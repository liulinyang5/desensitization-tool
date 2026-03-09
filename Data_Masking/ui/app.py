import os
import io
import json
import zipfile
from collections import defaultdict
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify, session
from werkzeug.utils import secure_filename
from typing import Dict, List, Any, Optional

# 动态计算项目根目录
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Data_Masking.masking import (
    MaskingStrategy, TypeBasedStrategy, ContextAwareStrategy, CustomReplacementStrategy,
    DataMasker, DocumentMasker
)
from Data_Masking.NER_model import NERModelLoader, batch_recognize_entities

# 创建Flask应用
app = Flask(__name__)
app.secret_key = os.urandom(24)

# 配置上传文件夹
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
OUTPUT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
MAP_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'maps')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(MAP_FOLDER, exist_ok=True)

# 允许上传的文件类型
ALLOWED_EXTENSIONS = {'md', 'txt'}

# 全局脱敏器实例
masker = DataMasker(mapping_file=os.path.join(MAP_FOLDER, 'masking_map.pkl'))
doc_masker = DocumentMasker(masker=masker, mapping_file=os.path.join(MAP_FOLDER, 'doc_masking_map.pkl'))

# 设置默认策略
type_strategy = TypeBasedStrategy()
context_strategy = ContextAwareStrategy(mapping_file=os.path.join(MAP_FOLDER, 'context_mapping.pkl'))
masker.set_default_strategy(context_strategy)

# 所有支持的实体类别
ALL_ENTITY_TYPES = [
    {'key': 'PER', 'label': '人名', 'default': True},
    {'key': 'ORG', 'label': '组织/机构名', 'default': True},
    {'key': 'LOC', 'label': '地址/地名(LOC)', 'default': True},
    {'key': 'GPE', 'label': '地址/地名(GPE)', 'default': True},
    {'key': 'PHONE', 'label': '电话号码', 'default': True},
    {'key': 'ID_CARD', 'label': '身份证号', 'default': False},
    {'key': 'BANK_CARD', 'label': '银行卡号', 'default': False},
    {'key': 'EMAIL', 'label': '邮箱', 'default': False},
    {'key': 'IP', 'label': 'IP地址', 'default': False},
    {'key': 'DATE', 'label': '日期', 'default': False},
    {'key': 'TIME', 'label': '时间', 'default': False},
    {'key': 'MONEY', 'label': '金额', 'default': False},
]


def allowed_file(filename):
    """检查文件类型是否允许上传"""
    if '.' not in filename:
        return False
    extension = filename.rsplit('.', 1)[1].lower()
    return extension in ALLOWED_EXTENSIONS


def _get_safe_filename(original_filename):
    """从上传文件名生成安全文件名，保留中文等 Unicode 字符"""
    import re
    # 去除路径分隔符和危险字符，保留中文等 Unicode 字符
    filename = os.path.basename(original_filename)
    filename = filename.replace('\x00', '')
    filename = re.sub(r'\.\.+', '.', filename)
    filename = filename.strip('. ')
    if not filename:
        filename = 'document.md'
    return filename


def _parse_entity_types(form):
    """从表单中解析用户勾选的实体类别列表"""
    selected = form.getlist('entity_types')
    if selected:
        return selected
    return None  # None 表示使用全部默认


def _apply_entity_types(entity_types):
    """设置 masker 的 enabled_entity_types"""
    masker.set_enabled_entity_types(entity_types)


def _group_entities(entities):
    """将同类型中互为子串的实体分组（Union-Find）。

    为每个实体添加 group_id 和 group_rep（组内最长实体文本），
    返回按组排列的实体列表（每组内最长的排在最前）。
    """
    n = len(entities)
    if n == 0:
        return entities

    # --- Union-Find ---
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # 按类型分桶
    by_type = defaultdict(list)
    for i, e in enumerate(entities):
        by_type[e['type']].append(i)

    # 同类型内，短串是长串的子串则合并
    for _type_key, indices in by_type.items():
        sorted_idx = sorted(indices, key=lambda i: len(entities[i]['span']))
        for i in range(len(sorted_idx)):
            for j in range(i + 1, len(sorted_idx)):
                si, sj = sorted_idx[i], sorted_idx[j]
                if entities[si]['span'] in entities[sj]['span']:
                    union(si, sj)

    # 收集每组的成员，选出最长 span 作为代表
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    group_id_counter = 0
    result = []
    for members in groups.values():
        rep_idx = max(members, key=lambda i: len(entities[i]['span']))
        rep_span = entities[rep_idx]['span']
        gid = group_id_counter
        group_id_counter += 1
        # 组内排序：最长的在前
        for idx in sorted(members, key=lambda i: -len(entities[i]['span'])):
            e = dict(entities[idx])
            e['group_id'] = gid
            e['group_rep'] = rep_span
            result.append(e)
    return result


@app.route('/')
def index():
    """首页"""
    return render_template(
        'index.html',
        entity_types=ALL_ENTITY_TYPES,
    )


@app.route('/upload', methods=['POST'])
def upload_file():
    """处理单文件上传或文本直接输入进行脱敏"""
    # 解析实体类别
    entity_types = _parse_entity_types(request.form)
    _apply_entity_types(entity_types)

    # 检查是否是文本直接输入
    direct_text = request.form.get('direct_text', '').strip()
    if direct_text:
        try:
            masked_text = masker.mask_text(direct_text)
            # 保存为文件以便复用结果页面
            output_filename = 'direct_input_masked.md'
            output_path = os.path.join(OUTPUT_FOLDER, output_filename)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(masked_text)
            flash('文本脱敏成功')
            return redirect(url_for('result', filename=output_filename))
        except Exception as e:
            flash(f'处理文本时出错: {str(e)}')
            return redirect(url_for('index'))

    # 文件上传处理
    if 'file' not in request.files:
        flash('没有选择文件或输入文本')
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        flash('没有选择文件')
        return redirect(url_for('index'))

    if not allowed_file(file.filename):
        flash(f'不支持的文件类型，请上传 {", ".join(ALLOWED_EXTENSIONS)} 格式的文件')
        return redirect(url_for('index'))

    filename = _get_safe_filename(file.filename)
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(file_path)

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        masked_text = masker.mask_text(content)

        original_name = os.path.splitext(filename)[0]
        masked_filename = f'{original_name}_masked.md'
        masked_path = os.path.join(OUTPUT_FOLDER, masked_filename)
        with open(masked_path, 'w', encoding='utf-8') as f:
            f.write(masked_text)

        flash('文档脱敏成功')
        return redirect(url_for('result', filename=masked_filename))
    except Exception as e:
        flash(f'处理文档时出错: {str(e)}')
        return redirect(url_for('index'))


@app.route('/preview', methods=['POST'])
def preview():
    """Step 1: 检测实体并展示预览，供用户勾选需要脱敏的实体"""
    # 解析实体类别
    entity_types = _parse_entity_types(request.form)
    _apply_entity_types(entity_types)

    # 获取文本内容（直接输入或文件上传）
    direct_text = request.form.get('direct_text', '').strip()
    content = None
    preview_filename = None

    if direct_text:
        content = direct_text
        preview_filename = 'direct_input.md'
        preview_path = os.path.join(UPLOAD_FOLDER, preview_filename)
        with open(preview_path, 'w', encoding='utf-8') as f:
            f.write(content)
    else:
        if 'file' not in request.files:
            flash('没有选择文件或输入文本')
            return redirect(url_for('index'))
        file = request.files['file']
        if file.filename == '':
            flash('没有选择文件')
            return redirect(url_for('index'))
        if not allowed_file(file.filename):
            flash(f'不支持的文件类型，请上传 {", ".join(ALLOWED_EXTENSIONS)} 格式的文件')
            return redirect(url_for('index'))
        preview_filename = _get_safe_filename(file.filename)
        preview_path = os.path.join(UPLOAD_FOLDER, preview_filename)
        file.save(preview_path)
        with open(preview_path, 'r', encoding='utf-8') as f:
            content = f.read()

    try:
        # 检测实体
        from collections import Counter
        entities = masker.detect_entities(content)

        # 统计每个 (span, type) 的出现次数
        span_counts = Counter()
        for e in entities:
            span_counts[(e['span'], e['type'])] += content.count(e['span'])

        # 去重后的实体列表（用于展示）
        unique_entities = []
        seen = set()
        for e in entities:
            key = (e['span'], e['type'])
            if key not in seen:
                seen.add(key)
                unique_entities.append({
                    'span': e['span'],
                    'type': e['type'],
                    'count': span_counts[key],
                    'prob': e.get('prob', 1.0),
                })

        # 对实体做子串分组
        unique_entities = _group_entities(unique_entities)

        # 构建分组映射存入 session，供 mask_selected 使用
        # { "span||type" : "representative_span" }
        entity_group_map = {}
        for e in unique_entities:
            entity_group_map[f"{e['span']}||{e['type']}"] = e['group_rep']

        # 存入 session
        session['preview_filename'] = preview_filename
        session['preview_entity_types'] = entity_types
        session['entity_group_map'] = entity_group_map

        return render_template(
            'preview.html',
            content=content,
            entities=unique_entities,
            filename=preview_filename,
            entity_types=ALL_ENTITY_TYPES,
        )
    except Exception as e:
        flash(f'检测实体时出错: {str(e)}')
        return redirect(url_for('index'))


@app.route('/mask_selected', methods=['POST'])
def mask_selected():
    """Step 2: 根据用户勾选的实体执行选择性脱敏"""
    preview_filename = session.get('preview_filename')
    if not preview_filename:
        flash('预览已过期，请重新上传')
        return redirect(url_for('index'))

    preview_path = os.path.join(UPLOAD_FOLDER, preview_filename)
    if not os.path.exists(preview_path):
        flash('原始文件不存在，请重新上传')
        return redirect(url_for('index'))

    with open(preview_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 恢复实体类别设置
    entity_types = session.get('preview_entity_types')
    _apply_entity_types(entity_types)

    # 解析用户勾选的实体（格式: span||type）
    selected_raw = request.form.getlist('selected_entities')
    selected_entities = []
    for item in selected_raw:
        if '||' in item:
            span, etype = item.split('||', 1)
            selected_entities.append((span, etype))

    # 利用分组信息：选中组内任一实体 → 自动包含同组所有实体
    entity_group_map_raw = session.get('entity_group_map', {})
    # 反向构建：representative → [(span, type), ...]
    rep_to_members = defaultdict(list)
    entity_rep = {}  # (span, type) → representative_span
    for key, rep in entity_group_map_raw.items():
        if '||' in key:
            span, etype = key.split('||', 1)
            rep_to_members[(rep, etype)].append((span, etype))
            entity_rep[(span, etype)] = rep

    # 扩展 selected_entities：如果选中了组内任何一个，则加入该组全部成员
    expanded = set(selected_entities)
    for span, etype in list(selected_entities):
        rep = entity_rep.get((span, etype), span)
        for member in rep_to_members.get((rep, etype), []):
            expanded.add(member)
    selected_entities = list(expanded)

    # 构建 entity_group_map 传给 masker：(span, type) → representative_span
    group_map_for_masker = {}
    for (span, etype) in selected_entities:
        rep = entity_rep.get((span, etype))
        if rep and rep != span:
            group_map_for_masker[(span, etype)] = rep

    try:
        masked_text = masker.mask_text(
            content,
            selected_entities=selected_entities,
            entity_group_map=group_map_for_masker,
        )

        original_name = os.path.splitext(preview_filename)[0]
        masked_filename = f'{original_name}_masked.md'
        masked_path = os.path.join(OUTPUT_FOLDER, masked_filename)
        with open(masked_path, 'w', encoding='utf-8') as f:
            f.write(masked_text)

        flash('文档脱敏成功')
        return redirect(url_for('result', filename=masked_filename))
    except Exception as e:
        flash(f'脱敏处理时出错: {str(e)}')
        return redirect(url_for('index'))


@app.route('/upload_batch', methods=['POST'])
def upload_batch():
    """批量文件/文件夹上传脱敏处理，同一 masker 实例确保映射一致"""
    entity_types = _parse_entity_types(request.form)
    _apply_entity_types(entity_types)

    files = request.files.getlist('files')
    if not files or all(f.filename == '' for f in files):
        flash('没有选择文件')
        return redirect(url_for('index'))

    # 过滤合法文件
    valid_files = [f for f in files if f.filename and allowed_file(f.filename)]
    if not valid_files:
        flash(f'没有支持的文件类型，请上传 {", ".join(ALLOWED_EXTENSIONS)} 格式的文件')
        return redirect(url_for('index'))

    # 创建批量输出子目录
    import time
    batch_id = str(int(time.time()))
    batch_dir = os.path.join(OUTPUT_FOLDER, f'batch_{batch_id}')
    os.makedirs(batch_dir, exist_ok=True)

    # 第一遍：读取所有文件内容，让 masker 建立统一映射
    file_contents = {}
    for f in valid_files:
        filename = _get_safe_filename(f.filename)
        content = f.read().decode('utf-8')
        file_contents[filename] = content
        masker.mask_text(content, save_mapping=False)

    # 第二遍：用已建立的映射进行替换
    masked_files = {}
    for filename, content in file_contents.items():
        masked_text = masker.mask_text(content, save_mapping=False)
        original_name = os.path.splitext(filename)[0]
        masked_filename = f'{original_name}_masked.md'
        masked_path = os.path.join(batch_dir, masked_filename)
        with open(masked_path, 'w', encoding='utf-8') as out:
            out.write(masked_text)
        masked_files[masked_filename] = masked_text

    masker._save_mapping()

    # 打包为 zip
    zip_filename = f'batch_{batch_id}_masked.zip'
    zip_path = os.path.join(OUTPUT_FOLDER, zip_filename)
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fname in masked_files:
            zf.write(os.path.join(batch_dir, fname), fname)

    flash(f'批量脱敏完成，共处理 {len(masked_files)} 个文件')
    return redirect(url_for('batch_result', zip_filename=zip_filename, batch_id=batch_id))


@app.route('/batch_result/<zip_filename>')
def batch_result(zip_filename):
    """批量处理结果页面"""
    batch_id = request.args.get('batch_id', '')
    batch_dir = os.path.join(OUTPUT_FOLDER, f'batch_{batch_id}')

    files_info = []
    if os.path.isdir(batch_dir):
        for fname in sorted(os.listdir(batch_dir)):
            fpath = os.path.join(batch_dir, fname)
            with open(fpath, 'r', encoding='utf-8') as f:
                content = f.read()
            files_info.append({'filename': fname, 'content': content[:500]})

    return render_template(
        'batch_result.html',
        zip_filename=zip_filename,
        files_info=files_info,
        batch_id=batch_id,
    )


@app.route('/unmask_batch', methods=['POST'])
def unmask_batch():
    """批量还原脱敏文件"""
    files = request.files.getlist('files')
    if not files or all(f.filename == '' for f in files):
        flash('没有选择文件')
        return redirect(url_for('index'))

    valid_files = [f for f in files if f.filename and allowed_file(f.filename)]
    if not valid_files:
        flash(f'没有支持的文件类型，请上传 {", ".join(ALLOWED_EXTENSIONS)} 格式的文件')
        return redirect(url_for('index'))

    import time
    batch_id = str(int(time.time()))
    batch_dir = os.path.join(OUTPUT_FOLDER, f'unbatch_{batch_id}')
    os.makedirs(batch_dir, exist_ok=True)

    unmasked_files = {}
    for f in valid_files:
        filename = _get_safe_filename(f.filename)
        content = f.read().decode('utf-8')
        unmasked_text = masker.unmask_text(content)
        original_name = os.path.splitext(filename)[0]
        unmasked_filename = f'{original_name}_unmasked.md'
        unmasked_path = os.path.join(batch_dir, unmasked_filename)
        with open(unmasked_path, 'w', encoding='utf-8') as out:
            out.write(unmasked_text)
        unmasked_files[unmasked_filename] = unmasked_text

    zip_filename = f'unbatch_{batch_id}_unmasked.zip'
    zip_path = os.path.join(OUTPUT_FOLDER, zip_filename)
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fname in unmasked_files:
            zf.write(os.path.join(batch_dir, fname), fname)

    flash(f'批量还原完成，共处理 {len(unmasked_files)} 个文件')
    return redirect(url_for('batch_unmask_result', zip_filename=zip_filename, batch_id=batch_id))


@app.route('/batch_unmask_result/<zip_filename>')
def batch_unmask_result(zip_filename):
    """批量还原结果页面"""
    batch_id = request.args.get('batch_id', '')
    batch_dir = os.path.join(OUTPUT_FOLDER, f'unbatch_{batch_id}')

    files_info = []
    if os.path.isdir(batch_dir):
        for fname in sorted(os.listdir(batch_dir)):
            fpath = os.path.join(batch_dir, fname)
            with open(fpath, 'r', encoding='utf-8') as f:
                content = f.read()
            files_info.append({'filename': fname, 'content': content[:500]})

    return render_template(
        'batch_unmask_result.html',
        zip_filename=zip_filename,
        files_info=files_info,
    )


@app.route('/result/<filename>')
def result(filename):
    """显示脱敏结果"""
    file_path = os.path.join(OUTPUT_FOLDER, filename)
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            masked_content = f.read()
        masked_entities = masker.get_masked_entities(masked_content)
        return render_template(
            'result.html',
            filename=filename,
            masked_content=masked_content,
            masked_entities=masked_entities
        )
    except Exception as e:
        flash(f'读取脱敏结果时出错: {str(e)}')
        return redirect(url_for('index'))


@app.route('/download/<filename>')
def download_file(filename):
    """下载文件"""
    filename = _get_safe_filename(filename)
    file_path = os.path.join(OUTPUT_FOLDER, filename)
    if not os.path.isfile(file_path):
        flash('文件不存在')
        return redirect(url_for('index'))
    return send_file(file_path, as_attachment=True, download_name=filename)


@app.route('/unmask/<filename>', methods=['POST'])
def unmask_file(filename):
    """恢复脱敏后的文件"""
    try:
        original_name = filename.replace('_masked.md', '')
        masked_file_path = os.path.join(OUTPUT_FOLDER, filename)

        if not os.path.exists(masked_file_path):
            raise FileNotFoundError(f"找不到脱敏文件: {filename}")

        with open(masked_file_path, 'r', encoding='utf-8') as f:
            masked_content = f.read()

        unmasked_content = masker.unmask_text(masked_content)

        unmasked_md_file_path = os.path.join(OUTPUT_FOLDER, f'{original_name}_unmasked.md')
        with open(unmasked_md_file_path, 'w', encoding='utf-8') as f:
            f.write(unmasked_content)

        flash('文档恢复成功')
        return redirect(url_for('unmasked_result', filename=os.path.basename(unmasked_md_file_path)))

    except Exception as e:
        flash(f'恢复文档时出错: {str(e)}')
        return redirect(url_for('result', filename=filename))


@app.route('/unmasked_result/<filename>')
def unmasked_result(filename):
    """显示恢复结果"""
    file_path = os.path.join(OUTPUT_FOLDER, filename)
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            unmasked_content = f.read()
        return render_template(
            'unmasked_result.html',
            filename=filename,
            unmasked_content=unmasked_content
        )
    except Exception as e:
        flash(f'读取恢复结果时出错: {str(e)}')
        return redirect(url_for('index'))


# ========== API 接口 ==========

@app.route('/api/mask_text', methods=['POST'])
def api_mask_text():
    """API接口 - 对文本进行脱敏处理"""
    data = request.json
    if not data or 'text' not in data:
        return jsonify({'error': '缺少必要的参数'}), 400

    entity_types = data.get('entity_types', None)
    _apply_entity_types(entity_types)

    try:
        masked_text = masker.mask_text(data['text'])
        return jsonify({
            'masked_text': masked_text,
            'masked_entities': {
                k: {'original_text': v[0], 'entity_type': v[1]}
                for k, v in masker.get_masked_entities(masked_text).items()
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/unmask_text', methods=['POST'])
def api_unmask_text():
    """API接口 - 恢复脱敏后的文本"""
    data = request.json
    if not data or 'masked_text' not in data:
        return jsonify({'error': '缺少必要的参数'}), 400
    try:
        unmasked_text = masker.unmask_text(data['masked_text'])
        return jsonify({'unmasked_text': unmasked_text})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/mask_document', methods=['POST'])
def api_mask_document():
    """API接口 - 对文档进行脱敏处理"""
    if 'file' not in request.files:
        return jsonify({'error': '没有选择文件'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': f'不支持的文件类型，请上传 {", ".join(ALLOWED_EXTENSIONS)} 格式的文件'}), 400

    entity_types = request.form.getlist('entity_types') or None
    _apply_entity_types(entity_types)

    filename = _get_safe_filename(file.filename)
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(file_path)

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        masked_text = masker.mask_text(content)

        original_name = os.path.splitext(filename)[0]
        masked_filename = f'{original_name}_masked.md'
        masked_path = os.path.join(OUTPUT_FOLDER, masked_filename)
        with open(masked_path, 'w', encoding='utf-8') as f:
            f.write(masked_text)

        return jsonify({
            'masked_md_file': masked_filename,
            'download_url': url_for('download_file', filename=masked_filename)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/unmask_document', methods=['POST'])
def api_unmask_document():
    """API接口 - 恢复脱敏后的文档"""
    data = request.json
    if not data or 'masked_file' not in data:
        return jsonify({'error': '缺少必要的参数'}), 400

    masked_file = data['masked_file']
    try:
        original_name = masked_file.replace('_masked.md', '')
        masked_file_path = os.path.join(OUTPUT_FOLDER, masked_file)

        if not os.path.exists(masked_file_path):
            raise FileNotFoundError(f"找不到脱敏文件: {masked_file}")

        with open(masked_file_path, 'r', encoding='utf-8') as f:
            masked_content = f.read()

        unmasked_content = masker.unmask_text(masked_content)

        unmasked_filename = f'{original_name}_unmasked.md'
        unmasked_path = os.path.join(OUTPUT_FOLDER, unmasked_filename)
        with open(unmasked_path, 'w', encoding='utf-8') as f:
            f.write(unmasked_content)

        return jsonify({
            'unmasked_md_file': unmasked_filename,
            'download_url': url_for('download_file', filename=unmasked_filename)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/get_mapping', methods=['GET'])
def api_get_mapping():
    """API接口 - 获取脱敏映射表"""
    try:
        mapping = {}
        for key, (original, entity_type) in masker.mapping.items():
            mapping[key] = {
                'original_text': original,
                'entity_type': entity_type
            }
        return jsonify({'mapping': mapping})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)

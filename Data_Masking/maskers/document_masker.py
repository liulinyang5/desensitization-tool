# 文档脱敏器 - 负责处理整个文档的脱敏和恢复

import os
import re
import json
from typing import Dict, List, Tuple, Union, Optional, Any

from .data_masker import DataMasker


class DocumentMasker:
    """文档脱敏器 - 负责处理整个文档的脱敏和恢复"""
    def __init__(self, masker: Optional[DataMasker] = None, mapping_file: str = "doc_masking_map.pkl"):
        # 数据脱敏器
        self.masker = masker if masker else DataMasker(mapping_file)

    def mask_markdown(self, markdown_content: str, save_mapping: bool = True) -> str:
        """对Markdown文本进行脱敏处理

        参数:
            markdown_content (str): 待脱敏的Markdown文本
            save_mapping (bool): 是否保存映射表，默认为True

        返回:
            str: 脱敏后的Markdown文本
        """
        # 第一遍扫描：收集所有实体并建立映射关系
        print("第一遍扫描：收集所有实体并建立映射关系...")
        self.masker.mask_text(markdown_content, save_mapping=False)

        # 第二遍：使用已建立的映射关系进行实际替换
        print("第二遍：使用已建立的映射关系进行实际替换...")

        paragraphs = re.split(r'(\n\n|\r\n\r\n)', markdown_content)

        masked_paragraphs = []
        for paragraph in paragraphs:
            if not paragraph.strip() or re.match(r'(\n\n|\r\n\r\n)', paragraph):
                masked_paragraphs.append(paragraph)
                continue
            masked_paragraph = self.masker.mask_text(paragraph, save_mapping=False)
            masked_paragraphs.append(masked_paragraph)

        masked_markdown = ''.join(masked_paragraphs)

        if save_mapping:
            self.masker._save_mapping()

        return masked_markdown

    def unmask_markdown(self, masked_markdown: str) -> str:
        """恢复脱敏后的Markdown文本

        参数:
            masked_markdown (str): 脱敏后的Markdown文本

        返回:
            str: 恢复后的Markdown文本
        """
        return self.masker.unmask_text(masked_markdown)

    def process_document_file(self, file_path: str, mask: bool, output_dir: str = "./output", save_mapping: bool = True) -> Tuple[str, str]:
        """处理文档文件（仅支持 MD/TXT），支持脱敏和恢复

        参数:
            file_path (str): 文档文件路径（.md 或 .txt）
            mask (bool): True表示脱敏，False表示恢复
            output_dir (str): 输出目录，默认为"./output"
            save_mapping (bool): 是否保存映射表，默认为True

        返回:
            Tuple[str, str]: (处理后的Markdown内容, 输出文件路径)
        """
        os.makedirs(output_dir, exist_ok=True)

        file_name = os.path.splitext(os.path.basename(file_path))[0]
        operation = "masked" if mask else "unmasked"
        md_output_path = os.path.join(output_dir, f"{file_name}_{operation}.md")

        # 直接读取文本文件内容
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        if mask:
            processed_content = self.mask_markdown(content, save_mapping=save_mapping)
        else:
            processed_content = self.unmask_markdown(content)

        with open(md_output_path, 'w', encoding='utf-8') as f:
            f.write(processed_content)

        return processed_content, md_output_path

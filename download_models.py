from modelscope import snapshot_download

if __name__ == '__main__':
    model_dir = snapshot_download('iic/nlp_raner_named-entity-recognition_chinese-base-generic')
    print(f'NER model downloaded to: {model_dir}')

"""对原始数据进行分词和编码，生成模型需要的数据。"""

import json
import random

from tqdm import tqdm

import config
from tokenizer import JiebaTokenizer


def create_samples(sentences, tokenizer):
    '''
    param:sentences 全部的样本句子
    param:tokenizer 分词器,对句子进行分词转换为index
    将处理后的原始数据转换为model需要的word2index的格式 并构建样本(input,target)
    '''
    samples = []

    for sentence in tqdm(sentences, desc='生成样本'):
        token_ids = tokenizer.encode(sentence)

        for index in range(len(token_ids) - config.SEQ_LEN):
            input_ids = token_ids[index:index + config.SEQ_LEN]
            target_id = token_ids[index + config.SEQ_LEN]

            samples.append({
                'input': input_ids,
                'target': target_id
            })

    return samples


def save_data(samples, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')


def process():
    # 1. 读取 row 文件夹中的对话
    sentences = []

    for file_path in config.RAW_DATA_DIR.glob('*.jsonl'):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)

                for sentence in data['dialog']:
                    # 删除句子开头的 user1：或 user2：
                    sentence = sentence.split('：', 1)[-1].strip()
                    sentences.append(sentence)

    # 2. 划分训练集和测试集
    random.seed(42)
    random.shuffle(sentences)

    split_index = int(len(sentences) * 0.8)
    train_sentences = sentences[:split_index]
    test_sentences = sentences[split_index:]

    # 3. 使用训练集建立词表
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    vocab_file = config.PROCESSED_DATA_DIR / 'vocab.txt'

    JiebaTokenizer.build_vocab(train_sentences, vocab_file)
    tokenizer = JiebaTokenizer.from_vocab(vocab_file)

    # 4. 把句子转换成训练样本
    train_samples = create_samples(train_sentences, tokenizer)
    test_samples = create_samples(test_sentences, tokenizer)

    # 5. 保存处理结果
    save_data(
        train_samples,
        config.PROCESSED_DATA_DIR / 'indexed_train.jsonl'
    )
    save_data(
        test_samples,
        config.PROCESSED_DATA_DIR / 'indexed_test.jsonl'
    )

    print('词表大小：', tokenizer.vocab_size)
    print('训练样本数量：', len(train_samples))
    print('测试样本数量：', len(test_samples))


if __name__ == '__main__':
    process()

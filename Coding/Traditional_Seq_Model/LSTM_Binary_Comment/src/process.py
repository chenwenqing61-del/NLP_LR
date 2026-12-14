# 数据预处理脚本
'''
读取数据 对数据进行去空、分词、构建符合model输入的数据格式
'''
import pandas as pd
from sklearn.model_selection import train_test_split
from tokenizer import JiebaTokenizer

import config

def process():

    print("开始进行数据处理")
    df = pd.read_csv(
        config.RAW_DATA_DIR/'online_shopping_10_cats.csv',
        usecols=['review','label'],
        encoding='utf-8')
    df = df.dropna()
    df['review'] = df['review'].str.strip()
    df = df[df['review'].ne('')]

    train_df,test_df = train_test_split(df,test_size=0.3,random_state=42)

    JiebaTokenizer.build_vocab(
        train_df['review'].tolist(),
        config.PROCESSED_DATA_DIR / 'vocab.txt'
    )

    tokenizer = JiebaTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'vocab.txt')

    train_df['review'] = train_df['review'].apply(lambda x : tokenizer.encode(x,seq_len=config.SEG_LEN))

    train_df.to_json(
        config.PROCESSED_DATA_DIR / 'indexed_train.jsonl',
        orient='records',
        lines=True
    )

    test_df['review'] = test_df['review'].apply(lambda x: tokenizer.encode(x,seq_len=config.SEG_LEN))

    test_df.to_json(
        config.PROCESSED_DATA_DIR / 'indexed_test.jsonl',
        orient='records',
        lines=True
    )

    print('数据处理完成')
    
if __name__== '__main__':
    process()
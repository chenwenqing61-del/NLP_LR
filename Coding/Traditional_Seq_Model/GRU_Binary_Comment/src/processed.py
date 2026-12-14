import pandas as pd
from sklearn.model_selection import train_test_split
from tokenizer import JiebaTokenizer

import config

def process():
    print("开始数据处理")

    #读取数据
    df = pd.read_csv(
        config.ROW_DATA_DIR / 'online_shopping_10_cats.csv',
        usecols=['review','label'],
        encoding='utf-8'
        )

    #数据处理
    df = df.dropna()
    df['review'] = df['review'].str.strip()
    df = df[df['review'].ne('')]

    #数据集划分
    train_df,test_df=train_test_split(df,test_size=0.2,random_state=42)

    #构建词表
    JiebaTokenizer.build_vocab(df['review'].tolist,config.PROCESSED_DATA_DIR/ 'vocab.txt')

    #构建Tokenizer对象
    tokenizer = JiebaTokenizer.from_vocab(config.POCESSED_DATA_DIR/'vocab_txt')

    #构建训练集和测试集并保存
    train_df['review'] = train_df['review'].apply(lambda x:tokenizer.encode(x,seq_len=config.SEQ_LEN))
    train_df.to_json(
        config.PROCESSED_DATA_DIR / 'indexed_train.jsonl',
        orient='records',
        lines=True
    )
    
    test_df['review'] = test_df['review'].apply(lambda x:tokenizer.encode(x,seq_len=config.SEQ_LEN))
    test_df.to_json(
        config.PROCESSED_DATA_DIR / 'indexed_test.jsonl',
        orient='records',
        lines=True
    )
    print('数据处理完成')

if __name__=='__main__':
    process()
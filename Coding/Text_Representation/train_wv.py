import jieba
from gensim.models import Word2Vec,KeyedVectors
import pandas as pd
#表示从该路径读取CSV文件，编码格式为utf-8，只读取review这一列
df = pd.read_csv("./Corpus/online_shopping_10_cats.csv",encoding='utf-8',usecols=['review'])
sentences = [[token for token in jieba.lcut(str(review)) if token.strip()!="" ] for review in df["review"]]

model = Word2Vec(
    sentences=sentences,
    vector_size=100, #词向量维度
    window=5, #上下文窗口大小
    min_count=2, #最小词频为2，低于这个词频的词语被忽略
    sg=1, #使用skip-gram模型
    workers=4 #使用4个线程进行训练
)

#.kv文件用于保存词向量，且只保存词向量，只能使用不能继续训练
model.wv.save_word2vec_format('./word_Vector/my_vectors.kv')
my_model = KeyedVectors.load_word2vec_format("./word_Vector/my_vectors.kv")
print(my_model)

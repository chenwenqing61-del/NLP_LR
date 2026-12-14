'''
使用gensim加载词向量
学会基本的词向量加载以及相似度计算
'''

from gensim.models import KeyedVectors
#You can get sgns.weibo.word.bz2 from https://pan.baidu.com/s/1zbuUJEEEpZRNHxZ7Gezzmw?_at_=1785842871214
model_path = './word_Vector/sgns.weibo.word.bz2' 
model = KeyedVectors.load_word2vec_format(model_path)
print(model.vector_size) #查看词向量的维度

print(model['地铁']) #查看某个词的向量

similarity = model.similarity("地铁","公交") #查看两个词的相似度
print("地铁和公交的相似度为：",similarity)

#找到与上班最相似的5个词
similar_words = model.most_similar(positive=["上班"],topn=5)
print("与上班最相似的词有：",similar_words)

#寻找与爸爸和女性最相似且与男性最不相似的词
result = model.most_similar(positive=["爸爸","女性"],negative=["男性"],topn=3)
print("与爸爸和女性最相似且与男性最不相似的词有：",result)

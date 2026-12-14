import torch
import torch.nn as nn
import jieba
from gensim.models import KeyedVectors
#加载词向量矩阵
word_vector = KeyedVectors.load_word2vec_format("./word_Vector/my_vectors.kv")

#构建词表和词向量
word2index = word_vector.key_to_index
embedding_dim = word_vector.vector_size
num_embeddings = len(word2index)

embedding_matrix = torch.zeros(num_embeddings,embedding_dim)
for word,index in word2index.items():
    embedding_matrix[index] = torch.tensor(word_vector[word])

embedding_layer = nn.Embedding.from_pretrained(embedding_matrix,freeze=False)

input_text = "我喜欢吃苹果"
input_tokens = jieba.lcut(input_text)
input_indices = [word2index[token] for token in input_tokens if token in word2index]

input_tensor = torch.tensor(input_indices).unsqueeze(0)  #使维度始终保持(batch_size, sequence_length, embedding_dim)

output = embedding_layer(input_tensor)
print(output.shape)


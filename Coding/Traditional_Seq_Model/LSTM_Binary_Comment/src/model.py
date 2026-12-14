# 模型结构定义

import torch
from torch import nn
import config
from torchinfo import summary

class ReviewAnalyzeModel(nn.Module):
    def __init__(self,vocab_size,padding_idx):
        '''
        vocab_size:表示词表大小
        padding_idx:表示padding token 的索引  -- 用于embeddin层初始化
        '''
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=config.EMBEDDING_DIM,
            padding_idx=padding_idx
        )

        self.LSTM = nn.LSTM(
            input_size = config.EMBEDDING_DIM,
            hidden_size = config.HIDDEN_DIM,
            batch_first=True
        )
        self.linear = nn.Linear(config.HIDDEN_DIM,1)

    def forward(slef,x):

        embd = slef.embedding(x)
        output,_ = slef.LSTM(embd) # output_size:(batch_size,seq_len,hidden_dim)
        result = slef.linear(output[:,-1,:]).squeeze(dim=1)# 将(batch_size,1)->一维(batch_size,)
        return result


if __name__ == '__main__':
    model=ReviewAnalyzeModel(vocab_size=1000,padding_idx=0)

    dummy_input = torch.randint(
        low=0,
        high=1000,
        size=(config.BATCH_SIZE,config.SEQ_LEN),
        dtype=torch.long
    )

    summary(model,dummy_input)



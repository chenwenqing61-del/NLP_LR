import torch
from torch import nn
from torchinfo import summary

import config

class TranslationEncoder(nn.Module):
    '''
    翻译模型编码器，基于双向 GRU
    先嵌入再进入GRU  
    '''
    def __init__(self,vocab_size,padding_index):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings = vocab_size,
            embedding_dim = config.EMBEDDING_DIM,
            padding_idx = padding_index
        )

        self.rnn = nn.GRU(
            input_size = config.EMBEDDING_DIM,
            hidden_size = config.ENCODER_HIDDEN_DIM,
            num_layers = config.ENCODER_LAYERS,
            batch_first = True,
            bidirectional = True
        )

    def forward(self,src):
        '''
        src 输入张量,形状(batch_size,seq_len)
        返回(输出张量，最终隐藏状态)
        '''
        embedded = self.embedding(src) #(batch+size,seq_len,embedding_dim)
        output,hidden = self.rnn(embedded)
        return output,hidden

class TranslationDecoder(nn.Module):
    '''
    翻译模型解码器，基于单向GRU
    '''
    def __init__(self,vocab_size,padding_index):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings = vocab_size,
            embedding_dim = config.EMBEDDING_DIM,
            padding_idx = padding_index
        )
        self.rnn = nn.GRU(
            input_size = config.EMBEDDING_DIM,
            hidden_size = config.DECODER_HIDDEN_DIM,
            batch_first = True
        ) 

        self.linear = nn.Linear(config.DECODER_HIDDEN_DIM,vocab_size)

    def forward(self,tgt,hidden):
        '''
        tgt:输入张量 (batch_size,1)
        '''
        embeded = self.embedding(tgt)
        output,hidden = self.rnn(embeded,hidden)
        output = self.linear(output)
        return output,hidden

if __name__=='__main__':
    encoder = TranslationEncoder(vocab_size=10000,padding_index=0)
    dummy_encoder_input = torch.randint(0,10000,size=(config.BATCH_SIZE,config.SEQ_LEN))
    summary(encoder,input_data=dummy_encoder_input)
    print('-'*100)

    decoder = TranslationDecoder(vocab_size=10000,padding_index=0)
    dummy_decoder_input = torch.randint(0,10000,size=(config.BATCH_SIZE,1))
    dummy_decoder_hidden = torch.randint(0,10000,size=(1,config.BATCH_SIZE,config.DECODER_HIDDEN_DIM))

    summary(decoder,input_data=[dummy_encoder_input,dummy_decoder_hidden])



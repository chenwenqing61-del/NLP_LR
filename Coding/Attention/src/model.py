import torch
from torch import nn
from torchinfo import summary
import config

class Attention(nn.Module):

    def forward(self,decoder_hidden,encoder_outputs):
        '''
        计算注意力权重和生成上下文向量
        decoder_hidden: (1,batch_size,hidden_size)当前时间步的解码器隐藏状态
        encoder_outputs:(batch_size,seq_len,hidden_size)编码器所有时间步的输出
        '''
        attention_scores = torch.bmm(
            decoder_hidden.transpose(0,1), #(batch_size,1,hidden_size)
            encoder_outputs.transpose(1,2) #(batch_size,hidden_size,seq_len)
        ) #bmm批量计算矩阵点积 (batch_size,1,seq_len)

        attention_weights = torch.softmax(attention_scores,dim=-1)
        #加权求和得到上下文向量
        context_vector = torch.bmm(
            attention_weights, #(batch_size,1,seq_len)
            encoder_outputs #( batch_size,seq_len,hidden_size)
        )
        return context_vector

class TranslationEncoder(nn.Module):
    '''
    嵌入层+双向GRU编码器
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
            bidirectional = True,
            batch_first = True
        )

    def forward(self,src):
        '''
        前向传播
        src:(batch_size,seq_len)
        return (encoder_outputs,encoder_hidden)
        '''
        embedded = self.embedding(src)
        output,hidden = self.rnn(embedded)
        return output,hidden


class TranslationDecoder(nn.Module):
    '''
    单向GRU+注意力机制解码器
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
        self.linear = nn.Linear(
            config.DECODER_HIDDEN_DIM*2,
            vocab_size
        )
        self.attention = Attention()

    def forward(self,tgt,hidden,encoder_outputs):
        '''
        tgt:当前输入token (batch_size,1)
        hidden:上一时间步隐藏状态(1,batch_size,hidden_size)
        encoder_outputs:编码器所有时间步输出(batch_size,seq_len,hidden_size)
        '''
        embedded = self.embedding(tgt)
        output,hidden = self.rnn(embedded,hidden)
        context_vector = self.attention(hidden,encoder_outputs)

        combined = torch.cat((output,context_vector),dim=2)
        output = self.linear(combined)

        return output,hidden
    

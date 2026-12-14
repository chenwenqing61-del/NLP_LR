import torch
from torch import nn
from torchinfo import summary
import config

class InputMethodModel(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=vocab_size,embedding_dim=config.EMBEDDING_DIM)
        self.rnn = nn.RNN(
            input_size=config.EMBEDDING_DIM,
            hidden_size=config.HIDDEN_SIZE,
            batch_first=True
        )
        self.linear = nn.Linear(in_features=config.HIDDEN_SIZE,out_features=vocab_size)
    def forward(self,x):
        embed = self.embedding(x)
        output,_=self.rnn(embed)

        result = self.linear(output[:, -1, :])
        return result

if __name__ == '__main__':
    model = InputMethodModel(vocab_size=20000).to('cuda')
    #输入一个实例
    dummy_input = torch.randint(
        low=0,
        high=20000,
        size=(config.BATCH_SIZE,config.SEQ_LEN),
        dtype=torch.long,
        device='cuda'
        )
    
    summary(model,input_data=dummy_input)

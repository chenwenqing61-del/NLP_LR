'''
对原始数据进行清洗、分词、编码与划分，最终生成模型课直接读取的标志格式数据集
并保存为jsonl文件中
'''
import time
import torch
import torch.nn  as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from dataset import get_dataloader
from model import InputMethodModel
from tokenizer import JiebaTokenizer
import config

def train_one_epoch(model,dataloader,loss_function,optimizer,device):

    total_loss = 0
    model.train()
    for inputs,targets in tqdm(dataloader,desc='训练'):
        inputs,targets = inputs.to(device),targets.to(device)
        outputs = model(inputs)
        optimizer.zero_grad()
        loss = loss_function(outputs,targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss/len(dataloader)
    return avg_loss

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("设备：",device)
    dataloader = get_dataloader()

    tokenizer = JiebaTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'vocab.txt')
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=config.LEARNING_RATE)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=config.LOG_DIR / time.strftime('%Y-%m-%d_%H-%M-%S'))

    best_loss = float('inf')

    for epoch in range(1, config.EPOCHS + 1):
        print(f'======== Epoch:{epoch} ==========')
        avg_loss = train_one_epoch(model,dataloader,loss_function,optimizer,device)
        print(f'Loss:{avg_loss:.4f}')

        #记录到tensorboard里面
        writer.add_scalar('Loss/train',avg_loss,epoch)

        if avg_loss<best_loss:
            best_loss = avg_loss
            #保存最优的一次模型
            torch.save(model.state_dict(),config.MODELS_DIR/'model.pt')
            print("模型保存成功")
    writer.close()
if __name__ == '__main__':
    train()

import torch
from torch.utils.data import Dataset,DataLoader
import pandas as pd

import config

class InputMethodDataset(Dataset):

    def __init__(self,file_path):
        #初始化数据集，读取jsonl文件数据并转为字典
        self.data = pd.read_json(file_path,lines=True).to_dict(orient='records')

    def __len__(self):
        #获取数据集样本数量
        return len(self.data)

    def __getitem__(self,index):
        #获取指定索引的数据样本
        input_tensor = torch.tensor(self.data[index]['input'],dtype=torch.long)
        target_tensor = torch.tensor(self.data[index]['target'],dtype=torch.long)
        return (input_tensor,target_tensor)

def get_dataloader(train=True):

    file_name = 'indexed_train.jsonl' if train else 'indexed_test.jsonl'
    dataset = InputMethodDataset(config.PROCESSED_DATA_DIR / file_name)

    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=train)

if __name__ == '__main__':
    dataloader=get_dataloader()
    for input_tensor,target_tensor in dataloader:
        print(input_tensor.shape,target_tensor.shape)
        break

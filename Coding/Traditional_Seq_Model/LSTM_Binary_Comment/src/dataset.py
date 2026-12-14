# 自定义 dataset，并包装为dataloader格式
import torch
from torch.utils.data import Dataset,DataLoader
import pandas as pd
import config

class ReviewAnalyzeDataset(Dataset):
    def __init__(self,file_path):
        #初始化数据
        self.data = pd.read_json(file_path,lines=True).to_dict(orient='records')

    def __len__(self):
        # 放回数据条数
        return len(self.data)

    def __getitem__(self,index):
        # 构建input,target  并返回tensor格式
        input_tensor = torch.tensor(self.data[index]['review'])
        target_tensor = torch.tensor(self.data[index]['label'],dtype=torch.float)
        return input_tensor,target_tensor

def get_dataloader(train=True):
    file_name = 'indexed_train.jsonl' if train else 'indexed_test.jsonl'

    dataset = ReviewAnalyzeDataset(config.PROCESSED_DATA_DIR/ file_name)

    return DataLoader(dataset,batch_size=config.BATCH_SIZE,shuffle=True)

if __name__ =='__main__':
    dataloader=get_dataloader()
    for input_tensor,target_tensor in dataloader:
        print(input_tensor.shape,target_tensor.shape)
        break

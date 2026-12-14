import torch
from torch.utils.data import Dataset,DataLoader
import config
import pandas as pd

class ReviewAnalyzeDataset(Dataset):
    def __init__(self,file_path):
        self.data = pd.read_json(file_path,lines=True).to_dict(orient='records')

    def __len__(self):
        return len(self.data)

    def __getitem__(self,index):
        input_tensor = torch.tensor(self.data[index]['review'],dtype=torch.long)
        target_tensor = torch.tensor(self.data[index]['label'],dtype=torch.float)
        return input_tensor,target_tensor

def get_dataloader(train:bool = True):

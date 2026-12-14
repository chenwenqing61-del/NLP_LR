import torch
from tqdm import tqdm
from tokenizer import JiebaTokenizer
import config
from model import InputMethodModel
from dataset import get_dataloader
from predict import predict_batch

def evaluate(model,dataloader,device):
    total_count = 0
    top1_correct = 0
    topk_correct=0
    model.eval()

    for inputs,targets in tqdm(dataloader,desc="评估"):
        inputs,targets = inputs.to(device),targets.to(device)

        predict_ids = predict_batch(inputs,model)

        for pred,target in zip(predict_ids,targets): 
            if pred[0] == target:
                top1_correct +=1
            if target in pred:
                topk_correct +=1
            total_count+=1
    top1_acc = top1_correct/total_count
    topk_acc = topk_correct/total_count

    return top1_acc,topk_acc

def run_evaluate():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = JiebaTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'vocab.txt')
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt', map_location=device))
    dataloader = get_dataloader(train=False)
    top1_acc,topk_acc = evaluate(model,dataloader,device)

    print("====== 评估结果 ======")
    print(f'Top-1准确率:{top1_acc:.4f}')
    print(f'Top-5准确率:{topk_acc:.4f}')

if __name__ == "__main__":
    run_evaluate()

import torch
from model import InputMethodModel
from tokenizer import JiebaTokenizer
import config

def predict_batch(input_tensor,model):
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        predict_ids = torch.topk(output,k=5,dim=-1).indices
    return predict_ids.tolist()

def predict(text,model,tokenizer,device):
    input_ids = tokenizer.encode(text)

    input_tensor = torch.tensor([input_ids],dtype=torch.long,device=device)

    topk_ids = predict_batch(input_tensor,model)
    return [tokenizer.index2word[topk_id] for topk_id in topk_ids[0]]

def run_predict():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tokenizer = JiebaTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'vocab.txt')

    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt', map_location=device))

    print('请输入词语：（输入q或者quit退出系统）')

    text = ''
    while True:
        user_input = input('>')
        if user_input in ['q','quit']:
            print('感谢使用！')
            break
        if not user_input:
            print("请输入词语！")
            continue
        text+=user_input
        print('历史输入：',text)

        topk_tokens = predict(text,model,tokenizer,device)
        print('预测结果：',topk_tokens)
if __name__ == '__main__':
    run_predict()

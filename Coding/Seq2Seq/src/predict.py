import torch
from tokenizer import ChineseTokenizer,EnglishTokenizer
from model import TranslationDecoder,TranslationEncoder
import config

def predict_batch(input_tensor,encoder,decoder,en_tokenizer,device):
    encoder.eval()
    decoder.eval()

    with torch.no_grad():
        encoder_output,encoder_hidden = encoder(input_tensor)

        context_vector = torch.cat([encoder_hidden[-2],encoder_hidden[-1]],dim=1)#(1,512)(1,512) (2,1024)
        batch_size = input_tensor.shape[0]
        decoder_input = torch.full(
            size=(batch_size,1),
            fill_value=en_tokenizer.sos_token_index,
            device=device
        )

        decoder_hidden = context_vector.unsqueeze(0)

        generated = [[] for _ in range(batch_size)]
        finished = [False for _ in range(batch_size)]

        for step in range(1,config.SEQ_LEN):
            decoder_output,decoder_hidden = decoder(decoder_input,decoder_hidden)
            predict_indexes = decoder_output.argmax(dim=-1)

            for i in range(batch_size):
                if finished[i]:
                    continue
                token_id = predict_indexes[i].item()
                if token_id == en_tokenizer.eos_token_index:
                    finished[i] = True
                    continue
                generated[i].append(token_id)

            if all(finished):
                break
            decoder_input = predict_indexes
    return generated

def predict(zh_sentence,encoder,decoder,zh_tokenizer,en_tokenizer,device):

    input_ids = zh_tokenizer.encode(zh_sentence,seq_len=config.SEQ_LEN,add_sos_eos=False)
    input_tensor = torch.tensor([input_ids],device=device)
    generated = predict_batch(input_tensor,encoder,decoder,en_tokenizer,device)
    en_indexes = generated[0]
    en_sentence = en_tokenizer.decode(en_indexes)

    return en_sentence

def run_predict():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    encoder = TranslationEncoder(zh_tokenizer.vocab_size,zh_tokenizer.pad_token_index).to(device)
    decoder = TranslationDecoder(en_tokenizer.vocab_size,en_tokenizer.pad_token_index).to(device)
    encoder.load_state_dict(torch.load(config.MODELS_DIR / 'encoder.pt',weights_only=True))
    decoder.load_state_dict(torch.load(config.MODELS_DIR / 'decoder.pt',weights_only=True))

    print("欢迎使用翻译系统，请输入中文句子：（输入q或quit退出）")
    while True:
        user_input = input('中文：')
        if user_input in ['q','quit']:
            print('谢谢使用，再见！')
            break
        if not user_input :
            print('请输入内容')
            continue

        result = predict(user_input,encoder,decoder,zh_tokenizer,en_tokenizer,device)
        print(f'英文：{result}')

if __name__=='__main__':
    run_predict()



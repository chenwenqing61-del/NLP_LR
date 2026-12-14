import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm
import config
from tokenizer import ChineseTokenizer,EnglishTokenizer
from model import TranslationDecoder,TranslationEncoder
from predict import predict_batch
from dataset import getdataloader

def evaluate(dataloader,encoder,decoder,zh_tokenizer,en_tokenizer,device):
    all_references = []
    all_predictions = []

    special_tokens = [
        zh_tokenizer.pad_token_index,
        zh_tokenizer.eos_token_index,
        zh_tokenizer.sos_token_index
    ]

    for src,tgt in tqdm(dataloader,desc='评估'):

        src = src.to(device)
        tgt = tgt.tolist()

        predict_indexes = predict_batch(src,encoder,decoder,en_tokenizer,device)
        all_predictions.extend(predict_indexes)

        for indexes in tgt:
            indexes = [index for index in indexes if index not in special_tokens]
            all_references.append([indexes])
    bleu = corpus_bleu(all_references,all_predictions)
    return bleu

def run_evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    encoder = TranslationEncoder(
        zh_tokenizer.vocab_size,
        zh_tokenizer.pad_token_index
    ).to(device)
    decoder = TranslationDecoder(
        en_tokenizer.vocab_size,
        en_tokenizer.pad_token_index
    ).to(device)
    encoder.load_state_dict(torch.load(config.MODELS_DIR / 'encoder.pt',weights_only=True))
    decoder.load_state_dict(torch.load(config.MODELS_DIR / 'decoder.pt',weights_only=True))

    dataloader = getdataloader(train=False)

    bleu = evaluate(dataloader,encoder,decoder,zh_tokenizer,en_tokenizer,device)

    print('==========评估结果==========')
    print(f'BLEU:{bleu:.2f}')
    print('==========评估结果==========')

if __name__ =='__main__':
    run_evaluate()



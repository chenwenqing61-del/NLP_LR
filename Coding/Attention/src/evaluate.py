import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm
import config
from tokenizer import EnglishTokenizer,ChineseTokenizer
from model import TranslationEncoder,TranslationDecoder
from predict import predict_batch
from dataset import get_dataloader

def evaluate(dataloader,encoder,decoder,zh_tokenizer,en_tokenizer,device):
    '''
    计算BLEU分数
    '''
    all_references = []
    all_predictions = []
    special_tokens = [
        zh_tokenizer.pad_token_index,
        zh_tokenizer.sos_token_index, 
        zh_tokenizer.eos_token_index,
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
def run_evaluation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataloader = get_dataloader(False)
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')
    encoder = TranslationEncoder(vocab_size=zh_tokenizer.vocab_size,padding_index=zh_tokenizer.pad_token_index).to(device)
    decoder = TranslationDecoder(vocab_size=en_tokenizer.vocab_size,padding_index=en_tokenizer.pad_token_index).to(device)
    checkpoint = torch.load(
        config.MODELS_DIR / 'best_model.pth',
        map_location=device,
        weights_only = False
    )
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    decoder.load_state_dict(checkpoint['decoder_state_dict'])

    bleu = evaluate(dataloader,encoder,decoder,zh_tokenizer,en_tokenizer,device)
    print('========== 评估结果 ==========')
    print(f'BLEU: {bleu:.2f}')
    print('=============================')

if __name__=='__main__':
    run_evaluation()
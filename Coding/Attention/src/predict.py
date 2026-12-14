import torch
from tokenizer import EnglishTokenizer,ChineseTokenizer
from model import TranslationEncoder,TranslationDecoder
import config

def predict_batch(input_tensor,encoder,decoder,en_tokenizer,device):
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        encoder_output,encoder_hidden = encoder(input_tensor)
        context_vector = torch.cat((encoder_hidden[-2],encoder_hidden[-1]),dim=1)
        batch_size = input_tensor.size(0)
        decoder_input = torch.full(
            size=(batch_size,1),
            fill_value = en_tokenizer.sos_token_index,
            device = device
        )
        decoder_hidden = context_vector.unsqueeze(0)

        generated = [[] for _ in range(batch_size)]
        finished = [False for _ in range(batch_size)]
        for step in range(1,config.SEQ_LEN):
            decoder_output,decoder_hidden = decoder(
                decoder_input,decoder_hidden,encoder_output
            )
            predict_indexes = decoder_output.argmax(dim=-1)

            for i in range(batch_size):
                if finished[i]:
                    continue
                token_id = predict_indexes[i].item()
                if token_id == en_tokenizer.eos_token_index:
                    finished[i] = True
                else:
                    generated[i].append(token_id)
            if all(finished):
                break
            decoder_input = predict_indexes
        return generated
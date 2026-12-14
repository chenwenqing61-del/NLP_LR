import torch
from tokenizer import ChineseTokenizer,EnglishTokenizer
from model import TranslationModel
import config

def predict_batch(input_tensor,model,en_tokenzier,device):
    model.eval()
    with torch.no_grad():
        src_pad_mask = (input_tensor == model.src_embedding.padding_idx)
        memory = model.encode(src=input_tensor,
                              src_pad_mask=src_pad_mask)

        batch_size = input_tensor.shape[0]
        decoder_input = torch.full(
            size=(batch_size,1),
            fill_value=en_tokenzier.sos_token_index,
            dtype=torch.long,
            device=device
        )

        generated = [[] for _ in range(batch_size)]
        finished = [False for _ in range(batch_size)]

        for step in range(1,config.SEQ_LEN):
            tgt_mask = torch.triu(
                torch.ones(decoder_input.shape[1], decoder_input.shape[1], dtype=torch.bool, device=device),
                diagonal=1
            )

            tgt_pad_mask = (decoder_input == en_tokenzier.pad_token_index)

            decoder_output = model.decode(decoder_input,memory,tgt_mask,tgt_pad_mask,src_pad_mask)

            predict_indexes = decoder_output[:,-1,:].argmax(dim=-1)

            for i in range(batch_size):
                if finished[i]:
                    continue
                if predict_indexes[i].item() ==en_tokenzier.eos_token_index:
                    finished[i] = True
                    continue
                generated[i].append(predict_indexes[i].item())

            if all(finished):
                break
            decoder_input = torch.cat([decoder_input,predict_indexes.unsqueeze(1)],dim=1)
        return generated



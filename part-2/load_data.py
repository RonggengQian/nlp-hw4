import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
BOS_IDX = 0

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
        self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        self.encoder_ids = []
        self.encoder_masks = []
        self.decoder_inputs = []
        self.decoder_targets = []
        self.initial_decoder_inputs = []
        nls = load_lines(os.path.join(data_folder, f'{split}.nl'))
        sqls = load_lines(os.path.join(data_folder, f'{split}.sql')) if split != 'test' else [None] * len(nls)
        for nl, sql in zip(nls, sqls):
            encode = tokenizer(nl, return_tensors='pt')
            self.encoder_ids.append(encode['input_ids'].squeeze(0))
            self.encoder_masks.append(encode['attention_mask'].squeeze(0))
            bos = torch.tensor([BOS_IDX])
            self.initial_decoder_inputs.append(bos)
            if split != 'test':
                sqlids = tokenizer(sql, return_tensors='pt')['input_ids'].squeeze(0)
                self.decoder_inputs.append(torch.cat([bos, sqlids[:-1]]))
                self.decoder_targets.append(sqlids)
    
    def __len__(self):
        return len(self.encoder_ids)

    def __getitem__(self, idx):
        if self.split != 'test':
            return (self.encoder_ids[idx], self.encoder_masks[idx], self.decoder_inputs[idx], self.decoder_targets[idx], self.initial_decoder_inputs[idx])
        else:
            return (self.encoder_ids[idx], self.encoder_masks[idx], self.initial_decoder_inputs[idx])
        

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = []
    encoder_masks = []
    decoder_inputs = []
    decoder_targets = []
    initial_decoder_inputs = []
    for a, b, c, d, e in batch:
        encoder_ids.append(a)
        encoder_masks.append(b)
        decoder_inputs.append(c)
        decoder_targets.append(d)
        initial_decoder_inputs.append(e)
    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_masks = pad_sequence(encoder_masks, batch_first=True, padding_value=0)
    decoder_inputs = pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_IDX)
    initial_decoder_inputs = torch.cat(initial_decoder_inputs)
    return encoder_ids, encoder_masks, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = []
    encoder_masks = []
    initial_decoder_inputs = []
    for a, b, c in batch:
        encoder_ids.append(a)
        encoder_masks.append(b)
        initial_decoder_inputs.append(c)
    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_masks = pad_sequence(encoder_masks, batch_first=True, padding_value=0)
    initial_decoder_inputs = torch.cat(initial_decoder_inputs)
    return encoder_ids, encoder_masks, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    # TODO
    train_x = load_lines(os.path.join(data_folder, 'train.nl'))
    train_y = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_x = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y = load_lines(os.path.join(data_folder, 'dev.sql'))
    test_x = load_lines(os.path.join(data_folder, 'test.nl'))
    return train_x, train_y, dev_x, dev_y, test_x
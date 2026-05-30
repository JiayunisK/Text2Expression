import torch
from torch.utils import data
import numpy as np
from os.path import join as pjoin
import random
import codecs as cs
from tqdm.auto import tqdm
from utils.word_vectorizer import WordVectorizer, POS_enumerator

import pandas as pd
import pdb

class Text2ExpressionDataset(data.Dataset):
    data_root = './data/emo'
    min_motion_len=40
    dim_pose = None
    max_motion_length = 252
    def __init__(self, opt, split, mode='train', accelerator=None):
        self.max_text_len = getattr(opt, 'max_text_len', 60)
        self.unit_length = getattr(opt, 'unit_length', 4)
        self.mode = mode
        motion_dir = pjoin(self.data_root, 'demo_data')
        text_dir = pjoin(self.data_root, 'texts')

        if mode not in ['train', 'eval','gt_eval']:
            raise ValueError(f"Mode '{mode}' is not supported. Please use one of: 'train', 'eval', 'gt_eval', 'xyz_gt','hml_gt'.")
        if mode in ['gt_eval','eval', 'train']:
            self.w_vectorizer = WordVectorizer(opt.glove_dir, 'our_vab')
        
        data_dict = {}
        id_list = []
        split_file = pjoin(self.data_root, f'{split}.txt')
        with cs.open(split_file, 'r') as f:
            for line in f.readlines():
                id_list.append(line.strip())

        name_list = []
        length_list = []
        for name in tqdm(id_list,disable=not accelerator.is_local_main_process if accelerator is not None else False):
            try:
                motion = pd.read_csv(pjoin(motion_dir, name + '.csv')).values[:, 2:]   #(length,dim)
                if (len(motion)) < self.min_motion_len or (len(motion) >= 300):
                    continue
                text_data = []
                with cs.open(pjoin(text_dir, name + '.txt')) as f:
                    for line in f.readlines():
                        text_dict = {}
                        line_split = line.strip().split('#')
                        caption = line_split[0]
                        tokens = line_split[1].split(' ')
                        text_dict['caption'] = caption
                        text_dict['tokens'] = tokens
                        text_data.append(text_dict)
        
                data_dict[name] = {'motion': motion,
                                    'length': len(motion),
                                    'text':[text_dict]}
                name_list.append(name)
                length_list.append(len(motion))
            except:
                pass

        self.data_dict = data_dict
        self.name_list = np.array(name_list)

    def __len__(self):
        return len(self.data_dict)

    def __getitem__(self, idx):
        data = self.data_dict[self.name_list[idx]]
        motion, m_length, text_list = data['motion'].astype(np.float32), data['length'], data['text']

        # Randomly select a caption
        text_data = random.choice(text_list)
        caption = text_data['caption']

        "crop motion"
        if self.mode in ['eval','gt_eval']:
            # Crop the motions in to times of 4, and introduce small variations
            if self.unit_length < 10:
                coin2 = np.random.choice(['single', 'single', 'double'])
            else:
                coin2 = 'single'
            if coin2 == 'double':
                m_length = (m_length // self.unit_length - 1) * self.unit_length
            elif coin2 == 'single':
                m_length = (m_length // self.unit_length) * self.unit_length
            idx = random.randint(0, len(motion) - m_length)
            motion = motion[idx:idx+m_length]
        elif m_length >= self.max_motion_length:
            idx = random.randint(0, len(motion) - self.max_motion_length)
            motion = motion[idx: idx + self.max_motion_length]
            m_length = self.max_motion_length
        
        "pad motion"
        if m_length < self.max_motion_length:
            motion = np.concatenate([motion,
                                        np.zeros((self.max_motion_length - m_length, motion.shape[1]))
                                        ], axis=0)
        assert len(motion) == self.max_motion_length

        if self.mode in ['gt_eval', 'eval']:
            "word embedding for text-to-motion evaluation"
            tokens = text_data['tokens']
            if len(tokens) < self.max_text_len:
                # pad with "unk"
                tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
                sent_len = len(tokens)
                tokens = tokens + ['unk/OTHER'] * (self.max_text_len + 2 - sent_len)
            else:
                # crop
                tokens = tokens[:self.max_text_len]
                tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
                sent_len = len(tokens)
            pos_one_hots = []
            word_embeddings = []
            for token in tokens:
                word_emb, pos_oh = self.w_vectorizer[token]
                pos_one_hots.append(pos_oh[None, :])
                word_embeddings.append(word_emb[None, :])
            pos_one_hots = np.concatenate(pos_one_hots, axis=0)
            word_embeddings = np.concatenate(word_embeddings, axis=0)
            return word_embeddings, pos_one_hots, caption, sent_len, motion, m_length, '_'.join(tokens)
        
        return caption, motion, m_length


class EMO(Text2ExpressionDataset):
    def __init__(self, opt, split="train", mode='train', accelerator=None):
        self.data_root = './data/emo'
        self.min_motion_len = 24
        self.dim_pose = 61
        self.max_motion_length = 252
        if accelerator:
            accelerator.print('\n Loading %s mode EMO %s dataset ...' % (mode,split))
        else:
            print('\n Loading %s mode EMO dataset ...' % mode)
        super(EMO, self).__init__(opt, split, mode, accelerator)
        
            


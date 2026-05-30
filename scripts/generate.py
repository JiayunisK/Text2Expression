import sys
import os

import torch
import numpy as np
from os.path import join as pjoin
import utils.paramUtil as paramUtil
from utils.plot_script import *

from utils.utils import *
from utils.motion_process import recover_from_ric
from accelerate.utils import set_seed
from models.gaussian_diffusion import DiffusePipeline
from options.generate_options import GenerateOptions
from utils.model_load import load_model_weights
from motion_loader import get_dataset_loader
from models import build_models
import pdb

if __name__ == '__main__':
    
    parser = GenerateOptions()
    opt = parser.parse()
    set_seed(opt.seed)
    device_id = opt.gpu_id
    device = torch.device('cuda:%d' % device_id if torch.cuda.is_available() else 'cpu')
    opt.device = device
    
    assert opt.dataset_name == 'emo'

    if opt.text_prompt != '':
        texts = [opt.text_prompt]
        opt.num_samples = 1
        motion_lens = [opt.motion_length * opt.fps]

    elif opt.input_text != '':
        with open(opt.input_text, 'r') as fr:
            texts = [line.strip() for line in fr.readlines()]
        opt.num_samples = len(texts)
        if opt.input_lens != '':
            with open(opt.input_lens, 'r') as fr:
                motion_lens = [int(line.strip()) for line in fr.readlines()]
            assert len(texts)==len(motion_lens), f'Please ensure that the motion length in {opt.input_lens} corresponds to the text in {opt.input_text}.'
        else:
            motion_lens = [opt.motion_length * opt.fps for _ in range(opt.num_samples)]
    # Or usining texts in dataset 
    else:
        gen_datasetloader = get_dataset_loader(opt, opt.num_samples, mode='hml_gt',split='test')
        texts, _, motion_lens = next(iter(gen_datasetloader))

    # load model
    model = build_models(opt)
    ckpt_path = pjoin(opt.model_dir, opt.which_ckpt + '.tar')  
    niter = load_model_weights(model, ckpt_path, use_ema=not opt.no_ema)

    # Create a pipeline for generation in diffusion model framework
    pipeline = DiffusePipeline(
        opt = opt,
        model = model, 
        diffuser_name = opt.diffuser_name, 
        device=device,
        num_inference_steps=opt.num_inference_steps,
        torch_dtype=torch.float32,
        )

    pred_motions = pipeline.generate(texts, torch.LongTensor([int(x) for x in motion_lens]))

    out_path = opt.output_dir
    if out_path == '':
        out_path = pjoin(opt.save_root,
                                'samples_iter{}_seed{}'.format(niter, opt.seed))
        if opt.text_prompt != '':
            out_path += '_' + opt.text_prompt.replace(' ', '_').replace('.', '')
        elif opt.input_text != '':
            out_path += '_' + os.path.basename(opt.input_text).replace('.txt', '').replace(' ', '_').replace('.', '')
    os.makedirs(out_path,exist_ok=True)

    npy_dir = pjoin(out_path, 'motions_npy')
    os.makedirs(npy_dir,exist_ok=True)
    print(f"saving results npy file to [{npy_dir}]")
   

    for i, motion in enumerate(pred_motions):

        motion = motion.cpu().numpy()
        npy_name = f'{i:03}.npy'
        motion = motion_temporal_filter(motion, sigma=1)
        np.save(pjoin(npy_dir, npy_name), motion)


    with open(pjoin(out_path, 'results.txt'), 'w') as fw:
        fw.write('\n'.join(texts))
    with open(pjoin(out_path, 'results_lens.txt'), 'w') as fw:
        fw.write('\n'.join([str(l) for l in motion_lens]))

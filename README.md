# Installation and Usage

This project was tested with Python 3.8, PyTorch 1.10.0 + CUDA 11.1, and a conda environment named `t2e`.

All commands below should be run from the project root:

```bash
cd Text2Expression
```

## 1. Create the Environment

```bash
conda create -n t2e python=3.8 -y
conda activate t2e
pip install -r requirements.txt
```

If the PyTorch CUDA wheel cannot be resolved automatically, install PyTorch first and then rerun the requirements command:

```bash
pip install torch==1.10.0+cu111 torchvision==0.11.0+cu111 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip install -r requirements.txt
```

## 2. Prepare Data and Checkpoints

Large data files, pretrained evaluator weights, GloVe-style word vectors, and training checkpoints are not included in Git. Download the required files first:

- Pretrained generation model: [Google Drive](https://drive.google.com/file/d/1goV_5yn2dMcU0KaZ0Yxq8uUkXr4XhErD/view?usp=drive_link)
- Pretrained evaluator model: [Google Drive](https://drive.google.com/file/d/1gHBp51_HEHb14kV77GRsqS8QOF0-e9bB/view?usp=drive_link)
- NSFE dataset: [Google Drive](https://drive.google.com/file/d/15Cdw8LuAqyz33VHCX4CguNeJUwf_TmmR/view?usp=drive_link)

After downloading, place or extract them manually using this layout:

```text
Text2Expression/
├── data/
│   ├── emo/
│   │   ├── demo_data/
│   │   │   ├── 1.csv
│   │   │   └── ...
│   │   ├── texts/
│   │   │   ├── 1.txt
│   │   │   └── ...
│   │   ├── train.txt
│   │   ├── val.txt
│   │   ├── test.txt
│   │   └── train_val.txt
│   ├── glove/
│   │   ├── our_vab_data.npy
│   │   ├── our_vab_idx.pkl
│   │   └── our_vab_words.pkl
│   └── pretrained_models/
│       └── emo/
│           └── text_mot_match/
│               └── model/
│                   └── finest.tar
└── checkpoints/
    └── emo/
        └── emo_condunet1d_lr1e-4/
            ├── opt.txt
            └── model/
                └── latest.tar
```

The evaluator checkpoint should be located at:

```text
data/pretrained_models/emo/text_mot_match/model/finest.tar
```

A trained generation checkpoint should be located at:

```text
checkpoints/emo/emo_condunet1d_lr1e-4/model/latest.tar
```

## 3. Train

Start a new training run:

```bash
conda activate t2e
python scripts/train.py \
  --name train \
  --model-ema
```

## 4. Evaluate

Evaluate a checkpoint trained with EMA:

```bash
conda activate t2e
python scripts/evaluation.py \
  --opt_path checkpoints/emo/emo_condunet1d_lr1e-4/opt.txt \
  --which_ckpt latest \
  --no_fp16
```

Use `--no_fp16` to avoid CLIP Half/Float dtype conflicts during text encoding.


# Training

MuseCritic uses two optimization stages.

## Stage I: Critique SFT

`sft_train.sh` fine-tunes
[MOSS-Audio-8B-Instruct](https://github.com/OpenMOSS/MOSS-Audio/tree/main)
on `dataset/sft_train.jsonl`, teaching the model to generate one critique that
covers all five aesthetic dimensions.

```bash
bash train/sft_train.sh
```

## Stage II: Reward Modeling

Starting from the Stage-I SFT model, `rm_train.py` initializes a
five-dimensional reward head and trains MuseCritic on `dataset/rm_train.jsonl`.
The LM backbone and reward head are conditioned on the song, rubric, and
self-generated critique, while expert mean ratings are used as regression
targets.

Launch Stage II with DeepSpeed:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 deepspeed train/rm_train.py
```

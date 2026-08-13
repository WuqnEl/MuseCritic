<div align="center">
  <h1>MuseCritic</h1>
  <p><b>Learning Multi-Aspect Song Rewards through Natural-Language Aesthetic Critiques</b></p>

  <p>
    <a href="https://arxiv.org/abs/2608.11755"><img src="https://img.shields.io/badge/Paper-arXiv%3A2608.11755-b31b1b?logo=arxiv" alt="Paper"></a>
    <a href="https://huggingface.co/WuqnEl/MuseCritic"><img src="https://img.shields.io/badge/Model-Hugging%20Face-ffd21e?logo=huggingface&amp;logoColor=black" alt="Hugging Face model"></a>
    <a href="#citation"><img src="https://img.shields.io/badge/Citation-BibTeX-4c8eda" alt="Citation"></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776ab?logo=python&amp;logoColor=white" alt="Python 3.12"></a>
  </p>
</div>

MuseCritic is a semi-scalar reward model for long-form song evaluation. Given a
song and an aesthetic rubric, it first generates a natural-language critique
covering five dimensions and then predicts five continuous aesthetic scores:
coherence, musicality, memorability, structural clarity, and vocal naturalness.

MuseCritic is trained in two stages. Stage I teaches a pretrained audio-language
model to generate high-quality critiques. Stage II replaces teacher critiques
with self-generated critiques and learns the five-dimensional reward function,
reducing the critique distribution shift between training and inference.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="MuseCritic training and inference pipeline">
</p>

## ✨ Highlights

- Critique-then-score reward modeling for interpretable song evaluation.
- Five-dimensional continuous aesthetic scoring in the interval `(1, 5)`.
- Two-stage training with offline teacher critiques and self-generated critiques.
- Evaluation utilities for MSE, LCC, SRCC, and Kendall's tau.
- Muse-GRPO integration for optimizing long-form song generation.

## 🔗 Resources

| Resource | Link |
|---|---|
| Paper | [arXiv:2608.11755](https://arxiv.org/abs/2608.11755) |
| Model | [WuqnEl/MuseCritic](https://huggingface.co/WuqnEl/MuseCritic) |
| Citation | [BibTeX](#citation) |

## 🛠️ Installation

```bash
git clone https://github.com/WuqnEl/MuseCritic.git
cd MuseCritic
conda create -n MuseCritic python=3.12 -y
conda activate MuseCritic
pip install -r requirements.txt
```

## 📁 Repository Structure

```text
MuseCritic/
├── assets/
├── dataset/      # SFT, reward-modeling, and test metadata
├── eval/         # MSE, LCC, SRCC, and Kendall's tau evaluation
├── infer/        # Single-example MuseCritic inference
├── muse_grpo/    # Downstream Muse-GRPO training
├── train/        # Stage-I SFT and Stage-II reward-model training
└── requirements.txt
```

Detailed instructions are provided in the corresponding subdirectories:

- [Dataset](dataset/README.md)
- [Evaluation](eval/README.md)
- [Inference](infer/README.md)
- [Muse-GRPO](muse_grpo/README.md)
- [Training](train/README.md)

## 🚀 Quick Start

1. Download the MuseCritic checkpoint from
   [Hugging Face](https://huggingface.co/WuqnEl/MuseCritic):

   ```bash
   hf download WuqnEl/MuseCritic --local-dir /path/to/MuseCritic
   ```

2. Follow [infer/README.md](infer/README.md) for inference or
   [train/README.md](train/README.md) for two-stage training.

## 🙏 Acknowledgements

This project builds on
[MOSS-Audio](https://github.com/OpenMOSS/MOSS-Audio/tree/main),
[SongEval](https://github.com/ASLP-lab/SongEval),
[ms-swift](https://github.com/modelscope/ms-swift),
[MuCodec](https://github.com/tencent-ailab/MuCodec), and
[Muse](https://github.com/yuhui1038/Muse/tree/main). We thank their authors for
making their work publicly available.

## Citation

If you find MuseCritic useful, please cite:

```bibtex
@misc{zhuang2026musecriticlearningmultiaspectsong,
      title={MuseCritic: Learning Multi-Aspect Song Rewards through Natural-Language Aesthetic Critiques},
      author={Jiabao Zhuang and Changhao Jiang and Hanchen Wang and Jiahao Chen and Zhixiong Yang and Zhenghao Xiang and Yifei Cao and Jiajun Sun and Hui Li and Ming Zhang and Tao Ji and Tao Gui and Qi Zhang and Xuanjing Huang},
      year={2026},
      eprint={2608.11755},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2608.11755},
}
```

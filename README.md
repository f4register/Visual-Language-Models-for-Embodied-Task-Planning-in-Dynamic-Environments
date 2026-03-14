# VLM-Embodied: Vision-Language Models for Embodied Task Planning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

This repository contains the official implementation of **VLM-Embodied**, a framework for embodied task planning combining temporal contrastive learning (TACO), visual prompting (TraceVLA), and adaptive human-in-the-loop optimization. The method is described in our paper:

> Yuquan Sun. "Visual-Language Models for Embodied Task Planning in Dynamic Environments: A Human-in-the-Loop Optimization Framework." 2026.

## Overview

VLM-Embodied consists of three main components:
- **Perception Encoder**: Pre-trained with TACO objective to extract control-relevant features.
- **Vision-Language Planner**: LLaMA-3-8B + CLIP, prompted with visual traces of execution history.
- **Human-in-the-Loop Optimizer**: Online adaptation via multimodal feedback (language, clicks, demonstrations).

![Framework Overview](docs/figures/framework.png)  
*Figure 1: VLM-Embodied architecture.*

## Installation

### Requirements
- Python 3.10+
- CUDA 12.1 (recommended)
- PyTorch 2.1+
- See `requirements.txt` for full list.

Create a conda environment (optional):
```bash
conda create -n vlm-embodied python=3.10
conda activate vlm-embodied
```

Install dependencies:
pip install -r requirements.txt

For development, install in editable mode:
pip install -e .

Data Preparation
We use the BEHAVIOR and VirtualHome simulators. Follow the official instructions to download and set up:

BEHAVIOR: https://behavior.stanford.edu/

VirtualHome: https://virtual-home.org/

After downloading, place the datasets in data/ and run preprocessing:
python data/preprocessing/preprocess_behavior.py --data_dir /path/to/behavior
python data/preprocessing/preprocess_virtualhome.py --data_dir /path/to/virtualhome

Sample data (for testing) is provided in data/sample_data/.

Pre-trained Models
Pre-trained checkpoints are available at:

TACO encoder: Download Link

VLM planner (LLaMA-3-8B + CLIP): Hugging Face Hub

Place downloaded weights in checkpoints/. The directory structure should be:

checkpoints/
├── taco_encoder.pth
└── vlm_planner/
    ├── config.json
    └── pytorch_model.bin

Usage
Training
TACO pre-training:

python scripts/train.py --config configs/taco_pretrain.yaml

VLM fine-tuning (with TraceVLA and human feedback simulation):

python scripts/train.py --config configs/vlm_finetune.yaml

Evaluation
Run evaluation on BEHAVIOR or VirtualHome:

python scripts/evaluate.py --config configs/eval_config.yaml --checkpoint path/to/checkpoint

Interactive Human-in-the-Loop Demo
Launch a simple GUI to simulate human feedback:

python scripts/run_human_loop.py --config configs/feedback_config.yaml

Visualization
Generate visual trace examples:

python scripts/visualize.py --image samples/scene.jpg --trajectory samples/traj.npy --output trace_overlay.png

Results
The main results from the paper are summarized in results/tables/. To reproduce the numbers, run evaluation with the provided checkpoints and configuration.

Citation
If you find this work useful, please cite:

@article{sun2026vlmembodied,
  title={Visual-Language Models for Embodied Task Planning in Dynamic Environments: A Human-in-the-Loop Optimization Framework},
  author={Sun, Yuquan},
  journal={Biomimetic Intelligence and Robotics},
  year={2026},
  note={Under review}
}

License
This project is licensed under the MIT License - see the LICENSE file for details.
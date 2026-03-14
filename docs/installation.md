# Installation Guide

Detailed instructions for setting up the environment, dependencies, and simulators.

## Step 1: Clone the repository
```bash
git clone https://github.com/your-username/vlm-embodied.git
cd vlm-embodied
```

## Step 2: Set up Python environment
We recommend using Conda:

```bash
conda create -n vlm-embodied python=3.10
conda activate vlm-embodied
pip install -r requirements.txt
```

## Step 3: Install simulators
BEHAVIOR
Download the BEHAVIOR simulator from stanford.edu.

Follow the installation instructions to set up the Unity environment and obtain the dataset.

VirtualHome
Clone the VirtualHome repository: git clone https://github.com/xavierpuigf/virtualhome.git

Follow the instructions to compile the Unity environment and generate episodes.

## Step 4: Preprocess datasets
Run the preprocessing scripts as described in data/README.md.

## Step 5: Download pre-trained models
Download checkpoints from the provided links and place them in checkpoints/.




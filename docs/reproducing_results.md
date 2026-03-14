# Reproducing Results

This document provides step-by-step instructions to reproduce the experiments and results reported in the paper.

## Prerequisites

- Python 3.10+ with dependencies installed (`pip install -r requirements.txt`)
- CUDA-compatible GPU with at least 24GB VRAM (for 8-bit loading, 16GB may suffice)
- BEHAVIOR and VirtualHome simulators installed (see [simulator_setup.md](simulator_setup.md))
- Downloaded and preprocessed datasets (see [dataset_preparation.md](dataset_preparation.md))

## Step 1: TACO Pre-training

Run the following command to pre-train the perception encoder with TACO objective:

```bash
python scripts/train.py --config configs/taco_pretrain_final.yaml
```

This will train for 50 epochs and save checkpoints to ./checkpoints/taco_pretrain/. The final model is taco_encoder_final.pth. Expected training loss should converge to ~0.5.

## Step 2: VLM Fine-tuning
Ensure the TACO encoder checkpoint path in configs/vlm_finetune_final.yaml is correct. Then run:
```bash
python scripts/train.py --config configs/vlm_finetune_final.yaml
```

This fine-tunes the LLaMA-3-8B model with LoRA for 10 epochs. The best model (based on validation loss) is saved in ./checkpoints/vlm_planner/best/. Training logs are available in TensorBoard:
```bash
tensorboard --logdir ./logs/vlm_finetune
```

## Step 3: Evaluation
To reproduce the main results (Table 1 in the paper), run evaluation in offline mode:
```bash
python scripts/evaluate.py --config configs/eval_config_final.yaml --mode offline
```

This computes BLEU, subgoal accuracy, and state prediction MSE. For action success rate, you need to run simulator-based evaluation:
```bash
python scripts/evaluate.py --config configs/eval_config_final.yaml --mode simulator
```

Ensure the simulator is running and properly configured. The results will be saved in ./results/eval_results.json.

To reproduce the ablation studies (Tables 2 and 3), modify the configuration accordingly (e.g., disable TACO, disable TraceVLA, disable human feedback) and re-run evaluation.

## Step 4: Generating Figures
Run the figure generation script to produce the plots used in the paper:
```bash
python scripts/generate_figures.py --results_dir ./results --output_dir ./figures
```

This will create PNG files for each figure.

## Expected Outputs
After successful reproduction, you should obtain numbers close to:

Metric	Paper Value	Reproduced
Goal Interpretation BLEU	0.72	~0.71-0.73
Subgoal Accuracy	74.8%	~74-75%
Action Success Rate	70.3%	~69-71%
State Prediction MSE	0.098	~0.095-0.102
Minor variations due to stochasticity are expected.

## Troubleshooting
Out of memory: Reduce batch size or enable CPU offloading.

Simulator connection issues: Ensure the simulator executable path is set in environment variable BEHAVIOR_EXE or VIRTUALHOME_EXE.

Missing datasets: Run preprocessing scripts first (see dataset_preparation.md).


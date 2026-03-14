# Data Directory

This directory contains scripts and instructions for preparing the BEHAVIOR and VirtualHome datasets.

- `preprocessing/`: Scripts to convert raw simulator data into a format suitable for training/evaluation.
- `sample_data/`: A small subset of episodes for quick testing (not included in repo due to size; generate via preprocessing).

## Download Instructions

### BEHAVIOR
1. Register at https://behavior.stanford.edu/ and download the dataset.
2. Extract the archive to a folder, e.g., `/path/to/behavior_data`.

### VirtualHome
1. Follow instructions at https://virtual-home.org/ to obtain the simulator and activity programs.
2. Generate episodes using the provided Unity environment.

## Preprocessing

After downloading, run the preprocessing scripts:

```bash
python preprocessing/preprocess_behavior.py --data_dir /path/to/behavior_data --output_dir ./processed/behavior
python preprocessing/preprocess_virtualhome.py --data_dir /path/to/virtualhome_data --output_dir ./processed/virtualhome

The processed data will be saved as HDF5 files containing observations, actions, and language instructions.


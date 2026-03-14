#!/usr/bin/env python3
"""
Preprocess BEHAVIOR dataset.
Converts raw simulator outputs (JSON + images) to HDF5 files with observations, actions, goals, subgoals, and trajectories.
"""
import argparse
import h5py
import numpy as np
import os
import json
from tqdm import tqdm
import cv2
from collections import defaultdict

def parse_args():
    parser = argparse.ArgumentParser(description='Preprocess BEHAVIOR dataset')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to raw BEHAVIOR data (should contain episodes folders)')
    parser.add_argument('--output_dir', type=str, default='./data/processed/behavior')
    parser.add_argument('--img_size', type=int, default=224, help='Resize images to this size')
    parser.add_argument('--max_episodes', type=int, default=None, help='Limit number of episodes (for debugging)')
    return parser.parse_args()

def process_episode(episode_path, img_size):
    """Process a single episode folder. Expected structure:
    episode_path/
        images/          # folder with frame_0000.jpg, frame_0001.jpg, ...
        metadata.json    # contains actions, goal, subgoals, trajectory (if available)
    """
    metadata_path = os.path.join(episode_path, 'metadata.json')
    if not os.path.exists(metadata_path):
        return None
    
    with open(metadata_path, 'r') as f:
        meta = json.load(f)
    
    # List images in order
    img_files = sorted([f for f in os.listdir(os.path.join(episode_path, 'images')) if f.endswith('.jpg')])
    if not img_files:
        return None
    
    # Read images
    images = []
    for img_file in img_files:
        img = cv2.imread(os.path.join(episode_path, 'images', img_file))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size, img_size))
        images.append(img)
    images = np.stack(images, axis=0)  # (T, H, W, 3)
    
    # Actions: assume discrete action indices (0..N-1) per step
    actions = np.array(meta.get('actions', []), dtype=np.int64)
    if len(actions) != len(images):
        # If missing, pad with zeros
        actions = np.zeros(len(images), dtype=np.int64)
    
    # Goal
    goal = meta.get('goal', '')
    
    # Subgoals (list of strings per step, or per episode)
    subgoals = meta.get('subgoals', [])  # list of strings, one per step
    if not subgoals:
        subgoals = [''] * len(images)
    
    # Trajectory (end-effector pixel coordinates), shape (T, 2)
    trajectory = np.array(meta.get('trajectory', [[0,0]] * len(images)), dtype=np.float32)
    
    return {
        'observations': images,
        'actions': actions,
        'goal': goal,
        'subgoals': subgoals,
        'trajectory': trajectory
    }

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Find all episode folders (each contains images/ and metadata.json)
    episode_folders = []
    for root, dirs, files in os.walk(args.data_dir):
        if 'metadata.json' in files:
            episode_folders.append(root)
    
    if args.max_episodes:
        episode_folders = episode_folders[:args.max_episodes]
    
    # Split into train/val/test (80/10/10)
    np.random.seed(42)
    np.random.shuffle(episode_folders)
    n = len(episode_folders)
    train_folders = episode_folders[:int(0.8*n)]
    val_folders = episode_folders[int(0.8*n):int(0.9*n)]
    test_folders = episode_folders[int(0.9*n):]
    
    splits = {'train': train_folders, 'val': val_folders, 'test': test_folders}
    
    for split_name, folders in splits.items():
        h5_path = os.path.join(args.output_dir, f'{split_name}.hdf5')
        with h5py.File(h5_path, 'w') as f:
            for ep_folder in tqdm(folders, desc=f'Processing {split_name}'):
                ep_data = process_episode(ep_folder, args.img_size)
                if ep_data is None:
                    continue
                ep_id = os.path.basename(ep_folder)
                grp = f.create_group(ep_id)
                grp.create_dataset('observations', data=ep_data['observations'], compression='gzip', chunks=True)
                grp.create_dataset('actions', data=ep_data['actions'], compression='gzip')
                grp.attrs['goal'] = ep_data['goal']
                # Store subgoals as variable-length string dataset
                dt = h5py.special_dtype(vlen=str)
                subgoals_ds = grp.create_dataset('subgoals', (len(ep_data['subgoals']),), dtype=dt)
                subgoals_ds[:] = ep_data['subgoals']
                grp.create_dataset('trajectory', data=ep_data['trajectory'], compression='gzip')
        print(f"Saved {split_name} set to {h5_path}")

if __name__ == '__main__':
    main()
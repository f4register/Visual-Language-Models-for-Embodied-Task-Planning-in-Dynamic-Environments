import h5py
import torch
from torch.utils.data import Dataset
import numpy as np
import random

class EmbodiedDataset(Dataset):
    """
    Dataset for embodied AI tasks stored in HDF5 format.
    Each episode contains:
        - observations: (T, H, W, 3) uint8 images
        - actions: (T,) discrete action indices or (T, action_dim) one-hot
        - goal: string
        - trajectories: (T, 2) pixel coordinates of end-effector (if available)
    """
    def __init__(self, hdf5_path, split='train', transform=None, history_len=5):
        self.hdf5_path = hdf5_path
        self.transform = transform
        self.history_len = history_len
        self.split = split
        
        # Open HDF5 file in read mode (will be closed by __del__)
        self.file = h5py.File(hdf5_path, 'r')
        # Assume groups are episode names
        self.episodes = list(self.file.keys())
        
        # Build index mapping: (episode_idx, step) -> sample
        self.samples = []
        for ep_idx, ep_name in enumerate(self.episodes):
            ep = self.file[ep_name]
            T = ep['observations'].shape[0]
            for t in range(T):
                self.samples.append((ep_idx, t))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        ep_idx, t = self.samples[idx]
        ep = self.file[self.episodes[ep_idx]]
        
        # Get current observation
        obs = ep['observations'][t]  # (H,W,3) uint8
        if self.transform:
            obs = self.transform(obs)
        else:
            obs = torch.from_numpy(obs).permute(2,0,1).float() / 255.0
        
        # Get goal string
        goal = ep.attrs['goal']
        
        # Get action at this step (for training, we might need next action or whole sequence)
        # For simplicity, we return action as a discrete label (if available)
        actions = ep['actions'][:]  # (T,) or (T, act_dim)
        if actions.ndim == 1:
            action = actions[t]  # discrete index
            action = torch.tensor(action, dtype=torch.long)
        else:
            action = torch.tensor(actions[t], dtype=torch.float32)
        
        # Get trajectory history up to current step (for trace overlay)
        # Trajectory points are assumed to be stored as (T,2) or similar
        if 'trajectories' in ep:
            traj = ep['trajectories'][max(0, t-self.history_len+1):t+1]  # list of (x,y)
            # If not enough history, pad with first point
            if len(traj) < self.history_len:
                pad = [traj[0]] * (self.history_len - len(traj))
                traj = pad + list(traj)
        else:
            # If no trajectory stored, generate dummy (e.g., all zeros)
            traj = np.zeros((self.history_len, 2), dtype=np.float32)
        
        traj = torch.tensor(traj, dtype=torch.float32)
        
        return {
            'obs': obs,
            'goal': goal,
            'action': action,
            'trajectory': traj,
            'episode': ep_idx,
            'step': t
        }
    
    def __del__(self):
        if hasattr(self, 'file'):
            self.file.close()

class TACODataset(Dataset):
    """Dataset that returns (anchor, positive, negatives) for TACO training."""
    def __init__(self, hdf5_path, split='train', transform=None, k=3, num_negatives=10):
        self.base_dataset = EmbodiedDataset(hdf5_path, split, transform)
        self.k = k
        self.num_negatives = num_negatives
        # Build a mapping from episode index to list of step indices
        self.episode_to_steps = {}
        for idx, (ep_idx, step) in enumerate(self.base_dataset.samples):
            if ep_idx not in self.episode_to_steps:
                self.episode_to_steps[ep_idx] = []
            self.episode_to_steps[ep_idx].append(idx)
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        # Get anchor sample
        anchor_sample = self.base_dataset[idx]
        ep_idx = anchor_sample['episode']
        step = anchor_sample['step']
        anchor_obs = anchor_sample['obs']
        
        # Find a positive sample from same episode, step + k (if within range)
        steps_in_ep = self.episode_to_steps[ep_idx]
        possible_pos = [s for s in steps_in_ep if s - step == self.k]
        if possible_pos:
            pos_idx = possible_pos[0]
        else:
            # If not, use same step (fallback, not ideal)
            pos_idx = idx
        pos_sample = self.base_dataset[pos_idx]
        pos_obs = pos_sample['obs']
        
        # Sample negatives from different episodes
        neg_indices = []
        other_episodes = [e for e in self.episode_to_steps.keys() if e != ep_idx]
        if other_episodes:
            for _ in range(self.num_negatives):
                neg_ep = random.choice(other_episodes)
                neg_step = random.choice(self.episode_to_steps[neg_ep])
                neg_indices.append(neg_step)
        else:
            # Fallback: use random indices
            neg_indices = random.sample(range(len(self.base_dataset)), self.num_negatives)
        neg_samples = [self.base_dataset[ni] for ni in neg_indices]
        neg_obs = torch.stack([ns['obs'] for ns in neg_samples])
        
        return {
            'anchor': anchor_obs,
            'positive': pos_obs,
            'negatives': neg_obs
        }            
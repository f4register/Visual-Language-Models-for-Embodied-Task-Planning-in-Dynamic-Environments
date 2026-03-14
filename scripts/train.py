#!/usr/bin/env python
"""
Training script for VLM-Embodied.
Supports TACO pre-training and VLM fine-tuning with TraceVLA and human feedback simulation.
"""
import argparse
import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import os
import numpy as np
from tqdm import tqdm
import random
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.perception_encoder import TACOEncoder, taco_loss
from models.vlm_planner import VLMPlanner
from models.trace_vla import apply_trace_to_batch
from models.human_feedback import HumanFeedbackOptimizer
from data.dataset import EmbodiedDataset

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def train_taco(config):
    set_seed(config.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Dataset with pair sampling
    from data.dataset import TACODataset  # we need a specialized dataset for TACO
    # TACODataset returns (anchor, positive, negatives) per sample.
    # We'll implement it below.
    
    train_dataset = TACODataset(
        hdf5_path=config['data']['data_dir'],
        split='train',
        transform=None,
        k=config['model']['temporal_k'],  # e.g., 3
        num_negatives=config['model']['num_negatives']  # e.g., 10
    )
    train_loader = DataLoader(train_dataset, batch_size=config['data']['batch_size'], shuffle=True,
                              num_workers=config['data']['num_workers'], pin_memory=True)
    
    encoder = TACOEncoder(latent_dim=config['model']['latent_dim']).to(device)
    optimizer = optim.Adam(encoder.parameters(), lr=config['train']['lr'], weight_decay=config['train']['weight_decay'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=config['train']['scheduler_step'], gamma=config['train']['scheduler_gamma'])
    
    writer = SummaryWriter(config['train']['log_dir'])
    os.makedirs(config['train']['checkpoint_dir'], exist_ok=True)
    
    global_step = 0
    for epoch in range(config['train']['epochs']):
        encoder.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f'Epoch {epoch}'):
            anchor = batch['anchor'].to(device)      # (B,3,H,W)
            positive = batch['positive'].to(device)  # (B,3,H,W)
            negatives = batch['negatives'].to(device) # (B, num_neg, 3, H,W)
            
            z_anchor = encoder(anchor)  # (B, dim)
            z_positive = encoder(positive)  # (B, dim)
            # Encode negatives: flatten batch and negatives
            B, N, C, H, W = negatives.shape
            negatives_flat = negatives.view(B*N, C, H, W)
            z_negatives = encoder(negatives_flat).view(B, N, -1)  # (B, N, dim)
            
            loss = taco_loss(z_anchor, z_positive, z_negatives, temperature=config['model']['temperature'])
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            global_step += 1
            writer.add_scalar('train/taco_loss', loss.item(), global_step)
        
        avg_loss = total_loss / len(train_loader)
        writer.add_scalar('train/epoch_loss', avg_loss, epoch)
        scheduler.step()
        
        if (epoch+1) % config['train']['save_interval'] == 0:
            torch.save(encoder.state_dict(), os.path.join(config['train']['checkpoint_dir'], f'encoder_epoch{epoch}.pth'))
    
    torch.save(encoder.state_dict(), os.path.join(config['train']['checkpoint_dir'], 'taco_encoder_final.pth'))
    writer.close()
    
def train_vlm(config):
    set_seed(config.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Datasets
    train_dataset = EmbodiedDataset(
        hdf5_path=config['data']['train_path'],
        split='train',
        history_len=config['data']['trace_history_len']
    )
    val_dataset = EmbodiedDataset(
        hdf5_path=config['data']['val_path'],
        split='val',
        history_len=config['data']['trace_history_len']
    )
    train_loader = DataLoader(train_dataset, batch_size=config['data']['batch_size'], shuffle=True, num_workers=config['data']['num_workers'], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['data']['batch_size'], shuffle=False, num_workers=config['data']['num_workers'], pin_memory=True)
    
    # Load pre-trained TACO encoder (optional)
    taco_encoder = None
    if 'encoder_checkpoint' in config['model']:
        taco_encoder = TACOEncoder(latent_dim=128)
        taco_encoder.load_state_dict(torch.load(config['model']['encoder_checkpoint'], map_location='cpu'))
        taco_encoder = taco_encoder.to(device)
        taco_encoder.eval()
        for param in taco_encoder.parameters():
            param.requires_grad = False
    
    # VLM Planner
    planner = VLMPlanner(
        llm_name=config['model']['llm_name'],
        vision_name=config['model']['vision_name'],
        lora_rank=config['model']['lora_rank'],
        load_in_8bit=config['model']['load_in_8bit']
    ).to(device)
    
    # Optimizer (only for LoRA parameters)
    optimizer = optim.AdamW(planner.llm.parameters(), lr=config['train']['lr'], weight_decay=config['train']['weight_decay'])
    # Scheduler
    from transformers import get_linear_schedule_with_warmup
    total_steps = len(train_loader) * config['train']['epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=config['train']['warmup_steps'], num_training_steps=total_steps)
    
    # Human feedback simulator (optional)
    if config['train'].get('use_human_feedback', False):
        feedback_optimizer = HumanFeedbackOptimizer(planner, lora_rank=config['model']['lora_rank'])
    
    # Logging
    writer = SummaryWriter(config['train']['log_dir'])
    os.makedirs(config['train']['checkpoint_dir'], exist_ok=True)
    
    global_step = 0
    best_val_loss = float('inf')
    
    for epoch in range(config['train']['epochs']):
        planner.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f'Epoch {epoch} (train)'):
            obs = batch['obs'].to(device)
            goals = batch['goal']
            actions = batch['action'].to(device)  # For simplicity, we treat as labels for language model
            trajectories = batch['trajectory']  # list of tensors
            
            # Apply TACO features if encoder exists
            if taco_encoder is not None:
                with torch.no_grad():
                    taco_feats = taco_encoder(obs)  # (B, dim)
                # Possibly fuse with visual features? For now, we ignore and just use raw obs.
                # In a full implementation, TACO features could be used to condition the VLM.
                pass
            
            # Apply trace overlay
            traced_obs = apply_trace_to_batch(obs, trajectories.cpu().numpy().tolist())  # expects list of list of (x,y)
            
            # Prepare text prompts: combine goal with action sequence? For training, we need to format input-output.
            # Here we assume the model is trained to predict the action sequence given the goal and image.
            # We'll use a simple format: "Goal: {goal}\nAction: {action}" and train with language modeling loss.
            # This requires tokenizing actions as text. We'll map action indices to words.
            # Simplified: we treat action as a token to predict.
            # For this demo, we'll create dummy labels (ignore).
            # In practice, we would convert actions to string and tokenize.
            labels = actions  # placeholder (not used)
            
            # Forward
            outputs = planner(traced_obs, goals, labels=labels)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            global_step += 1
            writer.add_scalar('train/loss', loss.item(), global_step)
            
            # Simulate human feedback occasionally
            if config['train'].get('use_human_feedback', False) and random.random() < config['train'].get('feedback_prob', 0.2):
                # Generate random feedback (mock)
                feedback_optimizer.incorporate_feedback('language', "correction")
        
        avg_loss = total_loss / len(train_loader)
        writer.add_scalar('train/epoch_loss', avg_loss, epoch)
        
        # Validation
        planner.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                obs = batch['obs'].to(device)
                goals = batch['goal']
                actions = batch['action'].to(device)
                trajectories = batch['trajectory']
                traced_obs = apply_trace_to_batch(obs, trajectories.cpu().numpy().tolist())
                outputs = planner(traced_obs, goals, labels=actions)
                val_loss += outputs.loss.item()
        val_loss /= len(val_loader)
        writer.add_scalar('val/loss', val_loss, epoch)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save LoRA weights
            planner.llm.save_pretrained(os.path.join(config['train']['checkpoint_dir'], 'best'))
            # Also save config
            with open(os.path.join(config['train']['checkpoint_dir'], 'best', 'planner_config.yaml'), 'w') as f:
                yaml.dump(config, f)
        
        # Save checkpoint
        if (epoch+1) % config['train']['save_interval'] == 0:
            planner.llm.save_pretrained(os.path.join(config['train']['checkpoint_dir'], f'epoch_{epoch}'))
    
    writer.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    
    if 'taco' in args.config.lower():
        train_taco(config)
    else:
        train_vlm(config)

if __name__ == '__main__':
    main()
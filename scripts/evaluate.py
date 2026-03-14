#!/usr/bin/env python3
"""
Evaluation script for VLM-Embodied.
Computes metrics: BLEU-4, subgoal accuracy, action success rate, state prediction MSE.
Integrates with BEHAVIOR/VirtualHome simulators for end-to-end evaluation.
"""
import argparse
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import json
import os
import sys
import re
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.perception_encoder import TACOEncoder
from models.vlm_planner import VLMPlanner
from models.trace_vla import apply_trace_to_batch
from data.dataset import EmbodiedDataset
from simulators.behavior_wrapper import BehaviorEnv
from simulators.virtualhome_wrapper import VirtualHomeEnv
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk
nltk.download('punkt', quiet=True)

def parse_plan(plan_text):
    """
    Parse generated plan into subgoals and actions.
    Expected format:
        Subgoals: [subgoal1, subgoal2, ...]
        Actions: [action1, action2, ...]
    Returns: (list of subgoal strings, list of action strings)
    """
    subgoals = []
    actions = []
    lines = plan_text.strip().split('\n')
    for line in lines:
        if line.startswith('Subgoals:'):
            # Extract list after colon
            content = line[len('Subgoals:'):].strip()
            # Try to parse as list
            if content.startswith('[') and content.endswith(']'):
                items = content[1:-1].split(',')
                subgoals = [item.strip().strip('"\'') for item in items]
        elif line.startswith('Actions:'):
            content = line[len('Actions:'):].strip()
            if content.startswith('[') and content.endswith(']'):
                items = content[1:-1].split(',')
                actions = [item.strip().strip('"\'') for item in items]
    return subgoals, actions

def compute_bleu(reference, hypothesis):
    """Compute BLEU-4 score with smoothing."""
    ref_tokens = nltk.word_tokenize(reference.lower())
    hyp_tokens = nltk.word_tokenize(hypothesis.lower())
    smoothie = SmoothingFunction().method4
    return sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothie)

def subgoal_accuracy(pred_subgoals, gt_subgoals):
    """Exact match of subgoal sequence."""
    if len(pred_subgoals) != len(gt_subgoals):
        return 0.0
    return float(all(p == g for p, g in zip(pred_subgoals, gt_subgoals)))

def evaluate_with_simulator(config, model, encoder, device):
    """Evaluate action success by executing in simulator."""
    env_name = config['simulator']['env']
    if env_name == 'behavior':
        env = BehaviorEnv(scene=config['simulator']['scene'], task=config['simulator']['task'])
    elif env_name == 'virtualhome':
        env = VirtualHomeEnv(activity=config['simulator']['activity'])
    else:
        raise ValueError(f"Unknown simulator: {env_name}")
    
    # Load episodes from dataset or use predefined list
    # For simplicity, we'll assume the dataset contains episode IDs that match simulator scenes.
    dataset = EmbodiedDataset(config['data']['data_path'], split='test', history_len=config['data']['trace_history_len'])
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    success_count = 0
    total = 0
    
    for batch in tqdm(dataloader, desc='Simulator evaluation'):
        obs = batch['obs'].to(device)
        goal = batch['goal'][0]
        trajectory = batch['trajectory']
        
        # Apply trace overlay
        traced_obs = apply_trace_to_batch(obs, trajectory.cpu().numpy().tolist())
        
        # Generate plan
        plan = model.generate_plan(traced_obs, [goal], max_new_tokens=256)
        _, actions = parse_plan(plan)
        
        # Reset simulator to the specific episode (if possible)
        # For now, we assume the environment is already set to the correct scene.
        env.reset()
        
        # Execute actions sequentially
        success = True
        for action_str in actions:
            # Map action string to simulator action ID (requires action space mapping)
            # Here we assume action_str is directly executable (e.g., "pickup mug")
            obs, reward, done, info = env.step(action_str)
            if done and not info.get('success', False):
                success = False
                break
        if success:
            success_count += 1
        total += 1
    
    env.close()
    return success_count / total if total > 0 else 0.0

def evaluate_offline(config, model, encoder, device):
    """Evaluate metrics using precomputed dataset (BLEU, subgoal accuracy, state prediction)."""
    dataset = EmbodiedDataset(
        hdf5_path=config['data']['data_path'],
        split='test',
        history_len=config['data']['trace_history_len']
    )
    dataloader = DataLoader(dataset, batch_size=config['data']['batch_size'], shuffle=False, num_workers=config['data']['num_workers'])
    
    # Load forward dynamics model for state prediction (trained separately)
    from models.forward_model import ForwardModel  # assume exists
    forward_model = ForwardModel().to(device)
    forward_model.load_state_dict(torch.load(config['model']['forward_model_checkpoint'], map_location='cpu'))
    forward_model.eval()
    
    bleu_scores = []
    subgoal_accs = []
    state_mse = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Offline evaluation'):
            obs = batch['obs'].to(device)
            goals = batch['goal']
            gt_subgoals = batch.get('subgoals', [''] * len(obs))
            trajectories = batch['trajectory']
            # For state prediction, we need next observations (if available)
            next_obs = batch.get('next_obs', None)
            
            # Apply trace overlay
            traced_obs = apply_trace_to_batch(obs, trajectories.cpu().numpy().tolist())
            
            # Generate plans
            plans = model.generate_plan(traced_obs, goals, max_new_tokens=256)
            if isinstance(plans, str):
                plans = [plans]
            
            for i, plan in enumerate(plans):
                # BLEU: compare generated plan with goal? Actually we want goal interpretation.
                # We'll compute BLEU between the generated plan and the goal (as proxy for interpretation)
                bleu = compute_bleu(goals[i], plan)
                bleu_scores.append(bleu)
                
                # Parse subgoals
                pred_subgoals, _ = parse_plan(plan)
                acc = subgoal_accuracy(pred_subgoals, gt_subgoals[i].split(','))  # assume comma-separated
                subgoal_accs.append(acc)
            
            # State prediction: use encoder to get latent, then forward model to predict next latent
            if next_obs is not None:
                z_t = encoder(obs)  # (B, dim)
                # Need actions for forward model (discrete actions)
                actions = batch['action'].to(device)
                pred_z_next = forward_model(z_t, actions)
                # Encode actual next observations
                z_next = encoder(next_obs)
                mse = F.mse_loss(pred_z_next, z_next, reduction='none').mean(dim=1).cpu().numpy()
                state_mse.extend(mse.tolist())
    
    results = {
        'goal_interpretation_bleu': np.mean(bleu_scores) if bleu_scores else 0,
        'subgoal_accuracy': np.mean(subgoal_accs) if subgoal_accs else 0,
        'state_pred_mse': np.mean(state_mse) if state_mse else 0,
    }
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--mode', type=str, choices=['offline', 'simulator'], default='offline')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load TACO encoder
    encoder = TACOEncoder(latent_dim=128)
    encoder.load_state_dict(torch.load(config['model']['encoder_checkpoint'], map_location='cpu'))
    encoder = encoder.to(device)
    encoder.eval()
    
    # Load VLM planner
    planner = VLMPlanner(
        llm_name=config['model']['llm_name'],
        vision_name=config['model']['vision_name'],
        lora_rank=config['model']['lora_rank'],
        load_in_8bit=config['model']['load_in_8bit']
    )
    planner.llm.load_adapter(config['model']['planner_checkpoint'], 'default')
    planner.to(device)
    planner.eval()
    
    if args.mode == 'offline':
        results = evaluate_offline(config, planner, encoder, device)
        # Also get action success from simulator if available
        if 'simulator' in config:
            action_success = evaluate_with_simulator(config, planner, encoder, device)
            results['action_success_rate'] = action_success
    else:
        action_success = evaluate_with_simulator(config, planner, encoder, device)
        results = {'action_success_rate': action_success}
    
    # Save results
    os.makedirs(os.path.dirname(config['eval']['output_file']), exist_ok=True)
    with open(config['eval']['output_file'], 'w') as f:
        json.dump(results, f, indent=2)
    
    print("Evaluation results:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

if __name__ == '__main__':
    main()
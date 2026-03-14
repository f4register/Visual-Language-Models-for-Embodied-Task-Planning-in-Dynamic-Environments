#!/usr/bin/env python
"""
Interactive human-in-the-loop demo.
Simulates a GUI for providing feedback.
"""
import argparse
import yaml
import torch
import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.perception_encoder import TACOEncoder
from models.vlm_planner import VLMPlanner
from models.trace_vla import overlay_trajectory
from models.human_feedback import HumanFeedbackOptimizer

class HumanLoopDemo:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load models
        self.encoder = TACOEncoder(latent_dim=128)
        self.encoder.load_state_dict(torch.load(config['model']['encoder_checkpoint'], map_location='cpu'))
        self.encoder = self.encoder.to(self.device)
        self.encoder.eval()
        
        self.planner = VLMPlanner(
            llm_name=config['model']['llm_name'],
            vision_name=config['model']['vision_name'],
            lora_rank=16,
            load_in_8bit=True
        )
        self.planner.llm.load_adapter(config['model']['planner_checkpoint'], 'default')
        self.planner.to(self.device)
        self.planner.eval()
        
        self.feedback_optimizer = HumanFeedbackOptimizer(self.planner)
        
        # Simulator (mock)
        self.env = self.load_simulator(config['simulator']['env'])
        self.reset_simulator()
        
        # Feedback history
        self.trajectory = []  # list of (x,y) pixel coordinates
        self.confidence_threshold = config['feedback']['confidence_threshold']
        
        # GUI window
        self.window_name = 'Human-in-the-Loop Demo'
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
    def load_simulator(self, env_name):
        # In a real implementation, this would initialize the simulator.
        # For demo, we'll just return a placeholder.
        return {'name': env_name}
    
    def reset_simulator(self):
        # Reset environment to initial state
        self.current_obs = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        self.goal = "make coffee"
        self.trajectory = []
        self.step_count = 0
    
    def get_current_obs(self):
        # In real simulator, get image from environment
        # For demo, just return the static image with some modifications to simulate movement
        img = self.current_obs.copy()
        # Draw a cursor at last trajectory point
        if self.trajectory:
            pt = tuple(map(int, self.trajectory[-1]))
            cv2.circle(img, pt, 5, (0,0,255), -1)
        return img
    
    def step(self, action):
        # Execute action in simulator, update observation
        # For demo, just move a random point
        if not self.trajectory:
            self.trajectory.append((320, 240))
        else:
            last = self.trajectory[-1]
            new_x = last[0] + np.random.randint(-10, 10)
            new_y = last[1] + np.random.randint(-10, 10)
            new_x = np.clip(new_x, 0, 639)
            new_y = np.clip(new_y, 0, 479)
            self.trajectory.append((new_x, new_y))
        self.step_count += 1
        return self.get_current_obs()
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # Provide visual feedback: click to set target
            print(f"Visual feedback: clicked at ({x}, {y})")
            self.feedback_optimizer.incorporate_feedback('visual', (x, y))
        elif event == cv2.EVENT_MBUTTONDOWN:
            # Demonstration: simulate kinesthetic teaching by recording trajectory
            print("Demonstration feedback: recording trajectory")
            # In real, would start recording mouse drag
            pass
    
    def run(self):
        print("Starting human-in-the-loop demo. Press:")
        print("  'r' - reset")
        print("  'l' - provide language feedback (enter text in console)")
        print("  'q' - quit")
        
        while True:
            # Get current observation
            obs = self.get_current_obs()
            
            # Apply trace overlay
            traced = overlay_trajectory(obs, self.trajectory, color=(0,255,0), thickness=2, fade=True)
            
            # Display
            cv2.imshow(self.window_name, traced)
            
            # Generate plan (simulate)
            # In real, we would call planner.generate_plan
            plan = f"Placeholder plan for goal: {self.goal}"
            
            # Estimate confidence (mock)
            confidence = 0.6 if self.step_count % 3 == 0 else 0.8
            if confidence < self.confidence_threshold:
                print(f"Low confidence ({confidence:.2f}), requesting feedback...")
                # Optionally, pause and wait for feedback. For demo, we just print.
            
            # Handle keyboard
            key = cv2.waitKey(100) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.reset_simulator()
                print("Reset environment")
            elif key == ord('l'):
                # Language feedback
                text = input("Enter correction: ")
                self.feedback_optimizer.incorporate_feedback('language', text)
            
            # Simulate environment step
            self.step("dummy_action")
        
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    demo = HumanLoopDemo(config)
    demo.run()

if __name__ == '__main__':
    main()
"""
Wrapper for BEHAVIOR simulator.
Provides a common interface for interacting with the environment.
"""
import numpy as np
import cv2
import subprocess
import time
import os

class BehaviorEnv:
    def __init__(self, scene_name, task_name, headless=True, port=8080):
        self.scene = scene_name
        self.task = task_name
        self.headless = headless
        self.port = port
        self.process = None
        self.conn = None
        self._start_simulator()
    
    def _start_simulator(self):
        # Launch the BEHAVIOR Unity executable (path must be set in environment)
        exe_path = os.environ.get('BEHAVIOR_EXE', './behavior/behavior.x86_64')
        cmd = [exe_path, f'--port={self.port}']
        if self.headless:
            cmd.append('--headless')
        self.process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(5)  # wait for simulator to start
        # Establish communication (e.g., via zmq or REST)
        # This is placeholder; actual communication depends on the simulator's API.
        # We'll assume we can send commands via HTTP.
        import requests
        self.base_url = f'http://localhost:{self.port}'
        # Load scene and task
        requests.post(f'{self.base_url}/load_scene', json={'scene': self.scene})
        requests.post(f'{self.base_url}/load_task', json={'task': self.task})
    
    def reset(self):
        response = requests.post(f'{self.base_url}/reset')
        return np.array(response.json()['image'])  # assume returns image
    
    def step(self, action):
        response = requests.post(f'{self.base_url}/step', json={'action': action})
        data = response.json()
        obs = np.array(data['image'])
        reward = data.get('reward', 0)
        done = data.get('done', False)
        info = data.get('info', {})
        return obs, reward, done, info
    
    def get_goal(self):
        response = requests.get(f'{self.base_url}/goal')
        return response.json()['goal']
    
    def close(self):
        if self.process:
            self.process.terminate()
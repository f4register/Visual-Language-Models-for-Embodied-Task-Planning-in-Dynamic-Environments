import unittest
import numpy as np
import torch
from models.trace_vla import overlay_trajectory, apply_trace_to_batch

class TestTraceVLA(unittest.TestCase):
    def test_overlay_trajectory(self):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        traj = [(10,10), (20,20), (30,30)]
        result = overlay_trajectory(img, traj, color=(0,255,0), thickness=2, fade=True)
        self.assertEqual(result.shape, img.shape)
        self.assertTrue(np.any(result != img))  # should have changed
    
    def test_apply_trace_to_batch(self):
        images = torch.rand(2, 3, 100, 100)
        trajectories = [[(10,10), (20,20)], [(5,5), (15,15)]]
        traced = apply_trace_to_batch(images, trajectories)
        self.assertEqual(traced.shape, images.shape)
        self.assertFalse(torch.allclose(traced, images))  # should be different

if __name__ == '__main__':
    unittest.main()
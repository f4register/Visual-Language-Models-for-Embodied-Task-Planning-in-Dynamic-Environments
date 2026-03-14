import unittest
import torch
from models.perception_encoder import TACOEncoder, taco_loss
from data.dataset import TACODataset
import numpy as np

class TestTACO(unittest.TestCase):
    def test_encoder_output_shape(self):
        encoder = TACOEncoder(latent_dim=128)
        x = torch.randn(2, 3, 224, 224)
        z = encoder(x)
        self.assertEqual(z.shape, (2, 128))
    
    def test_taco_loss_shape(self):
        z_t = torch.randn(4, 128)
        z_tk = torch.randn(4, 128)
        negatives = torch.randn(4, 10, 128)
        loss = taco_loss(z_t, z_tk, negatives, temperature=0.07)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertTrue(loss.item() > 0)
    
    def test_taco_loss_identical_positives(self):
        z = torch.randn(4, 128)
        negatives = torch.randn(4, 10, 128)
        loss = taco_loss(z, z, negatives)
        # Should be lower than with random positives
        z_rand = torch.randn(4, 128)
        loss_rand = taco_loss(z, z_rand, negatives)
        self.assertLess(loss.item(), loss_rand.item())

if __name__ == '__main__':
    unittest.main()
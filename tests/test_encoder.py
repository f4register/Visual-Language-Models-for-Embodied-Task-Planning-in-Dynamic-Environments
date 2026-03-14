import unittest
import torch
from models.perception_encoder import TACOEncoder, taco_loss

class TestTACOEncoder(unittest.TestCase):
    def test_forward_shape(self):
        encoder = TACOEncoder(latent_dim=128)
        x = torch.randn(2, 3, 224, 224)
        z = encoder(x)
        self.assertEqual(z.shape, (2, 128))
    
    def test_taco_loss(self):
        z_t = torch.randn(4, 128)
        z_tk = torch.randn(4, 128)
        negatives = torch.randn(4, 10, 128)
        loss = taco_loss(z_t, z_tk, negatives)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertTrue(loss.item() > 0)

if __name__ == '__main__':
    unittest.main()
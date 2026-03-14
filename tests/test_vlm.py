import unittest
import torch
from models.vlm_planner import VLMPlanner

class TestVLMPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use tiny models for testing
        cls.planner = VLMPlanner(
            llm_name='facebook/opt-125m',  # small model for testing
            vision_name='openai/clip-vit-base-patch32',
            lora_rank=4,
            load_in_8bit=False
        )
    
    def test_forward(self):
        images = torch.randn(1, 3, 224, 224)
        texts = ["Goal: make coffee"]
        outputs = self.planner(images, texts)
        self.assertIsNotNone(outputs)
        self.assertTrue(hasattr(outputs, 'logits'))
    
    def test_generate(self):
        images = torch.randn(1, 3, 224, 224)
        texts = ["Goal: make coffee"]
        plan = self.planner.generate_plan(images, texts, max_new_tokens=20)
        self.assertIsInstance(plan, str)
        self.assertTrue(len(plan) > 0)

if __name__ == '__main__':
    unittest.main()
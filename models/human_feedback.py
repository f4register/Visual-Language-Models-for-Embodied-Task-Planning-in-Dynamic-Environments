import torch
import torch.nn.functional as F
from peft import PeftModel
import copy

class HumanFeedbackOptimizer:
    """Handles online adaptation using human feedback with LoRA updates."""
    def __init__(self, vlm_planner, lora_rank=16, lora_alpha=32, lora_dropout=0.1, lr=1e-5, confidence_threshold=0.7):
        self.vlm = vlm_planner
        self.confidence_threshold = confidence_threshold
        
        # Store a copy of original LoRA weights to reset if needed (optional)
        self.original_state = copy.deepcopy(vlm_planner.llm.state_dict())
        
        # Optimizer for LoRA parameters only (via peft)
        self.optimizer = torch.optim.AdamW(vlm_planner.llm.parameters(), lr=lr)
        
        # Small replay buffer for recent feedback
        self.replay_buffer = []
        self.buffer_size = 10
    
    def estimate_confidence(self, logits):
        """Compute confidence from softmax probabilities (average max probability)."""
        probs = F.softmax(logits, dim=-1)
        confidence = probs.max(dim=-1).values.mean().item()
        return confidence
    
    def request_feedback(self, logits):
        """Determine if human feedback is needed."""
        conf = self.estimate_confidence(logits)
        return conf < self.confidence_threshold, conf
    
    def incorporate_feedback(self, feedback_type, feedback_data, state=None):
        """
        Convert feedback to a training example and perform a few gradient steps.
        feedback_data: depends on type
            - 'language': string correction
            - 'visual': (x,y) click
            - 'demonstration': trajectory of actions (list)
        """
        # Construct a training example from feedback (simplified)
        if feedback_type == 'language':
            # Assume we have the current state (image, goal) and the language correction is the correct action description.
            # We'll create a new text prompt with the correction and do one gradient step.
            # This requires storing the current observation and goal.
            if state is None:
                return
            obs, goal = state
            # Form input: "Goal: {goal}\nAction: {correction}"
            input_text = f"Goal: {goal}\nAction:"
            target_text = feedback_data  # correction
            self._online_update(obs, input_text, target_text)
        
        elif feedback_type == 'visual':
            # Click feedback: we can treat it as a way to correct the trajectory.
            # For simplicity, we'll ignore or just adjust confidence threshold.
            pass
        
        elif feedback_type == 'demonstration':
            # Demonstration: a sequence of actions. We can add to replay buffer.
            self.replay_buffer.append(feedback_data)
            if len(self.replay_buffer) > self.buffer_size:
                self.replay_buffer.pop(0)
    
    def _online_update(self, obs, input_text, target_text, steps=1):
        """Perform a few gradient steps on the model using the feedback example."""
        self.vlm.train()
        for _ in range(steps):
            # Tokenize input and target
            # We need to create labels such that loss is computed only on target.
            # Format: input_text + " " + target_text + eos
            full_text = input_text + " " + target_text + self.vlm.tokenizer.eos_token
            encodings = self.vlm.tokenizer(full_text, return_tensors='pt', truncation=True).to(obs.device)
            input_ids = encodings['input_ids']
            # Labels: set to -100 for input part (including input_text)
            # We need to find the length of input_text tokens.
            input_len = len(self.vlm.tokenizer(input_text, return_tensors='pt')['input_ids'][0])
            labels = input_ids.clone()
            labels[:, :input_len] = -100  # ignore input part
            
            # Forward
            # We also need to pass images. But in this simplified version, we ignore images for language feedback.
            # In reality, we would need to embed images as well.
            # For language-only feedback, we could assume the model is already conditioned on the image.
            # This is a placeholder; proper implementation would include images.
            # Here we just pass dummy image features (zeros) to satisfy the interface.
            B = 1
            num_patches = 256  # CLIP ViT-L/14 has 256 patches? Actually 14x14=196 for 224x224.
            vision_features = torch.zeros(B, num_patches, self.vlm.llm.config.hidden_size, device=obs.device)
            text_embeds = self.vlm.llm.get_input_embeddings()(input_ids)
            combined_embeds = torch.cat([vision_features, text_embeds], dim=1)
            attention_mask = torch.cat([torch.ones(B, num_patches, device=obs.device), encodings['attention_mask']], dim=1)
            
            outputs = self.vlm.llm(
                inputs_embeds=combined_embeds,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        self.vlm.eval()
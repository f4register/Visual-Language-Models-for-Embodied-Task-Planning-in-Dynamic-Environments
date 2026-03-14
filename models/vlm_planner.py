import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoProcessor, CLIPVisionModel, AutoTokenizer
from peft import get_peft_model, LoraConfig
import torch.nn.functional as F

class VLMPlanner(nn.Module):
    """Vision-Language planner combining CLIP vision encoder and LLaMA language model with proper fusion."""
    def __init__(self, llm_name='meta-llama/Llama-3-8B', vision_name='openai/clip-vit-large-patch14', 
                 lora_rank=16, load_in_8bit=False, vision_feature_dim=1024, llm_hidden_size=4096):
        super().__init__()
        # Vision encoder
        self.vision_encoder = CLIPVisionModel.from_pretrained(vision_name)
        self.vision_proj = nn.Linear(vision_feature_dim, llm_hidden_size)  # project to LLM dimension
        
        # Language model
        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_name,
            load_in_8bit=load_in_8bit,
            device_map='auto' if load_in_8bit else None,
            torch_dtype=torch.float16 if load_in_8bit else torch.float32
        )
        # Apply LoRA
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=32,
            target_modules=['q_proj', 'v_proj'],
            lora_dropout=0.1,
            bias='none',
            task_type='CAUSAL_LM'
        )
        self.llm = get_peft_model(self.llm, lora_config)
        
        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'  # for generation
        
        # Special tokens for vision embeddings
        # We'll use a learnable token to mark start of vision tokens
        self.vision_token_embed = nn.Embedding(1, llm_hidden_size)
    
    def embed_vision(self, pixel_values):
        """Extract and project vision features."""
        # pixel_values: (B, 3, H, W)
        vision_outputs = self.vision_encoder(pixel_values=pixel_values).last_hidden_state  # (B, num_patches, 1024)
        vision_features = self.vision_proj(vision_outputs)  # (B, num_patches, llm_hidden)
        # Add special token embeddings (optional)
        return vision_features
    
    def forward(self, images, text_prompts, labels=None):
        """
        images: (B, 3, H, W) - with trace overlay already applied
        text_prompts: list of strings (the input prompt, e.g., "Goal: make coffee\n")
        labels: optional target token ids (for training)
        """
        # Encode images
        vision_features = self.embed_vision(images)  # (B, num_patches, D)
        B, num_patches, D = vision_features.shape
        
        # Tokenize text prompts
        text_encodings = self.tokenizer(text_prompts, return_tensors='pt', padding=True, truncation=True)
        input_ids = text_encodings['input_ids'].to(images.device)
        attention_mask = text_encodings['attention_mask'].to(images.device)
        
        # Get text embeddings
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # (B, text_len, D)
        
        # Combine: prepend vision tokens to text tokens
        combined_embeds = torch.cat([vision_features, text_embeds], dim=1)  # (B, num_patches+text_len, D)
        combined_attention_mask = torch.cat([
            torch.ones(B, num_patches, device=images.device),
            attention_mask
        ], dim=1)
        
        # For training, we need to set labels such that we only compute loss on the text part.
        # Usually we set labels to -100 for vision tokens.
        if labels is not None:
            # labels should be token ids for the target (e.g., the action sequence)
            # We'll assume labels are for the entire sequence (including input prompt) but we ignore prompt.
            # Simpler: we can create labels for the response part only.
            # For this implementation, we'll assume labels is None and compute loss elsewhere.
            pass
        
        outputs = self.llm(
            inputs_embeds=combined_embeds,
            attention_mask=combined_attention_mask,
            labels=labels  # if labels provided, must align with combined_embeds length
        )
        return outputs
    
    def generate_plan(self, images, text_prompts, max_new_tokens=256, temperature=0.0):
        """Generate action sequence."""
        self.eval()
        with torch.no_grad():
            vision_features = self.embed_vision(images)  # (B, num_patches, D)
            B, num_patches, D = vision_features.shape
            
            # Tokenize text prompts (left padding for generation)
            text_encodings = self.tokenizer(text_prompts, return_tensors='pt', padding=True, truncation=True)
            input_ids = text_encodings['input_ids'].to(images.device)
            attention_mask = text_encodings['attention_mask'].to(images.device)
            
            text_embeds = self.llm.get_input_embeddings()(input_ids)
            
            # Combine
            combined_embeds = torch.cat([vision_features, text_embeds], dim=1)
            combined_attention_mask = torch.cat([
                torch.ones(B, num_patches, device=images.device),
                attention_mask
            ], dim=1)
            
            # Generate
            generated_ids = self.llm.generate(
                inputs_embeds=combined_embeds,
                attention_mask=combined_attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature if temperature > 0 else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            # Decode
            plans = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            return plans[0] if B == 1 else plans
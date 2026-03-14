import torch
import torch.nn as nn
import torchvision.models as models

class TACOEncoder(nn.Module):
    """ResNet-50 encoder pre-trained with TACO objective."""
    def __init__(self, latent_dim=128, pretrained_path=None):
        super().__init__()
        # Use ResNet-50 backbone without final FC layer
        resnet = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # output: (batch, 2048, 1, 1)
        self.fc = nn.Linear(2048, latent_dim)
        
        if pretrained_path:
            self.load_state_dict(torch.load(pretrained_path, map_location='cpu'))
    
    def forward(self, x):
        # x: (batch, 3, H, W)
        features = self.backbone(x)  # (batch, 2048, 1, 1)
        features = features.flatten(1)  # (batch, 2048)
        latent = self.fc(features)
        return latent  # (batch, latent_dim)

def taco_loss(z_t, z_tk, negatives, temperature=0.07):
    """
    z_t: anchor latent (batch, dim)
    z_tk: positive latent (batch, dim)
    negatives: negative latents (batch, num_neg, dim)
    """
    sim_pos = torch.cosine_similarity(z_t, z_tk, dim=-1) / temperature
    # negatives: compute similarity with each negative
    sim_neg = torch.einsum('bd,bnd->bn', z_t, negatives) / temperature
    logits = torch.cat([sim_pos.unsqueeze(1), sim_neg], dim=1)  # (batch, 1+num_neg)
    labels = torch.zeros(z_t.size(0), dtype=torch.long, device=z_t.device)
    return nn.CrossEntropyLoss()(logits, labels)
import cv2
import numpy as np
import torch

def overlay_trajectory(image, trajectory, color=(0, 255, 0), thickness=2, fade=True):
    """
    Overlay a trajectory on an image.
    
    Args:
        image: np.ndarray (H, W, 3) in RGB order.
        trajectory: list of (x, y) pixel coordinates (in order).
        color: base color for the trace.
        thickness: line thickness.
        fade: if True, older points become more transparent.
    
    Returns:
        np.ndarray with overlay.
    """
    overlay = image.copy()
    if len(trajectory) < 2:
        return overlay
    
    for i in range(1, len(trajectory)):
        pt1 = tuple(map(int, trajectory[i-1]))
        pt2 = tuple(map(int, trajectory[i]))
        if fade:
            alpha = i / len(trajectory)  # newer points more opaque
            # Draw line with alpha blending
            line_color = tuple(int(c * alpha) for c in color)
        else:
            line_color = color
        cv2.line(overlay, pt1, pt2, line_color, thickness)
    return overlay

def apply_trace_to_batch(images, trajectories):
    """
    Apply trajectory overlay to a batch of images.
    
    Args:
        images: torch.Tensor (B, C, H, W) normalized to [0,1].
        trajectories: list of lists of (x,y) for each batch.
    
    Returns:
        torch.Tensor same shape as images.
    """
    out_imgs = []
    for img, traj in zip(images, trajectories):
        # Convert to numpy HWC uint8
        img_np = (img.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
        traced = overlay_trajectory(img_np, traj)
        # Back to tensor
        traced_tensor = torch.from_numpy(traced).permute(2,0,1).float() / 255.0
        out_imgs.append(traced_tensor)
    return torch.stack(out_imgs).to(images.device)
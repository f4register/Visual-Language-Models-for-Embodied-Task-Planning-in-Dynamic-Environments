import argparse
import cv2
import numpy as np
from models.trace_vla import overlay_trajectory

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--trajectory', type=str, required=True)
    parser.add_argument('--output', type=str, default='trace_overlay.png')
    args = parser.parse_args()
    
    img = cv2.imread(args.image)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    traj = np.load(args.trajectory).tolist()  # expects list of (x,y)
    
    traced = overlay_trajectory(img, traj, color=(0,255,0), thickness=2, fade=True)
    traced_bgr = cv2.cvtColor(traced, cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.output, traced_bgr)
    print(f"Saved to {args.output}")

if __name__ == '__main__':
    main()
import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from PIL import Image
import numpy as np
import os
import random
import argparse

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def main():
    ap = argparse.ArgumentParser(description="Run inference on input images")
    ap.add_argument("--image_dir", type=str, required=True,
                    help="Path to directory containing input images")
    ap.add_argument("--save_path", type=str, required=True,
                    help="Path to save the output PLY file")
    ap.add_argument("--ckpt_path", type=str, default="./weights/model_params_30.pt",
                    help="Path to model checkpoint")
    ap.add_argument("--max_images", type=int, default=8,
                    help="Maximum number of images to use (default: 8)")
    ap.add_argument("--device", type=str, default="cuda",
                    help="Device to use (default: cuda)")

    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    model = VGGT().to(args.device)

    with open(args.ckpt_path, "rb") as f:
        checkpoint = torch.load(f, map_location="cpu")

    model_state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(model_state_dict)

    image_paths = [os.path.join(args.image_dir, image_name) for image_name in os.listdir(args.image_dir)]
    if len(image_paths) > args.max_images:
        image_paths = random.choices(image_paths, k=args.max_images)

    images, masks = load_and_preprocess_images(image_paths)
    images = images.to(args.device).unsqueeze(0)

    masks = masks.to(args.device).squeeze(1).unsqueeze(0)
    N = len(image_paths)
    smplx_params = dict()
    smplx_params['betas'] = torch.zeros(1, N, 10).to(args.device)
    smplx_params['root_pose'] = torch.zeros(1, N, 3).to(args.device)
    smplx_params['body_pose'] = torch.zeros(1, N, 21, 3).to(args.device)
    smplx_params['body_pose'][:, :, 0, 2] = torch.pi / 9
    smplx_params['body_pose'][:, :, 1, 2] = -torch.pi / 9
    smplx_params['jaw_pose'] = torch.zeros(1, N, 3).to(args.device)
    smplx_params['leye_pose'] = torch.zeros(1, N, 3).to(args.device)
    smplx_params['reye_pose'] = torch.zeros(1, N, 3).to(args.device)
    smplx_params['lhand_pose'] = torch.zeros(1, N, 15, 3).to(args.device)
    smplx_params['rhand_pose'] = torch.zeros(1, N, 15, 3).to(args.device)
    smplx_params['expr'] = torch.zeros(1, N, 100).to(args.device)
    smplx_params['trans'] = torch.zeros(1, N, 3).to(args.device)

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            predictions = model(images, target_smplx_params=smplx_params, point_masks=masks > 0.5)

            posed_gs = predictions["posed_gs"][0][0]

            posed_gs.save_ply(args.save_path)
            print(f"Saved output to: {args.save_path}")


if __name__ == "__main__":
    main()

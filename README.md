# VFAvatar: Feed-Forward 3D Avatar Reconstruction from Casual Image Collections

This repository contains the official implementation of **VFAvatar**, a feed-forward framework for reconstructing animatable 3D digital humans from casual image collections.

## Repository Structure

```
.
├── inference/          # Inference scripts and pre-trained models
│   ├── inference.py    # Main inference: images → 3D-GS avatar
│   ├── render_views.py # Multi-view rendering
│   ├── render_video.py # Video rendering
│   └── readme.md       # Detailed inference documentation
├── training/           # Training scripts and configurations
│   ├── launch.py       # Training launcher
│   ├── config/         # Training configurations
│   └── readme.md       # Detailed training documentation
└── requirements.txt    # Python dependencies
```

## To-Do List
- [x] Inference Code
- [x] Checkpoints
- [x] Training Code
- [ ] Data Process Code
- [ ] PuzzleIOI bench results

## Quick Start

### 1. Inference (Pre-trained Models: [download here](https://drive.google.com/file/d/18ITE4nXa0eYQqZueqnnzcLJQyNhhyHW7/view?usp=sharing))

To reconstruct 3D avatars using our pre-trained models:

```bash
# Navigate to inference directory
cd inference/

# Follow the setup instructions in inference/readme.md
cat readme.md

# Run inference
python inference.py \
    --image_dir ./data/images \
    --save_path ./output/result.ply \
    --max_images 8
```

**→ See [inference/readme.md](inference/readme.md) for detailed setup and usage instructions.**

### 2. Training

To train VFAvatar from scratch or fine-tune on your own dataset:

```bash
# Navigate to training directory
cd training/

# Follow the setup instructions in training/readme.md
cat readme.md

# Launch training
python launch.py --config default
```

**→ See [training/readme.md](training/readme.md) for detailed training documentation.**

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## License

This project is released under the license specified in the LICENSE file.

## Acknowledgments

This work builds upon [VGGT](https://github.com/facebookresearch/vggt) and [LHM](https://github.com/aigc3d/LHM). We thank the authors for their excellent contributions to the community.

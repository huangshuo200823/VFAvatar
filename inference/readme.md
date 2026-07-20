## Environment Dependencies

```bash
pip install -r requirements.txt
```

## Installation Steps

### 1. Clone and Configure LHM Dependencies

Download the `LHM/LHM` folder from the [LHM](https://github.com/aigc3d/LHM) project to the same level as `vggt`:

```bash
# Assume the current directory is the parent of inference
git clone https://github.com/aigc3d/LHM.git
# Copy LHM/LHM to the same level as vggt
cp -r LHM/LHM ./
```

### 2. Download Pre-trained Models

Configure the `./pretrained_models` directory according to the [LHM Documentation](https://github.com/aigc3d/LHM):


## Usage

### 1. Generate 3D-GS Digital Human (inference.py)

Generate 3D Gaussian Splatting model from input images:

```bash
python inference.py \
    --image_dir ./data/images \
    --save_path ./output/result.ply \
    --ckpt_path ./model_params.pt \
    --max_images 8
```

**Parameter Description:**
| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
| `--image_dir` | str | ✅ | - | Input image directory path |
| `--save_path` | str | ✅ | - | Output PLY file save path |
| `--ckpt_path` | str | ❌ | `./model_params.pt` | Model checkpoint path |
| `--max_images` | int | ❌ | `8` | Maximum number of images to use |
| `--device` | str | ❌ | `cuda` | Device to use (cuda/cpu) |

### 2. Horizontal Rotation View Rendering (render_views.py)

Generate horizontal rotation view renderings:

```bash
python render_views.py \
    --ply_path ./output/result.ply \
    --save_dir ./output/views \
    --smplx_path ./data/smplx_params.pkl \
    --num_views 8 \
    --size 512
```

**Parameter Description:**
| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
| `--ply_path` | str | ✅ | - | Input PLY file path |
| `--save_dir` | str | ✅ | - | Output directory |
| `--smplx_path` | str | ❌ | `None` | SMPLX parameter file path |
| `--num_views` | int | ❌ | `8` | Number of rendering views |
| `--size` | int | ❌ | `512` | Output image size |
| `--A_pose` | flag | ❌ | `False` | Use A-pose posture |
| `--head` | flag | ❌ | `False` | Head close-up mode |
| `--lhm_model` | str | ❌ | `AIGC3D/LHM-MINI` | HuggingFace model name or path for LHM model |
| `--weights_dir` | str | ❌ | `./weights` | Directory containing hand model weights (.pt files) |
| `--device` | str | ❌ | `cuda` | Device to use (cuda/cpu) |

### 3. Demo Video Rendering (render_video.py)

Generate showcase videos:

```bash
python render_video.py \
    --ply_path ./output/result.ply \
    --save_dir ./output/video \
    --smplx_path ./data/smplx_params.pkl \
    --num_views 32 \
    --size 512
```

**Parameter Description:**
Basically the same as `render_views.py`, with added video synthesis functionality.

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
| `--ply_path` | str | ✅ | - | Input PLY file path |
| `--save_dir` | str | ✅ | - | Output directory |
| `--smplx_path` | str | ❌ | `None` | SMPLX parameter file path |
| `--num_views` | int | ❌ | `32` | Number of rendering views |
| `--size` | int | ❌ | `512` | Output image size |
| `--A_pose` | flag | ❌ | `False` | Use A-pose posture |
| `--head` | flag | ❌ | `False` | Head close-up mode |
| `--lhm_model` | str | ❌ | `AIGC3D/LHM-MINI` | HuggingFace model name or path for LHM model |
| `--weights_dir` | str | ❌ | `./weights` | Directory containing hand model weights (.pt files) |
| `--device` | str | ❌ | `cuda` | Device to use (cuda/cpu) |

### 4. Face Close-up Rendering (render_views_face.py)

Specially designed for high-precision rendering of facial regions:

```bash
python render_views_face.py \
    --ply_path ./output/result.ply \
    --save_dir ./output/face_views \
    --smplx_path ./data/smplx_params.pkl \
    --num_views 8 \
    --size 512 \
    --head \
    --lhm_model AIGC3D/LHM-MINI \
    --weights_dir ./weights
```

**Parameter Description:**
| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
| `--ply_path` | str | ✅ | - | Input PLY file path |
| `--save_dir` | str | ✅ | - | Output directory |
| `--smplx_path` | str | ❌ | `None` | SMPLX parameter file path |
| `--num_views` | int | ❌ | `8` | Number of rendering views |
| `--size` | int | ❌ | `512` | Output image size |
| `--head` | flag | ❌ | `False` | Head close-up mode |
| `--lhm_model` | str | ❌ | `AIGC3D/LHM-MINI` | HuggingFace model name or path for LHM model |
| `--weights_dir` | str | ❌ | `./weights` | Directory containing hand model weights (.pt files) |
| `--device` | str | ❌ | `cuda` | Device to use (cuda/cpu) |

## File Description

```
inference/
├── inference.py              # Main inference script: images -> 3D-GS
├── render_views.py           # Multi-view rendering script
├── render_video.py           # Video rendering script
├── render_views_face.py      # Face close-up rendering script
├── model_params.pt           # VGGT model weights
├── vggt/                     # VGGT model code
│   ├── models/               # Model definitions
│   ├── heads/                # Various Head modules
│   │   └── human_modules/    # Human-related modules
│   ├── losses/               # Loss functions
│   └── utils/                # Utility functions
├── pretrained_models/        # Pre-trained model directory
└── weights/                  # Hand model weights directory
    ├── model_params_30.pt
    ├── left_hand_mean.pt
    ├── right_hand_mean.pt
    ├── left_hand_components_6.pt
    ├── right_hand_components_6.pt
    ├── left_hand_components_12.pt
    └── right_hand_components_12.pt
```

## Weights Directory

The `weights/` directory should contain the following hand model weight files:
- `left_hand_mean.pt` / `right_hand_mean.pt`: Mean hand poses
- `left_hand_components_6.pt` / `right_hand_components_6.pt`: 6-component PCA hand models
- `left_hand_components_12.pt` / `right_hand_components_12.pt`: 12-component PCA hand models

These files can be obtained from the SMPL-X model distribution.

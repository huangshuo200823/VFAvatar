# VFAvatar Training

This directory contains the training code for VFAvatar, a 3D digital human generation model based on VGGT architecture.

## Environment Dependencies

### 1. Install Requirements

```bash
pip install -r requirements.txt
```

### 2. Clone and Configure LHM Dependencies

Download the `LHM/LHM` folder from the [LHM](https://github.com/aigc3d/LHM) project to the same level as `vggt`:

```bash
# Assume the current directory is the parent of training
git clone https://github.com/aigc3d/LHM.git
# Copy LHM/LHM to the same level as vggt
cp -r LHM/LHM ./
```

### 3. Download Pre-trained Models

Configure the `./pretrained_models` directory according to the [LHM Documentation](https://github.com/aigc3d/LHM).

### 4. Prepare Pre-trained Weights

Place the pre-trained model weights in `./pretrained_weights/`:
- `model.pt` - Pre-trained checkpoint of [VGGT](https://github.com/facebookresearch/vggt)
- `sapiens_1b_epoch_173_clean.pth` - Pre-trained checkpoint of [Sapiens](https://github.com/facebookresearch/sapiens)

## Usage

### Training

Run distributed training using `torchrun`:

```bash
torchrun --nproc_per_node=8 launch.py --config ./config/VFAvatar.yaml
```


## Configuration

The training configuration is managed via YAML files in the `config/` directory:

### Main Config: `config/VFAvatar.yaml`

Key configuration sections:

**Training Hyperparameters:**
```yaml
exp_name: debug              # Experiment name
img_size: 518                # Input image size
num_workers: 8               # DataLoader workers
max_img_per_gpu: 6           # Max images per GPU
max_img_per_gpu_valid: 10    # Max images per GPU for validation
limit_train_batches: 800     # Limit training batches per epoch
limit_val_batches: 100       # Limit validation batches per epoch
max_epochs: 20               # Total training epochs
```

**Datasets:**
The training uses multiple datasets:
- THumanDataset
- Dress4DDataset
- Huge100kDataset
- MVHumanDataset
- Human4DiTDataset

Configure dataset paths and parameters in the `data` section of the config file.

**Optimizer:**
```yaml
optim:
  optimizer:
    _target_: torch.optim.AdamW
    lr: 5e-7
    weight_decay: 0.05
```

**Loss Functions:**
- Camera loss (weight: 5.0)
- Feature alignment loss (weight: 0.05)
- Point loss (weight: 1.0)
- Photometric loss (weight: 1.0)
- Regularization (ACAP: 10.0, ASAP: 50.0)
- Canonical loss (surface: 0.01, cano_point: 1.0)

**Checkpointing:**
```yaml
checkpoint:
  save_dir: logs/${exp_name}/ckpts
  save_freq: 5                    # Save every 5 epochs
  resume_checkpoint_path: ./pretrained_weights/model.pt
  strict: False
```

## File Structure

```
training/
├── launch.py                   # Training launcher script
├── trainer.py                  # Main trainer class with DDP support
├── loss.py                     # Loss function definitions
├── config/
│   ├── VFAvatar.yaml          # Main training configuration
│   └── default_dataset.yaml   # Default dataset config
├── data/
│   ├── base_dataset.py        # Base dataset class
│   ├── composed_dataset.py    # Multi-dataset composition
│   ├── dynamic_dataloader.py  # Dynamic data loading
│   ├── augmentation.py        # Data augmentation
│   ├── datasets/              # Dataset implementations
│   │   ├── thuman.py
│   │   ├── dress4d.py
│   │   ├── huge100k.py
│   │   ├── mvhuman.py
│   │   └── human4dit.py
│   └── preprocess/            # Data preprocessing scripts
├── train_utils/
│   ├── checkpoint.py          # Checkpoint saving/loading
│   ├── distributed.py         # Distributed training utilities
│   ├── freeze.py              # Module freezing utilities
│   ├── gradient_clip.py       # Gradient clipping
│   ├── logging.py             # Logging setup
│   ├── optimizer.py           # Optimizer construction
│   ├── normalization.py       # Normalization utilities
│   └── tb_writer.py           # TensorBoard writer
├── vggt/                      # VGGT model implementation
│   ├── models/                # Model definitions
│   ├── heads/                 # Task-specific heads
│   ├── layers/                # Layer implementations
│   ├── losses/                # Loss modules
│   └── utils/                 # Model utilities
├── pretrained_models/         # Pre-trained model directory
└── pretrained_weights/        # Training checkpoint weights
```

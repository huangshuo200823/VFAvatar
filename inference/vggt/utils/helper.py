# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
from pathlib import Path
from collections import defaultdict

def _strip_prefix(key: str, prefixes):
    for p in prefixes:
        if key.startswith(p):
            return key[len(p):]
    return key

def report_state_dict_diffs(
    model,
    ckpt,                           # 路径或已加载的 dict
    remove_prefixes=('module.', 'model.', 'ema.'),  # 常见需要去掉的前缀
    map_location='cpu',
    max_show=50                     # 每类最多打印多少条，防止刷屏
):
    # 1) 拿到 ckpt 的 state_dict
    if isinstance(ckpt, (str, Path)):
        ckpt_obj = torch.load(ckpt, map_location=map_location)
    else:
        ckpt_obj = ckpt

    if isinstance(ckpt_obj, dict) and 'state_dict' in ckpt_obj:
        ckpt_sd_raw = ckpt_obj['state_dict']
    else:
        ckpt_sd_raw = ckpt_obj

    # 2) 归一化 key（去掉常见前缀）
    ckpt_sd = {}
    for k, v in ckpt_sd_raw.items():
        k2 = _strip_prefix(k, remove_prefixes)
        ckpt_sd[k2] = v

    model_sd_raw = model.state_dict()
    model_sd = {}
    for k, v in model_sd_raw.items():
        k2 = _strip_prefix(k, remove_prefixes)
        model_sd[k2] = v

    ckpt_keys = set(ckpt_sd.keys())
    model_keys = set(model_sd.keys())

    # 3) 三类差异
    missing_in_ckpt = sorted(model_keys - ckpt_keys)
    unexpected_in_ckpt = sorted(ckpt_keys - model_keys)

    shape_mismatch = []
    for k in sorted(model_keys & ckpt_keys):
        if tuple(model_sd[k].shape) != tuple(ckpt_sd[k].shape):
            shape_mismatch.append((k, tuple(model_sd[k].shape), tuple(ckpt_sd[k].shape)))

    # 4) 摘要
    print("=== State Dict Diff Summary ===")
    print(f"Model keys: {len(model_keys)} | Checkpoint keys: {len(ckpt_keys)}")
    print(f"Missing in ckpt: {len(missing_in_ckpt)}")
    print(f"Unexpected in ckpt: {len(unexpected_in_ckpt)}")
    print(f"Shape mismatch: {len(shape_mismatch)}")
    print()

    # 5) 详细（限流打印）
    def _show_list(title, items):
        print(f"[{title}] ({len(items)})")
        for i, it in enumerate(items[:max_show]):
            print("  ", it)
        if len(items) > max_show:
            print(f"  ... and {len(items) - max_show} more")
        print()

    _show_list("Missing in ckpt (present in model only)", missing_in_ckpt)
    _show_list("Unexpected in ckpt (present in ckpt only)", unexpected_in_ckpt)

    print("[Shape mismatch] (name, model_shape, ckpt_shape)")
    for i, (k, ms, cs) in enumerate(shape_mismatch[:max_show]):
        print(f"   {k}: {ms} vs {cs}")
    if len(shape_mismatch) > max_show:
        print(f"  ... and {len(shape_mismatch) - max_show} more")
    print()

    # 6) 可选：按模块前缀做个小聚合，方便定位
    def _group_by_prefix(names, levels=2):
        bucket = defaultdict(int)
        for n in names:
            prefix = ".".join(n.split(".")[:levels])
            bucket[prefix] += 1
        return sorted(bucket.items(), key=lambda x: (-x[1], x[0]))

    print("Top prefixes of missing (by first 2 levels):")
    for p, c in _group_by_prefix(missing_in_ckpt):
        print(f"  {p}: {c}")
    print()

    print("Top prefixes of unexpected (by first 2 levels):")
    for p, c in _group_by_prefix(unexpected_in_ckpt):
        print(f"  {p}: {c}")
    print()

# ==== 用法示例 ====
# model = YourModel(...)
# report_state_dict_diffs(model, "/path/to/xxx.pth")


def randomly_limit_trues(mask: np.ndarray, max_trues: int) -> np.ndarray:
    """
    If mask has more than max_trues True values,
    randomly keep only max_trues of them and set the rest to False.
    """
    # 1D positions of all True entries
    true_indices = np.flatnonzero(mask)  # shape = (N_true,)

    # if already within budget, return as-is
    if true_indices.size <= max_trues:
        return mask

    # randomly pick which True positions to keep
    sampled_indices = np.random.choice(true_indices, size=max_trues, replace=False)  # shape = (max_trues,)

    # build new flat mask: True only at sampled positions
    limited_flat_mask = np.zeros(mask.size, dtype=bool)
    limited_flat_mask[sampled_indices] = True

    # restore original shape
    return limited_flat_mask.reshape(mask.shape)


def create_pixel_coordinate_grid(num_frames, height, width):
    """
    Creates a grid of pixel coordinates and frame indices for all frames.
    Returns:
        tuple: A tuple containing:
            - points_xyf (numpy.ndarray): Array of shape (num_frames, height, width, 3)
                                            with x, y coordinates and frame indices
            - y_coords (numpy.ndarray): Array of y coordinates for all frames
            - x_coords (numpy.ndarray): Array of x coordinates for all frames
            - f_coords (numpy.ndarray): Array of frame indices for all frames
    """
    # Create coordinate grids for a single frame
    y_grid, x_grid = np.indices((height, width), dtype=np.float32)
    x_grid = x_grid[np.newaxis, :, :]
    y_grid = y_grid[np.newaxis, :, :]

    # Broadcast to all frames
    x_coords = np.broadcast_to(x_grid, (num_frames, height, width))
    y_coords = np.broadcast_to(y_grid, (num_frames, height, width))

    # Create frame indices and broadcast
    f_idx = np.arange(num_frames, dtype=np.float32)[:, np.newaxis, np.newaxis]
    f_coords = np.broadcast_to(f_idx, (num_frames, height, width))

    # Stack coordinates and frame indices
    points_xyf = np.stack((x_coords, y_coords, f_coords), axis=-1)

    return points_xyf

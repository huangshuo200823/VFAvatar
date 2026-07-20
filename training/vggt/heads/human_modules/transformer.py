# -*- coding: utf-8 -*-

import pdb
from functools import partial
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
# from accelerate.logging import get_logger
from diffusers.utils import is_torch_version

# logger = get_logger(__name__)

import torch
import numpy as np
from scipy.spatial import KDTree

import torch

try:
    from pytorch3d.ops import knn_points
except Exception as e:
    raise ImportError(
        "pytorch3d is required to use knn_points. Please install pytorch3d. Original error:\n"
        f"{repr(e)}"
    )


def extract_features1(
    pred_xyz: torch.Tensor,        # [B, S, H, W, 3]
    masks: torch.Tensor,           # [B, S, H, W]  (>=0.5 is valid)
    query_points: torch.Tensor,    # [B, S, Q, 3]
    feature_map: torch.Tensor,     # [B, S, FH, FW, C]
    empty_feature: torch.Tensor,   # [C] or [1, C] etc. can be reshaped to [C]
    threshold: float = 0.05625,
):
    """
    Use PyTorch3D knn_points for nearest neighbor search:
    - Only put pred points with masks>=0.5 into the search set (padding + lengths2)
    - For each query, find the nearest pred point, if distance < threshold then take the corresponding feature_map patch feature
    Returns:
      output:   [B, S, Q, C]
      vis_mask: [B, S, Q]  bool
    """
    assert pred_xyz.ndim == 5 and pred_xyz.shape[-1] == 3
    assert query_points.ndim == 4 and query_points.shape[-1] == 3
    assert feature_map.ndim == 5

    B, S, H, W, _ = pred_xyz.shape
    _, _, Q, _ = query_points.shape
    _, _, FH, FW, C = feature_map.shape

    device = pred_xyz.device
    out_dtype = feature_map.dtype

    empty_feature = empty_feature.reshape(-1).to(device=device, dtype=out_dtype)  # [C]

    # --- Coordinate mapping parameters (confirm image_size=1024 is correct) ---
    image_size = 1024

    # Prevent division by zero when H/W is 1 (rare, but add insurance here)
    scale_h = (image_size - 1) / (H - 1) if H > 1 else 0.0
    scale_w = (image_size - 1) / (W - 1) if W > 1 else 0.0

    patch_h = image_size / FH
    patch_w = image_size / FW

    # --- Reshape to batch = B*S ---
    BS = B * S
    P = H * W

    pred_flat = pred_xyz.detach().reshape(BS, P, 3)
    qry_flat = query_points.detach().reshape(BS, Q, 3)
    mask_flat = (masks.reshape(BS, P) >= 0.5)

    # Output initialization
    output = empty_feature.view(1, 1, C).expand(BS, Q, C).clone()
    vis_mask = torch.zeros(BS, Q, dtype=torch.bool, device=device)

    lengths2 = mask_flat.sum(dim=1).to(torch.long)  # [BS]
    max_nv = int(lengths2.max().item()) if BS > 0 else 0
    if max_nv == 0:
        # All have no valid points, return empty features directly
        return output.reshape(B, S, Q, C), vis_mask.reshape(B, S, Q)

    # Build padded p2 (valid pred point set) and idx_map (map back to original flatten idx)
    # p2:      [BS, max_nv, 3]
    # idx_map: [BS, max_nv]  each valid point corresponds to original flatten index (0..P-1)
    p2 = pred_flat.new_zeros((BS, max_nv, 3))
    idx_map = torch.full((BS, max_nv), -1, dtype=torch.long, device=device)

    for i in range(BS):
        nv = int(lengths2[i].item())
        if nv == 0:
            continue
        sel = mask_flat[i].nonzero(as_tuple=False).squeeze(1)  # [nv]
        p2[i, :nv] = pred_flat[i, sel]
        idx_map[i, :nv] = sel

    # knn_points on GPU usually expects float32 for stability (especially under fp16)
    p1 = qry_flat.to(torch.float32)
    p2f = p2.to(torch.float32)

    # lengths1 are all Q
    lengths1 = torch.full((BS,), Q, dtype=torch.long, device=device)

    # --- 1-NN query ---
    # dists: [BS, Q, 1]  Note: this is squared L2 distance
    # idx:   [BS, Q, 1]  points to p2 index (0..max_nv-1, but valid range is limited by lengths2)
    dists, idx, _ = knn_points(
        p1=p1,
        p2=p2f,
        lengths1=lengths1,
        lengths2=lengths2,
        K=1,
        return_nn=False,
    )

    dists = dists.squeeze(-1)  # [BS, Q]
    idx = idx.squeeze(-1)      # [BS, Q]

    thr2 = float(threshold) * float(threshold)
    # If a batch has no valid points (lengths2=0), vis should also be False
    has_valid = (lengths2 > 0).unsqueeze(1)  # [BS, 1]
    vis = (dists < thr2) & has_valid         # [BS, Q]
    if not vis.any():
        return output.reshape(B, S, Q, C), vis_mask.reshape(B, S, Q)

    # idx -> original flatten idx
    flat_idx = idx_map.gather(1, idx.clamp(min=0))  # [BS, Q]
    # In theory flat_idx at vis positions must be >=0; add check for safety
    vis = vis & (flat_idx >= 0)

    # flatten idx -> (h0, w0)
    h0 = torch.div(flat_idx, W, rounding_mode="floor")  # [BS, Q]
    w0 = flat_idx - h0 * W                              # [BS, Q]

    # Map to feature_map patch grid (fh, fw)
    mapped_h = h0.to(torch.float32) * float(scale_h)
    mapped_w = w0.to(torch.float32) * float(scale_w)

    fh = torch.floor(mapped_h / float(patch_h)).to(torch.long)
    fw = torch.floor(mapped_w / float(patch_w)).to(torch.long)

    fh = fh.clamp(0, FH - 1)
    fw = fw.clamp(0, FW - 1)

    # --- Extract feature_map by vis ---
    fm = feature_map.reshape(BS, FH, FW, C)  # [BS, FH, FW, C]
    bs_idx, q_idx = vis.nonzero(as_tuple=True)  # [Nvis]
    gathered = fm[bs_idx, fh[bs_idx, q_idx], fw[bs_idx, q_idx]]  # [Nvis, C] dtype=feature_map.dtype

    output[bs_idx, q_idx] = gathered
    vis_mask[bs_idx, q_idx] = True

    return output.reshape(B, S, Q, C), vis_mask.reshape(B, S, Q)


def extract_features(pred_xyz, masks, query_points, feature_map, empty_feature, threshold=0.05625):
    B, S, H, W, _ = pred_xyz.shape
    _, _, Q, _ = query_points.shape
    _, _, FH, FW, C = feature_map.shape

    pred_xyz[masks < 0.5] = torch.ones_like(pred_xyz[masks < 0.5]) * 100.0

    device = pred_xyz.device
    dtype = feature_map.dtype

    empty_feature = empty_feature.reshape(-1).to(device=device, dtype=dtype)  # [C]

    image_size = 1024
    patch_size = image_size / FH  # 16.0
    scale = (image_size - 1) / (H - 1)

    output = empty_feature.view(1, 1, 1, C).expand(B, S, Q, C).clone()
    vis_mask = torch.zeros(B, S, Q, dtype=torch.bool, device=device)

    for b in range(B):
        for s in range(S):
            pred_flat = pred_xyz[b, s].reshape(-1, 3).detach().cpu().numpy()
            tree = KDTree(pred_flat)

            queries = query_points[b, s].detach().cpu().numpy()
            dists, idxs = tree.query(queries, k=1)  # [Q]

            mask_np = dists < threshold
            if not mask_np.any():
                continue

            h0 = idxs // W
            w0 = idxs % W

            valid_h0 = h0[mask_np]
            valid_w0 = w0[mask_np]

            mapped_h = valid_h0.astype(np.float32) * scale
            mapped_w = valid_w0.astype(np.float32) * scale

            fh = np.floor(mapped_h / patch_size).astype(np.int64)
            fw = np.floor(mapped_w / patch_size).astype(np.int64)
            fh = np.clip(fh, 0, FH - 1)
            fw = np.clip(fw, 0, FW - 1)

            mask_t = torch.from_numpy(mask_np).to(device=device)
            fh_t = torch.from_numpy(fh).to(device=device, dtype=torch.long)
            fw_t = torch.from_numpy(fw).to(device=device, dtype=torch.long)

            valid_features = feature_map[b, s][fh_t, fw_t]  # [num_valid, C]
            output[b, s][mask_t] = valid_features
            vis_mask[b, s] = mask_t

    return output, vis_mask


class TransformerDecoder(nn.Module):
    """
    Transformer blocks that process the input and optionally use condition and modulation.
    """

    motion_embed_type = ["sd3_mm_cond", "sd3_mm_bh_cond"]

    def __init__(
        self,
        block_type: str,
        num_layers: int,
        num_heads: int,
        inner_dim: int,
        cond_dim: int = None,
        mod_dim: int = None,
        gradient_checkpointing=False,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.block_type = block_type

        if (
            block_type == "sd3_cond"
            or block_type == "sd3_mm_cond"
            or block_type == "sd3_mm_bh_cond"
        ):
            # dual_attention_layers = list(range(num_layers//2))
            dual_attention_layers = []
            self.layers = nn.ModuleList(
                [
                    self._block_fn(inner_dim, cond_dim, mod_dim)(
                        num_heads=num_heads,
                        eps=eps,
                        context_pre_only=i == num_layers - 1,
                        use_dual_attention=(
                            True if i in dual_attention_layers else False
                        ),
                    )
                    for i in range(num_layers)
                ]
            )
        else:
            self.layers = nn.ModuleList(
                [
                    self._block_fn(inner_dim, cond_dim, mod_dim)(
                        num_heads=num_heads,
                        eps=eps,
                    )
                    for _ in range(num_layers)
                ]
            )

        self.norm = nn.LayerNorm(inner_dim, eps=eps)

        if self.block_type in [
            "cogvideo_cond",
            "sd3_cond",
            "sd3_mm_cond",
            "sd3_mm_bh_cond",
        ]:
            self.linear_cond_proj = nn.Linear(cond_dim, inner_dim)

    @property
    def block_type(self):
        return self._block_type

    @block_type.setter
    def block_type(self, block_type):
        assert block_type in [
            "basic",
            "cond",
            "mod",
            "cond_mod",
            "sd3_cond",
            "sd3_mm_cond",
            "sd3_mm_bh_cond",
            "cogvideo_cond",
        ], f"Unsupported block type: {block_type}"
        self._block_type = block_type

    def _block_fn(self, inner_dim, cond_dim, mod_dim):
        assert inner_dim is not None, f"inner_dim must always be specified"
        if self.block_type == "basic":
            assert (
                cond_dim is None and mod_dim is None
            ), f"Condition and modulation are not supported for BasicBlock"
            from .block import BasicBlock

            logger.debug(f"Using BasicBlock")
            return partial(BasicBlock, inner_dim=inner_dim)
        elif self.block_type == "cond":
            assert (
                cond_dim is not None
            ), f"Condition dimension must be specified for ConditionBlock"
            assert (
                mod_dim is None
            ), f"Modulation dimension is not supported for ConditionBlock"
            from .block import ConditionBlock

            logger.debug(f"Using ConditionBlock")
            return partial(ConditionBlock, inner_dim=inner_dim, cond_dim=cond_dim)
        elif self.block_type == "mod":
            logger.error(f"modulation without condition is not implemented")
            raise NotImplementedError(
                f"modulation without condition is not implemented"
            )
        elif self.block_type == "cond_mod":
            assert (
                cond_dim is not None and mod_dim is not None
            ), f"Condition and modulation dimensions must be specified for ConditionModulationBlock"
            from .block import ConditionModulationBlock

            logger.debug(f"Using ConditionModulationBlock")
            return partial(
                ConditionModulationBlock,
                inner_dim=inner_dim,
                cond_dim=cond_dim,
                mod_dim=mod_dim,
            )
        elif self.block_type == "cogvideo_cond":
            logger.debug(f"Using CogVideoXBlock")
            from LHM.models.transformer_dit import CogVideoXBlock

            # assert inner_dim == cond_dim, f"inner_dim:{inner_dim}, cond_dim:{cond_dim}"
            return partial(CogVideoXBlock, dim=inner_dim, attention_bias=True)
        elif self.block_type == "sd3_cond":
            logger.debug(f"Using SD3JointTransformerBlock")
            from LHM.models.transformer_dit import SD3JointTransformerBlock

            return partial(SD3JointTransformerBlock, dim=inner_dim, qk_norm="rms_norm")
        elif self.block_type == "sd3_mm_cond":
            logger.debug(f"Using SD3MMJointTransformerBlock")
            from LHM.models.transformer_dit import SD3MMJointTransformerBlock

            return partial(
                SD3MMJointTransformerBlock, dim=inner_dim, qk_norm="rms_norm"
            )
        elif self.block_type == "sd3_mm_bh_cond":
            # logger.debug(f"Using SD3MMJointTransformerBlock")
            from .transformer_dit import SD3BodyHeadMMJointTransformerBlock

            return partial(
                SD3BodyHeadMMJointTransformerBlock, dim=inner_dim, qk_norm="rms_norm"
            )
        else:
            raise ValueError(
                f"Unsupported block type during runtime: {self.block_type}"
            )

    def assert_runtime_integrity(
        self, x: torch.Tensor, cond: torch.Tensor, mod: torch.Tensor
    ):
        assert x is not None, f"Input tensor must be specified"
        if self.block_type == "basic":
            assert (
                cond is None and mod is None
            ), f"Condition and modulation are not supported for BasicBlock"
        elif "cond" in self.block_type:
            assert (
                cond is not None and mod is None
            ), f"Condition must be specified and modulation is not supported for ConditionBlock"
        elif self.block_type == "mod":
            raise NotImplementedError(
                f"modulation without condition is not implemented"
            )
        else:
            assert (
                cond is not None and mod is not None
            ), f"Condition and modulation must be specified for ConditionModulationBlock"

    def forward_layer(
        self, layer: nn.Module, x: torch.Tensor, cond: torch.Tensor, mod: torch.Tensor
    ):
        if self.block_type == "basic":
            return layer(x)
        elif self.block_type == "cond":
            return layer(x, cond)
        elif self.block_type == "mod":
            return layer(x, mod)
        else:
            return layer(x, cond, mod)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor = None,
        mod: torch.Tensor = None,
        temb: torch.Tensor = None,
        vggt_feature_list=None,
        dpt_head = None,
        query_points=None,
        merge_point_fn=None
    ) -> torch.Tensor:
        """
        Forward pass of the transformer model.
        Args:
            x (torch.Tensor): Input tensor of shape [N, L, D].
            cond (torch.Tensor, optional): Conditional tensor of shape [N, L_cond, D_cond] or None. Defaults to None.
            mod (torch.Tensor, optional): Modulation tensor of shape [N, D_mod] or None. Defaults to None.
            temb (torch.Tensor, optional): Modulation tensor of shape [N, D_mod] or None. Defaults to None.  # For SD3_MM_Cond, temb means MotionCLIP
        Returns:
            torch.Tensor: Output tensor of shape [N, L, D].
        """

        # x: [N, L, D]
        # cond: [N, L_cond, D_cond] or None
        # mod: [N, D_mod] or None
        self.assert_runtime_integrity(x, cond, mod)

        if self.block_type in [
            "cogvideo_cond",
            "sd3_cond",
            "sd3_mm_cond",
            "sd3_mm_bh_cond",
        ]:
            cond = self.linear_cond_proj(cond)
            for layer_idx, layer in enumerate(self.layers):
                point_feature_init = x.clone()
                vggt_feature = None
                if vggt_feature_list is not None:
                    vggt_feature = vggt_feature_list[layer_idx]
                if self.training and self.gradient_checkpointing:

                    def create_custom_forward(module):
                        def custom_forward(*inputs):
                            return module(*inputs)

                        return custom_forward

                    ckpt_kwargs: Dict[str, Any] = (
                        {"use_reentrant": False}
                        if is_torch_version(">=", "1.11.0")
                        else {}
                    )

                    if self.block_type not in self.motion_embed_type:
                        x, cond = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(layer),
                            x,
                            cond,
                            vggt_feature,
                            **ckpt_kwargs,
                        )
                    else:
                        x, cond = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(layer),
                            x,
                            cond,
                            temb,
                            vggt_feature,
                            **ckpt_kwargs,
                        )

                else:
                    x, cond = layer(
                        hidden_states=x,
                        encoder_hidden_states=cond,
                        temb=temb,
                        vggt_feature=vggt_feature,
                        # image_rotary_emb=None,
                    )

                point_feature_new = x.clone()

                if layer_idx == 0:
                    merged_vggt_feature = cond[:, :4096]

                    pred_xyz, pred_conf, b_v, empty_tensor, masks = dpt_head(merged_vggt_feature)

                    b, v = b_v

                feature_map = cond[:, :4096].reshape(b, v, 64, 64, -1)

                query_points_ = query_points.reshape(b, v, *query_points.shape[1:])

                point_patch_features, query_point_mask = extract_features1(pred_xyz, masks, query_points_, feature_map, empty_tensor, threshold=0.03)

                x, merge_weight = merge_point_fn(point_feature_init.reshape(b, v, *point_feature_init.shape[1:]), point_patch_features, point_feature_new.reshape(b, v, *point_feature_init.shape[1:]), layer_idx)
                x = x.flatten(0, 1)

            x = self.norm(x)
        else:
            exit(0)
            for layer in self.layers:
                x = self.forward_layer(layer, x, cond, mod)
            x = self.norm(x)

        return x, pred_xyz, pred_conf, query_point_mask, merge_weight

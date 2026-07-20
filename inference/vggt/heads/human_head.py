from .human_modules.modeling_human_lrm import ModelHumanLRMSapdinoBodyHeadSD3_5
from huggingface_hub import PyTorchModelHubMixin
from typing import List, Dict, Tuple, Union
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
torch._dynamo.config.disable = True
from .human_modules.rendering.gs_renderer import Camera
from .dpt_head import DPTHead
import torch.nn.functional as F
import math

class HFLHM(ModelHumanLRMSapdinoBodyHeadSD3_5, PyTorchModelHubMixin):
    def __init__(self, config: dict):
        super().__init__(**config)
        self.config = config

class HumanHead(nn.Module):
    def __init__(self):
        super(HumanHead, self).__init__()
        self.lhm = HFLHM.from_pretrained("./pretrained_models/huggingface/models--3DAIGC--LHM-MINI/snapshots/f0d32df3703a33027e58948b1d74df9b68956c74")
        self.zero_conv1 = nn.Conv2d(2048, 1024, kernel_size=1, stride=1, padding=0, bias=True)
        self.zero_conv2 = nn.Conv2d(2048, 1024, kernel_size=1, stride=1, padding=0, bias=True)
        self.lhm_to_vggt_feature_ln = nn.Linear(1024, 2048)
        nn.init.zeros_(self.zero_conv1.weight)
        nn.init.zeros_(self.zero_conv1.bias)
        nn.init.zeros_(self.zero_conv2.weight)
        nn.init.zeros_(self.zero_conv2.bias)
        self.dpt_head = DPTHead(2048, 14, 4, )

        C = 1024
        d_gate = 128
        self.ln_q = nn.LayerNorm(C)
        self.ln_k = nn.LayerNorm(C)
        self.ln_gate = nn.LayerNorm(C)
        self.q_proj = nn.Linear(C, d_gate, bias=False)
        self.k_proj = nn.Linear(C, d_gate, bias=False)
        self.gate_proj = nn.Linear(C, C, bias=False)

        self.merge_layers = []
        self.merge_layers.append(
            {
                "ln_q": self.ln_q,
                "ln_k": self.ln_k,
                "ln_gate": self.ln_gate,
                "q_proj": self.q_proj,
                "k_proj": self.k_proj,
                "gate_proj": self.gate_proj
            }
        )

        self.ln_q1 = nn.LayerNorm(C)
        self.ln_k1 = nn.LayerNorm(C)
        self.ln_gate1 = nn.LayerNorm(C)
        self.q_proj1 = nn.Linear(C, d_gate, bias=False)
        self.k_proj1 = nn.Linear(C, d_gate, bias=False)
        self.gate_proj1 = nn.Linear(C, C, bias=False)
        
        self.merge_layers.append(
            {
                "ln_q": self.ln_q1,
                "ln_k": self.ln_k1,
                "ln_gate": self.ln_gate1,
                "q_proj": self.q_proj1,
                "k_proj": self.k_proj1,
                "gate_proj": self.gate_proj1
            }
        )

        self.empty_tensor = nn.Parameter(torch.zeros(1024))

        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj1.weight)


    def forward(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,   # [B, V, 3, H, W]
        patch_start_idx: int,
        target_smplx_params,
        target_c2ws,   # [B, V_target, 4, 4]
        target_intrinsics,  # [B, V_target, 3, 3]
        point_masks
    ):
        B, V_in, _, H, W = images.shape
        V_tar = target_c2ws.shape[1]

        vggt_feature = aggregated_tokens_list[-1][:, :, patch_start_idx:]
        vggt_feature = vggt_feature.reshape(B * V_in, 37, 37, vggt_feature.shape[-1]).permute(0, 3, 1, 2)
        vggt_feature = nn.functional.interpolate(
            vggt_feature, (64, 64), mode='bilinear', align_corners=False
        )

        vggt_feature_list = [self.zero_conv1(vggt_feature), self.zero_conv2(vggt_feature)]

        def dpt_head_fn(new_feature):
            # new_feature: [b*v, 4096, 1024]
            new_feature = self.lhm_to_vggt_feature_ln(new_feature)
            new_feature = new_feature.transpose(1, 2).reshape(B*V_in, 2048, 64, 64)
            new_feature = nn.functional.interpolate(
                new_feature, (37, 37), mode='bilinear', align_corners=False
            )
            aggregated_tokens_list[-1][:, :, patch_start_idx:] = new_feature.reshape(B, V_in, -1, 37*37).transpose(2, 3)
            xyz, conf = self.dpt_head(aggregated_tokens_list, images, patch_start_idx)
            return xyz, conf, (B, V_in), self.empty_tensor, point_masks
        
        def merge_point_fn(point_feature_init, point_patch_features, point_feature_new, layer_idx):
            """
            Fuses features using attention mechanism with projections on Q and K,
            and gated attention (G1: gate after attention output).
            """
            B, N, K, C = point_feature_init.shape

            # share init across views
            init0 = point_feature_init[:, 0]  # [B, K, C]

            # residual per view
            delta = point_feature_new - point_feature_init  # [B, N, K, C]

            # ---- attention weights w (softmax over N views) ----
            q = self.merge_layers[layer_idx]["q_proj"](
                self.merge_layers[layer_idx]["ln_q"](init0)
            )  # [B, K, d]

            k = self.merge_layers[layer_idx]["k_proj"](
                self.merge_layers[layer_idx]["ln_k"](point_patch_features)
            )  # [B, N, K, d]

            logits_sim = (k * q.unsqueeze(1)).sum(dim=-1) / math.sqrt(q.shape[-1])  # [B, N, K]

            # === removed: logits_bias = mlp(k) ===
            logits = logits_sim
            w = torch.softmax(logits, dim=1)  # [B, N, K]

            # ---- fuse residual ----
            delta_fused = (w.unsqueeze(-1) * delta).sum(dim=1)  # [B, K, C]

            # ---- Gated Attention (paper's G1 style): gate after attention output ----
            # gate: [B, K, C]  (elementwise gate)
            gate = torch.sigmoid(
                self.merge_layers[layer_idx]["gate_proj"](
                    self.merge_layers[layer_idx]["ln_gate"](init0)
                )
            ) + 1.0

            delta_fused = delta_fused * gate
            out = init0 + delta_fused  # [B, K, C]

            return out.unsqueeze(1).expand(-1, N, -1, -1), w


        
        gs_app_model_list, query_points, transform_mat_neutral_pose, body_infos, pred_xyz, pred_conf, query_point_masks, merge_weight = self.lhm.forward_multi_view(
            images,
            torch.zeros((B, V_in, 3, 114, 114)).to(images.device),
            None,
            None,
            target_c2ws,
            target_intrinsics,
            torch.zeros((B, V_tar, 3)).to(images.device),
            target_smplx_params,
            vggt_feature_list,
            dpt_head_fn,
            merge_point_fn
        )
        
        offset_list = []
        scaling_list = []
        for i in range(B):
            offset_list.append(gs_app_model_list[i].offset_xyz)
            scaling_list.append(gs_app_model_list[i].scaling)
        offsets = torch.stack(offset_list)
        scalings = torch.stack(scaling_list)

        target_smplx_params['transform_mat_neutral_pose'] = transform_mat_neutral_pose.unsqueeze(1).repeat(1, V_in, 1, 1, 1)

        output_gs, posed_pred_xyz, cano_gs_xyz = self.lhm.forward_posed_gaussian(gs_app_model_list, query_points, target_smplx_params, pred_xyz, point_masks)

        out = self.lhm.forward_posed_image(output_gs, target_c2ws, target_intrinsics, 512, 512, torch.ones((B, V_tar, 3)).to(images.device))

        means3d = []
        for i in range(B):
            means3d_i = []
            for j in range(V_in):
                means3d_i.append(output_gs[i][j].xyz.detach())
            means3d_i = torch.stack(means3d_i)
            means3d.append(means3d_i)
        means3d = torch.stack(means3d)

        return means3d, cano_gs_xyz, out, body_infos, offsets, scalings, pred_xyz, posed_pred_xyz, pred_conf, query_point_masks, merge_weight

        # res = self.animation_infer(gs_app_model_list, query_points, smplx_params, torch.inverse(w2c).cuda().unsqueeze(0).unsqueeze(0), intrinsic.cuda().unsqueeze(0).unsqueeze(0),
        #     torch.Tensor([0.5, 0.5, 0.5]).cuda().unsqueeze(0).unsqueeze(0),)

        # comp_rgb = res["comp_rgb"] # [Nv, H, W, 3], 0-1
        # comp_mask = res["comp_mask"] # [Nv, H, W, 3], 0-1

        # comp_mask[comp_mask < 0.5] = 0.0

        # batch_rgb = comp_rgb * comp_mask + (1 - comp_mask) * 1
        # batch_rgb = (batch_rgb.clamp(0,1) * 255).to(torch.uint8).detach().cpu().numpy()
    
    def infer(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,   # [B, V, 3, H, W]
        patch_start_idx: int,
        target_smplx_params,
        point_masks
    ):
        B, V_in, _, H, W = images.shape

        vggt_feature = aggregated_tokens_list[-1][:, :, patch_start_idx:]
        vggt_feature = vggt_feature.reshape(B * V_in, 37, 37, vggt_feature.shape[-1]).permute(0, 3, 1, 2)
        vggt_feature = nn.functional.interpolate(
            vggt_feature, (64, 64), mode='bilinear', align_corners=False
        )

        vggt_feature_list = [self.zero_conv1(vggt_feature), self.zero_conv2(vggt_feature)]

        def dpt_head_fn(new_feature):
            # new_feature: [b*v, 4096, 1024]
            new_feature = self.lhm_to_vggt_feature_ln(new_feature)
            new_feature = new_feature.transpose(1, 2).reshape(B*V_in, 2048, 64, 64)
            new_feature = nn.functional.interpolate(
                new_feature, (37, 37), mode='bilinear', align_corners=False
            )
            aggregated_tokens_list[-1][:, :, patch_start_idx:] = new_feature.reshape(B, V_in, -1, 37*37).transpose(2, 3)
            xyz, conf = self.dpt_head(aggregated_tokens_list, images, patch_start_idx)
            return xyz, conf, (B, V_in), self.empty_tensor, point_masks
        
        def merge_point_fn(point_feature_init, point_patch_features, point_feature_new, layer_idx):
            """
            Fuses features using attention mechanism with projections on Q and K,
            and gated attention (G1: gate after attention output).
            """
            B, N, K, C = point_feature_init.shape

            # share init across views
            init0 = point_feature_init[:, 0]  # [B, K, C]

            # residual per view
            delta = point_feature_new - point_feature_init  # [B, N, K, C]

            # ---- attention weights w (softmax over N views) ----
            q = self.merge_layers[layer_idx]["q_proj"](
                self.merge_layers[layer_idx]["ln_q"](init0)
            )  # [B, K, d]

            k = self.merge_layers[layer_idx]["k_proj"](
                self.merge_layers[layer_idx]["ln_k"](point_patch_features)
            )  # [B, N, K, d]

            logits_sim = (k * q.unsqueeze(1)).sum(dim=-1) / math.sqrt(q.shape[-1])  # [B, N, K]

            # === removed: logits_bias = mlp(k) ===
            logits = logits_sim
            w = torch.softmax(logits, dim=1)  # [B, N, K]

            # ---- fuse residual ----
            delta_fused = (w.unsqueeze(-1) * delta).sum(dim=1)  # [B, K, C]

            # ---- Gated Attention (paper's G1 style): gate after attention output ----
            # gate: [B, K, C]  (elementwise gate)
            gate = torch.sigmoid(
                self.merge_layers[layer_idx]["gate_proj"](
                    self.merge_layers[layer_idx]["ln_gate"](init0)
                )
            ) + 1.0

            delta_fused = delta_fused * gate
            out = init0 + delta_fused  # [B, K, C]

            return out.unsqueeze(1).expand(-1, N, -1, -1), w


        
        gs_app_model_list, query_points, transform_mat_neutral_pose, body_infos, pred_xyz, pred_conf, query_point_masks, merge_weight = self.lhm.forward_multi_view(
            images,
            torch.zeros((B, V_in, 3, 114, 114)).to(images.device),
            None,
            None,
            None,
            None,
            torch.zeros((B, V_in, 3)).to(images.device),
            target_smplx_params,
            vggt_feature_list,
            dpt_head_fn,
            merge_point_fn
        )
        
        offset_list = []
        scaling_list = []
        for i in range(B):
            offset_list.append(gs_app_model_list[i].offset_xyz)
            scaling_list.append(gs_app_model_list[i].scaling)
        offsets = torch.stack(offset_list)
        scalings = torch.stack(scaling_list)

        target_smplx_params['transform_mat_neutral_pose'] = transform_mat_neutral_pose.unsqueeze(1).repeat(1, V_in, 1, 1, 1)

        output_gs, posed_pred_xyz, cano_gs_xyz = self.lhm.forward_posed_gaussian(gs_app_model_list, query_points, target_smplx_params, pred_xyz, point_masks)

        # out = self.lhm.forward_posed_image(output_gs, target_c2ws, target_intrinsics, 512, 512, torch.ones((B, V_tar, 3)).to(images.device))

        # means3d = []
        # for i in range(B):
        #     means3d_i = []
        #     for j in range(V_in):
        #         means3d_i.append(output_gs[i][j].xyz.detach())
        #     means3d_i = torch.stack(means3d_i)
        #     means3d.append(means3d_i)
        # means3d = torch.stack(means3d)

        return output_gs

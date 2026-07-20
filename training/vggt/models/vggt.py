# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from vggt.models.aggregator import Aggregator
from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead
from vggt.heads.track_head import TrackHead
from mmpretrain.models.backbones.vision_transformer import VisionTransformer
from mmengine.logging import MMLogger
import torch.nn.functional as F
from vggt.utils.helper import report_state_dict_diffs
from vggt.heads.human_head import HumanHead

logger = MMLogger.get_current_instance()

logger.setLevel('WARNING')

class VGGT(nn.Module, PyTorchModelHubMixin):
    def __init__(self, img_size=518, patch_size=14, embed_dim=1024,
                 enable_camera=True, enable_point=True, enable_depth=True, enable_track=True, enable_human=True):
        super().__init__()

        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)

        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1") if enable_point else None
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1") if enable_depth else None
        self.track_head = TrackHead(dim_in=2 * embed_dim, patch_size=patch_size) if enable_track else None
        # image_size = (768, 1024)
        # self.sapiens_preprocessor = SegDataPreProcessor(
        #     mean=[123.675, 116.28, 103.53],
        #     std=[58.395, 57.12, 57.375],
        #     bgr_to_rgb=True, ## convert from bgr to rgb for pretrained models
        #     pad_val=0,
        #     size=(image_size[1], image_size[0]),
        #     seg_pad_val=255
        # )
        # self.sapiens_mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 1, 3, 1, 1) / 255.0
        # self.sapiens_std = torch.tensor([58.395, 57.12, 57.375]).view(1, 1, 3, 1, 1) / 255.0
        # pretrained_checkpoint="./pretrained_weights/sapiens_1b_epoch_173_clean.pth"
        # self.sapiens = VisionTransformer(
        #     arch='sapiens_1b',
        #     img_size=(image_size[1], image_size[0]),
        #     patch_size=16,
        #     qkv_bias=True,
        #     final_norm=True,
        #     drop_path_rate=0.0,
        #     with_cls_token=False,
        #     out_type='featmap',
        #     patch_cfg=dict(padding=2),
        #     init_cfg=dict(
        #         type='Pretrained',
        #         checkpoint=pretrained_checkpoint
        #     ),   
        # )
        # # report_state_dict_diffs(self.sapiens, pretrained_checkpoint)
        # self.sapiens.init_weights()
        # # exit(0)
        # for p in self.sapiens.parameters():
        #     p.requires_grad_(False)
        # self.sapiens.eval()              

        # self.feature_align_sapiens = nn.Conv2d(2048, 1536, (1, 1), stride=1)

        self.human_head = HumanHead()

    def forward(self, images: torch.Tensor, query_points: torch.Tensor = None, feature_only=None, target_smplx_params=None, target_c2ws=None, target_intrinsics=None, seq_name=None, ids=None, point_masks=None):
        """
        Forward pass of the VGGT model.

        Args:
            images (torch.Tensor): Input images with shape [S, 3, H, W] or [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width
            query_points (torch.Tensor, optional): Query points for tracking, in pixel coordinates.
                Shape: [N, 2] or [B, N, 2], where N is the number of query points.
                Default: None

        Returns:
            dict: A dictionary containing the following predictions:
                - pose_enc (torch.Tensor): Camera pose encoding with shape [B, S, 9] (from the last iteration)
                - depth (torch.Tensor): Predicted depth maps with shape [B, S, H, W, 1]
                - depth_conf (torch.Tensor): Confidence scores for depth predictions with shape [B, S, H, W]
                - world_points (torch.Tensor): 3D world coordinates for each pixel with shape [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): Confidence scores for world points with shape [B, S, H, W]
                - images (torch.Tensor): Original input images, preserved for visualization

                If query_points is provided, also includes:
                - track (torch.Tensor): Point tracks with shape [B, S, N, 2] (from the last iteration), in pixel coordinates
                - vis (torch.Tensor): Visibility scores for tracked points with shape [B, S, N]
                - conf (torch.Tensor): Confidence scores for tracked points with shape [B, S, N]
        """  
     
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx = self.aggregator(images)   # [b, v, 5+37*37=1374, channel=2048], patch_start_idx=5, 1xcamera token + 4xregister tokens

        predictions = {}

        vggt_feature = aggregated_tokens_list[-1][:, :, 5:]
        b, v, hw, c = vggt_feature.shape
        vggt_feature = vggt_feature.reshape(b*v, 37, 37, c).permute(0, 3, 1, 2)
        # vggt_feature = self.feature_align_sapiens(vggt_feature)

        predictions['vggt'] = vggt_feature

        # with torch.no_grad():
        #     sapiens_images = (images - self.sapiens_mean.to(images.device)) / self.sapiens_std.to(images.device)
        #     sapiens_images = sapiens_images.flatten(0, 1)
        #     sapiens_images = F.interpolate(
        #         sapiens_images, 
        #         size=(768, 768), 
        #         mode='bilinear', 
        #         align_corners=False
        #     )
        #     background = torch.full(
        #         (sapiens_images.shape[0], 3, 1024, 768), 
        #         0.5, 
        #         dtype=sapiens_images.dtype, 
        #         device=sapiens_images.device
        #     )
        #     top = (1024 - 768) // 2
        #     bottom = top + 768
        #     background[:, :, top:bottom, :] = sapiens_images
        #     sapiens_feature_list = self.sapiens(background)
        #     predictions["sapiens"] = sapiens_feature_list[-1][:, :, 8:-8, :]   # only last feature now, [b*v, channels=1536, 64, 48]

        valid_batch_num = (feature_only < 0.5).sum()
        valid_aggregated_tokens_list = []
        for tokens in aggregated_tokens_list:
            valid_aggregated_tokens_list.append(tokens[feature_only < 0.5])

        with torch.cuda.amp.autocast(enabled=False):
            if self.camera_head is not None and valid_batch_num > 0:
                pose_enc_list = self.camera_head(valid_aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
                predictions["pose_enc_list"] = pose_enc_list
                
            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None and valid_batch_num > 0:
                pts3d, pts3d_conf = self.point_head(
                    valid_aggregated_tokens_list, images=images[feature_only < 0.5], patch_start_idx=patch_start_idx
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf
            
            if self.human_head is not None:
                # for i in range(b):
                #     ids_str = ""
                #     for j in range(v):
                #         ids_str = ids_str + "_" + str(ids[i, j].cpu().numpy())
                #     print(seq_name[i] + ids_str)
                posed_means3d, cano_means3d, renderings, body_infos, offsets, scalings, cano_pred_xyz, posed_pred_xyz, pred_conf, query_point_masks, merge_weight = self.human_head(
                    aggregated_tokens_list=aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx, target_smplx_params=target_smplx_params, target_c2ws=target_c2ws, target_intrinsics=target_intrinsics, point_masks=point_masks
                )
                predictions["posed_means3d"] = posed_means3d
                predictions["cano_means3d"] = cano_means3d
                predictions["rendered_images"] = renderings["comp_rgb"]
                predictions["rendered_masks"] = renderings["comp_mask"]
                predictions["body_infos"] = body_infos
                predictions["offsets"] = offsets
                predictions["scalings"] = scalings
                predictions["cano_points"] = cano_pred_xyz
                predictions["world_points"] = posed_pred_xyz
                predictions["world_points_conf"] = pred_conf
                predictions["query_point_masks"] = query_point_masks
                predictions["merge_weight"] = merge_weight
                # import os
                # os.makedirs('./output_test', exist_ok=True)
                # for i in range(b):
                #     for j in range(v):
                #         ply_path = "./output_test/" + seq_name[i] + "_" + str(ids[i, j].cpu().numpy()) + ".ply"
                #         gs_list[i][j].save_ply(ply_path)
                        # rgb_path = "./output_test/" + seq_name[i] + "_" + str(ids[i, j].cpu().numpy()) + ".png"
                #         import numpy as np
                #         from PIL import Image
                #         rgb_np = (renderings["comp_rgb"][i, j].detach().cpu().numpy() * 255.0).astype(np.uint8)
                #         rgb_pil = Image.fromarray(rgb_np.transpose(1, 2, 0))
                #         rgb_pil.save(rgb_path)
                # exit(0)

        if self.track_head is not None and query_points is not None:
            track_list, vis, conf = self.track_head(
                aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx, query_points=query_points
            )
            predictions["track"] = track_list[-1]  # track of the last iteration
            predictions["vis"] = vis
            predictions["conf"] = conf

        if not self.training:
            predictions["images"] = images  # store the images for visualization during inference

        return predictions
    
    def patch_acc(self, images: torch.Tensor, query_points: torch.Tensor = None, feature_only=None, target_smplx_params=None, target_c2ws=None, target_intrinsics=None, seq_name=None, ids=None, point_masks=None, gt_cano_xyz=None):
        """
        Forward pass of the VGGT model.

        Args:
            images (torch.Tensor): Input images with shape [S, 3, H, W] or [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width
            query_points (torch.Tensor, optional): Query points for tracking, in pixel coordinates.
                Shape: [N, 2] or [B, N, 2], where N is the number of query points.
                Default: None

        Returns:
            dict: A dictionary containing the following predictions:
                - pose_enc (torch.Tensor): Camera pose encoding with shape [B, S, 9] (from the last iteration)
                - depth (torch.Tensor): Predicted depth maps with shape [B, S, H, W, 1]
                - depth_conf (torch.Tensor): Confidence scores for depth predictions with shape [B, S, H, W]
                - world_points (torch.Tensor): 3D world coordinates for each pixel with shape [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): Confidence scores for world points with shape [B, S, H, W]
                - images (torch.Tensor): Original input images, preserved for visualization

                If query_points is provided, also includes:
                - track (torch.Tensor): Point tracks with shape [B, S, N, 2] (from the last iteration), in pixel coordinates
                - vis (torch.Tensor): Visibility scores for tracked points with shape [B, S, N]
                - conf (torch.Tensor): Confidence scores for tracked points with shape [B, S, N]
        """  
     
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx = self.aggregator(images)   # [b, v, 5+37*37=1374, channel=2048], patch_start_idx=5, 1xcamera token + 4xregister tokens

        predictions = {}

        vggt_feature = aggregated_tokens_list[-1][:, :, 5:]
        b, v, hw, c = vggt_feature.shape
        vggt_feature = vggt_feature.reshape(b*v, 37, 37, c).permute(0, 3, 1, 2)
        # vggt_feature = self.feature_align_sapiens(vggt_feature)

        predictions['vggt'] = vggt_feature

        # with torch.no_grad():
        #     sapiens_images = (images - self.sapiens_mean.to(images.device)) / self.sapiens_std.to(images.device)
        #     sapiens_images = sapiens_images.flatten(0, 1)
        #     sapiens_images = F.interpolate(
        #         sapiens_images, 
        #         size=(768, 768), 
        #         mode='bilinear', 
        #         align_corners=False
        #     )
        #     background = torch.full(
        #         (sapiens_images.shape[0], 3, 1024, 768), 
        #         0.5, 
        #         dtype=sapiens_images.dtype, 
        #         device=sapiens_images.device
        #     )
        #     top = (1024 - 768) // 2
        #     bottom = top + 768
        #     background[:, :, top:bottom, :] = sapiens_images
        #     sapiens_feature_list = self.sapiens(background)
        #     predictions["sapiens"] = sapiens_feature_list[-1][:, :, 8:-8, :]   # only last feature now, [b*v, channels=1536, 64, 48]

        valid_batch_num = (feature_only < 0.5).sum()
        valid_aggregated_tokens_list = []
        for tokens in aggregated_tokens_list:
            valid_aggregated_tokens_list.append(tokens[feature_only < 0.5])

        with torch.cuda.amp.autocast(enabled=False):
            
            if self.human_head is not None:
                # for i in range(b):
                #     ids_str = ""
                #     for j in range(v):
                #         ids_str = ids_str + "_" + str(ids[i, j].cpu().numpy())
                #     print(seq_name[i] + ids_str)
                patch_acc = self.human_head.patch_acc(
                    aggregated_tokens_list=aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx, target_smplx_params=target_smplx_params, target_c2ws=target_c2ws, target_intrinsics=target_intrinsics, point_masks=point_masks, gt_cano_xyz=gt_cano_xyz
                )
                print(patch_acc)
        return patch_acc


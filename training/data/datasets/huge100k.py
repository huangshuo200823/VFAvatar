# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import gzip
import json
import os.path as osp
import os
import logging

import cv2
import random
import numpy as np
import torch

from data.dataset_util import *
from data.base_dataset import BaseDataset

def get_hand_pose_mean():
    import numpy as np
    hand_pose_mean=  np.array([[ 0.11167871,  0.04289218, -0.41644183,  0.10881133, -0.06598568,
        -0.75622   , -0.09639297, -0.09091566, -0.18845929, -0.11809504,
         0.05094385, -0.5295845 , -0.14369841,  0.0552417 , -0.7048571 ,
        -0.01918292, -0.09233685, -0.3379135 , -0.45703298, -0.19628395,
        -0.6254575 , -0.21465237, -0.06599829, -0.50689423, -0.36972436,
        -0.06034463, -0.07949023, -0.1418697 , -0.08585263, -0.63552827,
        -0.3033416 , -0.05788098, -0.6313892 , -0.17612089, -0.13209307,
        -0.37335458,  0.8509643 ,  0.27692273, -0.09154807, -0.49983943,
         0.02655647,  0.05288088,  0.5355592 ,  0.04596104, -0.27735803,
         0.11167871, -0.04289218,  0.41644183,  0.10881133,  0.06598568,
         0.75622   , -0.09639297,  0.09091566,  0.18845929, -0.11809504,
        -0.05094385,  0.5295845 , -0.14369841, -0.0552417 ,  0.7048571 ,
        -0.01918292,  0.09233685,  0.3379135 , -0.45703298,  0.19628395,
         0.6254575 , -0.21465237,  0.06599829,  0.50689423, -0.36972436,
         0.06034463,  0.07949023, -0.1418697 ,  0.08585263,  0.63552827,
        -0.3033416 ,  0.05788098,  0.6313892 , -0.17612089,  0.13209307,
         0.37335458,  0.8509643 , -0.27692273,  0.09154807, -0.49983943,
        -0.02655647, -0.05288088,  0.5355592 , -0.04596104,  0.27735803]])
    return hand_pose_mean

def load_smplx_from_npy(smplx_path, device='cuda'):
    hand_mean = get_hand_pose_mean().reshape(-1)
    smplx_pose_param = np.load(smplx_path, allow_pickle=True)
    # if "person1" in smplx_pose_param:
    #     smplx_pose_param = smplx_pose_param['person1']
    smplx_pose_param = {
        'root_orient': smplx_pose_param[:, :3],  # controls the global root orientation
        'pose_body': smplx_pose_param[:, 3:3+63],  # controls the body
        'pose_hand': smplx_pose_param[:, 66:66+90],  # controls the finger articulation
        'pose_jaw': smplx_pose_param[:, 66+90:66+93],  # controls the yaw pose
        'face_expr': smplx_pose_param[:, 159:159+50],  # controls the face expression
        'face_shape': smplx_pose_param[:, 209:209+100],  # controls the face shape
        'trans': smplx_pose_param[:, 309:309+3],  # controls the global body position
        'betas': smplx_pose_param[:, 312:],  # controls the body shape. Body shape is static
    }

    smplx_param_list = []
    for i in range(1, 1800, 1):
        # for i in k.keys():
        #     k[i] = np.array(k[i])
        left_hands = np.array([1.4624, -0.1615,  0.1361,  1.3851, -0.2597,  0.0247, -0.0683, -0.4478,
            -0.6652, -0.7290,  0.0084, -0.4818])
        betas = torch.zeros((10))
        smplx_param = \
            np.concatenate([np.array([1]), smplx_pose_param['trans'][i], smplx_pose_param['root_orient'][i], \
                            smplx_pose_param['pose_body'][i],betas, \
                                smplx_pose_param['pose_hand'][i]-hand_mean, smplx_pose_param['pose_jaw'][i], np.zeros(6), smplx_pose_param['face_expr'][i][:10]], axis=0).reshape(1,-1)
        smplx_param_list.append(smplx_param)
    smplx_params = np.concatenate(smplx_param_list, 0)
    smpl_params = torch.Tensor(smplx_params).to(device)
    return smpl_params

def load_sparse_npz(path: str, dtype=np.float32) -> np.ndarray:

    z = np.load(path)
    H, W, C = map(int, z["shape"])
    mh, mw = map(int, z["mask_shape"])
    mask_stored = z["mask"]
    if mask_stored.dtype == np.uint8 and mask_stored.ndim == 1 and mask_stored.size < mh*mw:
        mask_flat = np.unpackbits(mask_stored)[:mh*mw].astype(bool)
    else:
        mask_flat = (mask_stored[:mh*mw] > 0)

    mask = mask_flat.reshape(mh, mw)
    out = np.zeros((H, W, C), dtype=dtype)
    out[mask] = z["values"].astype(dtype, copy=False)
    return out

def world_to_camera_points(extri_opencv: np.ndarray,
                           world_points: np.ndarray,
                           point_mask: np.ndarray,
                           invalid_value: float = 0.0) -> np.ndarray:

    if extri_opencv.shape == (3, 4):
        R = extri_opencv[:, :3]
        t = extri_opencv[:, 3]
    elif extri_opencv.shape == (4, 4):
        R = extri_opencv[:3, :3]
        t = extri_opencv[:3, 3]
    else:
        raise ValueError("extri_opencv must be shape (3,4) or (4,4)")

    H, W, _ = world_points.shape
    mask_flat = point_mask.astype(bool).reshape(-1)

    pts_world_valid = world_points.reshape(-1, 3)[mask_flat]     # (M, 3)
    pts_cam_valid = pts_world_valid @ R.T + t[None, :]           # (M, 3)

    cam_points_map = np.full((H * W, 3), fill_value=invalid_value, dtype=np.float32)
    cam_points_map[mask_flat] = pts_cam_valid.astype(np.float32)
    cam_points_map = cam_points_map.reshape(H, W, 3)

    return cam_points_map, cam_points_map[:, :, 2]



class Huge100kDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        Huge100k_DIR: str = '/PATH_TO_DATA',
        len_train: int = 100000,
        len_test: int = 10000,
        diff_out_view = False,
    ):
        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.load_depth = common_conf.load_depth
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img
        self.diff_out_view = diff_out_view

        if split == "train":
            split_name_list = ["train"]
            self.len_train = len_train
        elif split == "test":
            split_name_list = ["test"]
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        self.invalid_sequence = [] # set any invalid sequence names here


        self.category_map = {}
        self.data_store = {}
        self.seqlen = None

        logging.info(f"Huge100k_DIR is {Huge100k_DIR}")

        self.Huge100k_DIR = Huge100k_DIR

        self.sequence_list = []
        
        for subdata_name in os.listdir(self.Huge100k_DIR):
            subdata_folder = osp.join(self.Huge100k_DIR, subdata_name)
            if not osp.isdir(subdata_folder):
                continue
            for image_ind in os.listdir(subdata_folder):
                images_folder = osp.join(subdata_folder, image_ind, "images_nobg")
                if not osp.exists(images_folder):
                    continue
                for subject_name in os.listdir(images_folder):
                    self.sequence_list.append((subdata_name, image_ind, subject_name.split('.')[0]))
        
        self.sequence_list_len = len(self.sequence_list)
        self.num_images_per_sequence = 24
        self.total_frame_num = self.sequence_list_len * self.num_images_per_sequence

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: Huge100k Subject size: {self.sequence_list_len}")


    def build_intrinsics_from_normalized(self, fx, fy, cx, cy, dtype=np.float32):

        K = np.array([[fx, 0.0, cx],
                    [0.0,    fy, cy],
                    [0.0,    0.0,    1.0]], dtype=dtype)


        return K


    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        """
        Retrieve data for a specific sequence.

        Args:
            seq_index (int): Index of the sequence to retrieve.
            img_per_seq (int): Number of images per sequence.
            seq_name (str): Name of the sequence.
            ids (list): Specific IDs to retrieve.
            aspect_ratio (float): Aspect ratio for image processing.

        Returns:
            dict: A batch of data including images, depths, and other metadata.
        """
        if self.inside_random:
            seq_index = random.randint(0, self.sequence_list_len - 1)
            
        if seq_name is None:
            seq_name = self.sequence_list[seq_index]
        
        subdata_name, image_ind, subject_name = seq_name

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        image_paths = []
        original_sizes = []

        image_dir = osp.join(self.Huge100k_DIR, subdata_name, image_ind, 'images_nobg', subject_name)
        all_image_ids = [image_filename.split('.')[0] for image_filename in os.listdir(image_dir)]
        image_ids = random.choices(all_image_ids, k=img_per_seq)
        ids = np.array([int(id_) for id_ in image_ids])

        if self.diff_out_view:
            target_image_ids = random.choices(all_image_ids, k=img_per_seq)
        else:
            target_image_ids = image_ids

        for image_id in image_ids:
            image_path = osp.join(self.Huge100k_DIR, subdata_name, image_ind, 'images_nobg', subject_name, f'{image_id}.png')
            image, point_mask = read_png_rgb_and_mask_on_bg512_imedge(image_path)
            
            point_mask = point_mask > 0.95

            original_size = np.array(image.shape[:2])
            param_path = osp.join(self.Huge100k_DIR, subdata_name, image_ind, 'param', f'{subject_name}.npy')

            param = np.load(param_path, allow_pickle=True).item()

            camera_param = param["poses"]

            extri_opencv = camera_param[int(image_id)][0] # may be wrong!
            intri_opencv = self.build_intrinsics_from_normalized(640, 640, 256, 256)
            
            extri_opencv = extri_opencv[:3]
            world_coords_points = np.zeros_like(image)

            (
                image,
                world_coords_points,
                point_mask,
                extri_opencv,
                intri_opencv,
            ) = self.process_one_image_with_world_points(
                image,
                world_coords_points,
                point_mask,
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
            )

            cam_coords_points = np.zeros_like(image)
            depth_map = np.zeros_like(point_mask)

            images.append(image)
            depths.append(depth_map)
            extrinsics.append(extri_opencv)
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            image_paths.append(image_path)
            original_sizes.append(original_size)

        target_images = []
        # target_depths = []
        # target_world_points = []
        target_point_masks = []
        target_c2ws = []
        target_intrinsics = []
        # target_cam_points = []
        # target_image_paths = []
        # target_original_sizes = []
        root_pose_list = []
        trans_list = []
        betas_list = []
        body_pose_list = []
        lhand_pose_list = []
        rhand_pose_list = []
        jaw_pose_list = []
        leye_pose_list = []
        reye_pose_list = []
        scale_list = []
        expr_list = []

        for image_id in target_image_ids:
            image_path = osp.join(self.Huge100k_DIR, subdata_name, image_ind, 'images_nobg', subject_name, f'{image_id}.png')
            image, point_mask = read_png_rgb_and_mask_on_bg512_imedge(image_path)
            point_mask = point_mask > 0.95

            original_size = np.array(image.shape[:2])
            param_path = osp.join(self.Huge100k_DIR, subdata_name, image_ind, 'param', f'{subject_name}.npy')

            param = np.load(param_path, allow_pickle=True).item()

            camera_param = param["poses"]

            extri_opencv = camera_param[int(image_id)][0] # may be wrong!
            intri_opencv = self.build_intrinsics_from_normalized(640, 640, 256, 256)
            
            world_coords_points = np.zeros_like(image)

            cam_coords_points = np.zeros_like(image)
            depth_map = np.zeros_like(point_mask)

            smplx_path = osp.join(self.Huge100k_DIR, subdata_name, image_ind, 'param', f'{subject_name}.npy')
            param = np.load(smplx_path, allow_pickle=True).item()

            # Extract SMPL-X parameters
            smpl_params = param['smpl_params'].reshape(1, -1)
            scale, transl, global_orient, body_pose, betas, left_hand_pose, right_hand_pose, jaw_pose, leye_pose, reye_pose, expression = torch.split(smpl_params, [1, 3, 3, 63, 10, 45, 45, 3, 3, 3, 10], dim=1)
            
            root_pose_list.append(global_orient)
            trans_list.append(transl)
            betas_list.append(betas)
            body_pose_list.append(body_pose.reshape(-1, 21, 3))
            lhand_pose_list.append(left_hand_pose.reshape(-1, 15, 3))
            rhand_pose_list.append(right_hand_pose.reshape(-1, 15, 3))
            jaw_pose_list.append(jaw_pose)
            leye_pose_list.append(leye_pose)
            reye_pose_list.append(reye_pose)
            scale_list.append(scale)
            expr_list.append(torch.zeros((1, 100)))

            extri_opencv[:3, 3] = extri_opencv[:3, 3] / scale[0]

            target_images.append(image)
            # target_depths.append(depth_map)
            target_c2ws.append(np.linalg.inv(extri_opencv))
            target_intrinsics.append(intri_opencv)
            # target_cam_points.append(cam_coords_points)
            # target_world_points.append(world_coords_points)
            target_point_masks.append(point_mask)
            # target_image_paths.append(image_path)
            # target_original_sizes.append(original_size)

        set_name = "huge100k"

        smplx_params = {
            "root_pose": torch.cat(root_pose_list),
            "trans": torch.cat(trans_list),
            "betas": torch.cat(betas_list),
            "body_pose": torch.cat(body_pose_list),
            "lhand_pose": torch.cat(lhand_pose_list),
            "rhand_pose": torch.cat(rhand_pose_list),
            "jaw_pose": torch.cat(jaw_pose_list),
            "leye_pose": torch.cat(leye_pose_list),
            "reye_pose": torch.cat(reye_pose_list),
            "scale": torch.cat(scale_list).squeeze(-1),
            "expr": torch.cat(expr_list),
        }

        batch = {
            "seq_name": set_name + "_" + "_".join(seq_name),
            "ids": ids,
            "frame_num": len(extrinsics),
            "images": images,
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": original_sizes,
            "feature_only": True,
            "target_images": target_images,
            "target_c2ws": target_c2ws,
            "target_intrinsics": target_intrinsics,
            "target_point_masks": target_point_masks,
            "smplx_params": smplx_params
        }
        return batch

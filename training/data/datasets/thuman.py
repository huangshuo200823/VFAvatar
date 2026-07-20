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
import pickle

def load_pickle(file_path):
    with open(file_path, 'rb') as f:
        return pickle.load(f)
    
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



class THumanDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        THuman_DIR: str = '/PATH_TO_DATA',
        len_train: int = 10000,
        len_test: int = 400,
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

        if self.debug:
            category = ["apple"]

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

        logging.info(f"THuman_DIR is {THuman_DIR}")

        self.Thuman_DIR = THuman_DIR
        self.smplx_dir = "/PATH_TO_DATA/THuman/smplx_fitted/smplx"

        self.left_hand_mean = torch.load("./pretrained_models/human_model_files/left_hand_mean.pt").reshape(-1, 15, 3)
        self.right_hand_mean = torch.load("./pretrained_models/human_model_files/right_hand_mean.pt").reshape(-1, 15, 3)
        
        self.sequence_list = []
        if split == "train":
            for i in range(2445):
                if i % 5 > 0:
                    self.sequence_list.append(f'{i:04d}')
        elif split == "test":
            for i in range(2445):
                if i % 5 == 0:
                    self.sequence_list.append(f'{i:04d}')

        self.sequence_list_len = len(self.sequence_list)
        self.num_images_per_sequence = 32
        self.total_frame_num = self.sequence_list_len * self.num_images_per_sequence

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: THuman Data size: {self.sequence_list_len}")
        logging.info(f"{status}: THuman Data dataset length: {len(self)}")

    def _compute_extrinsics(self, cam_pos: np.ndarray, look_at: np.ndarray) -> np.ndarray:
        """
        Computes the extrinsic matrix for the camera.

        Args:
            cam_pos (np.ndarray): The position of the camera in world coordinates (3,).
            look_at (np.ndarray): The point the camera is looking at in world coordinates (3,).

        Returns:
            np.ndarray: A 4x4 extrinsic matrix.
        """
        # Define the camera coordinate system
        # z_axis points towards look_at
        # y_axis points downward
        # x_axis points to the right

        # Compute forward vector (z_axis)
        z_axis = look_at - cam_pos
        z_axis = z_axis / np.linalg.norm(z_axis)

        # Define a world up vector (assuming Y-up in world coordinates)
        world_up = np.array([0, -1, 0])  # Negative Y for downward in camera

        # Compute the right vector (x_axis)
        x_axis = np.cross(world_up, z_axis)
        if np.linalg.norm(x_axis) < 1e-6:
            # If z_axis is parallel to world_up, choose a different up vector
            world_up = np.array([0, 0, -1])
            x_axis = np.cross(world_up, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)

        # Recompute the true up vector (y_axis)
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)

        # Construct rotation matrix
        rotation = np.stack([x_axis, y_axis, z_axis], axis=0)  # Shape (3,3)

        # Construct extrinsic matrix
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = rotation
        extrinsic[:3, 3] = -rotation @ cam_pos  # Translation

        return extrinsic
    
    def _compute_extrinsics_z_up(self, cam_pos: np.ndarray, look_at: np.ndarray) -> np.ndarray:
        """
        Computes the extrinsic matrix for the camera.

        Args:
            cam_pos (np.ndarray): The position of the camera in world coordinates (3,).
            look_at (np.ndarray): The point the camera is looking at in world coordinates (3,).

        Returns:
            np.ndarray: A 4x4 extrinsic matrix.
        """
        # Define the camera coordinate system
        # z_axis points towards look_at
        # y_axis points downward
        # x_axis points to the right

        # Compute forward vector (z_axis)
        z_axis = look_at - cam_pos
        z_axis = z_axis / np.linalg.norm(z_axis)

        # Define a world up vector (assuming Y-up in world coordinates)
        world_up = np.array([0, 0, -1])  # Negative Y for downward in camera

        # Compute the right vector (x_axis)
        x_axis = np.cross(world_up, z_axis)
        if np.linalg.norm(x_axis) < 1e-6:
            # If z_axis is parallel to world_up, choose a different up vector
            world_up = np.array([0, 0, -1])
            x_axis = np.cross(world_up, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)

        # Recompute the true up vector (y_axis)
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)

        # Construct rotation matrix
        rotation = np.stack([x_axis, y_axis, z_axis], axis=0)  # Shape (3,3)

        # Construct extrinsic matrix
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = rotation
        extrinsic[:3, 3] = -rotation @ cam_pos  # Translation

        return extrinsic

    def _compute_intrinsics(self, fov: float, width, height) -> np.ndarray:
        """
        Computes the intrinsic matrix for the camera.

        Args:
            fov (float): The horizontal field of view in degrees.

        Returns:
            np.ndarray: A 3x3 intrinsic matrix.
        """

        # Compute focal length based on horizontal FOV
        focal_length = (width / 2) / np.tan(fov / 2)

        # Assume principal point is at the center
        principal_point = (width / 2, height / 2)

        # Construct intrinsic matrix
        intrinsic = np.array([
            [focal_length, 0, principal_point[0]],
            [0, focal_length, principal_point[1]],
            [0, 0, 1]
        ])

        return intrinsic

    def _load_camera_params_z_up(self, camera_path) -> None:
        """Loads camera extrinsic and intrinsic parameters."""

        with open(camera_path, "rb") as f:
            cam_info = np.load(f)
            cam_pos = cam_info[:3]
            look_at = cam_info[3:6]
            fov = cam_info[-1]


        extrinsics = self._compute_extrinsics_z_up(cam_pos, look_at)
        intrinsics = self._compute_intrinsics(fov, 512, 512)

        return extrinsics, intrinsics

    def _load_camera_params(self, camera_path) -> None:
        """Loads camera extrinsic and intrinsic parameters."""

        with open(camera_path, "rb") as f:
            cam_info = np.load(f)
            cam_pos = cam_info[:3]
            look_at = cam_info[3:6]
            fov = cam_info[-1]


        extrinsics = self._compute_extrinsics(cam_pos, look_at)
        intrinsics = self._compute_intrinsics(fov, 512, 512)

        return extrinsics, intrinsics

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

        image_dir = osp.join(self.Thuman_DIR, 'images', f'{seq_name}')
        all_image_ids = [image_filename.split('.')[0] for image_filename in os.listdir(image_dir)]
        image_ids = random.choices(all_image_ids, k=img_per_seq)
        ids = np.array([int(id_) for id_ in image_ids])
        
        if self.diff_out_view:
            target_image_ids = random.choices(all_image_ids, k=img_per_seq)
        else:
            target_image_ids = image_ids

        for image_id in image_ids:
            image_path = osp.join(self.Thuman_DIR, 'images', f'{seq_name}', f'{image_id}.png')
            image, point_mask = read_png_rgb_and_mask(image_path)

            original_size = np.array(image.shape[:2])
            camera_path = osp.join(self.Thuman_DIR, 'new_cameras', f'{seq_name}', f'{image_id}.npy')
            if int(seq_name) > 525:
                extri_opencv, intri_opencv = self._load_camera_params_z_up(camera_path)
            else:
                extri_opencv, intri_opencv = self._load_camera_params(camera_path)
            
            extri_opencv = extri_opencv[:3]
            
            world_coords_points_path = osp.join(self.Thuman_DIR, 'world_points', f'{seq_name}', f'{image_id}.npz')
            world_coords_points = load_sparse_npz(world_coords_points_path)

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

            cam_coords_points, depth_map = world_to_camera_points(extri_opencv, world_coords_points, point_mask)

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
            image_path = osp.join(self.Thuman_DIR, 'images', f'{seq_name}', f'{image_id}.png')
            image, point_mask = read_png_rgb_and_mask(image_path)

            original_size = np.array(image.shape[:2])
            camera_path = osp.join(self.Thuman_DIR, 'new_cameras', f'{seq_name}', f'{image_id}.npy')
            if int(seq_name) > 525:
                extri_opencv, intri_opencv = self._load_camera_params_z_up(camera_path)
            else:
                extri_opencv, intri_opencv = self._load_camera_params(camera_path)
            


            smplx_path = osp.join(self.smplx_dir, seq_name, "smplx_param.pkl")

            smplx_params = load_pickle(smplx_path)
            smplx_params = {key: torch.from_numpy(value).float() for key, value in smplx_params.items()}
            root_pose_list.append(smplx_params["global_orient"])
            trans_list.append(smplx_params["transl"])
            betas_list.append(smplx_params["betas"])
            body_pose_list.append(smplx_params["body_pose"].reshape(-1, 21, 3))
            lhand_pose_list.append(smplx_params["left_hand_pose"].reshape(-1, 15, 3) + self.left_hand_mean)
            rhand_pose_list.append(smplx_params["right_hand_pose"].reshape(-1, 15, 3) + self.right_hand_mean)
            jaw_pose_list.append(smplx_params["jaw_pose"])
            leye_pose_list.append(smplx_params["leye_pose"])
            reye_pose_list.append(smplx_params["reye_pose"])
            scale_list.append(smplx_params["scale"])
            expr_list.append(torch.zeros((1, 100)))

            extri_opencv[:3, 3] = extri_opencv[:3, 3] / smplx_params["scale"][0]
            
            # world_coords_points_path = osp.join(self.Thuman_DIR, 'world_points', f'{seq_name}', f'{image_id}.npz')
            # world_coords_points = load_sparse_npz(world_coords_points_path)

            # cam_coords_points, depth_map = world_to_camera_points(extri_opencv, world_coords_points, point_mask)

            target_images.append(image)
            # target_depths.append(depth_map)
            target_c2ws.append(np.linalg.inv(extri_opencv))
            target_intrinsics.append(intri_opencv)
            # target_cam_points.append(cam_coords_points)
            # target_world_points.append(world_coords_points)
            target_point_masks.append(point_mask)
            # target_image_paths.append(image_path)
            # target_original_sizes.append(original_size)

        set_name = "thuman"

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
            "scale": torch.cat(scale_list),
            "expr": torch.cat(expr_list),
        }

        for i in range(img_per_seq):
            world_points[i] = world_points[i] / scale_list[i][0]

        batch = {
            "seq_name": set_name + "_" + seq_name,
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
            "feature_only": False,
            "target_images": target_images,
            "target_c2ws": target_c2ws,
            "target_intrinsics": target_intrinsics,
            "target_point_masks": target_point_masks,
            "smplx_params": smplx_params
        }
        return batch

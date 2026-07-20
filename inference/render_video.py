import os
import math
import argparse
import numpy as np
import cv2
import torch
from plyfile import PlyData
from glob import glob
from pathlib import Path
from gsplat.rendering import rasterization
from LHM.models.modeling_human_lrm import ModelHumanLRMSapdinoBodyHeadSD3_5
from huggingface_hub import PyTorchModelHubMixin
from LHM.outputs.output import GaussianAppOutput
from smplx import SMPLX
import pickle
import trimesh
import re  # NEW: for natural sorting of frame filenames


def load_pickle(file_path):
    with open(file_path, 'rb') as f:
        return pickle.load(f)


class HfModel(ModelHumanLRMSapdinoBodyHeadSD3_5, PyTorchModelHubMixin):
    def __init__(self, config: dict):
        super().__init__(**config)
        self.config = config


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Hamilton product, both in (w,x,y,z). q1*q2.
    q1: [...,4], q2: [...,4]
    """
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return torch.stack([w, x, y, z], dim=-1)


def rot_y_matrix(theta: float) -> np.ndarray:
    # OpenGL/Right-hand coordinate system rotation around +Y axis: z->x is positive direction
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]], dtype=np.float32)


def axis_angle_to_quat_wxyz(axis: np.ndarray, theta: float) -> np.ndarray:
    axis = axis.astype(np.float32)
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    half = 0.5 * theta
    w = math.cos(half)
    xyz = axis * math.sin(half)
    return np.array([w, xyz[0], xyz[1], xyz[2]], dtype=np.float32)


def make_viewmat_opencv(center, right, up, direction) -> np.ndarray:
    """
    Matches your Camera.get_rotation_matrix():
      row0=right, row1=-up (down), row2=direction (forward)
    viewmat is world-to-cam.
    """
    R = np.stack([right, -up, direction], axis=0).astype(np.float32)  # (3,3)
    t = (-R @ center.astype(np.float32)).astype(np.float32)          # (3,)
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = R
    view[:3, 3] = t
    return view


def make_K_ortho(width: int, height: int, ortho_ratio: float) -> np.ndarray:
    """
    gsplat ortho projection: u = fx*x + cx, v = fy*y + cy
    For OpenGL-style ortho bounds [-W*ratio/2, +W*ratio/2], mapping is:
      u = x/ratio + W/2  => fx=1/ratio, cx=W/2
      v = y/ratio + H/2  => fy=1/ratio, cy=H/2
    """
    fx = 1.0 / ortho_ratio
    fy = 1.0 / ortho_ratio
    cx = width * 0.5
    cy = height * 0.5
    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    return K


import math
import numpy as np
import torch
from plyfile import PlyData


def load_3dgs_ply(ply_path: str, device="cuda", use_rgb: bool=False):
    """
    Match LHM GaussianModel.load_ply():
      - xyz: (N,3)
      - opacity: sigmoid(opacity_logit) -> (N,)
      - scales: exp(scale_log) -> (N,3)
      - rotation: normalize(quat wxyz) -> (N,4)
      - shs: (N, K, 3), where K=(sh_degree+1)^2
    Returns:
      means, quats, scales, opacities, shs, sh_degree
    """
    plydata = PlyData.read(ply_path)
    v = plydata.elements[0]
    names = v.data.dtype.names

    # xyz
    xyz = np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], axis=1).astype(np.float32)

    # opacity: stored as logit in LHM save_ply -> apply sigmoid
    opacity_logit = np.asarray(v["opacity"], dtype=np.float32)[:, None]  # (N,1)
    opacities = 1.0 / (1.0 + np.exp(-opacity_logit))                     # (N,1)
    opacities = opacities[:, 0]                                          # (N,)

    # f_dc
    features_dc = np.zeros((xyz.shape[0], 3, 1), dtype=np.float32)
    features_dc[:, 0, 0] = np.asarray(v["f_dc_0"], dtype=np.float32)
    features_dc[:, 1, 0] = np.asarray(v["f_dc_1"], dtype=np.float32)
    features_dc[:, 2, 0] = np.asarray(v["f_dc_2"], dtype=np.float32)

    # f_rest_* and sh_degree (exactly like LHM)
    extra_f_names = [p.name for p in v.properties if p.name.startswith("f_rest_")]
    extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
    sh_degree = int(math.sqrt((len(extra_f_names) + 3) / 3)) - 1
    K = (sh_degree + 1) ** 2

    features_extra = np.zeros((xyz.shape[0], len(extra_f_names)), dtype=np.float32)
    for idx, attr_name in enumerate(extra_f_names):
        features_extra[:, idx] = np.asarray(v[attr_name], dtype=np.float32)

    # reshape to (N, 3, K-1) like LHM
    features_extra = features_extra.reshape((xyz.shape[0], 3, K - 1)).astype(np.float32)

    # concat to (N, 3, K), then permute -> (N, K, 3)
    shs = np.concatenate([features_dc, features_extra], axis=2)           # (N,3,K)
    shs = np.transpose(shs, (0, 2, 1)).astype(np.float32)                # (N,K,3)

    # scales: stored as log-scale in LHM save_ply -> apply exp
    scale_names = [p.name for p in v.properties if p.name.startswith("scale_")]
    scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
    scales_log = np.zeros((xyz.shape[0], len(scale_names)), dtype=np.float32)
    for idx, attr_name in enumerate(scale_names):
        scales_log[:, idx] = np.asarray(v[attr_name], dtype=np.float32)
    scales = np.exp(scales_log).astype(np.float32)

    # rotations: stored as quaternion already -> normalize (keep wxyz order)
    rot_names = [p.name for p in v.properties if p.name.startswith("rot")]
    rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
    rots = np.zeros((xyz.shape[0], len(rot_names)), dtype=np.float32)
    for idx, attr_name in enumerate(rot_names):
        rots[:, idx] = np.asarray(v[attr_name], dtype=np.float32)
    # normalize
    rots_norm = rots / (np.linalg.norm(rots, axis=1, keepdims=True) + 1e-8)

    # to torch
    means_t = torch.from_numpy(xyz).to(device=device, dtype=torch.float32)
    opacities_t = torch.from_numpy(opacities).to(device=device, dtype=torch.float32)
    scales_t = torch.from_numpy(scales).to(device=device, dtype=torch.float32)
    quats_t = torch.from_numpy(rots_norm).to(device=device, dtype=torch.float32)
    shs_t = torch.from_numpy(shs).to(device=device, dtype=torch.float32)   # (N,K,3)

    def SH2RGB(sh):
        C0 = 0.28209479177387814
        return sh * C0 + 0.5

    if use_rgb:
        try:
            shs_n3k = shs_t.permute(0, 2, 1)  # (N,3,K)
            rgb = SH2RGB(shs_n3k)
            if rgb.dim() == 3 and rgb.shape[-1] == 1:
                rgb = rgb[..., 0]
            shs_t = rgb  # (N,3)
            sh_degree = None
        except Exception as e:
            raise RuntimeError(f"use_rgb=True requires SH2RGB to be importable, but import/call failed: {e}")

    return means_t, quats_t, scales_t, opacities_t, shs_t, sh_degree


def load_scan(mesh_file, with_normal=False, with_texture=False):
    vertex_data = []
    norm_data = []
    uv_data = []

    face_data = []
    face_norm_data = []
    face_uv_data = []

    if isinstance(mesh_file, str):
        f = open(mesh_file, "r")
    else:
        f = mesh_file
    for line in f:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        if line.startswith('#'):
            continue
        values = line.split()
        if not values:
            continue

        if values[0] == 'v':
            v = list(map(float, values[1:4]))
            vertex_data.append(v)
        elif values[0] == 'vn':
            vn = list(map(float, values[1:4]))
            norm_data.append(vn)
        elif values[0] == 'vt':
            vt = list(map(float, values[1:3]))
            uv_data.append(vt)

        elif values[0] == 'f':
            # quad mesh
            if len(values) > 4:
                f = list(map(lambda x: int(x.split('/')[0]), values[1:4]))
                face_data.append(f)
                f = list(map(lambda x: int(x.split('/')[0]), [values[3], values[4], values[1]]))
                face_data.append(f)
            # tri mesh
            else:
                f = list(map(lambda x: int(x.split('/')[0]), values[1:4]))
                face_data.append(f)

            # deal with texture
            if len(values[1].split('/')) >= 2:
                # quad mesh
                if len(values) > 4:
                    f = list(map(lambda x: int(x.split('/')[1]), values[1:4]))
                    face_uv_data.append(f)
                    f = list(map(lambda x: int(x.split('/')[1]), [values[3], values[4], values[1]]))
                    face_uv_data.append(f)
                # tri mesh
                elif len(values[1].split('/')[1]) != 0:
                    f = list(map(lambda x: int(x.split('/')[1]), values[1:4]))
                    face_uv_data.append(f)
            # deal with normal
            if len(values[1].split('/')) == 3:
                # quad mesh
                if len(values) > 4:
                    f = list(map(lambda x: int(x.split('/')[2]), values[1:4]))
                    face_norm_data.append(f)
                    f = list(map(lambda x: int(x.split('/')[2]), [values[3], values[4], values[1]]))
                    face_norm_data.append(f)
                # tri mesh
                elif len(values[1].split('/')[2]) != 0:
                    f = list(map(lambda x: int(x.split('/')[2]), values[1:4]))
                    face_norm_data.append(f)

    vertices = np.array(vertex_data)
    try:
        faces = np.array(face_data) - 1
    except:
        print(mesh_file)
    if with_texture and with_normal:
        uvs = np.array(uv_data)
        face_uvs = np.array(face_uv_data) - 1
        norms = np.array(norm_data)
        if norms.shape[0] == 0:
            norms = compute_normal(vertices, faces)
            face_normals = faces
        else:
            norms = normalize_v3(norms)
            face_normals = np.array(face_norm_data) - 1
        return vertices, faces, norms, face_normals, uvs, face_uvs

    if with_texture:
        uvs = np.array(uv_data)
        face_uvs = np.array(face_uv_data) - 1
        return vertices, faces, uvs, face_uvs

    if with_normal:
        norms = np.array(norm_data)
        norms = normalize_v3(norms)
        face_normals = np.array(face_norm_data) - 1
        return vertices, faces, norms, face_normals

    return vertices, faces


def save_pointcloud_as_ply(ply_path: Path,
                        xyz: np.ndarray,            # (H,W,3) or (N,3), float
                        rgb: np.ndarray = None,     # (H,W,3) or (N,3), uint8, optional
                        mask: np.ndarray = None,    # (H,W) or (N,), bool, optional
                        binary: bool = True):
    """
    Export point cloud to PLY (default binary little-endian). Can be directly imported into Blender.
    - Automatically filters non-finite values (NaN/Inf) and invalid points in optional mask.
    - If rgb is provided, writes per-vertex colors (uchar r,g,b).
    """
    xyz = np.asarray(xyz)
    assert xyz.shape[-1] == 3, "Last dimension of xyz must be 3"
    pts = xyz.reshape(-1, 3)

    if mask is not None:
        m = np.asarray(mask).reshape(-1).astype(bool)
    else:
        m = np.ones((pts.shape[0],), dtype=bool)

    finite = np.isfinite(pts).all(axis=1)
    keep = m & finite
    pts = pts[keep]

    cols = None
    if rgb is not None:
        cols = np.asarray(rgb).reshape(-1, 3)
        cols = cols[keep]
        if cols.dtype != np.uint8:
            if np.issubdtype(cols.dtype, np.floating):
                cols = np.clip(cols * 255.0, 0, 255).astype(np.uint8)
            else:
                cols = cols.astype(np.uint8)

    ply_path = Path(ply_path)
    ply_path.parent.mkdir(parents=True, exist_ok=True)

    n = pts.shape[0]
    has_color = cols is not None

    if binary:
        header = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
        ]
        if has_color:
            header += [
                "property uchar red",
                "property uchar green",
                "property uchar blue",
            ]
        header += ["end_header\n"]
        header = "\n".join(header).encode("ascii")

        with open(ply_path, "wb") as f:
            f.write(header)
            if has_color:
                rec = np.empty((n,), dtype=[("x","<f4"),("y","<f4"),("z","<f4"),
                                            ("r","u1"),("g","u1"),("b","u1")])
                rec["x"], rec["y"], rec["z"] = pts[:,0], pts[:,1], pts[:,2]
                rec["r"], rec["g"], rec["b"] = cols[:,0], cols[:,1], cols[:,2]
                rec.tofile(f)
            else:
                pts.astype("<f4").tofile(f)
    else:
        with open(ply_path, "w", encoding="ascii") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {n}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            if has_color:
                f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            if has_color:
                for (x,y,z),(r,g,b) in zip(pts, cols):
                    f.write(f"{x} {y} {z} {int(r)} {int(g)} {int(b)}\n")
            else:
                for (x,y,z) in pts:
                    f.write(f"{x} {y} {z}\n")
    print(f"[ok] Saved {n} points to {ply_path}")


# NEW: concatenate images into a video in the same folder (out_dir)
def images_to_video_same_dir(img_dir: str, out_path: str, fps: int = 15):
    """
    Concatenate all png/jpg images in img_dir into a video out_path (same directory).
    Rendering output is BGRA (.png), which will be converted to BGR for video writing.
    """
    exts = ("*.png", "*.jpg", "*.jpeg")
    frames = []
    for e in exts:
        frames += glob(os.path.join(img_dir, e))
    if not frames:
        raise FileNotFoundError(f"No images found under: {img_dir}")

    def natural_key(p: str):
        name = os.path.basename(p)
        parts = re.split(r"(\d+)", name)
        return [int(x) if x.isdigit() else x.lower() for x in parts]

    frames = sorted(frames, key=natural_key)

    first = cv2.imread(frames[0], cv2.IMREAD_UNCHANGED)
    if first is None:
        raise RuntimeError(f"Failed to read first frame: {frames[0]}")
    h, w = first.shape[:2]

    # Use mp4v codec (more stable across platforms). For H.264, ffmpeg is recommended.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    for p in frames:
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        if im.ndim == 3 and im.shape[2] == 4:
            if im.ndim == 3 and im.shape[2] == 4:
                bgr = im[:, :, :3].astype(np.float32)
                a = im[:, :, 3:4].astype(np.float32) / 255.0  # (H,W,1), 0..1

                white = np.full_like(bgr, 255.0, dtype=np.float32)
                bgr = bgr * a + white * (1.0 - a)             # alpha blend onto white

                im = np.clip(bgr, 0, 255).astype(np.uint8)

        if im.shape[0] != h or im.shape[1] != w:
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        vw.write(im)

    vw.release()
    print(f"[ok] Video saved: {out_path}")


@torch.no_grad()
def render_views_gsplat(
    ply_path: str,
    out_dir: str,
    num_views: int = 4,
    smplx_path = None,
    size: int = 512,
    head: bool = False,
    device: str = "cuda",
    # camera params (match your defaults)
    cam_center=(0.0, 0.0, 1.6),
    cam_right=(1.0, 0.0, 0.0),
    cam_up=(0.0, 1.0, 0.0),
    cam_dir=(0.0, 0.0, -1.0),
    A_pose=False,
    lhm_model: str = "AIGC3D/LHM-MINI",
    weights_dir: str = "./weights",
):
    device = torch.device('cuda')

    os.makedirs(out_dir, exist_ok=True)

    xyz, quats, scales, opacities, colors, sh_degree = load_3dgs_ply(ply_path)

    if smplx_path is not None and (not A_pose):
        model = HfModel.from_pretrained(lhm_model).to(device)
        smplx_params_path = smplx_path
        if smplx_params_path.endswith('.npz'):
            smplx_params = np.load(smplx_params_path)
        else:
            smplx_params = load_pickle(smplx_params_path)
        smplx_params = {key: torch.from_numpy(value).float().cuda() for key, value in smplx_params.items() if key not in ['gender']}

        if len(smplx_params['body_pose'].shape) == 1:
            smplx_params = {key: value.unsqueeze(0) for key, value in smplx_params.items()}

        smplx_params["root_pose"] = smplx_params["global_orient"]
        smplx_params["trans"] = smplx_params["transl"]

        smplx_params["body_pose"] = smplx_params["body_pose"].reshape(-1, 21, 3)
        smplx_params["expr"] = smplx_params["expression"]

        left_hand_mean = torch.load(os.path.join(weights_dir, "left_hand_mean.pt")).reshape(-1, 15, 3)
        right_hand_mean = torch.load(os.path.join(weights_dir, "right_hand_mean.pt")).reshape(-1, 15, 3)

        if smplx_params["left_hand_pose"].shape[-1] == 6:
            left_hand_components = torch.load(os.path.join(weights_dir, "left_hand_components_6.pt")).to(device)
            right_hand_components = torch.load(os.path.join(weights_dir, "right_hand_components_6.pt")).to(device)
            smplx_params["lhand_pose"] = torch.einsum('bi,ij->bj', [smplx_params["left_hand_pose"], left_hand_components]).reshape(-1, 15, 3)
            smplx_params["rhand_pose"] = torch.einsum('bi,ij->bj', [smplx_params["right_hand_pose"], right_hand_components]).reshape(-1, 15, 3)
        elif smplx_params["left_hand_pose"].shape[-1] == 12:
            left_hand_components = torch.load(os.path.join(weights_dir, "left_hand_components_12.pt")).to(device)
            right_hand_components = torch.load(os.path.join(weights_dir, "right_hand_components_12.pt")).to(device)
            smplx_params["lhand_pose"] = torch.einsum('bi,ij->bj', [smplx_params["left_hand_pose"], left_hand_components]).reshape(-1, 15, 3)
            smplx_params["rhand_pose"] = torch.einsum('bi,ij->bj', [smplx_params["right_hand_pose"], right_hand_components]).reshape(-1, 15, 3)
        else:
            smplx_params["lhand_pose"] = smplx_params["left_hand_pose"].reshape(-1, 15, 3)
            smplx_params["rhand_pose"] = smplx_params["right_hand_pose"].reshape(-1, 15, 3)
        smplx_params["lhand_pose"] = smplx_params["lhand_pose"].reshape(-1, 15, 3) + left_hand_mean.cuda()
        smplx_params["rhand_pose"] = smplx_params["rhand_pose"].reshape(-1, 15, 3) + right_hand_mean.cuda()
        smplx_params["leye_pose"] = torch.zeros((1, 3)).to(device)
        smplx_params["reye_pose"] = torch.zeros((1, 3)).to(device)
        smplx_params = {key: value.unsqueeze(0) for key, value in smplx_params.items()}

        query_points, smplx_params = model.renderer.get_query_points(
            smplx_params, device=device
        )
        smplx_params['betas'] = smplx_params['betas'].squeeze(0)

        posed_gs_model = model.animation_infer_gs(
            [GaussianAppOutput(
                offset_xyz=(xyz - query_points[0]), opacity=opacities, rotation=quats, scaling=scales, shs=colors, use_rgb=False
            )], query_points, smplx_params
        )

        xyz = posed_gs_model.xyz * smplx_params["scale"][..., 0]
        opacities = posed_gs_model.opacity
        quats = posed_gs_model.rotation
        scales = posed_gs_model.scaling
        colors = posed_gs_model.shs

    if A_pose:
        model = HfModel.from_pretrained(lhm_model).to(device)

        if smplx_path is not None:
            smplx_params_path = smplx_path
            if smplx_params_path.endswith('.npz'):
                smplx_params_ = np.load(smplx_params_path)
            else:
                smplx_params_ = load_pickle(smplx_params_path)
            betas = smplx_params_['betas']
        else:
            betas = np.zeros((1, 10))

        smplx_params =  dict()
        smplx_params['betas'] = torch.tensor(betas).float().reshape(1, 1, 10).to(device)

        smplx_params['root_pose'] = torch.zeros(1,1,3).to(device)
        smplx_params['body_pose'] = torch.zeros(1,1,21, 3).to(device)
        smplx_params['body_pose'][0, 0, 15, 2] = -45 * np.pi / 180.
        smplx_params['body_pose'][0, 0, 16, 2] = 45 * np.pi / 180.
        smplx_params['jaw_pose'] = torch.zeros(1, 1, 3).to(device)
        smplx_params['leye_pose'] = torch.zeros(1, 1, 3).to(device)
        smplx_params['reye_pose'] = torch.zeros(1, 1, 3).to(device)
        smplx_params['lhand_pose'] = torch.zeros(1, 1, 15, 3).to(device)
        smplx_params['rhand_pose'] = torch.zeros(1, 1, 15, 3).to(device)
        smplx_params['expr'] = torch.zeros(1, 1, 100).to(device)
        smplx_params['trans'] = torch.zeros(1, 1, 3).to(device)
        smplx_params['scale'] = torch.ones(1, 1, ).to(device)

        query_points, smplx_params = model.renderer.get_query_points(
            smplx_params, device=device
        )
        smplx_params['betas'] = smplx_params['betas'].squeeze(0)

        posed_gs_model = model.animation_infer_gs(
            [GaussianAppOutput(
                offset_xyz=(xyz - query_points[0]), opacity=opacities, rotation=quats, scaling=scales, shs=colors, use_rgb=False
            )], query_points, smplx_params
        )

        xyz = posed_gs_model.xyz * smplx_params["scale"][..., 0]
        opacities = posed_gs_model.opacity
        quats = posed_gs_model.rotation
        scales = posed_gs_model.scaling
        colors = posed_gs_model.shs

    save_pointcloud_as_ply("test.ply", xyz.detach().cpu())

    vmin = xyz.min(0).values
    vmax = xyz.max(0).values
    height = float(vmax[1] - vmin[1])
    vmed = 0.5 * (vmax + vmin)

    means_t = xyz.to(device=device, dtype=torch.float32) - torch.tensor(vmed, device=device, dtype=torch.float32)
    quats_t = quats.to(device=device, dtype=torch.float32)
    quats_t = quats_t / (torch.linalg.norm(quats_t, dim=-1, keepdim=True) + 1e-8)

    scales_t = scales.to(device=device, dtype=torch.float32)
    opacities_t = opacities.to(device=device, dtype=torch.float32)
    colors_t = colors.to(device=device, dtype=torch.float32)

    center = np.array(cam_center, dtype=np.float32)
    right = np.array(cam_right, dtype=np.float32)
    up = np.array(cam_up, dtype=np.float32)
    direction = np.array(cam_dir, dtype=np.float32)
    view = make_viewmat_opencv(center, right, up, direction)

    ortho_ratio = height * 0.4 / 180
    if head:
        ortho_ratio *= 0.4
    K = make_K_ortho(size, size, ortho_ratio)

    viewmats = torch.from_numpy(view[None, ...]).to(device=device, dtype=torch.float32)  # [C=1,4,4]
    Ks = torch.from_numpy(K[None, ...]).to(device=device, dtype=torch.float32)          # [C=1,3,3]

    for i in range(num_views):
        deg = (360.0 / num_views) * i
        theta = math.radians(deg)

        R = torch.from_numpy(rot_y_matrix(theta)).to(device=device, dtype=torch.float32)  # (3,3)
        means_r = (means_t @ R.T)

        qy = torch.from_numpy(axis_angle_to_quat_wxyz(np.array([0, 1, 0]), theta)).to(device=device, dtype=torch.float32)
        qy = qy[None, :].expand_as(quats_t)
        quats_r = quat_mul_wxyz(qy, quats_t)
        quats_r = quats_r / (torch.linalg.norm(quats_r, dim=-1, keepdim=True) + 1e-8)

        render, alpha, meta = rasterization(
            means=means_r,
            quats=quats_r,
            scales=scales_t,
            opacities=opacities_t,
            colors=colors_t,
            viewmats=viewmats,
            Ks=Ks,
            width=size,
            height=size,
            camera_model="ortho",
            sh_degree=sh_degree,
            render_mode="RGB",
            rasterize_mode="antialiased",
            eps2d=1e-4,
            packed=True,
        )

        img = torch.cat([render[0], alpha[0]], dim=-1).detach().cpu().numpy()
        img8 = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(img8, cv2.COLOR_RGBA2BGRA)

        out_path = os.path.join(out_dir, f"{int(deg):03d}.png")
        cv2.imwrite(out_path, bgr)
        print("write:", out_path)

    # NEW: by default concatenate all images in out_dir into a video, output to same path
    video_path = os.path.join(out_dir, "output.mp4")
    images_to_video_same_dir(out_dir, video_path, fps=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply_path", type=str, required=True)
    ap.add_argument("--save_dir", type=str, required=True)
    ap.add_argument("--smplx_path", type=str, default=None)
    ap.add_argument("--num_views", type=int, default=32)
    ap.add_argument("--A_pose", action="store_true")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--lhm_model", type=str, default="AIGC3D/LHM-MINI",
                    help="HuggingFace model name or path for LHM model")
    ap.add_argument("--weights_dir", type=str, default="./weights",
                    help="Directory containing hand model weights (.pt files)")

    ap.add_argument("--auto_fit_height", action="store_true",
                    help="If set, fit bbox height to --fit_height before rendering (disable if you already aligned)")
    ap.add_argument("--fit_height", type=float, default=1.8)

    args = ap.parse_args()

    render_views_gsplat(
        ply_path=args.ply_path,
        out_dir=args.save_dir,
        num_views=args.num_views,
        smplx_path=args.smplx_path,
        size=args.size,
        head=args.head,
        device=args.device,
        A_pose=args.A_pose,
        lhm_model=args.lhm_model,
        weights_dir=args.weights_dir,
    )


if __name__ == "__main__":
    main()

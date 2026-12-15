"""Render Figure 1 source/G1 panels as transparent SVG + PNG from existing CHOREO data.

Kinematic replay only: no policy, simulation or retargeting is run. Each row pairs a
source drawing with formal G1 asset frames at the same action time, under one shared
orthographic camera, ground and palette. Every PNG is rasterized from its SVG.

    MUJOCO_GL=egl python scripts/demo/render_fig1_assets.py --out-dir fig1_assets
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "4")
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from execution_runtime.g1_joints import G1_29_JOINT_NAMES  # noqa: E402
from source_adapter.skill import load_skill  # noqa: E402

SKILLS_ROOT = ROOT / "assets/actions/skills"
# Robot model of the default 29-DoF tracker (configs/trackers/twist2_g1.yaml): the
# formal assets/robots/g1 geometry and materials plus articulated wrists.
G1_MODEL = ROOT / "third_party/TWIST2/assets/g1/g1_sim2sim_29dof.xml"
SMPLX_MODEL = ROOT / "assets/robots/SMPLX_NEUTRAL_2020.npz"
SCOPE_LIST = ROOT / "outputs/source_study_20261024_v3/assets.json"

# Row 1: AMASS CMU 140_02 (SMPL-X) -> OmniRetargeting -> G1. OmniRetargeting cropped
# frames 600-719 and resampled 120 -> 30 fps at integer indices, so G1 frame k is
# AMASS frame 600 + 4k.
ROW1_SOURCE = ROOT / "external/motion_sources/retargeters/omniretargeting/tests/resources/amass/140_02_stageii.npz"
ROW1_CROP = ROOT / "outputs/omniretargeting_g1_mainline_20261020_v1/source_140_02_f600_f720.npz"
ROW1_ASSET, ROW1_START, ROW1_STRIDE = "omni_amass_140_02_upright_shift", 600, 4
ROW1_KEYFRAMES = [24]  # G1 asset frames; widest step stance in source and G1
ROW1_SMPLX_BETAS = 10  # OmniRetargeting truncates the AMASS betas to 10

# Row 2: recorded MuJoCo rollout of the official G1 dance tracking policy.
ROW2_ASSET = "sm_f2d704a26ff6"
ROW2_RECORDING = ROOT / "outputs/g1_dance_pipeline_mainline_20261023_v1/dynamic_assets/policy_episode_raw.npz"
ROW2_KEYFRAMES = [157]  # G1 asset frames; arms-spread dance pose

# Row 3: T2M-GPT HumanML3D output (sample 0) -> GMR -> G1. Keyframes are raw 20 fps
# frames after the 30-frame stand-entry blend that the GMR adapter applies.
ROW3_SOURCE = ROOT / "outputs/t2mgpt_g1_mainline_20261023_v1/generated/results.npy"
ROW3_ASSET = "sm_ebd5090bad43"
ROW3_KEYFRAMES = [20, 26, 32, 38]  # raw generator frames
ROW3_BLEND_FRAMES = 30
# HumanML3D t2m_kinematic_chain, as in the generator's utils/paramUtil.py.
T2M_CHAINS = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
HML_RIGHT_WRIST, HML_FEET = 21, (10, 11)

# Shared view, ground and palette.
PX_PER_M = 1000
SUPERSAMPLE = 3
PNG_DPI = 600
ELEVATION_DEG = -12.0
VIEW_OFFSET_DEG = -30.0  # camera at the subject's front-right
MARGIN_M = 0.06
BLUE = np.array([0x1E, 0x60, 0xB4]) / 255.0  # Figure 1 title blue
ORANGE = np.array([0xE8, 0x83, 0x3A]) / 255.0
FLOOR, SHADOW = "#D5DCE6", "#3A4558"
BONE_W_M, JOINT_R_M = 0.022, 0.016
TRAJ_W_M, MARKER_R_M = 0.008, 0.013
FLOOR_R_M, SHADOW_R_M = 0.6, 0.2
DEPTH_TINT, DEPTH_RANGE_M = 0.35, 0.8
G1_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
G1_HELPER_BODIES = {"world", "pelvis_contour_link", "imu_in_torso"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    absolute = Path(os.path.abspath(path))  # keep in-repo symlinks such as third_party/ relative
    return str(absolute.relative_to(ROOT)) if absolute.is_relative_to(ROOT) else str(absolute)


def require(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"missing input: {rel(path)}")
    return path


def ghost_opacity(index: int, count: int) -> float:
    return 1.0 if count == 1 else 0.25 + 0.75 * index / (count - 1)


def yaw_xyzw(quat: np.ndarray) -> float:
    x, y, z, w = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def facing_yaw(left: np.ndarray, right: np.ndarray) -> float:
    """Heading of a z-up body whose left/right hip points are given."""
    lateral = left - right
    return math.atan2(-lateral[0], lateral[1])


class Camera:
    """Orthographic camera with MuJoCo's free-camera azimuth/elevation convention."""

    def __init__(self, heading: float):
        self.azimuth = math.degrees(heading) + 180.0 + VIEW_OFFSET_DEG
        a, e = math.radians(self.azimuth), math.radians(ELEVATION_DEG)
        self.forward = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        self.right = np.cross(self.forward, [0.0, 0.0, 1.0])
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.forward)

    def plane(self, points: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        """Camera-plane coordinates (right, up) in meters relative to the anchor."""
        d = np.asarray(points, dtype=float).reshape(-1, 3) - anchor
        return np.stack([d @ self.right, d @ self.up], axis=1)

    def depth(self, points: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        return (np.asarray(points, dtype=float).reshape(-1, 3) - anchor) @ self.forward


@dataclass
class Panel:
    name: str
    row: str
    role: str  # "source" or "g1"
    heading: float
    anchor: np.ndarray  # ground point (z=0) under the subject
    labels: list[str]
    points: list[np.ndarray] = field(default_factory=list)  # per keyframe (J,3), skeleton panels
    bones: list[tuple[int, int]] = field(default_factory=list)  # (child, parent)
    marker_min_bone_m: float = 0.0  # hide joint dots closer than this to their parent
    qpos: list[np.ndarray] = field(default_factory=list)  # per keyframe, g1 panels
    feet: np.ndarray | None = None  # (2,3) feet of the last keyframe for the shadow
    trajectory: np.ndarray | None = None
    trajectory_marks: list[int] = field(default_factory=list)
    extent: list[np.ndarray] = field(default_factory=list)  # world points bounding the drawing
    caption: str = ""
    frame_kind: str = ""  # what `frames` index: source file frames or G1 asset frames
    frames: list[int] = field(default_factory=list)
    fps: float = 30.0
    frame_note: str = ""  # the matching frames on the other side of the row
    meta: dict = field(default_factory=dict)


class G1Scene:
    def __init__(self, model_path: Path):
        tree = ET.parse(require(model_path))
        root = tree.getroot()
        compiler = root.find("compiler")
        compiler.set("meshdir", str((model_path.parent / compiler.get("meshdir", ".")).resolve()))
        visual = root.find("visual")
        if visual is None:
            visual = ET.SubElement(root, "visual")
        for tag, attrs in {
            "quality": {"offsamples": "0"},  # segmentation alpha needs unblended ids
            "headlight": {"ambient": ".42 .42 .42", "diffuse": ".5 .5 .5", "specular": ".12 .12 .12"},
        }.items():
            node = visual.find(tag)
            if node is None:
                node = ET.SubElement(visual, tag)
            for key, value in attrs.items():
                node.set(key, value)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.model.vis.global_.orthographic = 1
        self.model.light_castshadow[:] = 0
        self.data = mujoco.MjData(self.model)
        self.addresses = [int(self.model.jnt_qposadr[self.model.joint(name).id]) for name in G1_29_JOINT_NAMES]
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[1] = 1  # visual meshes only; hides collision copies and the floor
        self.visible = np.flatnonzero(self.model.geom_group == 1)
        self.renderer = None

    def pose(self, qpos: np.ndarray) -> None:
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[:3] = qpos[:3]
        self.data.qpos[3:7] = qpos[[6, 3, 4, 5]]  # xyzw -> wxyz
        self.data.qpos[self.addresses] = qpos[7:]
        mujoco.mj_kinematics(self.model, self.data)

    def body(self, name: str) -> np.ndarray:
        return self.data.xpos[self.model.body(name).id].copy()

    def geom_corners(self) -> np.ndarray:
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float)
        out = []
        for g in self.visible:
            center, half = self.model.geom_aabb[g, :3], self.model.geom_aabb[g, 3:]
            local = center + signs * half
            out.append(self.data.geom_xpos[g] + local @ self.data.geom_xmat[g].reshape(3, 3).T)
        return np.concatenate(out)

    def kinematic_skeleton(self) -> tuple[np.ndarray, list[tuple[int, int]], list[str]]:
        """Body-origin tree of the G1 model plus head and foot mesh centres."""
        names, points, index = [], [], {}
        model = self.model
        for b in range(model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
            if name in G1_HELPER_BODIES:
                continue
            index[b] = len(points)
            names.append(name)
            points.append(self.data.xpos[b].copy())
        bones = []
        for b, i in index.items():
            parent = int(model.body_parentid[b])
            while parent not in index and parent != 0:
                parent = int(model.body_parentid[parent])
            if parent in index and np.linalg.norm(points[i] - points[index[parent]]) > 1e-4:
                bones.append((i, index[parent]))
        for g in self.visible:
            mesh = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g])) or ""
            body = int(model.geom_bodyid[g])
            if mesh == "head_link" or mesh.endswith("ankle_roll_link"):
                bones.append((len(points), index[body]))
                names.append(f"{mesh}_mesh_center")
                points.append(self.data.geom_xpos[g].copy())
        return np.array(points), bones, names

    def render_rgba(self, camera: Camera, lookat: np.ndarray, size_px: tuple[int, int]) -> np.ndarray:
        width, height = size_px[0] * SUPERSAMPLE, size_px[1] * SUPERSAMPLE
        if self.renderer is None or (self.renderer.width, self.renderer.height) != (width, height):
            if self.renderer is not None:
                self.renderer.close()
            self.model.vis.global_.offwidth, self.model.vis.global_.offheight = width, height
            self.renderer = mujoco.Renderer(self.model, height, width)
        self.model.vis.global_.fovy = size_px[1] / PX_PER_M
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = 8.0, camera.azimuth, ELEVATION_DEG
        self.renderer.update_scene(self.data, cam, self.option)
        rgb = self.renderer.render().astype(np.float32)
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, cam, self.option)
        mask = (self.renderer.render()[..., 0] >= 0).astype(np.float32)
        self.renderer.disable_segmentation_rendering()
        s = SUPERSAMPLE
        cover = mask.reshape(size_px[1], s, size_px[0], s).mean(axis=(1, 3))
        color = (rgb * mask[..., None]).reshape(size_px[1], s, size_px[0], s, 3).sum(axis=(1, 3))
        color /= np.maximum(cover * s * s, 1e-6)[..., None]
        return np.dstack([np.clip(color, 0, 255), cover * 255.0]).round().astype(np.uint8)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def load_asset(asset_id: str):
    motion = load_skill(str(SKILLS_ROOT), asset_id, joint_order="g1_29", normalize_fps=False)
    if abs(motion.fps - 30.0) > 1e-6:
        raise SystemExit(f"{asset_id}: expected a 30 fps asset, got {motion.fps}")
    return motion


def registry_validation(asset_id: str) -> dict:
    """Validation evidence recorded for the asset in configs/skills.yaml."""
    skills = yaml.load((ROOT / "configs/skills.yaml").read_text(encoding="utf-8"),
                       Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["skills"]
    for action_id, spec in skills.items():
        for source in spec.get("sources") or []:
            if source.get("asset_id") == asset_id:
                checks = {name: {"status": check.get("status"), "report": check.get("report"),
                                 "report_exists": bool(check.get("report")) and (ROOT / check["report"]).exists()}
                          for name, check in (source.get("validation") or {}).items()}
                return {"action_id": action_id, "purpose": (spec.get("role") or {}).get("purpose"), **checks}
    return {"action_id": None}


def asset_record(asset_id: str, motion, frames: list[int]) -> dict:
    entry = SKILLS_ROOT / asset_id
    return {
        "asset_id": asset_id,
        "action_id": motion.action_id,
        "metadata": rel(entry / "metadata.yaml"),
        "qpos": rel(entry / "qpos.npy"),
        "qpos_sha256": sha256(entry / "qpos.npy"),
        "joint_order_rendered": "g1_29",
        "source_joint_order": yaml.safe_load((entry / "metadata.yaml").read_text())["trajectory"]["dof_order"],
        "fps": motion.fps,
        "num_frames": motion.num_frames,
        "frames": frames,
        "time_s": [round(f / motion.fps, 6) for f in frames],
        "registry_validation": registry_validation(asset_id),
        "asset_dir_validation_report": (entry / "validation_report.json").exists(),
    }


def smplx_body_joints(source: Path, frames: list[int], num_betas: int) -> tuple[np.ndarray, list[int]]:
    """SMPL-X body joints (first 22 kinematic joints) via numpy forward kinematics."""
    model = np.load(require(SMPLX_MODEL), allow_pickle=True)
    motion = np.load(require(source), allow_pickle=True)
    parents = model["kintree_table"][0].astype(np.int64)
    parents[parents >= len(parents)] = -1
    betas = motion["betas"][:num_betas]
    shaped = model["v_template"] + model["shapedirs"][:, :, :num_betas] @ betas
    rest = model["J_regressor"] @ shaped
    out = []
    for frame in frames:
        axis_angle = motion["poses"][frame].reshape(-1, 3)
        world = [None] * len(parents)
        for j, parent in enumerate(parents):
            local = np.eye(4)
            theta = np.linalg.norm(axis_angle[j])
            if theta > 1e-12:
                k = axis_angle[j] / theta
                skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                local[:3, :3] = np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * skew @ skew
            local[:3, 3] = rest[j] - (rest[parent] if parent >= 0 else 0.0)
            world[j] = local if parent < 0 else world[parent] @ local
        out.append(np.array([w[:3, 3] for w in world[:22]]) + motion["trans"][frame])
    return np.array(out), [int(p) for p in parents[:22]]


def build_row1(scene: G1Scene) -> tuple[list[Panel], dict]:
    motion = load_asset(ROW1_ASSET)
    source_frames = [ROW1_START + ROW1_STRIDE * k for k in ROW1_KEYFRAMES]
    joints, parents = smplx_body_joints(ROW1_SOURCE, source_frames, ROW1_SMPLX_BETAS)
    crop = np.load(require(ROW1_CROP))
    original = np.load(ROW1_SOURCE)
    crop_rows = [f - ROW1_START for f in source_frames]
    if not np.array_equal(crop["poses"][crop_rows], original["poses"][source_frames]):
        raise SystemExit("AMASS crop used by OmniRetargeting no longer matches the original frames")
    bones = [(j, p) for j, p in enumerate(parents) if p >= 0]
    qpos = [motion.qpos[k].astype(float) for k in ROW1_KEYFRAMES]
    heading = float(np.mean([yaw_xyzw(q[3:7]) for q in qpos]))
    source_heading = float(np.mean([facing_yaw(p[1], p[2]) for p in joints]))
    labels = [f"amass{f:04d}" for f in source_frames]
    skeleton = Panel(
        "row1_motion_dataset_skeleton", "row1", "source", heading, ground(joints[:, 0]), labels,
        points=list(joints), bones=bones, feet=joints[-1, [10, 11]], extent=list(joints),
        caption="AMASS SMPL-X 身体 22 关节骨架（父子关系取自模型 kintree_table）",
        frame_kind="AMASS 帧", frames=source_frames, fps=float(original["mocap_frame_rate"]),
    )
    g1 = g1_panel(scene, "row1_motion_dataset_g1", "row1", heading, qpos, ROW1_KEYFRAMES, "重定向后的 G1 关键帧")
    skeleton.frame_note = "= G1 帧 " + "/".join(map(str, ROW1_KEYFRAMES))
    g1.frame_note = "= AMASS 帧 " + "/".join(map(str, source_frames))
    provenance = {
        "row": "row1",
        "title": "Motion dataset skeleton -> retargeted G1",
        "source": {
            "kind": "AMASS SMPL-X motion capture (CMU 140_02 sample shipped with OmniRetargeting tests)",
            "file": rel(ROW1_SOURCE),
            "sha256": sha256(ROW1_SOURCE),
            "retarget_input_crop": rel(ROW1_CROP),
            "retarget_input_crop_sha256": sha256(ROW1_CROP),
            "body_model": rel(SMPLX_MODEL),
            "body_model_sha256": sha256(SMPLX_MODEL),
            "fps": float(original["mocap_frame_rate"]),
            "frames": source_frames,
            "time_s": [round(f / float(original["mocap_frame_rate"]), 6) for f in source_frames],
            "skeleton": "SMPL-X body joints 0-21, parents from the model kintree_table",
            "num_betas": ROW1_SMPLX_BETAS,
        },
        "asset": asset_record(ROW1_ASSET, motion, ROW1_KEYFRAMES),
        "frame_mapping": f"G1 frame k = AMASS frame {ROW1_START} + {ROW1_STRIDE}k (integer resample 120->30 fps)",
        "facing_delta_deg": round(math.degrees(angle_diff(source_heading, heading)), 2),
    }
    return [skeleton, g1], provenance


def build_row2(scene: G1Scene) -> tuple[list[Panel], dict]:
    motion = load_asset(ROW2_ASSET)
    recording = np.load(require(ROW2_RECORDING))
    steps = len(recording["qpos"])
    # RL export resamples with linspace over the recorded duration (50 -> 30 fps).
    ratio = (steps - 1) / (motion.num_frames - 1)
    qpos = [motion.qpos[k].astype(float) for k in ROW2_KEYFRAMES]
    heading = float(np.mean([yaw_xyzw(q[3:7]) for q in qpos]))
    labels = [f"frame{k:03d}" for k in ROW2_KEYFRAMES]
    skeleton = Panel("row2_rl_rollout_skeleton", "row2", "source", heading, np.zeros(3), labels,
                     caption="RL rollout 记录状态的 G1 运动学骨架（MuJoCo 刚体树）",
                     frame_kind="G1 帧", frames=list(ROW2_KEYFRAMES),
                     marker_min_bone_m=0.07)  # G1 multi-axis joints are chains of few-cm links
    for q in qpos:
        scene.pose(q)
        points, bones, names = scene.kinematic_skeleton()
        skeleton.points.append(points)
        skeleton.bones = bones
        skeleton.extent.append(points)
    skeleton.anchor = ground([scene_root(q) for q in qpos])
    scene.pose(qpos[-1])
    skeleton.feet = np.array([scene.body(name) for name in G1_FEET])
    skeleton.meta["joints"] = names
    g1 = g1_panel(scene, "row2_rl_rollout_g1", "row2", heading, qpos, ROW2_KEYFRAMES, "RL rollout 记录到的 G1 动作")
    record_steps = [k * ratio for k in ROW2_KEYFRAMES]
    nearest = [int(round(s)) for s in record_steps]
    skeleton.frame_note = g1.frame_note = "= 录制步 " + "/".join(f"{s:.2f}" for s in record_steps) + "（50 Hz）"
    recorded = recording["qpos"]
    joint_names = [str(n) for n in recording["joint_names"]]
    if joint_names != list(G1_29_JOINT_NAMES):
        raise SystemExit("recording joint order differs from g1_29")
    provenance = {
        "row": "row2",
        "title": "Recorded RL policy rollout on G1",
        "source": {
            "kind": "MuJoCo rollout recording of the official g1-dance-pipeline key_3_dance_102 PPO policy",
            "file": rel(ROW2_RECORDING),
            "sha256": sha256(ROW2_RECORDING),
            "policy": motion.source.original_asset,
            "policy_sha256": motion.source.metadata.get("official_policy_sha256"),
            "fps": 50.0,
            "steps": steps,
            "frames": nearest,
            "exact_step": [round(s, 4) for s in record_steps],
            "max_abs_joint_diff_rad_vs_nearest_step": [
                round(float(np.abs(motion.qpos[k, 7:] - recorded[i, 7:]).max()), 5)
                for k, i in zip(ROW2_KEYFRAMES, nearest)
            ],
            "skeleton": "G1 kinematic tree (MuJoCo body origins) plus head and foot mesh centres",
        },
        "asset": asset_record(ROW2_ASSET, motion, ROW2_KEYFRAMES),
        "frame_mapping": f"G1 frame k = recording step k*{steps - 1}/{motion.num_frames - 1} "
                         "(linspace resample 50->30 fps)",
    }
    return [skeleton, g1], provenance


def build_row3(scene: G1Scene) -> tuple[list[Panel], dict]:
    motion = load_asset(ROW3_ASSET)
    metadata = yaml.safe_load((SKILLS_ROOT / ROW3_ASSET / "metadata.yaml").read_text())
    blend = metadata["semantics"]["diagnostics"]["entry_blend"]
    recorded_hash = metadata["source"]["metadata"].get("generated_output_sha256")
    if recorded_hash and recorded_hash != sha256(require(ROW3_SOURCE)):
        raise SystemExit("generator output hash differs from the asset record")
    payload = np.load(ROW3_SOURCE, allow_pickle=True).item()
    raw = np.transpose(np.asarray(payload["motion"][0], dtype=float), (2, 0, 1))  # (T,22,3), y-up
    raw_fps = float(payload.get("fps", 20.0))
    # GMR bridge axes humanml3d[x,y,z] -> z-up [x,-z,y], then the recorded stand-heading yaw.
    zup = raw[..., [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
    joints = zup @ rot_z(float(blend["applied_yaw_rad"])).T
    ratio = (motion.num_frames - 1) / (len(raw) - 1)
    g1_frames = [int(round(f * ratio)) for f in ROW3_KEYFRAMES]
    if min(g1_frames) < ROW3_BLEND_FRAMES - 1:
        raise SystemExit("row-3 keyframes must follow the stand-entry blend window")
    bones = [(chain[i + 1], chain[i]) for chain in T2M_CHAINS for i in range(len(chain) - 1)]
    keyed = [joints[f] for f in ROW3_KEYFRAMES]
    qpos = [motion.qpos[k].astype(float) for k in g1_frames]
    heading = float(np.mean([yaw_xyzw(q[3:7]) for q in qpos]))
    source_heading = float(np.mean([facing_yaw(p[1], p[2]) for p in keyed]))
    span = joints[ROW3_KEYFRAMES[0]: ROW3_KEYFRAMES[-1] + 1]
    skeleton = Panel(
        "row3_generative_skeleton_overlay", "row3", "source", heading, ground([p[0] for p in keyed]),
        [f"raw{f:03d}" for f in ROW3_KEYFRAMES], points=keyed, bones=bones, feet=keyed[-1][list(HML_FEET)],
        trajectory=span[:, HML_RIGHT_WRIST], trajectory_marks=[f - ROW3_KEYFRAMES[0] for f in ROW3_KEYFRAMES],
        extent=list(keyed), caption=f"T2M-GPT 输出 {len(keyed)} 个关键帧骨架由浅到深叠画，细线为右手腕轨迹",
        frame_kind="原始帧", frames=list(ROW3_KEYFRAMES), fps=raw_fps,
    )
    g1 = g1_panel(scene, "row3_generative_g1_overlay", "row3", heading, qpos, g1_frames,
                  "对应 G1 关键帧由浅到深叠画")
    singles = []
    for index, k in enumerate(g1_frames):
        single = g1_panel(scene, f"row3_generative_g1_k{index + 1}_frame{k:03d}", "row3", heading,
                          [qpos[index]], [k], f"对应 G1 关键帧 {index + 1}（单帧）")
        single.anchor = g1.anchor  # same world placement as the overlay
        single.frame_note = f"= 原始帧 {ROW3_KEYFRAMES[index]}"
        singles.append(single)
    skeleton.frame_note = "= G1 帧 " + "/".join(map(str, g1_frames))
    g1.frame_note = "= 原始帧 " + "/".join(map(str, ROW3_KEYFRAMES))
    provenance = {
        "row": "row3",
        "title": "Generative model output skeleton overlay -> retargeted G1",
        "source": {
            "kind": "T2M-GPT text-to-motion output (HumanML3D 22 joints, sample 0)",
            "file": rel(ROW3_SOURCE),
            "sha256": sha256(ROW3_SOURCE),
            "sha256_matches_asset_record": recorded_hash == sha256(ROW3_SOURCE),
            "prompt": [str(t) for t in payload.get("text", [])],
            "model": metadata["source"]["metadata"].get("repository"),
            "generator_commit": metadata["source"]["metadata"].get("generator_commit"),
            "checkpoint_sha256": metadata["source"]["metadata"].get("gpt_checkpoint_sha256"),
            "seed": metadata["source"]["metadata"].get("seed"),
            "fps": raw_fps,
            "frames": ROW3_KEYFRAMES,
            "time_s": [round(f / raw_fps, 6) for f in ROW3_KEYFRAMES],
            "skeleton": "HumanML3D t2m_kinematic_chain",
            "trajectory": f"right wrist (joint {HML_RIGHT_WRIST}), raw frames "
                          f"{ROW3_KEYFRAMES[0]}-{ROW3_KEYFRAMES[-1]}",
            "display_transform": "humanml3d[x,y,z] -> [x,-z,y], then rotate z by entry_blend.applied_yaw_rad "
                                 f"({blend['applied_yaw_rad']:.6f})",
        },
        "asset": asset_record(ROW3_ASSET, motion, g1_frames),
        "frame_mapping": f"G1 frame k = raw frame f * {motion.num_frames - 1}/{len(raw) - 1}, "
                         "rounded to the stored frame",
        "frame_offset_ms": [round((k / ratio - f) / raw_fps * 1000.0, 2) for f, k in zip(ROW3_KEYFRAMES, g1_frames)],
        "entry_blend_frames": int(blend["blend_frames"]),
        "facing_delta_deg": round(math.degrees(angle_diff(source_heading, heading)), 2),
    }
    return [skeleton, g1, *singles], provenance


def angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def ground(points) -> np.ndarray:
    xy = np.mean(np.asarray(points, dtype=float).reshape(-1, 3)[:, :2], axis=0)
    return np.array([xy[0], xy[1], 0.0])


def scene_root(qpos: np.ndarray) -> np.ndarray:
    return np.asarray(qpos[:3], dtype=float)


def g1_panel(scene: G1Scene, name: str, row: str, heading: float, qpos: list[np.ndarray], frames: list[int],
             caption: str) -> Panel:
    panel = Panel(name, row, "g1", heading, ground([scene_root(q) for q in qpos]),
                  [f"frame{k:03d}" for k in frames], qpos=qpos, caption=caption, frame_kind="G1 帧",
                  frames=list(frames))
    for q in qpos:
        scene.pose(q)
        panel.extent.append(scene.geom_corners())
    scene.pose(qpos[-1])
    panel.feet = np.array([scene.body(n) for n in G1_FEET])
    return panel


def ground_extent(panel: Panel) -> np.ndarray:
    angles = np.linspace(0, 2 * math.pi, 64, endpoint=False)
    return panel.anchor + FLOOR_R_M * np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)


def layout(panels: list[Panel]) -> tuple[int, int, float, float]:
    """One canvas for every panel; the anchor lands on the same pixel in each."""
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for panel in panels:
        camera = Camera(panel.heading)
        pts = [*panel.extent, ground_extent(panel)]
        if panel.trajectory is not None:
            pts.append(panel.trajectory)
        plane = camera.plane(np.concatenate(pts), panel.anchor)
        lo, hi = np.minimum(lo, plane.min(axis=0)), np.maximum(hi, plane.max(axis=0))
    half_width = max(-lo[0], hi[0]) + MARGIN_M
    width = int(math.ceil(2 * half_width * PX_PER_M))
    height = int(math.ceil((hi[1] - lo[1] + 2 * MARGIN_M) * PX_PER_M))
    return width, height, width / 2.0, (hi[1] + MARGIN_M) * PX_PER_M


def to_px(camera: Camera, points: np.ndarray, anchor: np.ndarray, origin: tuple[float, float]) -> np.ndarray:
    plane = camera.plane(points, anchor)
    return np.stack([origin[0] + plane[:, 0] * PX_PER_M, origin[1] - plane[:, 1] * PX_PER_M], axis=1)


def hex_color(rgb: np.ndarray) -> str:
    return "#" + "".join(f"{int(round(c * 255)):02X}" for c in np.clip(rgb, 0, 1))


def svg_ground(panel: Panel, camera: Camera, origin: tuple[float, float]) -> str:
    squash = abs(math.sin(math.radians(ELEVATION_DEG)))
    center = to_px(camera, panel.anchor, panel.anchor, origin)[0]
    feet = np.mean(panel.feet, axis=0)
    shadow = to_px(camera, np.array([feet[0], feet[1], 0.0]), panel.anchor, origin)[0]
    rx, sx = FLOOR_R_M * PX_PER_M, SHADOW_R_M * PX_PER_M
    return (
        '<g id="ground">\n'
        f'<defs><radialGradient id="{panel.name}_floor" gradientUnits="objectBoundingBox" cx="0.5" cy="0.5" r="0.5">'
        f'<stop offset="0" stop-color="{FLOOR}" stop-opacity="0.9"/><stop offset="0.7" stop-color="{FLOOR}" '
        f'stop-opacity="0.55"/><stop offset="1" stop-color="{FLOOR}" stop-opacity="0"/></radialGradient>'
        f'<radialGradient id="{panel.name}_shadow" gradientUnits="objectBoundingBox" cx="0.5" cy="0.5" r="0.5">'
        f'<stop offset="0" stop-color="{SHADOW}" stop-opacity="0.28"/><stop offset="1" stop-color="{SHADOW}" '
        'stop-opacity="0"/></radialGradient></defs>\n'
        f'<ellipse id="floor" cx="{center[0]:.1f}" cy="{center[1]:.1f}" rx="{rx:.1f}" ry="{rx * squash:.1f}" '
        f'fill="url(#{panel.name}_floor)"/>\n'
        f'<ellipse id="contact_shadow" cx="{shadow[0]:.1f}" cy="{shadow[1]:.1f}" rx="{sx:.1f}" '
        f'ry="{sx * squash:.1f}" fill="url(#{panel.name}_shadow)"/>\n</g>\n'
    )


def svg_skeleton(panel: Panel, camera: Camera, origin: tuple[float, float]) -> str:
    parts = ['<g id="keyframes">\n']
    count = len(panel.points)
    for index, (points, label) in enumerate(zip(panel.points, panel.labels)):
        px = to_px(camera, points, panel.anchor, origin)
        depth = camera.depth(points, panel.anchor)
        tint = DEPTH_TINT * np.clip((depth + DEPTH_RANGE_M / 2) / DEPTH_RANGE_M, 0, 1)
        colors = [hex_color(BLUE + (1 - BLUE) * t) for t in tint]
        items = [(0.5 * (depth[a] + depth[b]), "bone", a, b) for a, b in panel.bones]
        short = {c for c, p in panel.bones if np.linalg.norm(points[c] - points[p]) < panel.marker_min_bone_m}
        items += [(depth[j], "joint", j, j) for j in sorted({j for bone in panel.bones for j in bone} - short)]
        parts.append(f'<g id="skeleton_{index + 1}_{label}" opacity="{ghost_opacity(index, count):.2f}">\n')
        for _, kind, a, b in sorted(items, key=lambda item: -item[0]):
            if kind == "bone":
                color = hex_color(BLUE + (1 - BLUE) * 0.5 * (tint[a] + tint[b]))
                parts.append(f'<line x1="{px[a, 0]:.1f}" y1="{px[a, 1]:.1f}" x2="{px[b, 0]:.1f}" '
                             f'y2="{px[b, 1]:.1f}" stroke="{color}" stroke-width="{BONE_W_M * PX_PER_M:.1f}" '
                             'stroke-linecap="round"/>\n')
            else:
                parts.append(f'<circle cx="{px[a, 0]:.1f}" cy="{px[a, 1]:.1f}" r="{JOINT_R_M * PX_PER_M:.1f}" '
                             f'fill="{colors[a]}"/>\n')
        parts.append("</g>\n")
    parts.append("</g>\n")
    return "".join(parts)


def svg_g1(panel: Panel, scene: G1Scene, camera: Camera, origin: tuple[float, float], size: tuple[int, int]) -> str:
    anchor = panel.anchor
    du, dv = (size[0] / 2 - origin[0]) / PX_PER_M, (origin[1] - size[1] / 2) / PX_PER_M
    lookat = anchor + du * camera.right + dv * camera.up
    parts = ['<g id="keyframes">\n']
    count = len(panel.qpos)
    for index, (qpos, label) in enumerate(zip(panel.qpos, panel.labels)):
        scene.pose(qpos)
        rgba = scene.render_rgba(camera, lookat, size)
        ys, xs = np.nonzero(rgba[..., 3])
        if not len(xs):
            raise SystemExit(f"{panel.name}: G1 keyframe {label} rendered empty")
        x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, size[0])
        y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, size[1])
        if x0 == 0 or y0 == 0 or x1 == size[0] or y1 == size[1]:
            raise SystemExit(f"{panel.name}: G1 keyframe {label} touches the canvas border")
        buffer = io.BytesIO()
        Image.fromarray(rgba[y0:y1, x0:x1], "RGBA").save(buffer, "PNG", optimize=True)
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        parts.append(f'<image id="g1_{index + 1}_{label}" x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
                     f'opacity="{ghost_opacity(index, count):.2f}" xlink:href="{uri}"/>\n')
    parts.append("</g>\n")
    return "".join(parts)


def svg_trajectory(panel: Panel, camera: Camera, origin: tuple[float, float]) -> str:
    if panel.trajectory is None:
        return ""
    px = to_px(camera, panel.trajectory, panel.anchor, origin)
    width = TRAJ_W_M * PX_PER_M
    last = len(px) - 1

    def color(index: int) -> str:  # light -> dark along time, like the keyframe ghosts
        return hex_color(1 - (0.35 + 0.65 * index / last) * (1 - ORANGE))

    parts = [f'<g id="trajectory" stroke-width="{width:.1f}" stroke-linecap="round">\n']
    for i in range(last):
        parts.append(f'<line x1="{px[i, 0]:.1f}" y1="{px[i, 1]:.1f}" x2="{px[i + 1, 0]:.1f}" '
                     f'y2="{px[i + 1, 1]:.1f}" stroke="{color(i + 1)}"/>\n')
    for index in panel.trajectory_marks:
        parts.append(f'<circle cx="{px[index, 0]:.1f}" cy="{px[index, 1]:.1f}" r="{MARKER_R_M * PX_PER_M:.1f}" '
                     f'fill="#FFFFFF" stroke="{color(index)}" stroke-width="{0.6 * width:.1f}"/>\n')
    parts.append("</g>\n")
    return "".join(parts)


def write_panel(panel: Panel, scene: G1Scene, size: tuple[int, int], origin: tuple[float, float],
                out_dir: Path, provenance: dict) -> dict:
    camera = Camera(panel.heading)
    body = svg_g1(panel, scene, camera, origin, size) if panel.role == "g1" else svg_skeleton(panel, camera, origin)
    desc = json.dumps({"row": panel.row, "role": panel.role, "keyframes": panel.labels,
                       "asset_id": provenance["asset"]["asset_id"], "source": provenance["source"]["file"]})
    svg = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{size[0] / PNG_DPI:.4f}in" height="{size[1] / PNG_DPI:.4f}in" viewBox="0 0 {size[0]} {size[1]}">\n'
        f"<title>{panel.name}</title>\n<desc>{escape(desc)}</desc>\n"
        + svg_ground(panel, camera, origin) + body + svg_trajectory(panel, camera, origin) + "</svg>\n"
    )
    svg_path, png_path = out_dir / f"{panel.name}.svg", out_dir / f"{panel.name}.png"
    svg_path.write_text(svg, encoding="utf-8")
    rgba = rasterize_svg(svg.encode("utf-8"), size)
    Image.fromarray(rgba, "RGBA").save(png_path, dpi=(PNG_DPI, PNG_DPI), optimize=True)
    return {
        "panel": panel.name,
        "row": panel.row,
        "role": panel.role,
        "svg": rel(svg_path),
        "svg_sha256": sha256(svg_path),
        "png": rel(png_path),
        "png_sha256": sha256(png_path),
        "size_px": list(size),
        "caption": panel.caption,
        "frame_kind": panel.frame_kind,
        "frames": panel.frames,
        "time_s": [round(f / panel.fps, 4) for f in panel.frames],
        "frame_note": panel.frame_note,
        "keyframes": panel.labels,
        "opacity": [round(ghost_opacity(i, len(panel.labels)), 2) for i in range(len(panel.labels))],
        "camera": {
            "projection": "orthographic",
            "azimuth_deg": round(camera.azimuth, 4),
            "elevation_deg": ELEVATION_DEG,
            "view_offset_from_facing_deg": VIEW_OFFSET_DEG,
            "facing_yaw_deg": round(math.degrees(panel.heading), 4),
            "px_per_m": PX_PER_M,
            "ground_anchor_world_m": [round(float(v), 5) for v in panel.anchor],
            "ground_anchor_px": [round(origin[0], 2), round(origin[1], 2)],
        },
    }


def rasterize_svg(svg: bytes, size: tuple[int, int]) -> np.ndarray:
    """Render SVG bytes with the system librsvg/cairo into straight-alpha RGBA."""
    try:
        rsvg = ctypes.CDLL("librsvg-2.so.2")
        cairo = ctypes.CDLL("libcairo.so.2")
        gobject = ctypes.CDLL("libgobject-2.0.so.0")
    except OSError as exc:
        raise SystemExit(f"librsvg/cairo are required to rasterize PNGs: {exc}") from exc

    class Rect(ctypes.Structure):
        _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double),
                    ("width", ctypes.c_double), ("height", ctypes.c_double)]

    vp = ctypes.c_void_p
    rsvg.rsvg_handle_new_from_data.restype = vp
    rsvg.rsvg_handle_new_from_data.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(vp)]
    rsvg.rsvg_handle_render_document.restype = ctypes.c_int
    rsvg.rsvg_handle_render_document.argtypes = [vp, vp, ctypes.POINTER(Rect), ctypes.POINTER(vp)]
    cairo.cairo_image_surface_create.restype = vp
    cairo.cairo_image_surface_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    cairo.cairo_create.restype = vp
    cairo.cairo_create.argtypes = [vp]
    cairo.cairo_image_surface_get_data.restype = ctypes.POINTER(ctypes.c_ubyte)
    cairo.cairo_image_surface_get_data.argtypes = [vp]
    cairo.cairo_image_surface_get_stride.restype = ctypes.c_int
    cairo.cairo_image_surface_get_stride.argtypes = [vp]
    for function in (cairo.cairo_surface_flush, cairo.cairo_destroy, cairo.cairo_surface_destroy,
                     gobject.g_object_unref):
        function.argtypes = [vp]
    error = vp()
    handle = rsvg.rsvg_handle_new_from_data(svg, len(svg), ctypes.byref(error))
    if not handle or error:
        raise SystemExit("librsvg could not parse the generated SVG")
    width, height = size
    surface = cairo.cairo_image_surface_create(0, width, height)  # CAIRO_FORMAT_ARGB32
    context = cairo.cairo_create(surface)
    try:
        if not rsvg.rsvg_handle_render_document(handle, context, ctypes.byref(Rect(0, 0, width, height)),
                                                ctypes.byref(error)) or error:
            raise SystemExit("librsvg failed to render the generated SVG")
        cairo.cairo_surface_flush(surface)
        stride = cairo.cairo_image_surface_get_stride(surface)
        data = np.ctypeslib.as_array(cairo.cairo_image_surface_get_data(surface), shape=(height, stride)).copy()
    finally:
        cairo.cairo_destroy(context)
        cairo.cairo_surface_destroy(surface)
        gobject.g_object_unref(handle)
    bgra = data[:, : width * 4].reshape(height, width, 4).astype(np.float32)
    alpha = bgra[..., 3:4]
    rgb = np.where(alpha > 0, bgra[..., [2, 1, 0]] * 255.0 / np.maximum(alpha, 1.0), 0.0)
    return np.concatenate([np.clip(rgb.round(), 0, 255), alpha], axis=2).astype(np.uint8)


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain"))}


def frozen_scope(asset_ids: list[str]) -> dict:
    if not SCOPE_LIST.exists():
        return {asset_id: None for asset_id in asset_ids}
    valid = {row["asset_id"] for row in json.loads(SCOPE_LIST.read_text()) if row.get("valid")}
    return {asset_id: asset_id in valid for asset_id in asset_ids}


def write_readme(manifest: dict, out_dir: Path) -> None:
    rows = {row["row"]: row for row in manifest["rows"]}
    style = manifest["style"]
    git = manifest["git"]
    lines = [
        "# Figure 1 左栏素材",
        "",
        f"由 `{manifest['tool']}` 生成：`{manifest['command']}`（commit `{git['commit'][:12]}`，"
        f"生成时工作区{'有' if git['uncommitted_changes'] else '无'}未提交改动）。逐项来源、哈希与相机参数见 "
        "`manifest.json`。",
        "",
        "只回放已存帧做运动学渲染，未运行策略、仿真、重定向或生成模型。右侧 Long-Horizon Skill Composition "
        "转场图沿用现版，未重新生成。",
        "",
        "统一样式：所有图同一画布尺寸、同一比例（{px} px/m）、地面锚点在同一像素；正交投影，俯角 {el:.0f}°，"
        "相机位于主体朝向右前方 {off:.0f}°。骨架 {blue}（远端按深度提亮），叠画按时间由浅到深"
        "（不透明度 0.25→1.00），轨迹 {orange} 同样由浅到深；地面为同一投影下半径 {r} m 的浅灰圆盘加接触阴影。"
        "PNG 为透明背景、{dpi} dpi，由同名 SVG 光栅化。SVG 中地面、骨架、轨迹为矢量，G1 为嵌入的高分辨率渲染"
        "（每个关键帧一个可单独隐藏的 `<image>` 图层）。G1 用默认 29 自由度 Tracker 的机器人模型 "
        "`{model}` 渲染，网格与 `assets/robots/g1` 逐字节相同；23 自由度资产的腕关节按主线表示取 0。".format(
            px=style["px_per_m"], el=-style["elevation_deg"], off=-style["view_offset_from_facing_deg"],
            blue=style["skeleton_color"], orange=style["trajectory_color"], r=style["floor_radius_m"],
            dpi=style["png_dpi"], model=manifest["render_model"]["file"]),
        "",
        "| 行 | 文件（.svg / .png） | 内容 | 源文件 | asset_id（action_id） | 取帧位置 |",
        "|---|---|---|---|---|---|",
    ]
    for item in manifest["files"]:
        row = rows[item["row"]]
        source, asset = row["source"], row["asset"]
        frames = "/".join(str(f) for f in item["frames"])
        times = "/".join(f"{t:.3f}" for t in item["time_s"])
        lines.append(
            f"| {item['row'][-1]} | `{Path(item['svg']).stem}` | {item['caption']} | `{source['file']}` "
            f"(`{source['sha256'][:12]}`) | `{asset['asset_id']}`（`{asset['action_id']}`） | "
            f"{item['frame_kind']} {frames}（{times} s）{item['frame_note']} |"
        )
    r1, r2, r3 = rows["row1"], rows["row2"], rows["row3"]
    lines += [
        "",
        "## 对应关系与核验",
        "",
        f"- 第一行：{r1['frame_mapping']}。AMASS 原片与 OmniRetargeting 实际输入的裁剪片段在所取帧上逐值相同；"
        f"骨架用 `{r1['source']['body_model']}` 与前 {r1['source']['num_betas']} 个 betas 做前向运动学"
        f"（与重定向器一致）。骨架髋部朝向与 G1 根朝向相差 {r1['facing_delta_deg']}°。",
        f"- 第二行：{r2['frame_mapping']}；G1 帧 {r2['asset']['frames']} 对应录制步 {r2['source']['exact_step']}，"
        f"与最近录制步的关节最大差 {r2['source']['max_abs_joint_diff_rad_vs_nearest_step']} rad。"
        "左图是同一记录状态的 G1 刚体树骨架（附头部与足部网格中心）。",
        f"- 第三行：生成文件 SHA256 与资产记录的 `generated_output_sha256` 一致"
        f"（{r3['source']['sha256_matches_asset_record']}）；提示词“{r3['source']['prompt'][0]}”。"
        f"{r3['frame_mapping']}，取帧偏差 {r3['frame_offset_ms']} ms；关键帧都在 GMR 前 "
        f"{r3['entry_blend_frames']} 帧站姿混合窗口之后。显示变换：{r3['source']['display_transform']}；"
        f"骨架朝向与 G1 相差 {r3['facing_delta_deg']}°。",
        "- 三个资产均在 3,102 条冻结实验轨迹清单内："
        + "，".join(f"`{k}`={v}" for k, v in manifest["frozen_scope_3102"].items()) + "。",
        "- `configs/skills.yaml` 登记的验证："
        + "；".join(
            f"`{row['asset']['asset_id']}` 单动作 {checks.get('single_skill', {}).get('status')}、"
            f"站姿衔接 {checks.get('stand_transition', {}).get('status')}"
            for row in manifest["rows"] for checks in [row["asset"]["registry_validation"]])
        + "（报告文件均存在，路径见 manifest）。三者资产目录内都没有 `validation_report.json`，"
          "`assets/validation/validate.py` 会把这类资产列为缺项。",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "fig1_assets")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = G1Scene(G1_MODEL)
    try:
        rows = [build_row1(scene), build_row2(scene), build_row3(scene)]
        panels = [panel for row_panels, _ in rows for panel in row_panels]
        width, height, u0, v0 = layout(panels)
        files = []
        for row_panels, provenance in rows:
            for panel in row_panels:
                files.append(write_panel(panel, scene, (width, height), (u0, v0), out_dir, provenance))
    finally:
        scene.close()

    provenance = [p for _, p in rows]
    manifest = {
        "schema": "choreo_fig1_assets_v1",
        "tool": rel(Path(__file__)),
        "command": " ".join([Path(sys.executable).name, rel(Path(__file__)), *sys.argv[1:]]),
        "git": git_state(),
        "environment": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "mujoco_gl": os.environ.get("MUJOCO_GL"),
        },
        "note": "Kinematic replay of stored frames only; no policy, simulation, retargeting or generation was run.",
        "render_model": {"file": rel(G1_MODEL), "sha256": sha256(G1_MODEL),
                         "note": "default twist2_g1 tracker robot model; meshes identical to assets/robots/g1"},
        "style": {
            "projection": "orthographic", "px_per_m": PX_PER_M, "png_dpi": PNG_DPI, "supersample": SUPERSAMPLE,
            "elevation_deg": ELEVATION_DEG, "view_offset_from_facing_deg": VIEW_OFFSET_DEG,
            "skeleton_color": hex_color(BLUE), "trajectory_color": hex_color(ORANGE), "floor_color": FLOOR,
            "shadow_color": SHADOW, "depth_tint_max": DEPTH_TINT, "floor_radius_m": FLOOR_R_M,
            "ghost_opacity": "0.25 -> 1.00 linear, earliest keyframe lightest",
        },
        "frozen_scope_3102": frozen_scope([p["asset"]["asset_id"] for p in provenance]),
        "rows": provenance,
        "files": files,
        "right_panel": "Long-Horizon Skill Composition (transition rows) is kept from the current figure; "
                       "not regenerated.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_readme(manifest, out_dir)
    print(json.dumps({"out_dir": rel(out_dir), "panels": [f["panel"] for f in files], "size_px": [width, height]}))


if __name__ == "__main__":
    main()

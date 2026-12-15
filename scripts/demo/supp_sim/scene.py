"""Render-only MuJoCo scene: a copy of the Figure-1 G1 visual model with the video look.

Only appearance changes here (floor, sky, lights, fog, colours).  The model is never
stepped; poses are written with ``mj_kinematics`` from logged states.
"""
from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from execution_runtime.g1_joints import G1_29_JOINT_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
G1_VISUAL = ROOT / "third_party/TWIST2/assets/g1/g1_sim2sim_29dof.xml"  # same model as Figure 1

RENDER_W, RENDER_H = 3840, 2160


def hex_rgb(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


PALETTE = {
    "text": "#E9F0F8", "dim": "#8E9DB2", "action": "#39B5FF", "bridge": "#6DA744",
    "hermite": "#FFFFFF", "stand": "#F2A93B", "fail": "#E5484D", "block_text": "#0B0F16", "bg": "#0B0F16",
}


def _rgb_str(color: str) -> str:
    return " ".join(f"{c:.4f}" for c in hex_rgb(color))


def build_render_xml() -> str:
    tree = ET.parse(G1_VISUAL)
    root = tree.getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((G1_VISUAL.parent / compiler.get("meshdir", ".")).resolve()))
    for tag in ("actuator", "sensor", "keyframe", "visual"):
        for node in root.findall(tag):
            root.remove(node)
    assets = root.findall("asset")
    for asset in assets[1:]:  # second <asset> holds the white skybox/checker of the original scene
        root.remove(asset)
    worldbodies = root.findall("worldbody")
    robot_world = worldbodies[0]
    for extra in worldbodies[1:]:
        root.remove(extra)
    # No logos on screen: drop the logo mesh geoms from the render copy.
    for parent in root.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("mesh") == "logo_link":
                parent.remove(geom)
    # Light-grey robot shells read better on the dark set; dark parts stay dark.
    for geom in root.iter("geom"):
        rgba = geom.get("rgba")
        if rgba == "0.7 0.7 0.7 1":
            geom.set("rgba", "0.80 0.82 0.85 1")
        elif rgba == "0.2 0.2 0.2 1":
            geom.set("rgba", "0.16 0.17 0.19 1")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(RENDER_W), offheight=str(RENDER_H), fovy="32")
    ET.SubElement(visual, "quality", shadowsize="8192", offsamples="8")
    ET.SubElement(visual, "headlight", ambient="0.24 0.25 0.28", diffuse="0.42 0.42 0.44", specular="0.08 0.08 0.08")
    # extent 1 makes the map distances below metres (fog from 9 m, gone by 24 m)
    ET.SubElement(root, "statistic", extent="1", center="0 0 0.8")
    ET.SubElement(visual, "map", znear="0.02", zfar="80", fogstart="9", fogend="24", shadowclip="5", shadowscale="0.8")
    ET.SubElement(visual, "rgba", fog=_rgb_str(PALETTE["bg"]) + " 1", haze="0.06 0.08 0.11 1")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1=_rgb_str("#0F141C"),
                  rgb2=_rgb_str("#020305"), width="512", height="3072")
    ET.SubElement(asset, "texture", name="floor_tex", type="2d", builtin="checker", mark="edge",
                  rgb1=_rgb_str("#1A1F26"), rgb2=_rgb_str("#14181F"), markrgb=_rgb_str("#2E3847"),
                  width="512", height="512")
    ET.SubElement(asset, "material", name="floor_mat", texture="floor_tex", texuniform="true",
                  texrepeat="1 1", reflectance="0", specular="0.12", shininess="0.2")
    ET.SubElement(robot_world, "geom", name="floor", type="plane", size="0 0 0.05", material="floor_mat",
                  group="2", contype="0", conaffinity="0")
    rig = ET.SubElement(robot_world, "body", name="light_rig", mocap="true", pos="0 0 0")
    ET.SubElement(rig, "light", name="key", directional="true", pos="1.6 -1.25 3.6", dir="-0.45 0.35 -1",
                  diffuse="1.0 0.97 0.92", specular="0.45 0.45 0.45", castshadow="true")
    ET.SubElement(rig, "light", name="fill", directional="true", pos="0 0 0", dir="0.55 -0.6 -0.45",
                  diffuse="0.20 0.27 0.40", specular="0.05 0.07 0.10", castshadow="false")
    ET.SubElement(rig, "light", name="rim", directional="true", pos="0 0 0", dir="0.2 0.9 -0.25",
                  diffuse="0.10 0.13 0.20", specular="0.15 0.18 0.25", castshadow="false")
    return ET.tostring(root, encoding="unicode")


@dataclass
class Cam:
    lookat: np.ndarray
    distance: float
    azimuth: float      # degrees, MuJoCo free-camera convention
    elevation: float    # degrees, negative looks down
    fovy: float = 32.0

    def axes(self):
        az, el = np.radians(self.azimuth), np.radians(self.elevation)
        forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        right = np.array([np.sin(az), -np.cos(az), 0.0])
        up = np.cross(right, forward)
        pos = np.asarray(self.lookat, float) - self.distance * forward
        return pos, forward, right, up

    def project(self, points, width=1920, height=1080) -> np.ndarray:
        """Pixel coordinates (x right, y down) of world points in a width x height frame."""
        pos, forward, right, up = self.axes()
        p = np.atleast_2d(np.asarray(points, float)) - pos
        z = p @ forward
        f = (height / 2) / np.tan(np.radians(self.fovy) / 2)
        u = width / 2 + f * (p @ right) / z
        v = height / 2 - f * (p @ up) / z
        return np.stack([u, v], axis=1)

    @staticmethod
    def framed(anchor, screen_xy, distance, azimuth, elevation, fovy=32.0, width=1920, height=1080) -> "Cam":
        """Camera whose lookat is shifted so that ``anchor`` projects to ``screen_xy``."""
        cam = Cam(np.asarray(anchor, float), distance, azimuth, elevation, fovy)
        _, _, right, up = cam.axes()
        f = (height / 2) / np.tan(np.radians(fovy) / 2)
        dx = (screen_xy[0] - width / 2) / f * distance
        dy = (height / 2 - screen_xy[1]) / f * distance
        cam.lookat = np.asarray(anchor, float) - right * dx - up * dy
        return cam


class G1Renderer:
    """Offscreen 4K renderer with translucent ghost copies, arrows and dashed lines."""

    def __init__(self, width=RENDER_W, height=RENDER_H):
        self.model = mujoco.MjModel.from_xml_string(build_render_xml())
        self.data = mujoco.MjData(self.model)
        self.addr = [int(self.model.jnt_qposadr[self.model.joint(n).id]) for n in G1_29_JOINT_NAMES]
        self.visual_geoms = np.flatnonzero((self.model.geom_group == 1) & (self.model.geom_bodyid > 0))
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[1] = 1
        self.option.geomgroup[2] = 1
        self.ghost_model = copy.deepcopy(self.model)
        self.ghost_model.geom_matid[:] = -1
        self.ghost_data = mujoco.MjData(self.ghost_model)
        self.pert = mujoco.MjvPerturb()
        self.renderer = mujoco.Renderer(self.model, height, width, max_geom=20000)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = True
        self.rig = self.model.body("light_rig").mocapid[0]
        self.width, self.height = width, height

    def close(self):
        self.renderer.close()

    def set_floor(self, origin=(0.0, 0.0), yaw=0.0):
        """Place the checker grid (purely visual); used to align it with a walking direction."""
        g = self.model.geom("floor").id
        self.model.geom_pos[g, :2] = origin
        self.model.geom_quat[g] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def _write(self, model, data, qpos):
        data.qpos[:] = model.qpos0
        data.qpos[:7] = qpos[:7]
        data.qpos[self.addr] = qpos[7:36]
        mujoco.mj_kinematics(model, data)

    def bodies(self, qpos) -> np.ndarray:
        self._write(self.ghost_model, self.ghost_data, qpos)
        return self.ghost_data.xpos.copy()

    def body_pos(self, qpos, name="pelvis") -> np.ndarray:
        self._write(self.ghost_model, self.ghost_data, qpos)
        return self.ghost_data.xpos[self.ghost_model.body(name).id].copy()

    def render(self, qpos, cam: Cam, ghosts=(), arrows=(), dashes=(), show_robot=True, light_focus=None):
        """ghosts: [(qpos, rgba)], arrows: [(from, to, rgba, width)], dashes: [(a, b, rgba, radius)]."""
        self.model.vis.global_.fovy = cam.fovy
        focus = np.asarray(light_focus if light_focus is not None else cam.lookat, float)
        self.data.mocap_pos[self.rig] = [focus[0], focus[1], 0.0]
        if qpos is not None and show_robot:
            self._write(self.model, self.data, qpos)
        else:  # no solid robot: park it far below the opaque floor
            self.data.qpos[:] = self.model.qpos0
            self.data.qpos[2] = -50.0
            mujoco.mj_kinematics(self.model, self.data)
        mjcam = mujoco.MjvCamera()
        mjcam.type = mujoco.mjtCamera.mjCAMERA_FREE
        mjcam.lookat[:] = cam.lookat
        mjcam.distance, mjcam.azimuth, mjcam.elevation = cam.distance, cam.azimuth, cam.elevation
        self.renderer.update_scene(self.data, mjcam, self.option)
        scene = self.renderer.scene
        for ghost in ghosts:
            gq, rgba = ghost[0], ghost[1]
            opts = ghost[2] if len(ghost) > 2 else {}
            hidden = set()
            if opts.get("moved_from") is not None:   # draw only the bodies that moved (afterimages)
                self._write(self.ghost_model, self.ghost_data, opts["moved_from"])
                before = self.ghost_data.xpos.copy()
                self._write(self.ghost_model, self.ghost_data, gq)
                moved = np.linalg.norm(self.ghost_data.xpos - before, axis=1)
                hidden = set(np.flatnonzero(moved < opts.get("min_move", 0.04)).tolist())
            else:
                self._write(self.ghost_model, self.ghost_data, gq)
            first = scene.ngeom
            mujoco.mjv_addGeoms(self.ghost_model, self.ghost_data, self.option, self.pert,
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            keep = first
            for i in range(first, scene.ngeom):  # flat translucent tint, self-lit so it reads as a ghost
                g = scene.geoms[i]
                if int(self.ghost_model.geom_bodyid[g.objid]) in hidden:
                    continue
                if keep != i:
                    _copy_geom(scene.geoms[keep], g)
                g = scene.geoms[keep]
                g.rgba[:] = rgba
                g.emission = opts.get("emission", 0.55)
                g.specular = 0.1
                g.reflectance = 0.0
                keep += 1
            scene.ngeom = keep
        for start, end, rgba, width in arrows:
            self._connector(scene, mujoco.mjtGeom.mjGEOM_ARROW, start, end, rgba, width)
        for a, b, rgba, radius in dashes:
            self._connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, a, b, rgba, radius)
        return self.renderer.render()

    @staticmethod
    def _connector(scene, geom_type, a, b, rgba, width):
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("scene geom buffer full")
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, geom_type, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, geom_type, width, np.asarray(a, float), np.asarray(b, float))
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1


_GEOM_FIELDS = ("type", "dataid", "objtype", "objid", "category", "matid", "texcoord", "segid", "transparent",
                "camdist", "modelrbound", "emission", "specular", "shininess", "reflectance", "label")


def _copy_geom(dst, src):
    for name in _GEOM_FIELDS:
        setattr(dst, name, getattr(src, name))
    for name in ("size", "pos", "mat", "rgba"):
        getattr(dst, name)[:] = getattr(src, name)


def dashed_segments(a, b, dash=0.12, gap=0.08):
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    if length < 1e-6:
        return []
    direction = (b - a) / length
    out, s = [], 0.0
    while s < length:
        e = min(s + dash, length)
        out.append((a + direction * s, a + direction * e))
        s = e + gap
    return out

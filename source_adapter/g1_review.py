"""Local review of the live G1 Skill library; replay saved poses, never run a policy."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import threading
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("g1_review.html")
SOURCE_FILES = {"metadata.yaml": None, "qpos.npy": "qpos", "qvel.npy": "qvel", "features.npz": "features"}
VERDICTS = {"pass", "fail", "unknown"}
TAGS = {"语义不符", "左右错误", "方向错误", "幅度不足", "漏动作", "延迟", "偏航", "脚滑", "抖动", "失稳", "跌倒", "其他"}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_yaml(path: Path) -> dict:
    value = yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} 必须是 mapping")
    return value


def array_path(entry: Path, metadata: dict, key: str) -> Path:
    relative = metadata["arrays"][key]
    path = (entry / relative).resolve()
    if not isinstance(relative, str) or Path(relative).is_absolute() or not path.is_relative_to(entry.resolve()):
        raise ValueError("数组路径必须位于当前 Skill 目录内")
    return path


def known_semantics(metadata: dict) -> str:
    semantic = metadata.get("semantic") or {}
    text = str(semantic.get("display_name") or (metadata.get("semantics") or {}).get("description") or "").strip()
    return "" if text.lower().startswith(("unknown", "unnamed", "未定义")) else text


def load_reference(entry: Path, metadata: dict) -> tuple[np.ndarray, float]:
    identity, trajectory = metadata["identity"], metadata["trajectory"]
    if (identity.get("robot") != "g1" or identity.get("dof") != 23 or
            trajectory.get("dof_order") != "gmt_g1_23" or trajectory.get("units") != "meters_radians"):
        raise ValueError("尚无此 G1 本体/关节顺序的回放映射；不能仅按维度推断")
    fps = float(identity["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Reference fps 无效")
    qpos = np.load(array_path(entry, metadata, "qpos"), allow_pickle=False)
    validate_poses(qpos)
    if len(qpos) != identity["num_frames"]:
        raise ValueError("Reference 帧数与 metadata 不一致")
    order = trajectory.get("root_quat_order")
    if order not in {"xyzw", "wxyz"}:
        raise ValueError("未知根部四元数顺序")
    qpos = qpos.copy()
    if order == "xyzw":
        qpos[:, 3:7] = qpos[:, [6, 3, 4, 5]]
    return qpos, fps


def validate_poses(qpos: np.ndarray) -> None:
    if qpos.ndim != 2 or qpos.shape[1] != 30 or not len(qpos) or not np.all(np.isfinite(qpos)):
        raise ValueError("G1-23 qpos 必须是非空、有限的 N×30 数组")
    if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1, atol=0.02):
        raise ValueError("根部四元数不是单位四元数")


class G1Review:
    def __init__(self, library: Path, state: Path, evidence_root: Path, repo: Path = ROOT):
        self.library, self.state, self.evidence_root, self.repo = map(Path.resolve, (library, state, evidence_root, repo))
        self.state.mkdir(parents=True, exist_ok=True)
        self.lockfile = (self.state / "server.lock").open("a")
        try:
            fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.lock, self.render_lock = threading.RLock(), threading.Lock()
            self.token = secrets.token_urlsafe(32)
            self.log = self.state / "reviews.jsonl"
            self.reviews, self.hashes, self.assets, self.trace_checks = {}, {}, {}, {}
            if self.log.exists():
                for line in self.log.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    self.reviews[row["asset_id"]] = row
            self.profile_path = self.repo / "configs/trackers/gmt_g1.yaml"
            self.refresh()
        except BaseException:
            self.lockfile.close()
            raise

    def close(self):
        self.lockfile.close()

    def sha(self, path: Path) -> str:
        stat = path.stat()
        signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self.hashes.get(path)
        if cached and cached[0] == signature:
            return cached[1]
        digest = file_sha(path)
        after = path.stat()
        if signature != (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("文件正在变化，请稍后刷新：" + path.name)
        self.hashes[path] = signature, digest
        return digest

    def refresh(self):
        with self.lock:
            self.profile = read_yaml(self.profile_path)
            self.model = self.repo / self.profile["robot_model"]
            self.model_sha = self.sha(self.model)
            checkpoint = self.repo / self.profile["checkpoint"]
            self.checkpoint_sha = self.sha(checkpoint) if checkpoint.is_file() else None
            evidence = {}
            manifest = self.evidence_root / "raw_trials.jsonl"
            if manifest.is_file():
                for line in manifest.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    # Only this saved arm tracked the original G1 Skill, before human conversion.
                    if row.get("arm") == "baseline":
                        if row["asset_id"] in evidence:
                            raise ValueError("同一资产有重复 baseline 记录，不能任意挑选成功试次")
                        evidence[row["asset_id"]] = row
            self.evidence = evidence
            assets = {}
            for entry in sorted(self.library.iterdir()):
                if not entry.is_dir() or not (entry / "metadata.yaml").is_file():
                    continue
                try:
                    metadata = read_yaml(entry / "metadata.yaml")
                    if metadata.get("identity", {}).get("robot") != "g1":
                        continue
                    assets[entry.name] = self._asset(entry, metadata)
                except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
                    assets[entry.name] = {"asset_id": entry.name, "action_id": entry.name,
                                          "semantic_text": "", "error": str(error), "version": None}
            self.assets = assets
            return self.snapshot()

    def _asset(self, entry: Path, metadata: dict) -> dict:
        identity = metadata["identity"]
        if identity.get("asset_id", entry.name) != entry.name:
            raise ValueError("metadata asset_id 与目录不一致")
        hashes = {name: self.sha(entry / name if key is None else array_path(entry, metadata, key))
                  for name, key in SOURCE_FILES.items()}
        return {"asset_id": entry.name, "action_id": identity.get("action_id") or identity["name"],
                "semantic_text": known_semantics(metadata), "fps": identity["fps"],
                "num_frames": identity["num_frames"], "dof": identity["dof"],
                "version": content_sha(hashes), "source_files_sha256": hashes, "error": None}

    def _trace(self, asset: dict) -> dict:
        row = self.evidence.get(asset["asset_id"])
        result = {"available": False, "tracker_id": "gmt_g1", "reason": "没有与当前 G1 资产绑定的已保存跟踪证据"}
        if not row:
            return result
        result["trial"] = {k: row.get(k) for k in ("trial_key", "status", "failure_class", "fall", "full_duration",
                            "actual_control_steps", "requested_control_steps", "metrics", "inputs")}
        expected = row.get("source_files_sha256") or {}
        if (row.get("source_files_unchanged") is not True or asset.get("error") or
                any(not expected.get(k) or expected[k] != asset["source_files_sha256"][k] for k in SOURCE_FILES)):
            result["reason"] = "历史试次输入与当前 G1 文件不一致，不能作为本条跟踪证据"
            return result
        inputs = row.get("inputs") or {}
        if (not self.checkpoint_sha or inputs.get("checkpoint_sha256") != self.checkpoint_sha or
                self.profile.get("checkpoint_sha256") != self.checkpoint_sha or
                inputs.get("robot_xml_sha256") != self.model_sha):
            result["reason"] = "历史试次的 checkpoint 或 G1 模型与当前配置不一致"
            return result
        path = self.evidence_root / asset["asset_id"] / "baseline_trace.npz"
        if not path.is_file() or not row.get("trace_sha256") or self.sha(path) != row["trace_sha256"]:
            result["reason"] = "保存轨迹缺失或 SHA256 不符"
            return result
        digest = row["trace_sha256"]
        if digest not in self.trace_checks:
            try:
                with np.load(path, allow_pickle=False) as archive:
                    qpos = archive["qpos"]
                    validate_poses(qpos)
                    if len(qpos) != row.get("actual_control_steps"):
                        raise ValueError("保存轨迹帧数与 trial 记录不一致")
                self.trace_checks[digest] = None
            except (OSError, ValueError, KeyError) as error:
                self.trace_checks[digest] = str(error)
        if self.trace_checks[digest] is not None:
            result["reason"] = "保存轨迹无效：" + self.trace_checks[digest]
            return result
        result.update(available=True, reason="历史保存轨迹；原始 G1 输入及 checkpoint 已匹配，未按当前代码重跑",
                      sha256=row["trace_sha256"], control_hz=50.0)
        return result

    def _review(self, asset: dict, trace: dict) -> dict | None:
        row = self.reviews.get(asset["asset_id"])
        if row and row["version"] == asset["version"] and row["trace_sha256"] == trace.get("sha256") and row["model_sha256"] == self.model_sha:
            return row
        return None

    def snapshot(self) -> dict:
        with self.lock:
            rows = []
            for asset in self.assets.values():
                trace = self._trace(asset)
                review = self._review(asset, trace)
                rows.append({k: asset.get(k) for k in ("asset_id", "action_id", "semantic_text", "version", "error")})
                rows[-1].update(review=review, tracker_available=trace["available"],
                                stale_review=asset["asset_id"] in self.reviews and review is None)
            return {"scope": "current_g1_skill_library", "library_root": str(self.library), "assets": rows,
                    "counts": {"total": len(rows), "reviewed": sum(bool(x["review"]) for x in rows),
                               "accepted": sum(bool(x["review"] and x["review"]["status"] == "accepted") for x in rows),
                               "with_tracking": sum(x["tracker_available"] for x in rows),
                               "errors": sum(bool(x["error"]) for x in rows)}}

    def detail(self, asset_id: str) -> dict:
        with self.lock:
            if asset_id not in self.assets:
                raise KeyError("资产不在当前 G1 主库中")
            entry = self.library / asset_id
            metadata_sha = self.sha(entry / "metadata.yaml")
            metadata = read_yaml(entry / "metadata.yaml")
            asset = self._asset(entry, metadata)
            qpos, fps = load_reference(entry, metadata)
            if (metadata_sha != asset["source_files_sha256"]["metadata.yaml"] or
                    self._asset(entry, metadata)["version"] != asset["version"]):
                raise ValueError("读取期间资产变化，请稍后刷新")
            asset["duration_s"] = (len(qpos) - 1) / fps
            self.assets[asset_id] = asset
            trace = self._trace(asset)
            return {**asset, "tracker": trace, "review": self._review(asset, trace),
                    "stale_review": asset_id in self.reviews and self._review(asset, trace) is None,
                    "description": (metadata.get("semantics") or {}).get("description", ""),
                    "quality": metadata.get("quality") or {}, "model_sha256": self.model_sha}

    def save(self, payload: dict) -> dict:
        with self.lock:
            if not isinstance(payload, dict):
                raise ValueError("审核请求必须是 JSON object")
            detail = self.detail(payload["asset_id"])
            if payload.get("version") != detail["version"] or payload.get("trace_sha256") != detail["tracker"].get("sha256"):
                raise ValueError("资产或跟踪证据已变化，请刷新并重新审核")
            verdicts = {k: payload.get(k, "unknown") for k in ("semantic", "tracking", "physical")}
            if any(value not in VERDICTS for value in verdicts.values()):
                raise ValueError("审核结果必须是 pass / fail / unknown")
            if not detail["tracker"]["available"] and any(verdicts[k] != "unknown" for k in ("tracking", "physical")):
                raise ValueError("没有匹配的已保存轨迹，跟踪与物理表现只能记为未验证")
            text, note = payload.get("semantic_text", ""), payload.get("note", "")
            if not isinstance(text, str) or len(text) > 1000 or not isinstance(note, str) or len(note) > 2000:
                raise ValueError("语义或备注过长/格式错误")
            if verdicts["semantic"] != "unknown" and not (detail["semantic_text"] or text.strip()):
                raise ValueError("原动作语义未知，请先补充可审核的动作描述，或记为待标注")
            tags = payload.get("tags", [])
            if not isinstance(tags, list) or any(not isinstance(tag, str) or tag not in TAGS for tag in tags):
                raise ValueError("无效问题标签")
            interval = payload.get("time_range", "")
            if not isinstance(interval, str) or len(interval) > 80:
                raise ValueError("异常时间段格式错误")
            status = ("issue" if "fail" in verdicts.values() else
                      "accepted" if all(v == "pass" for v in verdicts.values()) else "needs_information")
            row = {"schema_version": 1, "asset_id": detail["asset_id"], "action_id": detail["action_id"],
                   "version": detail["version"], "source_files_sha256": detail["source_files_sha256"],
                   "trace_sha256": detail["tracker"].get("sha256"), "tracker_id": "gmt_g1",
                   "trial_key": (detail["tracker"].get("trial") or {}).get("trial_key"),
                   "model_sha256": self.model_sha, "checkpoint_sha256": self.checkpoint_sha,
                   "original_semantic_text": detail["semantic_text"], "semantic_text": text.strip(),
                   **verdicts, "tags": list(dict.fromkeys(tags)), "time_range": interval.strip(),
                   "note": note.strip(), "status": status, "reviewed_at": datetime.now(timezone.utc).isoformat()}
            with self.log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self.reviews[row["asset_id"]] = row
            return row

    def export(self, issues=False) -> str:
        rows = [a["review"] for a in self.snapshot()["assets"] if a["review"]]
        if not issues:
            return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        return "".join(f'{r["asset_id"]} | 语义={r["semantic"]} | GMT={r["tracking"]} | 物理={r["physical"]}'
                       f' | {r["time_range"]} | {",".join(r["tags"])} | {r["note"]}\n'
                       for r in rows if r["status"] != "accepted")

    def video(self, asset_id: str, kind: str, version: str) -> Path:
        if kind not in {"reference", "tracker"}:
            raise ValueError("无效视频类型")
        detail = self.detail(asset_id)
        if version != detail["version"]:
            raise ValueError("资产已变化，请刷新页面")
        if kind == "tracker" and not detail["tracker"]["available"]:
            raise ValueError(detail["tracker"]["reason"])
        key = content_sha({"version": version, "trace": detail["tracker"].get("sha256"),
                           "model": self.model_sha, "renderer": file_sha(Path(__file__))})
        target = self.state / "videos" / asset_id / f"{kind}_{key}.mp4"
        with self.render_lock:
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                metadata = read_yaml(self.library / asset_id / "metadata.yaml")
                reference, fps = load_reference(self.library / asset_id, metadata)
                poses, rate = reference, fps
                if kind == "tracker":
                    with np.load(self.evidence_root / asset_id / "baseline_trace.npz", allow_pickle=False) as archive:
                        poses = archive["qpos"].copy()
                    validate_poses(poses)
                    rate = detail["tracker"]["control_hz"]
                render_video(target, self.model, self.profile["native_joint_names"], poses, rate, reference, fps)
                # A library expansion may replace a file while the video is being rendered.
                if self.detail(asset_id)["version"] != version:
                    target.unlink(missing_ok=True)
                    raise ValueError("渲染期间资产变化，请刷新页面")
        return target


def render_video(target: Path, model_path: Path, joint_names: list[str], poses: np.ndarray,
                 fps: float, reference: np.ndarray, reference_fps: float):
    """Forward kinematics only. Both cameras follow the same reference root, exposing drift."""
    import mujoco

    tree = ET.parse(model_path)
    root = tree.getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((model_path.parent / compiler.get("meshdir", ".")).resolve()))
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_ = visual.find("global")
    if global_ is None:
        global_ = ET.SubElement(visual, "global")
    global_.set("offwidth", "640"); global_.set("offheight", "480")
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.set("ambient", ".5 .5 .5"); headlight.set("diffuse", ".8 .8 .8")
    asset, world = root.find("asset"), root.find("worldbody")
    ET.SubElement(asset, "texture", name="review_sky", type="skybox", builtin="gradient", rgb1=".19 .24 .33", rgb2=".45 .52 .65", width="256", height="256")
    ET.SubElement(asset, "texture", name="review_grid", type="2d", builtin="checker", rgb1=".35 .40 .48", rgb2=".45 .50 .58", width="128", height="128")
    ET.SubElement(asset, "material", name="review_floor", texture="review_grid", texrepeat="100 100", texuniform="true", reflectance="0", specular=".1")
    ET.SubElement(world, "geom", name="review_ground", type="plane", size="100 100 .01", material="review_floor", contype="0", conaffinity="0")
    ET.SubElement(world, "light", name="review_light", pos="0 -3 5", dir="0 0 -1", directional="true")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data, camera = mujoco.MjData(model), mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 2.7, -12, 135
    addresses = [int(model.jnt_qposadr[model.joint(name).id]) for name in joint_names]
    if len(addresses) != 23 or len(set(addresses)) != 23:
        raise ValueError("G1 关节名称映射无效")
    fd, temporary = tempfile.mkstemp(suffix=".mp4", dir=target.parent)
    os.close(fd)
    renderer, encoder = None, None
    try:
        renderer = mujoco.Renderer(model, height=480, width=640)
        with tempfile.TemporaryFile() as errors:
            encoder = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "640x480", "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
                "-crf", "23", "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", temporary],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            frames = max(1, math.ceil((len(poses) - 1) / fps * 30) + 1)
            for index in range(frames):
                time_s = index / 30
                pose = poses[min(int(time_s * fps + 1e-7), len(poses) - 1)]
                data.qpos[:] = model.qpos0
                data.qpos[:7], data.qpos[addresses] = pose[:7], pose[7:]
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                camera.lookat[:] = reference[min(int(time_s * reference_fps + 1e-7), len(reference) - 1), :3]
                camera.lookat[2] = 0.8
                renderer.update_scene(data, camera)
                encoder.stdin.write(renderer.render().tobytes())
            encoder.stdin.close()
            if encoder.wait(timeout=60):
                errors.seek(0)
                raise RuntimeError("视频编码失败：" + errors.read().decode(errors="replace")[-1500:])
        os.replace(temporary, target)
    finally:
        if renderer is not None:
            renderer.close()
        if encoder is not None and encoder.poll() is None:
            encoder.kill(); encoder.wait()
        Path(temporary).unlink(missing_ok=True)


def make_server(review: G1Review, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body, mime="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def local(self):
            return bool(re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::\d+)?", self.headers.get("Host", "")))

        def do_GET(self):
            if not self.local():
                self.reply(403, {"error": "仅支持本地访问或端口转发"}); return
            parts = urlsplit(self.path)
            path = parts.path
            try:
                if path in {"/", "/review.html", "/index.html"}:
                    self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif path == "/api/session":
                    self.reply(200, {"token": review.token})
                elif path == "/api/state":
                    self.reply(200, review.snapshot())
                elif path.startswith("/api/assets/"):
                    self.reply(200, review.detail(unquote(path.removeprefix("/api/assets/"))))
                elif path.startswith("/api/video/"):
                    fields = path.split("/")
                    if len(fields) != 7:
                        raise ValueError("无效视频路径")
                    self.serve_video(review.video(unquote(fields[3]), fields[4], fields[5]))
                elif path in {"/reviews.jsonl", "/issues.txt"}:
                    self.reply(200, review.export(issues=path == "/issues.txt").encode(), "text/plain; charset=utf-8")
                elif path == "/history.docx":
                    self.reply(200, (review.repo / "outputs/unitree_g1_skill_review_v1/unitree_g1_skill_audit.docx").read_bytes(),
                               "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                else:
                    self.reply(404, {"error": "无此页面"})
            except (KeyError, FileNotFoundError) as error:
                self.reply(404, {"error": str(error)})
            except (ValueError, TypeError, OSError, RuntimeError, yaml.YAMLError) as error:
                self.reply(409, {"error": str(error)})

        do_HEAD = do_GET

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (not self.local() or origin and urlsplit(origin).netloc != self.headers.get("Host") or
                    not secrets.compare_digest(self.headers.get("X-Review-Token", ""), review.token)):
                self.reply(403, {"error": "审核请求来源或会话无效"}); return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("请求长度无效")
                payload = json.loads(self.rfile.read(length))
                if urlsplit(self.path).path == "/api/refresh":
                    self.reply(200, review.refresh())
                elif urlsplit(self.path).path == "/api/audit":
                    self.reply(200, review.save(payload))
                else:
                    self.reply(404, {"error": "无此接口"})
            except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as error:
                self.reply(400, {"error": str(error)})

        def serve_video(self, path: Path):
            size = path.stat().st_size
            start, end = 0, size - 1
            request = self.headers.get("Range")
            if request:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", request)
                if not match or not any(match.groups()):
                    start = size
                elif not match[1]:
                    start = max(0, size - int(match[2]))
                else:
                    start = int(match[1]); end = min(end, int(match[2])) if match[2] else end
                if start > end or start >= size:
                    self.send_response(416); self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0"); self.end_headers(); return
            self.send_response(206 if request else 200)
            self.send_header("Content-Type", "video/mp4"); self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if request:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    block = stream.read(min(65536, remaining))
                    if not block:
                        break
                    try:
                        self.wfile.write(block)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    remaining -= len(block)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)

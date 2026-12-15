"""Zero-dependency Web UI for the CHOREO language-to-execution pipeline.

Pure Python standard library (http.server + threading). No gradio, no Flask,
no pip installs. Runs in any conda env that already has the project's own
dependencies (mujoco, torch, cv2, yaml).

Run from the repository root:

    python demo/app_lite.py

then open http://127.0.0.1:7860
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_CONFIG = Path("demo/app_config.yaml")
APP_OUTPUT_ROOT = Path("outputs/app")
LOG_CHAR_LIMIT = 40000
PORT = int(os.environ.get("CHOREO_APP_PORT", "7860"))

MODE_LLM = "llm"
MODE_MANUAL = "manual"

_runs: dict[str, "RunState"] = {}
_runs_lock = threading.Lock()


class RunState:
    def __init__(self, run_id: str, run_dir: Path) -> None:
        self.run_id = run_id
        self.run_dir = run_dir
        self.log = ""
        self.status = "pending"
        self.message = ""
        self.rows: list = []
        self.video_path: Path | None = None
        self.summary: dict = {}
        self.exit_code: int | None = None
        self._lock = threading.Lock()

    def append_log(self, text: str) -> None:
        with self._lock:
            self.log += text
            if len(self.log) > LOG_CHAR_LIMIT:
                self.log = self.log[-LOG_CHAR_LIMIT:]

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "run_id": self.run_id,
                "status": self.status,
                "message": self.message,
                "log": self.log,
                "rows": self.rows,
                "video_ready": bool(self.video_path and self.video_path.is_file()),
                "summary_status": self.summary.get("status"),
                "n_skills": len(self.summary.get("skills", [])),
                "n_ok": sum(
                    1 for s in self.summary.get("skills", [])
                    if s.get("execution_status") == "success"
                ),
                "exit_code": self.exit_code,
            }


def _load_demo_config() -> dict:
    import yaml

    return yaml.safe_load((REPO_ROOT / APP_CONFIG).read_text(encoding="utf-8"))


def _build_registry():
    from demo.demo import _apply_asset_overrides
    from task_plan.skill_registry import SkillRegistry

    demo = _load_demo_config()
    registry = SkillRegistry.from_yaml(str(REPO_ROOT / demo["skills_config"]))
    _apply_asset_overrides(
        registry, dict(demo.get("demo", {}).get("asset_overrides") or {})
    )
    return demo, registry


def _aliases(demo: dict) -> dict[str, str]:
    return {str(k).lower(): str(v) for k, v in dict(demo.get("demo", {}).get("aliases") or {}).items()}


def _parse_manual_skills(text: str, aliases: dict[str, str]) -> list[str]:
    tokens = [t for t in re.split(r"[\s,，、]+", str(text or "").strip()) if t]
    return [aliases.get(t.lower(), t) for t in tokens]


def _spec_row(index: int, action_id: str, status: str, registry) -> list:
    if registry.has(action_id):
        spec = registry.get(action_id)
        asset_id = spec.asset_id or "-"
        source_type = spec.source_type or "-"
        description = (spec.description or "").strip().replace("\n", " ")[:60]
    else:
        asset_id, source_type, description = "-", "-", ""
    return [index, action_id, status, asset_id, source_type, description]


def plan_actions(mode: str, instruction: str, manual_text: str) -> dict:
    demo, registry = _build_registry()
    aliases = _aliases(demo)

    if mode == MODE_LLM:
        text = str(instruction or "").strip()
        if not text:
            return {"error": "请输入自然语言指令。"}
        from task_plan.agent import TaskPlanAgent
        from task_plan.planner import RealLLMPlanner

        try:
            planner = RealLLMPlanner(
                model=None,
                api_key_env="ANTHROPIC_API_KEY",
                repo_root=REPO_ROOT,
                api_url=None,
            )
            plan = TaskPlanAgent(planner, registry).plan(text)
        except Exception as exc:
            return {
                "error": (
                    f"LLM 规划失败：{exc}\n\n"
                    "请检查 configs/local_llm_credentials.py 中的 API key/URL，"
                    "或切换到手动动作序列模式。"
                )
            }
        items = [
            (
                item.skill,
                "已生成" if item.status == "generated" else (
                    "就绪" if item.status == "ready" else f"缺失：{item.failure_reason}"
                ),
            )
            for item in plan.sequence
        ]
    else:
        skills = _parse_manual_skills(manual_text, aliases)
        if not skills:
            return {"error": "请输入动作序列（空格或逗号分隔，支持 demo 别名）。"}
        items = [
            (action_id, {"mainline": "就绪", "internal": "内部辅助", "pending": "待验证"}[registry.get(action_id).catalog_status]
             if registry.has(action_id) else "未注册 action_id")
            for action_id in skills
        ]

    skills = [action_id for action_id, _ in items]
    rows = [
        _spec_row(index, action_id, status, registry)
        for index, (action_id, status) in enumerate(items, 1)
    ]
    missing = [action_id for action_id, status in items if status not in {"就绪", "内部辅助", "已生成"}]
    md = (
        f"主线可规划动作：{len(registry.mainline_actions())} 个\n\n"
        f"**分解结果（{len(skills)} 个动作）**\n\n"
        + " → ".join(f"`{s}`" for s in skills)
        + (f"\n\n[警告] 以下动作不可执行：**{', '.join(missing)}**" if missing else "")
    )
    return {"rows": rows, "md": md, "skills": skills}


def _summary_rows(summary: dict) -> list:
    return [
        [
            skill.get("index"),
            skill.get("action_id"),
            skill.get("asset_id") or "-",
            skill.get("source_type") or "-",
            skill.get("selected_tracker") or "-",
            skill.get("execution_status") or "-",
            skill.get("failure_reason") or "",
        ]
        for skill in summary.get("skills", [])
    ]


def _run_worker(state: RunState, cmd: list[str]) -> None:
    state.status = "running"
    state.message = "执行中… MuJoCo/GMT 加载需要几十秒，请耐心等待。"
    state.append_log("$ " + " ".join(cmd) + "\n")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
    except Exception as exc:
        state.status = "error"
        state.message = f"无法启动执行进程：{exc}"
        return

    assert proc.stdout is not None
    for line in proc.stdout:
        state.append_log(line)
    exit_code = proc.wait()
    state.exit_code = exit_code

    summary_path = state.run_dir / "demo_summary.json"
    if exit_code != 0 or not summary_path.is_file():
        detail = ""
        for name in ("preflight_failure.json", "demo_failure.json"):
            failure = state.run_dir / name
            if failure.is_file():
                detail = "\n\n" + failure.read_text(encoding="utf-8")[:2000]
                break
        state.status = "error"
        state.message = f"执行失败（exit {exit_code}）。{detail}"
        return

    state.summary = json.loads(summary_path.read_text(encoding="utf-8"))
    state.rows = _summary_rows(state.summary)
    state.status = "rendering"
    state.message = "执行完成，正在渲染 Reference | Tracker 双画面视频…"

    try:
        from demo.render_split_screen import render_split_screen

        state.video_path = render_split_screen(state.run_dir)
    except Exception as exc:
        fallback = state.summary.get("continuous_video_path")
        if fallback and Path(fallback).is_file():
            state.video_path = Path(fallback)
            state.status = "done"
            state.message = f"双画面渲染失败（{exc}），已切换为 tracker 单视角视频。"
        else:
            state.status = "error"
            state.message = f"双画面渲染失败：{exc}"
        return

    n_skills = len(state.summary.get("skills", []))
    n_ok = sum(1 for s in state.summary.get("skills", []) if s.get("execution_status") == "success")
    state.status = "done"
    state.message = f"{state.summary.get('status','unknown')} · {n_ok}/{n_skills} 个动作成功。左侧参考轨迹，右侧 Tracker 追踪。"


def start_run(mode: str, instruction: str, manual_text: str, skills: list[str] | None) -> str:
    cmd = [
        sys.executable,
        "demo/demo.py",
        "--config",
        str(APP_CONFIG),
        "--headless",
        "--record",
    ]
    if skills:
        cmd += ["--skills", *skills]
    elif mode == MODE_LLM:
        text = str(instruction or "").strip()
        if not text:
            raise ValueError("请输入自然语言指令。")
        cmd += ["--instruction", text]
    else:
        demo = _load_demo_config()
        parsed = _parse_manual_skills(manual_text, _aliases(demo))
        if not parsed:
            raise ValueError("请输入动作序列。")
        cmd += ["--skills", *parsed]

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    cmd += ["--output-dir", str(APP_OUTPUT_ROOT / run_id)]

    state = RunState(run_id, REPO_ROOT / APP_OUTPUT_ROOT / run_id)
    with _runs_lock:
        _runs[run_id] = state
    worker = threading.Thread(target=_run_worker, args=(state, cmd), daemon=True)
    worker.start()
    return run_id


HTML_PATH = REPO_ROOT / "demo" / "app_lite.html"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/index.html":
            self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            return
        if self.path.startswith("/video/"):
            run_id = self.path[len("/video/"):].split("?")[0]
            with _runs_lock:
                state = _runs.get(run_id)
            if not state or not state.video_path or not state.video_path.is_file():
                self._send(404, b"not ready", "text/plain")
                return
            data = state.video_path.read_bytes()
            self._send(200, data, "video/mp4")
            return
        if self.path.startswith("/api/run/"):
            run_id = self.path[len("/api/run/"):]
            with _runs_lock:
                state = _runs.get(run_id)
            if not state:
                self._json(404, {"error": "run not found"})
                return
            self._json(200, state.snapshot())
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            self._json(400, {"error": "invalid json"})
            return

        if self.path == "/api/plan":
            result = plan_actions(
                str(payload.get("mode") or MODE_LLM),
                str(payload.get("instruction") or ""),
                str(payload.get("manual") or ""),
            )
            self._json(200, result)
            return

        if self.path == "/api/run":
            try:
                run_id = start_run(
                    str(payload.get("mode") or MODE_LLM),
                    str(payload.get("instruction") or ""),
                    str(payload.get("manual") or ""),
                    payload.get("skills"),
                )
            except Exception as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, {"run_id": run_id})
            return

        self._json(404, {"error": "not found"})


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"CHOREO app_lite running on http://127.0.0.1:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()

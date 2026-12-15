"""Web UI for the real CHOREO language-to-execution pipeline.

Run from the repository root:

    python demo/app.py

then open http://127.0.0.1:7860

The page shows, for one instruction:
  1. how the LLM TaskPlanAgent decomposes it into an action_id sequence,
  2. how each action matches a validated SkillMotion asset in the library,
  3. the real MuJoCo/GMT execution as a Reference | Tracker split-screen video.

Requires gradio (optional, not part of the frozen artifact environment):

    python -m pip install gradio
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_CONFIG = Path("demo/app_config.yaml")
APP_OUTPUT_ROOT = Path("outputs/app")
LOG_CHAR_LIMIT = 30000

try:
    import gradio as gr
except ImportError as exc:
    raise SystemExit(
        "Gradio is not installed in this environment. Install it first:\n"
        "  python -m pip install gradio\n"
        "then rerun: python demo/app.py"
    ) from exc

MODE_LLM = "自然语言指令（LLM 分解）"
MODE_MANUAL = "手动动作序列（跳过 LLM）"

PLAN_HEADERS = ["#", "action_id", "状态", "匹配资产 asset_id", "来源", "说明"]
RESULT_HEADERS = ["#", "action_id", "asset_id", "来源", "Tracker", "执行状态", "失败原因"]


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
    tokens = [token for token in re.split(r"[\s,，、]+", str(text or "").strip()) if token]
    return [aliases.get(token.lower(), token) for token in tokens]


def _spec_row(index: int, action_id: str, status: str, registry) -> list:
    if registry.has(action_id):
        spec = registry.get(action_id)
        asset_id = spec.asset_id or "-"
        source_type = spec.source_type or "-"
        description = (spec.description or "").strip().replace("\n", " ")[:60]
    else:
        asset_id, source_type, description = "-", "-", ""
    return [index, action_id, status, asset_id, source_type, description]


def plan_actions(mode: str, instruction: str, manual_text: str):
    """Decompose the instruction and match each action against the library."""
    demo, registry = _build_registry()
    aliases = _aliases(demo)
    raw_text = instruction if mode == MODE_LLM else manual_text

    if mode == MODE_LLM:
        text = str(instruction or "").strip()
        if not text:
            return [], "请输入自然语言指令。", None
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
            return [], (
                f"LLM 规划失败：{exc}\n\n"
                "请检查 `configs/local_llm_credentials.py` 中的 API key/URL，"
                "或切换到手动动作序列模式。"
            ), None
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
            return [], "请输入动作序列（空格或逗号分隔，支持 demo 别名）。", None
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
        + (f"\n\n[警告] 以下动作不可执行，执行阶段会失败：**{', '.join(missing)}**" if missing else "")
    )
    state = {"mode": mode, "text": raw_text, "skills": skills}
    return rows, md, state


def _summary_rows(summary: dict) -> list:
    rows = []
    for skill in summary.get("skills", []):
        rows.append([
            skill.get("index"),
            skill.get("action_id"),
            skill.get("asset_id") or "-",
            skill.get("source_type") or "-",
            skill.get("selected_tracker") or "-",
            skill.get("execution_status") or "-",
            skill.get("failure_reason") or "",
        ])
    return rows


def execute_pipeline(mode: str, instruction: str, manual_text: str, state: dict | None):
    """Run the real demo pipeline headless+record, then render both views."""
    raw_text = instruction if mode == MODE_LLM else manual_text
    cmd = [
        sys.executable,
        "demo/demo.py",
        "--config",
        str(APP_CONFIG),
        "--headless",
        "--record",
    ]
    reused = False
    if state and state.get("mode") == mode and state.get("text") == raw_text and state.get("skills"):
        cmd += ["--skills", *state["skills"]]
        reused = True
    elif mode == MODE_LLM:
        text = str(instruction or "").strip()
        if not text:
            yield "", None, None, "请输入自然语言指令。"
            return
        cmd += ["--instruction", text]
    else:
        demo = _load_demo_config()
        skills = _parse_manual_skills(manual_text, _aliases(demo))
        if not skills:
            yield "", None, None, "请输入动作序列。"
            return
        cmd += ["--skills", *skills]

    run_dir = APP_OUTPUT_ROOT / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    cmd += ["--output-dir", str(run_dir)]
    abs_run_dir = REPO_ROOT / run_dir

    note = "（使用上方分解结果执行）" if reused else ""
    log = f"$ {' '.join(cmd)}\n{note}\n"
    yield log, None, None, f"[执行中]{note} MuJoCo 和所选 Tracker 加载需要几十秒，请耐心等待…"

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
        yield log, None, None, f"[错误] 无法启动执行进程：{exc}"
        return

    assert proc.stdout is not None
    for line in proc.stdout:
        log += line
        if len(log) > LOG_CHAR_LIMIT:
            log = log[-LOG_CHAR_LIMIT:]
        yield log, None, None, "[执行中] 日志实时更新…"
    exit_code = proc.wait()

    summary_path = abs_run_dir / "demo_summary.json"
    if exit_code != 0 or not summary_path.is_file():
        detail = ""
        for name in ("preflight_failure.json", "demo_failure.json"):
            failure = abs_run_dir / name
            if failure.is_file():
                detail = f"\n\n```json\n{failure.read_text(encoding='utf-8')[:2000]}\n```"
                break
        yield log, None, None, (
            f"[失败] 执行退出码 {exit_code}。输出目录：`{abs_run_dir}`{detail}"
        )
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = _summary_rows(summary)
    yield log, rows, None, "[渲染中] 执行完成，正在渲染 Reference | Tracker 双画面视频…"

    from demo.render_split_screen import render_split_screen

    try:
        video_path = render_split_screen(abs_run_dir)
    except Exception as exc:
        fallback = summary.get("continuous_video_path")
        yield log, rows, (str(fallback) if fallback else None), (
            f"[警告] 双画面渲染失败：{exc}（下方为 tracker 单视角视频，若存在）"
        )
        return

    status = summary.get("status", "unknown")
    n_skills = len(summary.get("skills", []))
    n_ok = sum(1 for s in summary.get("skills", []) if s.get("execution_status") == "success")
    yield log, rows, str(video_path), (
        f"**{status}** · {n_ok}/{n_skills} 个动作成功\n\n"
        f"输出目录：`{abs_run_dir}`\n\n"
        f"左侧为参考轨迹（SkillMotion），右侧为 GMT Tracker 实际追踪效果。"
    )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="CHOREO · 语言到动作执行台") as app:
        gr.Markdown(
            "# CHOREO · 语言到动作执行台\n"
            "输入自然语言指令 → LLM 分解为动作序列 → 动作库匹配 SkillMotion "
            "→ 自适应过渡 → 冻结 GMT Tracker 驱动 Unitree G1 (MuJoCo)。\n\n"
            "**步骤：先点 ① 分解动作查看规划与匹配，再点 ② 执行查看双画面视频。**"
        )
        with gr.Row():
            with gr.Column(scale=1):
                mode = gr.Radio(
                    [MODE_LLM, MODE_MANUAL],
                    value=MODE_LLM,
                    label="输入模式",
                )
                instruction = gr.Textbox(
                    label="自然语言指令",
                    lines=3,
                    placeholder="例如：向前走，做马步，右转，踢腿，挥手",
                )
                manual = gr.Textbox(
                    label="动作序列（空格/逗号分隔，支持别名）",
                    lines=2,
                    placeholder="walk_forward horse_squat turn_right kick wave",
                    visible=False,
                )
                with gr.Row():
                    plan_btn = gr.Button("① 分解动作", variant="secondary")
                    run_btn = gr.Button("② 执行动作序列", variant="primary")
                status_md = gr.Markdown()
                log_box = gr.Textbox(
                    label="运行日志",
                    lines=16,
                    max_lines=22,
                    interactive=False,
                )
            with gr.Column(scale=1):
                plan_md = gr.Markdown()
                plan_df = gr.Dataframe(
                    headers=PLAN_HEADERS,
                    interactive=False,
                    label="动作分解与动作库匹配",
                    wrap=True,
                )
                video = gr.Video(
                    label="Reference 轨迹 ｜ Tracker 追踪",
                    format="mp4",
                )
                result_df = gr.Dataframe(
                    headers=RESULT_HEADERS,
                    interactive=False,
                    label="执行结果",
                    wrap=True,
                )
        state = gr.State(None)

        gr.Examples(
            examples=[
                ["Walk forward, perform a horse squat, turn right, kick, and wave."],
                ["向前走，做马步，然后挥手"],
                ["walk forward and kick"],
            ],
            inputs=instruction,
        )

        mode.change(
            fn=lambda m: (
                gr.update(visible=m == MODE_LLM),
                gr.update(visible=m == MODE_MANUAL),
            ),
            inputs=mode,
            outputs=[instruction, manual],
        )
        plan_btn.click(
            fn=plan_actions,
            inputs=[mode, instruction, manual],
            outputs=[plan_df, plan_md, state],
        )
        run_btn.click(
            fn=execute_pipeline,
            inputs=[mode, instruction, manual, state],
            outputs=[log_box, result_df, video, status_md],
        )
    return app


if __name__ == "__main__":
    build_app().queue().launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("CHOREO_APP_PORT", "7860")),
        inbrowser=True,
    )

# CHOREO 代码框架整理建议

## 当前目标

CHOREO 的运行时应该只消费 `SkillMotion`。RL 和 diffusion 不应该作为
runtime loop 里直接追踪的第二条路径，而应该作为 motion generator：

```text
任务请求某个 skill
-> 检查 skillmotion_library 是否已有可执行 SkillMotion
-> 如果存在，直接执行
-> 如果不存在，调用合适的 generator
   -> RL rollout / diffusion / qpos import / future teleop
-> generator 输出 SkillMotion 并写回 skillmotion_library
-> runtime 重新加载 SkillMotion 并执行
```

这次已完成第一步：旧 Registry runtime path 已去掉，runtime 只走
`skillmotion_library`。

## 建议目录职责

```text
task_plan/
  skill_plan.py              # 只解析 task sequence
  skill_registry.py          # 建议后续改名为 skill_catalog.py；当前负责 skill -> library_entry

middle_architecture/
  skill_motion.py            # SkillMotion schema / loader / library adapter
  motion_resolver.py         # runtime 前检查 library entry，缺失时给 generator/import 提示
  harness_orchestrator.py    # sequence execution; 只从 SkillMotionLibraryAdapter 取 motion
  matcher.py                 # entry matching / pose search
  transition_builder.py      # transition reference construction
  transition_planner.py      # runtime transition decision
  execution_monitor.py       # log-only / recovery event detection
  recovery_manager.py        # recovery recommendation / gated insertion
  source_adapters/
    qpos_clip.py             # 旧 qpos/pkl -> SkillMotion 离线导入
    rl_policy_rollout.py     # RL rollout recording -> SkillMotion
    diffusion_motion.py      # diffusion raw output -> SkillMotion
    humanml3d_retarget.py    # HumanML3D upper-body retarget MVP

low_level_execution/
  gmt_tracking_runner.py     # GMT backend runner
  tracker_adapter.py         # canonical tracker wrapper

configs/
  harness.yaml               # runtime config
  skills.yaml                # 默认 runtime skill table，只写 library_entry
  skills_*_demo.yaml         # demo-specific runtime skill table
  transitions*.yaml          # transition graph
  sequences/*.yaml           # task sequence
  sources/*.yaml             # generator/import source configs
  trackers/*.yaml            # tracker spec

skillmotion_library/
  <skill_name>/              # runtime executable motion cache/library

scripts/
  run_harness_sequence.py    # runtime entrypoint
  convert_qpos_clips_to_skillmotion.py
  rollout_rl_policy_to_skillmotion.py
  diffusion/generate_mdm_motion.py
  validation/
```

## 已删除或降级的旧代码

- 已删除 `scripts/compare_registry_vs_skillmotion.py`。
- 已删除 `scripts/validation/validate_skillmotion_pipeline_parity.py`。
- 已删除静态网页 / GitHub Pages 代码：`index.html`、`.nojekyll`、
  `site/` 下的页面资源、`.github/workflows/pages.yml`。
- `scripts/run_harness_sequence.py --motion-source registry` 已被拒绝。
- `configs/skills.yaml` 不再包含 `motion_file`，只保留 runtime
  `library_entry`。
- 旧 qpos/pkl 资产没有删除，转移到
  `configs/sources/qpos_clip_import.yaml` 作为离线导入源。

## 还应继续清理的内容

- `Prompt.md`、`Plan.md`、`Implement.md` 里还有“保留旧 registry”的历史约束。
  建议移动到 `archive/` 或重写为 SkillMotion-only 当前计划。
- `CHOREO_Project_Summary.md` 和 `CHOREO_Project_Summary_zh.md` 中仍有旧
  A/B 叙述，建议重生成为 SkillMotion-only 架构说明。
- `outputs/choreo_ab/` 是旧 A/B 输出，建议只作为历史验证证据归档，不再作为
  当前 validation gate。
- `scripts/validation/validate_*` 中一些很老的局部测试仍使用 `motion_file`
  mock。若这些测试不在当前 suite 中，建议归档或改成 SkillMotion mock。

## 下一步应该新增的核心模块

已新增 resolver 层，不把 generator 调用塞进 orchestrator：

```text
middle_architecture/motion_resolver.py
```

职责：

- 输入：`skill_name`、task context、skill catalog、library root。
- 先检查 `skillmotion_library/<library_entry>/metadata.yaml`。
- 如果存在且 schema / tracker audit 可用，返回 `library_entry`。
- 如果不存在，根据 source config 给出 generator/import 提示：
  - stabilization / safe stand -> RL rollout source。
  - text / gesture / upper-body action -> diffusion source。
  - legacy qpos asset -> qpos import source。
- generator 必须离线输出 SkillMotion，不能直接把 raw output 送进 tracker。
- 生成失败必须显式报 blocked，不能伪造 SkillMotion。

这样 orchestrator 仍然保持简单：

```text
skill_plan -> motion_resolver.ensure_skillmotion(skill)
           -> SkillMotionLibraryAdapter.load_for_skill(skill)
           -> TrackerAdapter.track(...)
```

当前实现先做 fail-fast 检查和清晰错误提示；真正的自动生成可在下一步通过
`--generate-missing` 或独立 prepare 命令实现，仍然不要放进 tracker loop。

## 当前验证命令

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source registry
```

预期：

- 前三个命令通过。
- `--motion-source registry` 失败，argparse exit 2，这是预期结果。

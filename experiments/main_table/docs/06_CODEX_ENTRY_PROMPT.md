# Codex Entry Prompt

Copy this text into Codex:

```text
在本地项目 G:\Code\Python\HumaSkill 中完成 Table 1 主表实验。

开始前依次阅读：

1. AGENTS.md
2. experiments/main_table/docs/00_TASK_OVERVIEW.md
3. experiments/main_table/docs/01_BENCHMARK_SPEC.md
4. experiments/main_table/docs/02_BASELINE_SETUP.md
5. experiments/main_table/docs/03_EXECUTION_AND_GPU.md
6. experiments/main_table/docs/04_METRICS_AND_RESULTS.md
7. experiments/main_table/docs/05_ACCEPTANCE_CHECKLIST.md
8. experiments/main_table/progress.md

严格按照文档定义的 Phase 顺序执行。

当前从 progress.md 标记的阶段继续。首次运行从 Phase 1 开始：

1. 审计现有 CHOREO 代码、正式执行入口、日志、指标和当前动作库扩展任务。
2. 保持动作库扩展任务运行。
3. 创建主表 benchmark 的目录、schema、配置与统一 method adapter 接口。
4. 创建或更新 progress.md 与 progress.json。
5. 运行当前阶段的最小验证。
6. 验证通过后继续下一阶段。

每完成一个阶段，更新进度文件，记录修改文件、执行命令、验证结果、资源使用和阻塞项。随后重新阅读下一阶段对应文档并继续执行，直到全部验收项完成。

CHOREO 使用当前本地工作区。Baseline 通过网络查找并下载官方代码、checkpoint 与必要资产到 external_baselines。实验代码和结果写入 experiments/main_table 与 scripts/benchmarks。

保持 Source Adapter、动作库扩展、SkillMotion、Runtime、Transition Planner 和 GMT Tracker 的现有功能。gold action IDs 仅进入独立 evaluator。测试阶段所有模型、生成器、控制器和 Tracker 保持冻结。

允许 GPU 并行。先通过 smoke test 测量每个方法峰值显存，再根据剩余显存安排有限并发。动作库扩展任务具有资源优先级。

全程跳过 git commit、git push、git pull 和 git staging。

完成后仅在对话框中汇报文档要求的最终结果。
```

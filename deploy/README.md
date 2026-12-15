# G1 SDK2 独立部署示例

本目录是独立的 Unitree G1 SDK2 部署工程示例，包含 SDK2 实际发送入口。它不是论文 §4.6 /
表 S14 真机实验（45/45）的复现入口：论文报告的 45 次真机试验无法用本发布复现，仓库中也没有
该实验的执行包、日志或视频。

- `run` 只执行控制开始前已固定的参考时间线。衔接段必须已包含在执行包中；运行中不根据真机
  实测状态生成衔接，只做一次整体 yaw 对齐和进入姿态检查。
- 控制器允许沿执行包中显式列出的路由逐段切换 Tracker；论文每条指令只使用式 (2) 选出的一个
  Tracker。
- 部署注册表列出 6 个 Tracker，真机策略适配器只有 `gmt_g1` 与 `sonic_g1` 两个（GMT 不属于式 (2)
  的 8 个 Tracker）。按冻结的 group-0 分配，式 (2) 为表 S14 的 9 条指令中的 7 条分配了 MimicLite
  或 HoloMotion，本目录无法运行它们。缺少真机适配器的 Tracker 会在启动发送进程前明确拒绝。
- 本发布不含任何 Tracker 权重，也不含本目录的本机安装、运行记录或导出包（`.venv/`、`vendor/`、
  `artifacts/`）。
- 软件验证与物理验收分开：仓库中没有本目录驱动真机的运行记录，不能标记为已完成真机验收。
  `configs/g1_29dof.yaml` 是不能直接驱动电机的待填写模板。

开发时验证过的软件运行环境为 Linux x86_64（本次发布整理未重新验证）；原生 Windows x64 现有安装和运行入口，仍需在
目标 Windows 电脑完成依赖构建、网卡通信、时序和故障退出验证，不视为真机验收。
机型范围是 29 自由度 G1、三轴腰部可控、串联 PR 模式、50 Hz 策略和 500 Hz
SDK 指令刷新。输入是 CHOREO 完成资产解析和衔接规划后的有限参考时间线。运行时
不调用 LLM，不做仿真 reset，也不做依赖世界坐标状态估计的在线重新规划。

## 维护入口与代码结构

统一命令入口是 `deploy/python -m deploy <command>`。运行
`deploy/python -m deploy tracker-status` 可查看部署注册表中 6 个 Tracker 的仿真集成准入和真机适配状态。
`deploy/*.py` 是维护源码；`artifacts/` 是本地日志、验证报告和导出包的位置，不随发布提供。
修改源码后用 `export` 生成新包，不直接修改旧导出包。`.venv/`、`vendor/` 是安装脚本生成的本机
安装目录，不随发布提供。

| 职责 | 文件 |
|---|---|
| 命令分发 | `__main__.py` → `cli.py` |
| 配置、Tracker 目录、频率与固定版本 | `config.py`、`catalog.py`、`contracts.py` |
| 参考转换与部署包导出 | `bundle.py`、`reference.py`、`package.py` |
| 冻结策略与多 Tracker 状态机 | `policies.py`、`sonic_contract.py`、`controller.py` |
| 真机执行及独立发送进程 | `runner.py`、`transport.py` |
| SDK2 接口、状态和指令约束 | `unitree.py`、`types.py`、`joints.py`、`safety.py` |
| 检查、采集与记录 | `audit.py`、`diagnostics.py`、`io.py` |

`config.py` 统一验证静态配置和真机配置；`diagnostics.py` 汇总记录检查、状态采集、
策略诊断与 SDK 回环检查。SDK2 对象仅在显式调用时创建。模块依赖和数据流见
[ARCHITECTURE.md](ARCHITECTURE.md)。

## 从哪里运行

`deploy/python` 调用 `deploy/.venv` 中的解释器，该环境不随发布提供，需先运行下文的安装脚本建立。
之后统一使用：

```bash
deploy/python -m deploy --help
deploy/python -m deploy check
deploy/python -m unittest discover -s deploy/tests -v
```

目标电脑使用新的部署目录，运行 `bash deploy/install.sh`。需要 Python >=3.10、
C/C++ 编译工具、CMake、Git 和安装依赖所需的网络。脚本固定 SDK、CycloneDDS、
Torch/ONNX Runtime 版本，仅写入该目录的 `.venv` 和 `vendor`。不复用旧实验环境。
开发时实测环境为 Linux x86_64 / Python 3.11；其他目标架构仍需在目标机验证依赖和时延。

### 原生 Windows x64 目标机

在全新的导出包中，用 PowerShell 运行 `deploy/install.ps1`。需要 Python 3.11 x64
（`py -3.11`）、Git、CMake 3.16+、Visual Studio 2022 C++ 构建工具与 Windows SDK、网络。
脚本从固定提交构建 CycloneDDS 0.10.2，并编译与固定 SDK CRC 合同逐值核对的
原生 DLL，再在独立 `.venv` 安装固定 SDK 和模型依赖。缺少该 DLL 时 Windows
通信入口直接拒绝启动。
当前 Windows PyPI 二进制源没有该固定 CycloneDDS 版本的 CPython 3.11 wheel，
所以不能跳过源码构建；安装失败时保留失败输出并停止。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\install.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\python.ps1 -m deploy check
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\python.ps1 -m deploy validate-sdk --protocol real_robot_deploy_v1 --output-dir .\sdk-loopback-1
```

`Get-NetAdapter` 找到连接 G1 的网卡名称，填入机器专用配置的 `hardware.interface`，
并用该名称做 `capture-state`。Windows 的 SDK 回环检查使用 domain 222 和唯一诊断
topic，自动选择网卡，不发布 `rt/lowcmd`；状态采集只订阅 `rt/lowstate`。
官方 SDK 在 Windows 默认使用 Python CRC 回退；本部署入口接入安装时生成的原生 DLL。
本机源码合同检查与固定 SDK 一致，不代表目标 Windows 满足 2 ms 发送周期；
必须在目标机核查实际时序和退出过程。
目标机还必须完成下文的机型标定、遥控停止、支撑和执行参考核验，才能进入 `run`。
目前尚未有 Windows 真机物理验收证据。

普通 SDK wheel 漏带 CRC 动态库，安装脚本因此使用固定 commit 的 editable 源码。
不要仅执行 `pip install unitree_sdk2py` 后就假定通信已经可用。

## 搬到机载电脑

```bash
deploy/python -m deploy export --output-dir /YOUR/NEW/choreo-g1-package
```

该命令复制部署代码、所需 runtime Python 代码、配置中选定的 checkpoint、原生观测配置、
协议与许可证，生成 `package_sha256.json`。本发布不含任何 Tracker 权重：checkpoint 需先按
`configs/trackers/*.yaml` 记录的路径和 SHA-256 从各官方来源自行获取。模型以实际文件复制，
不保留指向本机其他目录的软链接。完整 6 Tracker 目录快照保留在 `provenance/tracker_catalog.json`；
模拟器路径和旧解释器路径从**部署副本**移除，所配置 profile 原样保留在
`provenance/source_profiles.json`。已准备好的执行包可用 `--bundle PATH/bundle.json`
一并复制。复制整个输出目录到目标机，进入该目录后安装和检查。

## 准备执行参考

`prepare` 只接收上游离线生成、已含全部衔接段的参考，例如仿真运行中由 orchestrator 的
`_save_reference_frames` 导出的段；这些衔接基于该次仿真运行的状态，而非真机实测状态。
部署入口不直接拼接动作库中的原始 clips，也不提供在电机运行期间输入任意文本并在线重新规划的入口。
生成参考所需的动作资产中，源自 AMASS、LAFAN1、GMT 动作库及其他受限/GPL 来源的 2,967 个资产的轨迹不随发布提供，
需先按根目录 README 重建。

1. 保存任务计划 JSON，以及各段 `reference_frames.npz`。现有 orchestrator 的
   `_save_reference_frames` 已导出这种格式；也可在上层完成规划后直接保存同结构。
2. 复制 `configs/recipe.example.yaml`，填写计划文件及 SHA256、每段实际 action_id、
   asset_id、tracker_id 和参考哈希。transition/bridge 也必须作为有序段保留。
   同一资产重复使用时分配不同 segment_id。提供明确的 29 维参考默认值补足手腕。
3. 所有 Tracker 切换列入 `routes` 中的精确有向资产对。该列表只是本次调试要执行的
   路由，不代表已经通过物理验收，不自动导入仿真候选 allowlist。
4. 第一段必须能从现场已支撑的准备姿态进入；末段至少包含 1 秒稳定站立参考。
   不自动插入未经验证的站起、姿态跳变或跨动作接缝。

```bash
deploy/python -m deploy prepare \
  --recipe /YOUR/recipe.yaml --output-dir /YOUR/NEW/prepared-task
```

canonical 输入：fps、root_pos[N,3]、root_rot[N,4] **xyzw**、dof_pos[N,23] GMT 序。
`prepare` 重采样至 50 Hz，复制计划文件并固定所有哈希。
执行包可以保留部署注册表中 6 个 Tracker 的逐段身份，但 `run` 只接受本机配置中已有原生适配器
的 Tracker，即 GMT/SONIC。OpenTrack、TWIST2、HACT、HoloMotion 没有真机适配器，在发送进程启动前
即被拒绝；TWIST2 的冻结策略还需要 100 Hz，当前 50 Hz 真机循环不能直接执行。MimicLite、
ProtoMotions GTP、Humanoid-GPT 不在部署注册表中，配置和执行包加载时即被拒绝。
`sequences`/`run-sequences` 依赖未随发布提供的旧 130 条仿真序列库，不是表 S14 的指令集。
也支持 `format: prepared_g1_29`：fps=50、root_pos、root_quat_wxyz、joint_pos[N,29]、
joint_names、end_behavior=hold、可选 joint_vel。拒绝 pickle、缺关节和未知顺序。

## 填写真机配置

复制 `configs/g1_29dof.yaml` 为独立机型配置，设置 `mode: hardware`。
必须用实际机器人信息填写：

- 型号 `g1_29dof_unlocked_waist`、序列号、固件、SDK commit、网卡、DDS domain；
- 验证过的关节映射、IMU wxyz/body gyro；29 维位置上下界、力矩和增益上限；
- 启动保持 kp/kd、故障 stop_kd、增益爬升时间、状态/指令超时、温度与进入姿态容差；
- 遥控器 arm/deadman/stop mask，以及真实的遥控停止、失联退出和参数核验记录。

模板不自动填写“已验证”。`safety` 和 wrist gains 的现有数值也只是离线模板，需与
实际硬件核对。SDK commit 使用安装脚本固定的
`814556d15970dd2ecf1c9984e845ca02ab07e206`；更换 SDK 必须重新做接口验证。

遥控按键位见 [NATIVE_CONTRACT.md](NATIVE_CONTRACT.md)。例如 L1+start 的 mask 是
`(1<<1)|(1<<2)=6`，R1 是 1，B 是 512；这些只是解码示例，不是厂商硬件急停配置。
软件启动要求先释放启动组合键，再保持 deadman 并按下启动键；释放 deadman 或按
stop 后锁定退出，不能在同一进程中重新启动。

## 先在目标机检查

```bash
deploy/python -m deploy check --config /YOUR/g1.yaml \
  --output /YOUR/NEW/preflight.json

deploy/python -m deploy validate-policy --config /YOUR/g1.yaml \
  --protocol real_robot_deploy_v1 --frames 100 \
  --output-dir /YOUR/NEW/policy-check

deploy/python -m deploy validate-sdk --protocol real_robot_deploy_v1 \
  --output-dir /YOUR/NEW/sdk-loopback
```

`check` 不打开 DDS、不加载策略；`configuration_ready` 是配置/资源检查结果，
`hardware_ready` 不会因静态检查自动置为 true。
`validate-policy` 使用真实冻结模型和合成输入，无机器人连接；检查有限输出及 20 ms
推理 deadline，不能用于评判动作稳定性。
`validate-sdk` 固定 `lo`/domain 222/独立随机诊断 topic，不写 `rt/lowcmd`。

只读采集机器人数据：

```bash
deploy/python -m deploy capture-state --interface YOUR_ROBOT_NIC \
  --domain-id 0 --seconds 10 --output-dir /YOUR/NEW/state-capture

deploy/python -m deploy inspect-recording /YOUR/state-capture/states.jsonl \
  --config /YOUR/g1.yaml
```

## 现场执行入口

以下命令会在现场遥控启动后接管控制并发布电机指令，适用于有支撑和操作者在场的
初次调试。没有自动重启服务；每次使用新输出目录。

```bash
deploy/python -m deploy run \
  --protocol real_robot_deploy_v1 \
  --config /YOUR/g1.yaml \
  --bundle /YOUR/prepared-task/bundle.json \
  --output-dir /YOUR/NEW/robot-run
```

执行顺序：校验配置/参考/checkpoint → 加载并预热冻结模型 → 等待遥控启动 →
确认并释放高层运动服务 → 从实测姿态缓慢增加保持增益 → 检查进入姿态 →
整体对齐参考 yaw → 20 帧实测状态/已发送指令历史 → 逐段策略控制 → 退出阻尼。
不会自动把机器人移动到参考初始姿态；姿态不匹配会退出，现场需先用已有流程完成准备。

SDK 发送进程与策略进程分离。它独立检查接收时间、tick、温度、模式、遥控、指令
heartbeat、关节边界、增益和估计 PD 力矩。父进程崩溃/推理卡住时，发送端仍按超时
进入 kp=0 的配置阻尼，持续指定时长后退出；策略错误不会回退到 GMT。结束后的
阻尼不是自平衡站立，现场支撑和已验证的固件失联行为仍然必要。主机/发送进程本身
卡死时，软件 watchdog 无法替代物理停止通道。主机文件锁防止本程序重复启动，不能
阻止另一台机器同时发布 DDS 指令。遥控失联行为需在实际固件上核对。

日志：preflight/config/bundle/summary JSON、50 Hz 控制状态与候选指令、发送端
抽样记录、退出阻尼记录。500 Hz 期间保持上一条有效命令，日志不声称逐包捕获 DDS。
故障记录不删除；不生成或修改论文 benchmark 结果。

## 验证状态与剩余现场工作

据开发记录，开发机曾完成真实模型 CPU 推理、SDK CRC/序列化、回环通信、切换状态机及父进程
停止更新时的独立 watchdog 测试。这些结果（原 `artifacts/live-software-20260924/`）不随发布提供，
本次发布整理也未重新运行；`deploy/tests/` 中的单元测试随发布提供。

仍需实际 G1 型号/固件/机载系统和标定数据、真实执行参考包、目标机时延检查、支撑
条件下单 Tracker 动作验证，以及每条多 Tracker 切换的现场验证。没有这些信息，代码
会拒绝进入 live，不能将本次交付描述为“已在用户真机上跑通”。

部署边界另见 [agent.md 第 4 节「真机边界与进度」](../agent.md)。历史 benchmark 和
`execution_runtime` 的算法行为未因本目录修改。原生接口依据与部署观测修正在
[NATIVE_CONTRACT.md](NATIVE_CONTRACT.md)。

# 部署代码维护边界

## 调用主线

```text
python -m deploy → cli.main(argv)
  tracker-status   → catalog.tracker_status
  check            → audit.preflight
  prepare          → bundle.prepare
  export           → package.export_package
  inspect-recording / capture-state / validate-policy / validate-sdk
                   → diagnostics
  run              → runner.run
                       ├─ policies.load_policies / warm_models
                       ├─ controller.PolicyController
                       └─ transport.Writer（独立进程）
                            ├─ safety.CommandGuard
                            └─ unitree.SDKTransport
```

CLI 只负责参数、分发和退出码；诊断代码不通过 runner 加载策略。`policies.py`
负责冻结模型的加载、离线预热和单步推理。`unitree.py` 集中处理 SDK revision、
状态解码、CRC、遥控字节、控制权和 DDS 对象；`transport.py` 负责共享内存、
发送循环、watchdog 和停止过程。

## 配置与数据

- `contracts.py`：部署协议、六个项目 Tracker、两个现有真机适配器、控制频率及 SDK/CycloneDDS 固定版本。
  无第三方依赖，安装脚本和 Python 代码共用同一份版本号。
- `catalog.py`：读取六个冻结项目 profile 与受限仿真路由，只读显示项目注册、
  仿真集成启用及真机适配情况；导出包保存目录快照。
- `config.py`：路径解析、文件哈希、profile 加载、真机配置验证和阻塞项报告。
- `safety.py`：只消费配置中的数值并检查状态/指令，不读取配置文件。
- `types.py`：实测 `SensorState` 和候选 `JointCommand`；状态记录统一通过
  `SensorState.from_record` 解码。
- `bundle.json`：保存任务计划引用、参考哈希、逐段 Tracker/资产身份和精确有向路由。
  `runner` 将 `routes` 显式传给 `PolicyController`，不改写 `offline_routes`。
  后者仅保留给原有离线调用；`ShadowController` 是同一控制器类的兼容名称。
- `io.write_json`：UTF-8、拒绝 NaN/Infinity、独占创建。已有报告不会被覆盖。

## 目录与生成物

`configs/` 的机型模板与动作配方是用户输入。导出时只携带显式指定的机型配置和
动作配方模板，不扫描复制其他私有机型配置。源码和模型被复制至新目录并计算哈希；
`.venv/`、`vendor/`、`artifacts/`、缓存和软链接目录不进入源码扫描。

`artifacts/` 内旧包/失败日志保留用于追溯，不作为新的源码入口。每次交付用当前
源码重新执行 `export`。安装脚本在目标电脑新建环境，不复制服务器上的虚拟环境。
Linux 使用 `install.sh`/`python`；原生 Windows x64 使用 `install.ps1`/`python.ps1`。
Windows 的固定 CycloneDDS 和原生 CRC DLL 需在目标机源码构建，`transport` 用系统文件锁；
目标机实际通信和 500 Hz 时序尚需现场验证。

## 验证与范围

```bash
deploy/python -m unittest discover -s deploy/tests -v
deploy/python -m deploy check
```

`test_deploy.py` 覆盖观测、映射及切换门；`test_live.py` 覆盖 SDK 序列化、独立进程
超时和使用测试输入的完整执行；`test_interfaces.py` 覆盖 CLI、配置错误、模块导入
边界及打包排除规则。测试替身只在 tests 内使用，不作为 CLI 后端。

真机运行仅对执行包实际用到的 Tracker 加载原生策略；未实现者在创建发送进程前拒绝。
此次收束保留 GMT/SONIC 数学、频率、切换门和故障退出语义。实际模型推理检查和
SDK 回环检查仍需显式命令；真机物理验收仍需真实机型参数和现场测试。`agent.md`
第 11 节是该部署工作的协议边界，论文实验代码和冻结 profile 不在本目录修改。

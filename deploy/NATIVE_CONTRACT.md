# 原生接口核对记录

本记录固定到实际阅读的官方源代码；现有 `execution_runtime/tracker/worker.py`
及论文 tracker profile 不改动。

## SONIC

源仓库：<https://github.com/NVlabs/GR00T-WholeBodyControl>

固定 revision：`4141c34280abb67c82e115342a8720f4a83d750d`。

核对路径：

- `gear_sonic_deploy/policy/release/observation_config.yaml`
- `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp`
- `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp`
- `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/gamepad.hpp`

原生 `InitializeEncoder` 按 YAML 顺序保留所有 enabled 字段的偏移；
`GatherEncoderObservations` 每次清零，只填写当前模式 required 字段。
G1 mode_id=0；`encoder_mode_4` 是数值 mode id 加三个零，不是 one-hot。

| G1 模式字段 | 零基偏移 | 宽度 |
|---|---:|---:|
| mode | 0 | 4 |
| 10 帧 joint position，步长 5，IsaacLab 序 | 4 | 290 |
| 10 帧 joint velocity，步长 5，IsaacLab 序 | 294 | 290 |
| 10 帧相对 root orientation | 601 | 60 |

其余维度为零，包括 root height/current orientation/lower body/VR/SMPL/wrist。
未来 orientation 使用实测完整机身姿态的逆乘已对齐的参考姿态，旋转矩阵前两列按
行展平为六维。启动时整体对齐一次 yaw，后续段保留相对转向，不能每切一段重置。

原生 StateLogger 在策略推理前记录上一拍 action；decoder 以 oldest-first 顺序拼接
64 token + gyro30 + q290 + dq290 + action290 + gravity30 = 994。
推理后只更新 `last_action`，不能覆写刚记录的历史帧。部署参考可携带显式 joint_vel；
canonical 导出不含速度时，在重采样至 50 Hz 后用数值梯度生成，并写进准备好的 NPZ。
这些测试验证数学和字段合同，没有宣称 Python 程序通过了全套原生真机回归。

## SDK2

固定 revision：`814556d15970dd2ecf1c9984e845ca02ab07e206`。

接口依据：

- [G1 low level example](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/example/g1/low_level/g1_low_level_example.py)
- [MotionSwitcherClient](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/comm/motion_switcher/motion_switcher_client.py)

`CheckMode()` 返回 `(code, result)`；`ReleaseMode()` 返回 `(code, None)`。
只有成功释放且再次查询确认无活动高层服务后才写低层指令。这个 SDK 的普通 wheel
遗漏 CRC 动态库，因此安装脚本使用固定 commit 的 editable checkout，并在运行前
检查 commit 及 tracked source 是否改动。CycloneDDS C 库固定到 0.10.2 commit
`9995905bce6c4cf9f740d6438bbf7fcfd1c83dfd`，只安装在 deploy/vendor。

29 个串联 PR 电机写入 LowCmd 的前 29 个 slot，其余 6 个关闭；每次复制 LowState
的 mode_machine，dq/tau=0，设置 q/kp/kd 后计算官方 CRC。IMU wxyz、body gyro。

遥控器 40 字节：bytes 2/3 为小端 uint16 按键。位编号：
R1=0，L1=1，start=2，select=3，R2=4，L2=5，F1=6，F2=7，
A=8，B=9，X=10，Y=11，上=12，右=13，下=14，左=15。
软件 mask 由现场配置给出，不把某个组合键描述为厂商硬件急停。

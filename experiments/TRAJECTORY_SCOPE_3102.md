# CHOREO 实验轨迹统一口径：3,102 条

从 2026-10-31 起，新实验及其轨迹数量统计统一使用 **3,102 条冻结 G1 SkillMotion 资产**。本文件只固定实验轨迹集合；任务、指标、成功阈值和运行协议仍须由各实验单独明确。历史实验结果不按本口径重算。

## 唯一清单与计数

- 清单：`experiments/trajectory_scope/assets_3102.json`（原始位置 `$CHOREO_OUTPUTS/source_study_20261024_v3/assets.json`，逐字节相同）
- 清单 SHA256：`3ac3b78d250b56c1634c925611526791a6a7d53bcfa4c59c79b81637dd61829e`
- 选择规则：取 `valid == true` 的记录，以 `asset_id` 去重；必须恰好得到 3,102 个不同 ID。
- 分类取同一清单的 `source` 字段：Motion **2,950**、RL **76**、Generate **76**，合计 **3,102**。
- 清单原有 3,103 条记录；`sm_ec593759be0c` 是合成测试样例，`valid == false`，不进入实验集合。

后续实验的样本数、完成数、成功率及按来源分组的统计，均先限定到这 3,102 个 `asset_id`。每个 Tracker、种子或试次产生的多条记录不增加轨迹数；新入库轨迹也不自动改变本集合。需要改变实验集合时，另立有版本号的清单并明确记录，不覆盖本清单。

## 与现存资产的关系

这是**实验集合**，不是当前磁盘资产总数或普通任务动作名称数。它包含 100 条历史 Table 5 来源资产；冻结时的其余 3,002 条属于当时的 G1 主库。之后新增的轨迹仍保留在仓库，但不计入本口径。模型、历史输入与输出同样保留。本文件不声明 3,102 条全部通过当前主线动作目录准入，也不声明它们在任意 Tracker 或多动作序列下成功。

## 复核命令

```bash
sha256sum experiments/trajectory_scope/assets_3102.json
python - <<'PY'
import collections
import json

rows = json.load(open('experiments/trajectory_scope/assets_3102.json'))
selected = [row for row in rows if row['valid']]
counts = collections.Counter(row['source'] for row in selected)
assert len(selected) == len({row['asset_id'] for row in selected}) == 3102
assert counts == {'motion': 2950, 'rl': 76, 'generate': 76}
print('trajectories:', len(selected), 'sources:', dict(counts))
PY
```

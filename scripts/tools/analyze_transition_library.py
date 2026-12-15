"""Read-only state clustering and bridge proposals for the current G1 library."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import yaml

from execution_runtime.transition.library_analysis import (
    HEIGHT, LINEAR, VELOCITY, cluster_features, directed_matches, read_boundaries, select_bridges,
)
from execution_runtime.transition.planner import TransitionPlanner
from execution_runtime.transition_candidate_pool import get_active_candidates, get_rejected_candidates
from task_plan.skill_registry import SkillRegistry


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()
    if args.clusters < 2 or args.count < 1:
        parser.error("clusters >= 2 and count >= 1 are required")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = dict(started_at=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                                     numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                    resources=dict(workers=1, cpu_threads_max=4, simulations=0, gpu_inference=0,
                                   policy_updates=0, checkpoint_sha256="not applicable: no model loaded"))
    source_paths = [Path(__file__), ROOT/"execution_runtime/transition/library_analysis.py",
                    ROOT/"execution_runtime/transition/planner.py", ROOT/"task_plan/skill_registry.py",
                    ROOT/"execution_runtime/g1_joints.py", ROOT/"source_adapter/feature_extraction.py",
                    ROOT/"execution_runtime/transition_candidate_pool.py", ROOT/"configs/harness.yaml",
                    ROOT/"configs/skills.yaml", ROOT/"agent.md"]
    manifest["source_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    write(out/"manifest.json", manifest)
    (out/"git_status_before.txt").write_text(subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True))
    config = yaml.load((ROOT/"configs/harness.yaml").read_text(), Loader=yaml.CSafeLoader)
    registry = SkillRegistry.from_yaml(ROOT/"configs/skills.yaml")
    thresholds = TransitionPlanner(registry, None, config["transition_planner"])._thresholds()
    rows, arrays, errors = [], [], []
    directories = sorted((ROOT/config["skill"]["library_root"]).glob("*/metadata.yaml"))
    for number, path in enumerate(directories, 1):
        try:
            states, row = read_boundaries(path.parent)
            arrays.append(states)
            rows.append(row)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            errors.append(dict(asset_id=path.parent.name, error=f"{type(exc).__name__}: {exc}"))
        if number % 500 == 0:
            print(f"Read {number}/{len(directories)} assets; errors={len(errors)}", flush=True)
    write(out/"errors.json", errors)
    states = np.stack(arrays)
    index = {row["asset_id"]: i for i, row in enumerate(rows)}
    validated = defaultdict(list)
    rejected = {c.action_id for c in get_rejected_candidates()}
    rejected_assets = {registry.get(a).asset_id for a in rejected if registry.has(a)}
    for name, spec in registry.skills.items():
        for source in spec.source_candidates():
            checks = source.get("validation") or {}
            if (source["source_type"] == "skill" and name not in rejected
                    and all((checks.get(k) or {}).get("status") == "passed"
                            for k in ("single_skill", "stand_transition"))):
                validated[source["asset_id"]].append(name)
    for row in rows:
        names = validated.get(row["asset_id"], [])
        name = row["action_id"] if row["action_id"] in names else next(iter(names), None)
        row.update(validated_actions=names, proposal_action_id=name,
                   proposal_is_default_asset=bool(name and registry.get(name).asset_id == row["asset_id"]),
                   description=registry.get(name).description if name else "",
                   previously_rejected_asset=row["asset_id"] in rejected_assets)
    print(f"Clustering {states.size//62} boundary samples", flush=True)
    features = cluster_features(states, thresholds)
    model = KMeans(n_clusters=args.clusters, n_init=10, random_state=20261031).fit(features)
    labels = model.labels_.reshape(states.shape[:3])
    clusters = []
    flat = states.reshape(-1, 62)
    for k in range(args.clusters):
        members = np.flatnonzero(model.labels_ == k)
        representative = members[np.argmin(np.linalg.norm(features[members]-model.cluster_centers_[k], axis=1))]
        asset, side, sample = np.unravel_index(representative, states.shape[:3])
        clusters.append(dict(cluster=k, sampled_states=len(members),
                             assets=int(len(np.unique(members//np.prod(states.shape[1:3])))),
                             median_height_m=float(np.median(flat[members, HEIGHT])),
                             median_root_speed_m_s=float(np.median(np.linalg.norm(flat[members, LINEAR], axis=1))),
                             median_joint_speed_rad_s=float(np.median(np.abs(flat[members, VELOCITY]))),
                             representative_asset=rows[asset]["asset_id"],
                             representative_action=rows[asset]["action_id"],
                             representative_side=("entry", "exit")[side],
                             representative_frame=rows[asset]["sampled_frames"][side][sample]))
    print("Screening directed geometric connections (3 frames per boundary)", flush=True)
    edges = directed_matches(states, thresholds)
    for i, row in enumerate(rows):
        row.update(entry_cluster=int(np.bincount(labels[i, 0], minlength=args.clusters).argmax()),
                   exit_cluster=int(np.bincount(labels[i, 1], minlength=args.clusters).argmax()),
                   potential_incoming_assets=int(edges[:, i].sum()),
                   potential_outgoing_assets=int(edges[i].sum()))
    eligible = [i for i, row in enumerate(rows) if row["validated_actions"] and not row["previously_rejected_asset"]]
    print(f"Selecting up to {args.count} bridges from {len(eligible)} previously validated assets", flush=True)
    picks = select_bridges(edges, eligible, [r["duration_s"] for r in rows], args.count)
    selected = [dict(rows[p["index"]], additional_ordered_pairs=p["additional_ordered_pairs"]) for p in picks]
    compact_eligible = [i for i in eligible if rows[i]["duration_s"] <= 5
                        and rows[i]["root_path_length_m"] <= 1
                        and not any(rows[i]["low_confidence_windows"])]
    compact_picks = select_bridges(edges, compact_eligible, [r["duration_s"] for r in rows], args.count)
    compact = [dict(rows[p["index"]], additional_ordered_pairs=p["additional_ordered_pairs"]) for p in compact_picks]
    current = []
    for candidate in get_active_candidates():
        asset = registry.get(candidate.action_id).asset_id if registry.has(candidate.action_id) else None
        current.append(dict(action_id=candidate.action_id, asset_id=asset,
                            potential_incoming_assets=int(edges[:, index[asset]].sum()) if asset in index else None,
                            potential_outgoing_assets=int(edges[index[asset]].sum()) if asset in index else None))
    report = dict(scope="offline reference-kinematics exploration; not a benchmark or admission",
                  discovered_assets=len(directories), analyzed_assets=len(rows), errors=len(errors),
                  registered_actions=len(registry.skills), mainline_actions=len(registry.mainline_actions()),
                  generation_only_mainline=[a for a, s in registry.mainline_actions().items() if not s.asset_id],
                  source_counts=dict(Counter(r["source"] for r in rows)),
                  native_dof_counts=dict(Counter(r["native_dof"] for r in rows)),
                  assets_without_contact_evidence=sum(r["contact_known_fraction"] == 0 for r in rows),
                  assets_with_low_confidence_window=sum(any(r["low_confidence_windows"]) for r in rows),
                  window_split_assets=sum(r["window_split"] for r in rows),
                  clusters=clusters, thresholds=thresholds,
                  sampled_directed_edges=int(edges.sum()), possible_ordered_pairs=len(rows)*(len(rows)-1),
                  candidate_assets=len(eligible), selected=selected, current_pool=current,
                  compact_candidate_assets=len(compact_eligible), compact_selected=compact,
                  compact_screen=dict(max_full_clip_duration_s=5, max_root_path_m=1,
                                      require_confident_boundary_windows=True,
                                      status="exploratory usability filter, not semantic or physical validation"),
                  method=dict(clustering="KMeans, k=%s, seed=20261031, n_init=10" % args.clusters,
                              sampling="3 equally spaced frames per entry/exit window; every asset has equal sample weight",
                              representation="shared G1 23 joints; root vectors rotated into heading frame; world XY/yaw excluded",
                              ranking="greedy additional two-edge ordered-pair coverage beyond sampled direct edges; duration breaks ties",
                              contact="only known disagreements rejected; unknown is neither support evidence nor a mismatch"),
                  limitations=["Cluster count is exploratory, not selected by an optimality or physical-quality criterion.",
                               "Sparse boundary samples can miss valid connections; geometric edges can fail physically.",
                               "Heading-normalized screening differs from Runtime's world-frame matcher/live-state adaptive policy.",
                               "Six wrist joints in 29-DoF assets are not scored; this is a shared-23-joint screening only.",
                               "Asset windows, not action-specific trimming or tracker-specific representations, are analyzed.",
                               "Coverage counts assets, not independent semantic actions; similar or duplicated clips count separately.",
                               "Registry pass labels are historical source checks, not validation of new pairs, crops or trackers.",
                               "No semantic-neutrality constraint: walking, gestures or other task content may be inserted.",
                               "No simulations, policy calls, library admission or runtime configuration changes."])
    write(out/"report.json", report)
    (out/"assets.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in rows))
    np.savez_compressed(out/"boundary_states.npz", states=states, labels=labels, asset_ids=np.array([r["asset_id"] for r in rows]))
    np.savez_compressed(out/"directed_edges.npz", edges=edges)
    pca = PCA(n_components=2, svd_solver="full").fit(features)
    projection = pca.transform(features)
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(*projection.T, c=model.labels_, s=5, alpha=0.30, cmap="tab10", rasterized=True)
    for rank, pick in enumerate(picks, 1):
        points = projection.reshape(*states.shape[:3], 2)[pick["index"]].mean(axis=1)
        ax.plot(points[:, 0], points[:, 1], "k-", linewidth=1)
        ax.scatter(points[:, 0], points[:, 1], marker="*", s=100, c="black")
        ax.annotate(str(rank), points.mean(axis=0), fontsize=11)
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)",
           title=f"{len(rows):,} G1 assets: sampled entry / exit state distribution\nColors = {args.clusters} clusters; numbers = proposed bridges")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(out/"boundary_distribution.png", dpi=170)
    plt.close(fig)
    summary = ["# 全库衔接候选离线统计", "",
               f"分析 {len(rows)} / {len(directories)} 条资产；读取失败 {len(errors)}。当前主线 {len(registry.mainline_actions())} 个动作。",
               "这是入口/出口状态空间分布，不是世界坐标中的路径重叠统计。每条资产各取 3 个入口帧、3 个出口帧。",
               f"{report['assets_without_contact_evidence']} 条资产没有有效接触置信度；所有排名只是运动学候选。", "",
               "## 聚类", "", "| 类别 | 样本数 | 涉及资产 | 高度中位数 m | 根速度中位数 m/s | 实际代表帧 |",
               "|---|---:|---:|---:|---:|---|"]
    for c in clusters:
        summary.append(f"| {c['cluster']} | {c['sampled_states']} | {c['assets']} | {c['median_height_m']:.3f} | {c['median_root_speed_m_s']:.3f} | {c['representative_action']} / {c['representative_side']} {c['representative_frame']} |")
    summary += ["", "## 按连接覆盖率排序的原始候选", "", "新增覆盖是此前未被直接连接或已选候选覆盖的有序资产对，不是执行成功数。入口样本严格早于出口样本。", "",
                "| 顺位 | 动作 / 资产 | 可接入资产 | 可接出资产 | 新增覆盖资产对 | 全片时长 s | 全片根路径 m |",
                "|---|---|---:|---:|---:|---:|---:|"]
    for rank, r in enumerate(selected, 1):
        summary.append(f"| {rank} | {r['proposal_action_id']} / {r['asset_id']} | {r['potential_incoming_assets']} | {r['potential_outgoing_assets']} | {r['additional_ordered_pairs']} | {r['duration_s']:.2f} | {r['root_path_length_m']:.2f} |")
    summary += ["", "## 短片候选复核清单", "",
                f"探索性筛选：全片不超过 5 秒、根路径不超过 1 米、入口出口无低置信度标记。共 {len(compact_eligible)} 条满足，按新增连接覆盖选取下列片段。这些条件不代表语义中性或物理安全。", "",
                "| 动作 / 资产 | 默认资产 | 接入 / 接出资产数 | 时长 s | 路径 m |", "|---|---|---:|---:|---:|"]
    for r in compact:
        summary.append(f"| {r['proposal_action_id']} / {r['asset_id']} | {'是' if r['proposal_is_default_asset'] else '否，需明确指定资产'} | {r['potential_incoming_assets']} / {r['potential_outgoing_assets']} | {r['duration_s']:.2f} | {r['root_path_length_m']:.2f} |")
    summary += ["", "名称包含 sprint/jumping/throwing 的候选仍可能有明显任务语义；必须核查实际片段内容。不能因端点相近，就把整段当成中性衔接。", "",
                "## 现有候选池的同口径统计", "", "| 动作 | 接入资产数 | 接出资产数 |", "|---|---:|---:|"]
    for r in current:
        summary.append(f"| {r['action_id']} | {r['potential_incoming_assets']} | {r['potential_outgoing_assets']} |")
    summary += ["", "None 表示未找到注册资产；0 仅表示本轮稀疏采样未找到匹配，不能据此否定完整窗口或实际运行时的衔接能力。", "",
                "## 方法与边界", "",
                f"按当前兼容阈值缩放状态，KMeans 分 {args.clusters} 类（探索参数，并非最优类别数结论）。聚类用于描述入口/出口分布；实际候选排序依据有向连接图的新增覆盖，不把簇中心直接当成动作。",
                "先构建有向的入口/出口匹配图，再贪心选能补充最多间接连接的资产。候选沿用同来源已有单动作及站姿衔接通过标签，并排除已有明确拒绝的资产；未增加任何准入。",
                "比较使用统一 23 关节与朝向局部坐标；29 关节资产腕部未参与筛选。当前 Runtime 的世界速度、实时状态、裁剪和 Tracker 适配会影响实际结果。",
                "低置信度边界、未知接触以及动作语义均需复核。长片中的走动/手势可能改变任务意图，统计排名不能直接作为产品默认桥。",
                "本轮未执行 MuJoCo、Tracker、训练或修改现有候选池。完整阈值、每资产哈希、采样帧、状态、连接图和旧候选计数见同目录 JSON/NPZ。", "",
                "![状态分布](boundary_distribution.png)", ""]
    (out/"summary.md").write_text("\n".join(summary))
    manifest.update(completed_at=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic()-started,
                    output_sha256={p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != "manifest.json"})
    write(out/"manifest.json", manifest)
    print(json.dumps(dict(output=str(out), analyzed=len(rows), errors=len(errors),
                          edges=int(edges.sum()), selected=[r["proposal_action_id"] for r in selected]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

# External baselines

Downloaded repositories, environments, checkpoints, and model caches are local
artifacts and are intentionally not retained here. Recreate one isolated
baseline at a time with:

```text
python scripts/benchmarks/provision_baseline_environment.py --method <name> --execute
```

Pinned repositories, commits, licenses, checkpoint URLs, and SHA-256 values are
stored in `experiments/main_table/results/baseline_manifests/`. Local UniAct
and OMG changes are stored in `experiments/main_table/baseline_patches/`.

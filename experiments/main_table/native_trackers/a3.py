"""Recording-only subclass of the official A3 closed-chain MuJoCo runner."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

from .common import Trace


def run(request: dict, output: Path) -> None:
    source = Path(request["source_code"])
    spec = importlib.util.spec_from_file_location("choreo_official_a3", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    class RecordedRunner(module.LoopSimRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.trace = Trace(self.model, output)

        def _reset_to_current_reference(self):
            super()._reset_to_current_reference()
            self.trace.begin(self.data)

        def _record_metrics_step(self, policy_step, ref_frame, step_result):
            super()._record_metrics_step(policy_step, ref_frame, step_result)
            self.trace.record(self.data, ref_qpos=self.reference.qpos[ref_frame],
                              action=step_result.raw_action_il, observation=step_result.actor_obs,
                              target=step_result.q_des_il, ref_index=ref_frame)

        def _close(self):
            try:
                super()._close()
            finally:
                self.trace.save(expected_steps=self.reference.num_frames,
                                policy_dt=module.POLICY_DT)

    module.LoopSimRunner = RecordedRunner
    sys.argv = [str(source), "--checkpoint", request["runner_checkpoint"],
                "--motion", request["reference"], "--batch-once",
                "--metrics-out", str(output / "official_metrics.json"),
                "--timeseries-out", str(output / "official_timeseries.json")]
    module.main()

import io
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from execution_runtime.tracker.adapter import load_tracker_spec
from execution_runtime.tracker.external import (
    ExternalTrackerAdapter,
    G1_23_JOINT_NAMES,
    G1_29_JOINT_NAMES,
    _initial_state_from_worker,
)
from execution_runtime.tracker import worker as worker_module
from execution_runtime.tracker import external as external_module


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def spec():
    return replace(
        load_tracker_spec(str(ROOT / "configs/trackers/sonic_g1.yaml")),
        checkpoint="", secondary_checkpoint="",
    )


@pytest.fixture
def native_worker(monkeypatch, spec):
    # Deliberately reverse model joint order to catch positional 29-DoF assumptions.
    names = list(reversed(G1_29_JOINT_NAMES))
    model = SimpleNamespace(
        nq=36, nv=35, njnt=30,
        joint_names=names,
        jnt_type=np.array([0] + [3] * 29),
        jnt_qposadr=np.r_[0, np.arange(7, 36)],
        jnt_dofadr=np.r_[0, np.arange(6, 35)],
        qpos0=np.r_[[1.2, -0.4, 0.77, 1.0, 0.0, 0.0, 0.0], np.arange(29) * 0.01],
    )
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(
        mjtJoint=SimpleNamespace(mjJNT_FREE=0, mjJNT_HINGE=3),
        mjtObj=SimpleNamespace(mjOBJ_JOINT=3),
        mj_name2id=lambda current, _kind, name: (
            current.joint_names.index(name) + 1 if name in current.joint_names else -1
        ),
        MjData=lambda current: SimpleNamespace(
            qpos=current.qpos0.copy(), qvel=np.arange(current.nv, dtype=float) * 0.001,
        ),
    ))
    instance = worker_module.Worker.__new__(worker_module.Worker)
    instance.spec = spec
    instance.model = model
    return instance


def test_native_model_startup_maps_named_joints_and_keeps_root(native_worker, spec):
    payload = native_worker.initial_state()
    state = _initial_state_from_worker(payload, spec)
    assert payload["source"] == "mujoco_model_qpos0"
    assert payload["joint_names"] == G1_29_JOINT_NAMES
    np.testing.assert_allclose(state.root_pos, [1.2, -0.4, 0.77])
    np.testing.assert_allclose(state.root_quat, [1.0, 0.0, 0.0, 0.0])
    indices = [list(reversed(G1_29_JOINT_NAMES)).index(name) for name in G1_23_JOINT_NAMES]
    np.testing.assert_allclose(state.dof_pos, np.asarray(indices) * 0.01)
    np.testing.assert_allclose(state.dof_vel, (np.asarray(indices) + 6) * 0.001)
    assert state.dof_order == "gmt_g1_23"


def test_model_with_extra_hand_joints_maps_only_named_g1_subset(native_worker, spec):
    model = native_worker.model
    model.joint_names = ["left_finger_joint", *model.joint_names, "right_finger_joint"]
    model.nq, model.nv, model.njnt = 38, 37, 32
    model.jnt_type = np.array([0] + [3] * 31)
    model.jnt_qposadr = np.r_[0, np.arange(7, model.nq)]
    model.jnt_dofadr = np.r_[0, np.arange(6, model.nv)]
    model.qpos0 = np.r_[model.qpos0[:7], 9.5, model.qpos0[7:], -8.5]
    payload = native_worker.initial_state()
    assert len(payload["dof_pos"]) == len(payload["dof_vel"]) == 29
    assert 9.5 not in payload["dof_pos"] and -8.5 not in payload["dof_pos"]
    state = _initial_state_from_worker(payload, spec)
    indices = [model.joint_names.index(name) for name in G1_23_JOINT_NAMES]
    np.testing.assert_allclose(state.dof_pos, (np.asarray(indices) - 1) * 0.01)
    np.testing.assert_allclose(state.dof_vel, (np.asarray(indices) + 6) * 0.001)


@pytest.mark.parametrize("field,value", [
    ("robot", "h1"),
    ("joint_names", ["unrelated_joint"] * 29),
    ("root_quat_order", "xyzw"),
    ("root_pos", [0.0, 0.0]),
    ("root_quat", [0.0, 0.0, 0.0, 0.0]),
    ("dof_pos", [float("nan")] * 29),
    ("dof_vel", [0.0] * 23),
])
def test_client_rejects_invalid_initial_state(native_worker, spec, field, value):
    payload = native_worker.initial_state()
    payload[field] = value
    with pytest.raises(ValueError, match="initial-state"):
        _initial_state_from_worker(payload, spec)


def test_client_rejects_same_dimension_non_g1_profile(native_worker, spec):
    unrelated = replace(spec, native_joint_names=[f"other_joint_{index}" for index in range(29)])
    with pytest.raises(ValueError, match="G1 joint/root contract"):
        _initial_state_from_worker(native_worker.initial_state(), unrelated)


def test_model_requires_named_g1_hinges_and_free_root(native_worker):
    native_worker.model.jnt_type[5] = 2
    with pytest.raises(ValueError, match="hinge joints"):
        native_worker.initial_state()
    native_worker.model.jnt_type[0] = 3
    with pytest.raises(ValueError, match="free-root"):
        native_worker.initial_state()


@pytest.mark.parametrize("field", ["jnt_qposadr", "jnt_dofadr"])
def test_model_rejects_root_at_wrong_address(native_worker, field):
    getattr(native_worker.model, field)[0] = 1
    with pytest.raises(ValueError, match="free-root"):
        native_worker.initial_state()


def test_model_rejects_missing_named_joint(native_worker, monkeypatch):
    monkeypatch.setattr(sys.modules["mujoco"], "mj_name2id", lambda *_args: -1)
    with pytest.raises(ValueError, match="named G1"):
        native_worker.initial_state()


def test_initialize_exposes_state_and_preserves_explicit_reset(native_worker, spec, monkeypatch):
    adapter = ExternalTrackerAdapter(spec, ROOT)
    report = {"initialized": True, "contract_verified": True}
    monkeypatch.setattr(adapter, "_rpc", lambda command: {
        "report": report, "initial_state": native_worker.initial_state(),
    })
    try:
        assert adapter.initialize() is report
        initial = adapter.get_state()
        np.testing.assert_allclose(initial.root_pos, native_worker.model.qpos0[:3])
        reset_state = replace(initial, root_pos=np.array([2.0, 3.0, 0.8], np.float32))
        adapter.reset(reset_state)
        adapter.initialize()
        assert adapter.get_state() is reset_state
    finally:
        adapter.close()


def test_initialize_fails_without_native_state(spec, monkeypatch):
    adapter = ExternalTrackerAdapter(spec, ROOT)
    monkeypatch.setattr(adapter, "_rpc", lambda command: {"report": {"initialized": True}})
    try:
        with pytest.raises(ValueError, match="initial-state"):
            adapter.initialize()
        assert adapter._initialization is None
        with pytest.raises(RuntimeError, match="no robot state"):
            adapter.get_state()
    finally:
        adapter.close()


@pytest.mark.parametrize("persistent", [False, True])
def test_worker_log_location_lifetime_and_report(native_worker, spec, monkeypatch, tmp_path, persistent):
    log_root = tmp_path / "tracker_workers" if persistent else None
    adapter = ExternalTrackerAdapter(spec, ROOT, worker_log_root=log_root)
    adapter.spec.runtime_python = sys.executable
    monkeypatch.setattr(external_module.subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(
        poll=lambda: 0, stdout=io.StringIO(""), stdin=io.StringIO(),
    ))
    monkeypatch.setattr(adapter, "_rpc", lambda _command: {
        "report": {"initialized": True}, "initial_state": native_worker.initial_state(),
    })
    try:
        adapter._start()
        first_path = adapter._worker_log_path
        assert first_path.parent == (log_root if persistent else Path(adapter._temp.name))
        report = adapter.initialize()
        if persistent:
            assert report["worker_log_path"] == str(first_path)
            adapter._start()
            assert adapter._worker_log_path != first_path
        else:
            assert "worker_log_path" not in report
        adapter._log_handle.write("worker stderr evidence\n")
        final_path = adapter._worker_log_path
    finally:
        adapter.close()
    assert final_path.exists() is persistent
    if persistent:
        assert final_path.read_text(encoding="utf-8") == "worker stderr evidence\n"
        assert first_path.exists()


def test_initialize_rpc_adds_state_without_changing_report(monkeypatch):
    report = {"initialized": True, "contract_verified": True}
    payload = {"source": "test model only"}
    monkeypatch.setattr(worker_module, "Worker", lambda *_args: SimpleNamespace(
        initialize=lambda: report, initial_state=lambda: payload,
    ))
    monkeypatch.setattr(sys, "argv", ["worker", "--repo-root", str(ROOT), "--profile", "unused"])
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"command":"initialize"}\n{"command":"shutdown"}\n'))
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    worker_module.main()
    initialized, shutdown = [json.loads(line) for line in output.getvalue().splitlines()]
    assert initialized == {"ok": True, "report": report, "initial_state": payload}
    assert shutdown == {"ok": True}


def test_worker_initial_state_imports_without_torch_in_fresh_process():
    program = textwrap.dedent('''
        import importlib.abc
        import sys
        from types import SimpleNamespace

        class BlockTorch(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise AssertionError("ONNX tracker workers must not import torch")

        sys.meta_path.insert(0, BlockTorch())
        import numpy as np
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES, _initial_state_from_worker
        from execution_runtime.tracker.worker import Worker
        model = SimpleNamespace(
            nq=36, nv=35, njnt=30, jnt_type=np.array([0] + [3] * 29),
            jnt_qposadr=np.r_[0, np.arange(7, 36)],
            jnt_dofadr=np.r_[0, np.arange(6, 35)],
        )
        sys.modules["mujoco"] = SimpleNamespace(
            mjtJoint=SimpleNamespace(mjJNT_FREE=0, mjJNT_HINGE=3),
            mjtObj=SimpleNamespace(mjOBJ_JOINT=3),
            mj_name2id=lambda _model, _kind, name: G1_29_JOINT_NAMES.index(name) + 1,
            MjData=lambda _model: SimpleNamespace(
                qpos=np.r_[[0, 0, 0.8, 1, 0, 0, 0], np.zeros(29)], qvel=np.zeros(35),
            ),
        )
        spec = SimpleNamespace(name="onnx_only", robot="g1", native_joint_names=G1_29_JOINT_NAMES)
        worker = Worker.__new__(Worker)
        worker.spec, worker.model = spec, model
        state = _initial_state_from_worker(worker.initial_state(), spec)
        assert state.dof_pos.shape == (23,)
        assert "torch" not in sys.modules
        assert "execution_runtime.tracker.gmt_runner" not in sys.modules
        print("torch-free worker initial state passed")
    ''')
    result = subprocess.run(
        [sys.executable, "-c", program], cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "torch-free worker initial state passed"

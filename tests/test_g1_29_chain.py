"""Software contracts only: synthetic wrist references are never motor commands."""
from copy import deepcopy
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from execution_runtime.canonical import CanonicalReference, CanonicalRobotState
from execution_runtime.g1_joints import GMT_INDICES, WRIST_INDICES, convert_g1_joints
from execution_runtime.reference_ops import interpolate_reference_frames, slice_motion_to_reference_frames
from execution_runtime.robot_state import KinematicFrame
from execution_runtime.skill_resolver import SkillResolver
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.metrics import SegmentMetrics
from execution_runtime.transition.registry import TransitionRegistry, TransitionSpec
from execution_runtime.tracker.adapter import GMTTrackerAdapter, load_tracker_spec
from execution_runtime.tracker.external import reference_to_g1_29, _state_from_npz, _state_to_npz, ExternalTrackerAdapter
from execution_runtime.tracker.gmt_runner import RunnerTrackResult
from source_adapter.g1_representation import sha256, write_g1_29_representation
from source_adapter.qpos.qpos_clip import QposClipAdapter
from source_adapter.skill import load_skill, save_skill, SkillLibraryAdapter
from task_plan.skill_registry import SkillRegistry, SkillSpec
from task_plan.skill_plan import SkillPlan, SkillPlanItem
from deploy.reference import PreparedReference

ROOT = Path(__file__).resolve().parents[1]


def native_skill():
    skill = load_skill(str(ROOT / "assets/actions/skills"), "sm_35cf49df1c4e", joint_order="g1_29")
    skill = deepcopy(skill)
    skill.asset_id = None
    skill.action_id = skill.name = "software_wrist_fixture"
    skill.qpos[:, 7 + WRIST_INDICES] = np.linspace(0, .15, skill.num_frames)[:, None]
    skill.qvel[:, 6 + WRIST_INDICES] = .15 * skill.fps / (skill.num_frames - 1)
    skill.features["qvel"] = skill.qvel.copy()
    skill.tracker_audit = {}
    return skill


class G1DimensionTests(unittest.TestCase):
    def test_named_mapping_keeps_right_arm_and_waist(self):
        original = np.arange(23, dtype=np.float32)
        expanded = convert_g1_joints(original, "gmt_g1_23", "g1_29")
        np.testing.assert_array_equal(expanded[GMT_INDICES], original)
        np.testing.assert_array_equal(expanded[WRIST_INDICES], 0)
        self.assertEqual(expanded[13], 13)
        self.assertEqual(expanded[22], 19)
        np.testing.assert_array_equal(convert_g1_joints(expanded, "g1_29", "gmt_g1_23"), original)
        with self.assertRaises(ValueError):
            convert_g1_joints(expanded, "gmt_g1_23", "g1_29")

    def test_legacy_representation_preserves_originals_and_checks_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            skill = native_skill()
            from source_adapter.g1_representation import convert_skill_joints
            skill = convert_skill_joints(skill, "gmt_g1_23")
            entry = save_skill(skill, temp)
            before = {p.name: sha256(p) for p in entry.iterdir() if p.is_file()}
            manifest = write_g1_29_representation(entry)
            self.assertEqual(manifest, write_g1_29_representation(entry))
            self.assertEqual(before, {p.name: sha256(p) for p in entry.iterdir() if p.is_file()})
            old = load_skill(temp, entry.name)
            new = load_skill(temp, entry.name, joint_order="g1_29")
            self.assertEqual(new.qpos.shape[1], 36)
            self.assertEqual(new.qvel.shape[1], 35)
            self.assertEqual(new.features["qvel"].shape[1], 35)
            np.testing.assert_array_equal(new.dof_pos[:, GMT_INDICES], old.dof_pos)
            with (entry / "representations/g1_29/qpos.npy").open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_skill(temp, entry.name, joint_order="g1_29")

    def test_native_wrist_import_save_load_and_transition(self):
        with tempfile.TemporaryDirectory() as temp:
            source = native_skill()
            path = Path(temp) / "source.pkl"
            with path.open("wb") as stream:
                pickle.dump(dict(fps=source.fps, root_pos=source.root_pos, root_rot=source.root_rot, dof_pos=source.dof_pos), stream)
            converted = QposClipAdapter().convert(SkillSpec("software_wrist_fixture", motion_file=str(path)))
            self.assertEqual(converted.dof, 29)
            np.testing.assert_array_equal(converted.dof_pos, source.dof_pos)
            entry = save_skill(converted, temp)
            loaded = load_skill(temp, entry.name)
            np.testing.assert_array_equal(loaded.dof_pos, source.dof_pos)
            a = KinematicFrame(loaded.root_pos[0], loaded.root_rot[0], loaded.dof_pos[0])
            b = KinematicFrame(loaded.root_pos[-1], loaded.root_rot[-1], loaded.dof_pos[-1])
            transition = interpolate_reference_frames(a, b, num_frames=10, fps=50)
            self.assertEqual(transition.dof_pos.shape, (10, 29))
            self.assertGreater(float(transition.dof_pos[-1, WRIST_INDICES[0]]), .1)
            reference = CanonicalReference.from_reference_frames(transition)
            payload = reference_to_g1_29(reference, 50)
            np.testing.assert_array_equal(payload["qpos"][:, 7:], transition.dof_pos)
            prepared = PreparedReference.from_canonical(reference, end_behavior="hold")
            np.testing.assert_array_equal(prepared.joint_pos, transition.dof_pos)
            self.assertEqual(prepared.joint_vel.shape, (10, 29))

    def test_gmt_projects_reference_preview_reset_action_and_state(self):
        skill = native_skill()
        reference = CanonicalReference.from_reference_frames(slice_motion_to_reference_frames(skill.to_gmt_motion(), 0, skill.num_frames))
        state = CanonicalRobotState(skill.root_pos[0], np.array([1, 0, 0, 0]), skill.dof_pos[0], np.zeros(3), np.zeros(3), skill.qvel[0, 6:])
        class Runner:
            default_dof_pos = np.zeros(23)
            pd_target = np.arange(23, dtype=np.float32)
            def reset_to_robot_state(self, state):
                self.state = state
            def get_robot_state(self):
                return self.state
            def track(self, frames, **kwargs):
                self.frames, self.kwargs = frames, kwargs
                return RunnerTrackResult(True, len(frames.root_pos))
        runner = Runner()
        adapter = GMTTrackerAdapter(runner, load_tracker_spec(str(ROOT / "configs/trackers/gmt_g1.yaml")))
        adapter.reset(state)
        self.assertEqual(runner.state.dof_pos.shape, (23,))
        adapter.track(reference, future_reference=reference, handoff_previous_target=np.zeros(29))
        np.testing.assert_array_equal(runner.frames.dof_pos, skill.dof_pos[:, GMT_INDICES])
        self.assertEqual(runner.kwargs["future_reference_frames"].dof_pos.shape[1], 23)
        self.assertEqual(runner.kwargs["handoff_previous_target"].shape, (23,))
        self.assertEqual(adapter.get_state().dof_pos.shape, (29,))
        self.assertEqual(adapter.get_canonical_action().values.shape, (29,))

    def test_external_state_and_action_preserve_nonzero_wrists(self):
        skill = native_skill()
        state = CanonicalRobotState(skill.root_pos[-1], np.array([1, 0, 0, 0]), skill.dof_pos[-1], np.zeros(3), np.zeros(3), skill.qvel[-1, 6:])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "state.npz"
            np.savez(path, **_state_to_npz(state))
            restored = _state_from_npz(path, "g1_29")
            np.testing.assert_array_equal(restored.dof_pos, state.dof_pos)
            np.testing.assert_array_equal(restored.dof_vel, state.dof_vel)
        action = ExternalTrackerAdapter._canonical_action({"canonical_action": state.dof_pos.tolist()}, "g1_29")
        np.testing.assert_array_equal(action.values, state.dof_pos)

    def test_runtime_resolution_and_library_selection_use_29_dimensions(self):
        registry = SkillRegistry.from_yaml(str(ROOT / "configs/skills.yaml"))
        adapter = SkillLibraryAdapter(str(ROOT / "assets/actions/skills"), registry, joint_order="g1_29")
        record = SkillResolver().resolve_skill(registry, "motionlcm_left_arm_raise_lower_g1", entry_state={"dof_pos": np.zeros(29)})
        self.assertEqual(record.status, "available")
        adapter.select(record.action_id, record.asset_id, record.resolved_library_root)
        self.assertEqual(adapter.load_for_skill(record.action_id).dof_pos.shape[1], 29)
        self.assertEqual(adapter.motion_source_block(record.action_id)["reference_joint_dimension"], 29)

    def test_normal_runtime_keeps_29_joints_through_two_skills_and_transition(self):
        """A test double checks data flow, not physical execution or motion quality."""
        import yaml
        config = yaml.safe_load((ROOT / "configs/harness.yaml").read_text())
        registry = SkillRegistry.from_yaml(str(ROOT / "configs/skills.yaml"))
        initial = load_skill(str(ROOT / "assets/actions/skills"), "sm_35cf49df1c4e", joint_order="g1_29")
        class SoftwareAdapter:
            active_tracker_id = "software_fixture"
            def __init__(self):
                self.frames = []
                self.state = CanonicalRobotState(initial.root_pos[0], np.array([1, 0, 0, 0]), initial.dof_pos[0], np.zeros(3), np.zeros(3), np.zeros(29))
            def initialize(self):
                return {}
            def get_state(self):
                return self.state
            def track(self, reference, **kwargs):
                self.frames.append(reference)
                self.state = CanonicalRobotState(reference.root_pos[-1], reference.root_rot[-1][[3, 0, 1, 2]], reference.dof_pos[-1], np.zeros(3), np.zeros(3), np.zeros(29))
                return RunnerTrackResult(True, len(reference.root_pos), metrics=SegmentMetrics(0, 0, 0, 0, 0, 0, 1, 0, len(reference.root_pos)))
        with tempfile.TemporaryDirectory() as temp:
            config["runtime"]["output_root"] = temp
            config["tracker_routing"] = {"enabled": False}
            config["initial_stabilization"] = {"enabled": False}
            config["execution_monitor"] = {"enabled": False}
            config["transition_planner"] = {"enabled": False}
            config["matching"] = {"mode": "static", "contact_align": False}
            adapter = SoftwareAdapter()
            action = "motionlcm_left_arm_raise_lower_g1"
            transitions = TransitionRegistry({(action, action): TransitionSpec(action, action, "interpolation", num_frames=10)})
            runtime = HarnessOrchestrator(None, registry, transitions, None, config, tracker_adapter=adapter)
            results = runtime.execute(SkillPlan("software_dimension_fixture", [SkillPlanItem(action), SkillPlanItem(action)]))
            self.assertTrue(results)
            self.assertTrue(all(r.success for r in results), [(r.segment_id, r.failed_reason) for r in results])
            self.assertGreaterEqual(len(adapter.frames), 3)
            self.assertTrue(all(r.dof_order == "g1_29" and r.dof_pos.shape[1] == 29 for r in adapter.frames))


if __name__ == "__main__":
    unittest.main()

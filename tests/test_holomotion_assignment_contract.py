"""Native model/FK with fake inference and no physics; never admission evidence."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from execution_runtime.tracker import worker
from execution_runtime.tracker.holomotion_observation import build_observation, load_metadata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"external_baselines/omg/src"))


import importlib.util as _ilu


@unittest.skipIf(_ilu.find_spec("omg") is None, "OMG/HoloMotion reference code not shipped (external baseline)")
class HoloMotionAssignmentContractTest(unittest.TestCase):
    def test_extra_observation_terms_match_independent_mujoco_rotation(self):
        from omg.tracking.holomotion import reference
        quats = Rotation.from_euler("xyz",[[.1,.2,.3],[.4,-.2,.7],[-.1,.3,-.8]]).as_quat()[:,[3,0,1,2]]
        robot = Rotation.from_euler("xyz",[.2,-.1,.5]).as_quat()[[3,0,1,2]]
        refs = np.zeros((3,36)); refs[:,3:7] = quats
        base = np.arange(522,dtype=np.float32)[None]
        with patch.object(reference,"build_holomotion_obs",return_value=base):
            result = build_observation(ref_features={"qpos_g1":refs},frame_idx=0,n_fut_frames=10,
                data=SimpleNamespace(xquat=robot[None]),g1_handles={"pelvis_body_id":0})[0]
        self.assertEqual(len(result),604)
        np.testing.assert_array_equal(result[:39],base[0,:39])
        np.testing.assert_array_equal(result[41:524],base[0,39:])
        np.testing.assert_allclose(result[39:41],[np.sin(-.2),np.cos(-.2)],atol=1e-6)
        expected=[]
        inverse=robot.copy(); inverse[1:]*=-1
        for index in reference.future_indices(0,3,10):
            relative=np.zeros(4); matrix=np.zeros(9)
            mujoco.mju_mulQuat(relative,inverse,quats[index])
            mujoco.mju_quat2Mat(matrix,relative)
            expected.extend(matrix.reshape(3,3)[:,:2].reshape(-1))
        np.testing.assert_allclose(result[-60:],expected,atol=1e-6)

    def test_604_observations_and_native_kv_wrap_without_physics(self):
        from omg.tracking.holomotion import runner as official
        metadata=yaml.safe_load((ROOT/"configs/trackers/holomotion_g1.yaml").read_text())
        seen=[]
        cache_shape=[1,2,1,32,4,64]
        def infer(names,feed):
            self.assertEqual(feed["obs"].shape,(1,604))
            seen.append((int(feed["step_idx"][0]),float(feed["past_key_values"].flat[0])))
            return [np.zeros((1,29),np.float32),feed["past_key_values"]+1]
        session=SimpleNamespace(
            get_inputs=lambda:[SimpleNamespace(name="obs",shape=[1,604],type="tensor(float)"),
                SimpleNamespace(name="past_key_values",shape=cache_shape,type="tensor(float)"),
                SimpleNamespace(name="step_idx",shape=[1],type="tensor(int64)")],
            get_outputs=lambda:[SimpleNamespace(name="actions",shape=[1,29]),
                SimpleNamespace(name="present_key_values",shape=cache_shape)],
            get_providers=lambda:["CPUExecutionProvider"],run=infer,
            get_modelmeta=lambda:SimpleNamespace(custom_metadata_map={
                "joint_names":",".join(metadata["native_joint_names"]),
                "default_joint_pos":",".join(["0"]*29),"action_scale":",".join([".25"]*29),
                "joint_stiffness":",".join(["40"]*29),"joint_damping":",".join(["2"]*29)}))
        fake_ort=SimpleNamespace(get_available_providers=lambda:["CPUExecutionProvider"])
        runtime=worker.Worker(ROOT,ROOT/"configs/trackers/holomotion_g1.yaml")
        with patch.dict(sys.modules,{"onnxruntime":fake_ort}), \
                patch.object(official,"build_onnx_session",return_value=session), \
                patch.object(mujoco,"mj_step",return_value=None):
            report=runtime._initialize_holomotion(mujoco,
                ROOT/metadata["checkpoint"],ROOT/metadata["robot_model"],ROOT/metadata["upstream_root"])
            self.assertEqual(report["providers"],["CPUExecutionProvider"])
            state={"root_pos":np.array([0.,0.,.8]),"root_quat":np.array([1.,0.,0.,0.]),
                "dof_pos":np.zeros(29),"root_lin_vel":np.zeros(3),"root_ang_vel":np.zeros(3),"dof_vel":np.zeros(29)}
            qpos=np.tile(np.r_[state["root_pos"],state["root_quat"],state["dof_pos"]],(70,1))
            prior_builder=official.build_holomotion_obs
            runtime._track_holomotion(qpos,np.zeros((70,35)),state,50.)
            self.assertIs(official.build_holomotion_obs,prior_builder)
        self.assertEqual(seen,[(i%32,float(i)) for i in range(70)])


if __name__=="__main__":
    unittest.main()

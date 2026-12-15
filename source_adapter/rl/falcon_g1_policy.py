"""Frozen FALCON G1-29 ONNX rollout in its official MuJoCo scene.

Run with the isolated FALCON environment. This headless adapter reproduces
the official sorted observation/history and PD command path without DDS or
the optional hand IK, elastic band, or external force helpers.
"""
import argparse
import json
from pathlib import Path
import hashlib

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "external/motion_sources/rl_policies/falcon/source_git"
CFG = SOURCE / "sim2real/config/g1/g1_29dof_falcon.yaml"
POLICY = SOURCE / "sim2real/models/falcon/g1_29dof.onnx"
SCENE = SOURCE / "humanoidverse/data/robots/g1/scene_g1_29dof_freebase.xml"

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def inverse_rotate(q, v):
    w = q[0]
    xyz = q[1:]
    return v * (2 * w * w - 1) - 2 * w * np.cross(xyz, v) + 2 * xyz * np.dot(xyz, v)

def rpy(q):
    w,x,y,z=q
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    return roll,pitch,yaw

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--vx", type=float, default=0.0)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--warmup", type=float, default=0.0)
    p.add_argument("--output", type=Path, required=True)
    a=p.parse_args()
    cfg=yaml.safe_load(CFG.read_text())
    assert sha(POLICY)=="8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
    assert sha(CFG)=="d56f9a633b925ce6ca7355a85615610cc9a0246e04aaf5a695e02756641f18af"
    assert sha(SCENE)=="8182b089b4105124c061333dcb51bf0c3b714dd7233631e1dd317c97a2abc7dd"
    model=mujoco.MjModel.from_xml_path(str(SCENE))
    assert (model.nq,model.nv,model.nu)==(36,35,35)
    model.opt.timestep=float(cfg["SIMULATE_DT"])
    actual=[model.joint(i).name for i in range(1,model.njnt)]
    expected=["left_hip_pitch_joint","left_hip_roll_joint","left_hip_yaw_joint","left_knee_joint","left_ankle_pitch_joint","left_ankle_roll_joint","right_hip_pitch_joint","right_hip_roll_joint","right_hip_yaw_joint","right_knee_joint","right_ankle_pitch_joint","right_ankle_roll_joint","waist_yaw_joint","waist_roll_joint","waist_pitch_joint","left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint","left_elbow_joint","left_wrist_roll_joint","left_wrist_pitch_joint","left_wrist_yaw_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint","right_elbow_joint","right_wrist_roll_joint","right_wrist_pitch_joint","right_wrist_yaw_joint"]
    assert actual==expected
    sess=ort.InferenceSession(str(POLICY),providers=["CPUExecutionProvider"])
    assert [(i.name,i.shape) for i in sess.get_inputs()]==[("actor_obs",[1,575])]
    assert [(i.name,i.shape) for i in sess.get_outputs()]==[("action",[1,29])]
    default=np.array(cfg["DEFAULT_DOF_ANGLES"],dtype=float)
    kp=np.array(cfg["MOTOR_KP"],dtype=float)
    kd=np.array(cfg["MOTOR_KD"],dtype=float)
    effort=np.array(cfg["motor_effort_limit_list"],dtype=float)
    lower=np.array(cfg["motor_pos_lower_limit_list"],dtype=float)
    upper=np.array(cfg["motor_pos_upper_limit_list"],dtype=float)
    data=mujoco.MjData(model)
    data.qpos[:]=model.qpos0
    data.qpos[7:]=default
    mujoco.mj_forward(model,data)
    def advance(target):
        for _ in range(4):
            tau=np.clip(kp*(target-data.qpos[7:])-kd*data.qvel[6:],-effort,effort)
            data.ctrl[:6]=0
            data.ctrl[6:]=tau
            mujoco.mj_step(model,data)
    # Official get-ready has converged to the default posture before policy control.
    for _ in range(round(a.warmup / 0.02)): advance(default)
    warmup={"end_root_height":float(data.qpos[2]),"end_rpy":rpy(data.qpos[3:7])}
    obs_names=sorted(cfg["obs_dict"]["actor_obs"])
    obs_dim=sum(cfg["obs_dims"][name] for name in obs_names)
    assert obs_dim==115
    history=np.zeros((5,obs_dim),dtype=np.float32)
    last_action=np.zeros(29)
    qpos_rows=[];qvel_rows=[];actions=[];contacts=[]
    command=np.array([a.vx,a.vy,a.yaw],dtype=float)
    stand=float(any(abs(command)>1e-6))
    feet=[set() for _ in range(2)]
    for i in range(model.ngeom):
        body=model.body(model.geom_bodyid[i]).name or ""
        for k,side in enumerate(("left","right")):
            if body==side+"_ankle_roll_link" or (side=="left" and body.startswith("dummy_lf_")):
                feet[k].add(i)
    assert all(feet),feet
    floor=model.geom("floor").id
    for step in range(round(a.duration/0.02)):
        quat=data.qpos[3:7]
        obs={
            "actions":last_action,
            "base_ang_vel":data.qvel[3:6],
            "command_ang_vel":np.array([a.yaw]),
            "command_base_height":np.array([cfg["DESIRED_BASE_HEIGHT"]]),
            "command_lin_vel":np.array([a.vx,a.vy]),
            "command_stand":np.array([stand]),
            "command_waist_dofs":np.zeros(3),
            "dof_pos":data.qpos[7:]-default,
            "dof_vel":data.qvel[6:],
            "projected_gravity":inverse_rotate(quat,np.array([0,0,-1.])),
            "ref_upper_dof_pos":default[15:],
        }
        vec=np.concatenate([obs[n]*float(cfg["obs_scales"][n]) for n in obs_names]).astype(np.float32)
        assert vec.shape==(115,) and np.isfinite(vec).all()
        history[:-1]=history[1:]
        history[-1]=vec
        action=sess.run(["action"],{"actor_obs":history.reshape(1,-1)})[0][0].astype(float)
        assert action.shape==(29,) and np.isfinite(action).all()
        last_action=np.clip(action,-100,100)
        target=np.clip(default+0.25*last_action,lower,upper)
        advance(target)
        qpos_rows.append(data.qpos.copy())
        qvel_rows.append(data.qvel.copy())
        actions.append(action.copy())
        contacts.append([float(any(floor in (data.contact[j].geom1,data.contact[j].geom2) and bool({data.contact[j].geom1,data.contact[j].geom2}&ids) for j in range(data.ncon))) for ids in feet])
        if data.qpos[2]<0.45 or max(abs(x) for x in rpy(data.qpos[3:7])[:2])>1.0:
            print(json.dumps({"status":"physical_failure","step":step,"height":float(data.qpos[2]),"rpy":rpy(data.qpos[3:7])}),flush=True)
            break
    qpos=np.asarray(qpos_rows);qvel=np.asarray(qvel_rows);actions=np.asarray(actions)
    if not len(qpos):
        raise RuntimeError("FALCON produced no rollout states")
    xy=qpos[-1,:2]-qpos[0,:2]
    report={"name":a.name,"status":"complete" if len(qpos)==round(a.duration/0.02) else "physical_failure",
            "command":command.tolist(),"control_steps":len(qpos),"warmup":warmup,
            "min_root_height":float(qpos[:,2].min()),"max_abs_roll":float(max(abs(rpy(q)[0]) for q in qpos[:,3:7])),"max_abs_pitch":float(max(abs(rpy(q)[1]) for q in qpos[:,3:7])),
            "displacement_xy":xy.tolist(),"final_yaw":float(rpy(qpos[-1,3:7])[2]),
            "mean_action_abs":float(np.mean(np.abs(actions))),"max_action_abs":float(np.max(np.abs(actions))),
            "contact_fraction":np.asarray(contacts).mean(axis=0).tolist(),
            "policy_sha256":sha(POLICY),"model_sha256":sha(SCENE),"config_sha256":sha(CFG),
            "mujoco_version":mujoco.__version__,"onnxruntime_version":ort.__version__,
            "obs_order":obs_names,"obs_dim":115,"history":5,"source_commit":"a967a6d8494f57777cf8d266a644ac8e45833301",
            "headless_no_sdk":True,"upper_body_ik_enabled":False,"elastic_band_enabled":False,"external_force_enabled":False,"test_time_gradient_updates":0}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,qpos=qpos,qvel=qvel,actions=actions,contacts=np.asarray(contacts),report=json.dumps(report))
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()

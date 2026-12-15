"""SDK2 state decoding and command encoding; transport.py owns live publication."""
from __future__ import annotations

from pathlib import Path
import json
import os
import re

from functools import lru_cache
import threading
import time

from deploy.types import SensorState
from deploy.safety import SafetyFault


_windows_crc_ready = False


def enable_windows_crc():
    global _windows_crc_ready
    if os.name != "nt" or _windows_crc_ready:
        return
    import ctypes
    from unitree_sdk2py.utils.crc import CRC

    library_path = Path(__file__).resolve().parent / "vendor/choreo-crc-install/bin/choreo_crc.dll"
    if not library_path.is_file():
        raise RuntimeError("Windows native CRC library missing; run deploy/install.ps1")
    library = ctypes.CDLL(str(library_path))
    library.crc32_core.argtypes = (ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32)
    library.crc32_core.restype = ctypes.c_uint32

    def native_crc(self, data):
        words = (ctypes.c_uint32 * len(data))(*data)
        return library.crc32_core(words, len(data))

    CRC._crc_py = native_crc
    _windows_crc_ready = True


def initialize_channel(domain_id, interface):
    from unitree_sdk2py.core import channel

    if os.name == "nt" and interface is not None:
        enable_windows_crc()
        # The pinned SDK writes its diagnostic log under /tmp for named interfaces.
        config, count = re.subn(
            r"\s*<Tracing>.*?</Tracing>",
            "",
            channel.ChannelConfigHasInterface,
            count=1,
            flags=re.DOTALL,
        )
        if count != 1:
            raise ValueError("pinned SDK channel configuration changed")
        channel.ChannelConfigHasInterface = config
    elif os.name == "nt":
        enable_windows_crc()
    channel.ChannelFactoryInitialize(domain_id, interface)


def decode_lowstate(message, *, received_at, stop_requested=False):
    if int(message.mode_pr) != 0:
        raise ValueError("expected serial PR feedback; parallel AB is unsupported")
    if len(message.motor_state) < 29:
        raise ValueError("LowState contains fewer than 29 motor slots")
    motors = message.motor_state[:29]
    return SensorState(
        received_at=received_at,
        tick=int(message.tick),
        q=[m.q for m in motors],
        dq=[m.dq for m in motors],
        quat=message.imu_state.quaternion,
        gyro=message.imu_state.gyroscope,
        mode_machine=int(message.mode_machine),
        motor_fault=any(int(m.motorstate) != 0 for m in motors),
        stop_requested=stop_requested,
    )


class LowStateReader:
    def __init__(self, interface, domain_id):
        if not interface or not isinstance(domain_id, int) or domain_id < 0:
            raise ValueError("explicit network interface and non-negative DDS domain required")
        self.interface, self.domain_id = interface, domain_id
        self.subscriber = None
        self.lock = threading.Lock()
        self.latest = self.error = None

    def start(self):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.crc = CRC()
        initialize_channel(self.domain_id, self.interface)
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        # Direct callback, no application-side backlog presented as fresh data.
        self.subscriber.Init(self._receive, 0)

    def _receive(self, message):
        received_at = time.monotonic()
        try:
            if self.crc.Crc(message) != message.crc:
                raise ValueError("LowState CRC mismatch")
            state = decode_lowstate(message, received_at=received_at)
            record = state.to_dict()
            record["wireless_remote"] = list(message.wireless_remote)
            record["motor_temperature"] = [list(m.temperature) for m in message.motor_state[:29]]
            record["motor_status"] = [int(m.motorstate) for m in message.motor_state[:29]]
            with self.lock:
                self.latest = record
        except Exception as exc:
            with self.lock:
                self.error = str(exc)  # latched; a later good sample cannot clear it

    def snapshot(self):
        if not self.lock.acquire(timeout=0.001):
            raise RuntimeError("LowState callback lock deadline")
        try:
            if self.error:
                raise RuntimeError(self.error)
            return self.latest
        finally:
            self.lock.release()

    def close(self):
        if self.subscriber is not None:
            self.subscriber.Close()
            self.subscriber = None


def encode_candidate_lowcmd(command, mode_machine):
    """Encode a previously guarded serial-PR command; extra slots are disabled."""
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_

    if not isinstance(mode_machine, int) or not 0 <= mode_machine <= 255:
        raise ValueError("mode_machine must come from valid LowState")
    message = unitree_hg_msg_dds__LowCmd_()
    message.mode_pr, message.mode_machine = 0, mode_machine
    for motor in message.motor_cmd:
        motor.mode = 0
        motor.q = motor.dq = motor.tau = motor.kp = motor.kd = 0.0
    for i in range(29):
        motor = message.motor_cmd[i]
        motor.mode = 1
        motor.q, motor.kp, motor.kd = (
            float(command.q[i]),
            float(command.kp[i]),
            float(command.kd[i]),
        )
    message.crc = _command_crc().Crc(message)
    return message


@lru_cache(maxsize=1)
def _command_crc():
    from unitree_sdk2py.utils.crc import CRC

    enable_windows_crc()
    return CRC()


def remote_buttons(raw):
    if len(raw) != 40 or any(not isinstance(x, int) or not 0 <= x <= 255 for x in raw):
        raise SafetyFault("invalid remote packet")
    return raw[2] | raw[3] << 8


def verify_sdk_revision(expected):
    # pip VCS installations record the immutable commit in direct_url.json.
    import importlib.metadata

    for distribution in importlib.metadata.distributions():
        if "unitree_sdk2py" in (distribution.read_text("top_level.txt") or "").split():
            raw = distribution.read_text("direct_url.json")
            if raw and json.loads(raw).get("vcs_info", {}).get("commit_id") == expected:
                return
    # Official setup.py omits CRC .so files from wheels; editable source retains them.
    import unitree_sdk2py
    import subprocess

    source = Path(unitree_sdk2py.__file__).resolve().parent.parent
    if (source / ".git").exists():
        revision = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        clean = (
            subprocess.run(
                ["git", "-C", str(source), "diff", "--quiet", "HEAD"], check=False
            ).returncode
            == 0
        )
        if revision == expected and clean:
            return
    raise ValueError("installed SDK lacks matching clean pinned source; use deploy installer")


class SDKTransport:
    def __init__(self, config):
        verify_sdk_revision(config["hardware"]["sdk_revision"])
        hw = config["hardware"]
        self.reader = LowStateReader(hw["interface"], hw["domain_id"])
        self.publisher = None
        self.reader.start()

    def read(self):
        return self.reader.snapshot()

    def acquire(self):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

        client = MotionSwitcherClient()
        client.SetTimeout(3.0)
        client.Init()
        status, result = client.CheckMode()
        if status != 0:
            raise SafetyFault(f"MotionSwitcher CheckMode failed: {status}")
        if result.get("name"):
            status, _ = client.ReleaseMode()
            if status != 0:
                raise SafetyFault(f"MotionSwitcher ReleaseMode failed: {status}")
        status, result = client.CheckMode()
        if status != 0 or result.get("name"):
            raise SafetyFault("high-level controller still owns the robot")
        self.publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.publisher.Init()

    def write(self, command, state):
        result = self.publisher.Write(encode_candidate_lowcmd(command, state.mode_machine))
        if result is False:
            raise SafetyFault("DDS LowCmd write failed")

    def close(self):
        if self.publisher is not None:
            self.publisher.Close()
        self.reader.close()

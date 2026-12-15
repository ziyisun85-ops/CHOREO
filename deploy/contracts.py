"""Shared deployment constants; standard-library-only for the installer."""

PROTOCOL = "real_robot_deploy_v1"
# Project registry and live policy adapters are separate admission layers.
PROJECT_TRACKER_IDS = (
    "gmt_g1",
    "sonic_g1",
    "opentrack_g1",
    "twist2_g1",
    "hact_g1",
    "holomotion_g1",
)
LIVE_ADAPTER_IDS = ("gmt_g1", "sonic_g1")
CONTROL_HZ = 50
CONTROL_DT = 1.0 / CONTROL_HZ
CONTROL_JITTER_S = 0.002
PUBLISH_HZ = 500
SDK_REVISION = "814556d15970dd2ecf1c9984e845ca02ab07e206"
CYCLONEDDS_VERSION = "0.10.2"
CYCLONEDDS_REVISION = "9995905bce6c4cf9f740d6438bbf7fcfd1c83dfd"


if __name__ == "__main__":
    # install.sh reads these before the deployment environment exists.
    print(SDK_REVISION, CYCLONEDDS_VERSION, CYCLONEDDS_REVISION)

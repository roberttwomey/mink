"""Stream mink IK joint angles to a real UFACTORY xArm 7 (servo mode).

    mjpython examples/arm_xarm7_stream.py 192.168.1.xxx
    mjpython examples/arm_xarm7_stream.py --dry-run          # no robot needed

Drag the red target box in the viewer (double-click it, then Ctrl+right-drag to
move, Ctrl+left-drag to rotate). The IK is arm_xarm7.py's; the streaming, its
safety layers and the options are in ufactory_stream.py. By default streaming
starts from the arm's current joints; --start home first moves it slowly to the
model's home pose. On exit the arm is put back in position mode (mode 0); it is
not moved home.

FIRST RUN ON HARDWARE: keep the default (slow) speed, keep a hand on the e-stop,
and start from a pose with clearance around the arm.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from arm_xarm7 import build_ik, clamp_target, load_model  # noqa: E402
from ufactory_stream import RobotSpec, run  # noqa: E402


def check_arm(arm):
    if arm.axis != 7:
        return f"reports {arm.axis} axes."
    return None


XARM7 = RobotSpec(
    name="xArm 7",
    n_joints=7,
    max_joint_speed_deg=180.0,
    load_model=load_model,
    build_ik=build_ik,
    clamp_target=clamp_target,
    check_arm=check_arm,
)

if __name__ == "__main__":
    run(XARM7, __doc__)

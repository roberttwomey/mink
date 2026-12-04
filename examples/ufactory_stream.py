"""Shared code for streaming mink IK joint angles to a real UFACTORY arm.

Used by arm_xarm7_stream.py and arm_lite6_stream.py. Each of those supplies a
RobotSpec (model, IK setup, workspace clamp, and a check that the connected arm
is the right model) and calls run().

Drag the red target box in the viewer (double-click it, then Ctrl+right-drag to
move, Ctrl+left-drag to rotate). The IK solves joint angles at 200 Hz; a
separate thread sends them to the arm with set_servo_angle_j at a fixed rate
(default 100 Hz).

Safety layers, in order:
  1. Workspace box clamp on the target, joint limits and collision avoidance (IK).
  2. Joint speed cap in the IK and again in the sender (--max-joint-speed).
  3. Sender clamps every command to the model's joint limits.
  4. Watchdog: if the IK stops updating (viewer stalls), the sender stops sending
     and the arm holds its last commanded position.
  5. Any SDK error code, controller error or state 4 stops streaming, and so
     does a non-finite (NaN) joint target from the IK.
On exit the arm is put back in position mode (mode 0); it is not moved home.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

import mujoco
import mujoco.viewer
import numpy as np
from loop_rate_limiters import RateLimiter

import mink

WATCHDOG_S = 0.25  # hold if the IK has not produced a new solution for this long
HOME_SPEED = np.radians(20.0)  # rad/s for the optional move to the model's home pose
HOME_ACC = np.radians(200.0)


@dataclass
class RobotSpec:
    name: str  # e.g. "xArm 7", used in messages
    n_joints: int
    max_joint_speed_deg: float  # hardware limit per joint, deg/s
    load_model: Callable[[], mujoco.MjModel]
    build_ik: Callable  # (model, max_joint_vel) -> object with configuration, tasks, ...
    clamp_target: Callable[[mink.SE3], mink.SE3]
    # Returns None if the connected arm is this model, else a reason it is not.
    check_arm: Callable[[object], str | None]
    # Start pose (rad) for --start home and the dry-run arm; None = model keyframe "home".
    home: np.ndarray | None = None
    home_name: str = "the model's home pose"
    default_start: str = "current"


class DryRunArm:
    """Stand-in for XArmAPI: accepts the same calls, moves instantly."""

    error_code = 0
    state = 0
    mode = 0
    connected = True

    def __init__(self, n_joints: int, start) -> None:
        self.axis = n_joints
        self.angles = list(start) + [0.0] * (7 - n_joints)  # the SDK always returns 7
        self.n_servo = 0

    def motion_enable(self, enable=True):
        return 0

    def set_mode(self, mode=0):
        self.mode = mode
        return 0

    def set_state(self, state=0):
        self.state = state
        return 0

    def get_servo_angle(self, is_radian=True):
        return 0, list(self.angles)

    def set_servo_angle(self, angle=None, wait=True, is_radian=True, **kw):
        self.angles[: len(angle)] = list(angle)
        return 0

    def set_servo_angle_j(self, angles, is_radian=True, **kw):
        if self.mode != 1:
            return 1  # the real controller rejects servo commands outside mode 1
        self.angles[: len(angles)] = list(angles)
        self.n_servo += 1
        return 0

    def register_error_warn_changed_callback(self, cb):
        pass

    def register_state_changed_callback(self, cb):
        pass

    def disconnect(self):
        self.connected = False


class JointStreamer(threading.Thread):
    """Sends the latest IK joint solution to the arm at a fixed rate."""

    def __init__(self, arm, q_start, joint_ranges, rate_hz, max_speed):
        super().__init__(daemon=True)
        self.arm = arm
        self.n = len(q_start)
        self.dt = 1.0 / rate_hz
        self.max_speed = max_speed  # rad/s
        self.lo, self.hi = joint_ranges[:, 0], joint_ranges[:, 1]
        self._lock = threading.Lock()
        self._target = np.array(q_start, dtype=float)
        self._target_time = time.monotonic()
        self.last_sent = np.array(q_start, dtype=float)
        self.stop_event = threading.Event()
        self.stop_reason = ""
        self.sent = 0
        self.held = 0
        self.max_lag = 0.0

    def set_target(self, q) -> None:
        q = np.array(q[: self.n], dtype=float)
        if not np.all(np.isfinite(q)):
            # Never forward NaN/inf to the arm; stop instead.
            self.stop(f"non-finite joint target from the IK: {q.tolist()}")
            return
        with self._lock:
            self._target = q
            self._target_time = time.monotonic()

    def stop(self, reason: str) -> None:
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()

    def run(self) -> None:
        next_tick = time.monotonic()
        last_send_time = next_tick
        while not self.stop_event.is_set():
            now = time.monotonic()
            with self._lock:
                target = self._target.copy()
                age = now - self._target_time
            if self.arm.error_code or self.arm.state == 4:
                self.stop(
                    f"controller error {self.arm.error_code} / state {self.arm.state}"
                )
                break
            if age > WATCHDOG_S:
                self.held += 1  # IK stalled: send nothing, the arm holds position
                last_send_time = now  # resume from rest, not with a catch-up step
            else:
                # Size the step from the real time since the last send, so a late
                # tick or two sends close together never exceed the speed cap.
                elapsed = min(now - last_send_time, 2.0 * self.dt)
                max_step = self.max_speed * elapsed
                step = np.clip(target - self.last_sent, -max_step, max_step)
                cmd = np.clip(self.last_sent + step, self.lo, self.hi)
                code = self.arm.set_servo_angle_j(cmd.tolist(), is_radian=True)
                if code != 0:
                    self.stop(f"set_servo_angle_j returned code {code}")
                    break
                self.last_sent = cmd
                last_send_time = now
                self.sent += 1
            next_tick += self.dt
            delay = next_tick - time.monotonic()
            if delay < 0:
                self.max_lag = max(self.max_lag, -delay)
                next_tick = time.monotonic() + self.dt  # fell behind: resync, don't burst
                delay = self.dt
            time.sleep(delay)


def connect(spec: RobotSpec, ip: str | None, dry_run: bool, home):
    if dry_run:
        print("Dry run: no robot, commands go to a stand-in arm.")
        return DryRunArm(spec.n_joints, home)
    from xarm.wrapper import XArmAPI

    arm = XArmAPI(ip, is_radian=True)
    if not arm.connected:
        sys.exit(f"Could not connect to the arm at {ip}.")
    problem = spec.check_arm(arm)
    if problem:
        arm.disconnect()
        sys.exit(f"Arm at {ip}: {problem} This script is for the {spec.name}.")
    if arm.error_code:
        arm.disconnect()
        sys.exit(
            f"Controller has error {arm.error_code}. Clear it (UFACTORY Studio or "
            "arm.clean_error()) after checking why, then run again."
        )
    arm.motion_enable(enable=True)
    arm.set_mode(0)
    arm.set_state(0)
    time.sleep(0.2)
    return arm


def parse_args(spec: RobotSpec, doc: str, argv=None):
    ap = argparse.ArgumentParser(
        description=doc.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("ip", nargs="?", help="arm controller IP address")
    ap.add_argument("--dry-run", action="store_true", help="run without a robot")
    ap.add_argument("--rate", type=float, default=100.0, help="send rate in Hz (default 100)")
    ap.add_argument(
        "--max-joint-speed",
        type=float,
        default=30.0,
        help=f"per-joint speed cap in deg/s (default 30; {spec.name} max "
        f"{spec.max_joint_speed_deg:.0f})",
    )
    ap.add_argument(
        "--start",
        choices=["current", "home"],
        default=spec.default_start,
        help=f"'current': start from the arm's current joints; 'home': first move "
        f"the arm slowly to {spec.home_name} (default: {spec.default_start})",
    )
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args(argv)
    if not args.dry_run and not args.ip:
        ap.error("give the arm's IP address, or use --dry-run")
    if not 1.0 <= args.max_joint_speed <= spec.max_joint_speed_deg:
        ap.error(
            f"--max-joint-speed must be between 1 and {spec.max_joint_speed_deg:.0f} deg/s"
        )
    if not 10.0 <= args.rate <= 250.0:
        ap.error("--rate must be between 10 and 250 Hz")
    return args


def run(spec: RobotSpec, doc: str, argv=None) -> None:
    args = parse_args(spec, doc, argv)
    n = spec.n_joints
    max_speed = np.radians(args.max_joint_speed)

    model = spec.load_model()
    ik = spec.build_ik(model, max_joint_vel=max_speed)
    jids = [model.joint(f"joint{i}").id for i in range(1, n + 1)]
    joint_ranges = np.array([model.jnt_range[j] for j in jids])
    home = (
        np.array(spec.home, dtype=float)
        if spec.home is not None
        else model.key("home").qpos[:n].copy()
    )

    arm = connect(spec, args.ip, args.dry_run, home)
    streamer = None
    def read_joints():
        code, angles = arm.get_servo_angle(is_radian=True)
        if code != 0:
            sys.exit(f"get_servo_angle failed with code {code}.")
        return np.array(angles[:n], dtype=float)

    deg = lambda q: np.round(np.degrees(q), 1).tolist()  # noqa: E731
    try:
        q_now = read_joints()
        print("Arm joints now (deg):", deg(q_now))
        if args.start == "home":
            print(f"Will first move to {spec.home_name} (deg): {deg(home)} "
                  f"at {np.degrees(HOME_SPEED):.0f} deg/s.")
        if not args.yes and not args.dry_run:
            input(
                f"Then streaming to the {spec.name} at {args.rate:.0f} Hz, max "
                f"{args.max_joint_speed:.0f} deg/s. Hand on the e-stop? Press Enter to "
                "start (Ctrl-C to abort) "
            )
        if args.start == "home":
            code = arm.set_servo_angle(
                angle=home.tolist(), speed=HOME_SPEED, mvacc=HOME_ACC, wait=True,
                is_radian=True,
            )
            if code != 0:
                sys.exit(f"Move to {spec.home_name} failed with code {code}.")
        q0 = read_joints()
        outside = (q0 < joint_ranges[:, 0] - 1e-3) | (q0 > joint_ranges[:, 1] + 1e-3)
        if outside.any():
            bad = [
                f"J{i + 1}={np.degrees(q0[i]):.1f} (allowed "
                f"{np.degrees(joint_ranges[i, 0]):.0f}..{np.degrees(joint_ranges[i, 1]):.0f})"
                for i in np.where(outside)[0]
            ]
            sys.exit(
                f"Arm is outside the IK's joint limits: {', '.join(bad)}. Move it into "
                "range first (or use --start home)."
            )
        print("Start joints (deg):", deg(q0))

        # Seed the IK with the arm's real joints so the first command is a no-op.
        data = ik.configuration.data
        data.qpos[:n] = q0
        ik.configuration.update(data.qpos)
        ik.posture_task.set_target(ik.configuration.q)
        mink.move_mocap_to_frame(model, data, "target", "attachment_site", "site")

        def on_error(d):
            if d and d.get("error_code"):
                streamer and streamer.stop(f"controller error {d['error_code']}")

        def on_state(d):
            if d and d.get("state") == 4:
                streamer and streamer.stop("controller entered state 4 (stopped)")

        arm.register_error_warn_changed_callback(on_error)
        arm.register_state_changed_callback(on_state)

        arm.set_mode(1)  # servo mode: set_servo_angle_j streaming
        arm.set_state(0)
        time.sleep(0.1)

        streamer = JointStreamer(arm, q0, joint_ranges, args.rate, max_speed)
        streamer.start()

        with mujoco.viewer.launch_passive(
            model=model, data=data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            mujoco.mjv_defaultFreeCamera(model, viewer.cam)
            rate = RateLimiter(frequency=200.0, warn=False)
            t_report = time.monotonic()
            while viewer.is_running() and not streamer.stop_event.is_set():
                T_wt = mink.SE3.from_mocap_name(model, data, "target")
                ik.end_effector_task.set_target(spec.clamp_target(T_wt))
                vel = mink.solve_ik(
                    ik.configuration, ik.tasks, rate.dt, "daqp", damping=1e-3,
                    limits=ik.limits,
                )
                ik.configuration.integrate_inplace(vel, rate.dt)
                streamer.set_target(ik.configuration.q)
                mujoco.mj_camlight(model, data)
                viewer.sync()
                if time.monotonic() - t_report > 5.0:
                    print(
                        f"sent {streamer.sent}  held {streamer.held}  "
                        f"max lag {streamer.max_lag * 1000:.1f} ms"
                    )
                    t_report = time.monotonic()
                rate.sleep()
        if streamer and not streamer.stop_reason:
            streamer.stop("viewer closed")
    except KeyboardInterrupt:
        if streamer:
            streamer.stop("Ctrl-C")
    finally:
        if streamer:
            streamer.stop("exiting")
            streamer.join(timeout=1.0)
            print(
                f"Stopped: {streamer.stop_reason}. Sent {streamer.sent} commands, "
                f"held {streamer.held} ticks, max lag {streamer.max_lag * 1000:.1f} ms."
            )
        try:
            arm.set_mode(0)  # back to position mode; arm stays where it is
            arm.set_state(0)
        finally:
            arm.disconnect()

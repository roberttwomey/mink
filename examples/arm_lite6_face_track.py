"""Lite 6 face tracking with a webcam mounted on the flange (eye-in-hand).

    python examples/arm_lite6_face_track.py 192.168.4.16
    python examples/arm_lite6_face_track.py --dry-run        # no robot needed
    python examples/arm_lite6_face_track.py --list-cameras   # find --camera index
    mjpython examples/arm_lite6_face_track.py 192.168.4.16 --viewer   # 3D view too
    python examples/arm_lite6_face_track.py 192.168.4.16 --calibrate   # measure --cam-roll

Run with plain python, not mjpython: the OpenCV window needs the main thread.
With --viewer, run with mjpython instead: the MuJoCo viewer shows the arm, the
estimated face position (orange sphere) and the flange target (red box), with the
camera feed inset in the corner, in place of the OpenCV window.

The arm moves slowly to UFACTORY's Initial Position, glides to a "look" pose in
front of the robot (camera level, pointing along +x), then turns the camera to
keep the largest face centred. It also moves to keep about --distance (default
0.5 m) from the face, moving along the line between the face and LOOK_POSITION:
it comes forward as you move away and backs off as you lean in, within --travel
(default 0.12 m) of LOOK_POSITION (--travel 0 turns this off). Backing off towards
the robot can stop a few cm short where the collision limits keep the wrist off
the base. Faces are found with MediaPipe Face Landmarker (the successor of Face
Mesh). The camera aims between the eyes, and the face's distance is estimated
from the spacing of the outer eye corners (about EYE_WIDTH_M apart on an adult),
using the landmarks' depth so a turned head does not look further away.
The horizon stays level, so the USB cable is not wound up.

When the face is lost, the arm first keeps following the face's last motion
for LOST_HOLD_S, then stays where it is and sweeps the camera in a slow
figure-eight (SEARCH_YAW_DEG side to side, SEARCH_PITCH_DEG up and down) around
where the face was heading. If no face turns up within --search-time (default
8 s) it eases back to the front and settles there.

Each detected face is turned into a direction in the world using the camera
pose at the moment the frame was captured, so camera latency does not make the
arm overshoot. To follow someone walking round the robot, joint1 turns the whole
look pose (camera position and straight-ahead direction) to face them, up to
--max-azimuth (default 150 deg) either side of the front, which keeps the camera
cable from wrapping round the base. The gaze is limited to a cone around that
direction.

Smoothing: the face position is filtered with a One Euro filter (heavy smoothing
when the face is still, light when it moves), and the IK loop follows the gaze
and position targets through a critically damped spring at SPRING_HZ, so the arm
moves in smooth curves rather than 30 Hz steps.

Keys: space pauses/resumes tracking; q or Esc quits (OpenCV window), or close the
MuJoCo viewer window.
Quitting (q, Esc, closing the viewer, or Ctrl-C) moves the arm back to the
front-facing look pose at 20 deg/s; Ctrl-C again stops that move. After an error
or a controller stop the arm stays where it is.

Safety: everything in arm_lite6.py's IK (joint limits, joint5 limit, self- and
floor-collision avoidance) plus the camera body as a collision cylinder, joint4
and joint6 kept near their look-pose angles (cable), and the streamer from
ufactory_stream.py (speed cap, watchdog, error stops). On exit the arm is put
back in position mode where it is; it is not moved home.

--dry-run sends nothing to a robot. The camera is then treated as fixed at the
look pose, so you can try the tracking with any webcam pointed at you.

Set --cam-roll for how the camera is rotated on the flange: the angle (deg) from
the flange x axis to the image's x axis (rightwards), about the flange z axis.
If it is off by more than ~15 deg the arm turns the wrong way and can lose the
face. --calibrate measures it: at the look pose it turns the camera 8 deg left,
measures how the image shifts (phase correlation), compares that with the shift
the model predicts, prints the --cam-roll to use, and stops. Point the camera at
a scene with some texture (not a blank wall) for this.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import mujoco
import numpy as np
from loop_rate_limiters import RateLimiter
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

import mink

sys.path.insert(0, str(Path(__file__).parent))
from arm_lite6 import INITIAL_POSITION, build_ik, clamp_target, load_model  # noqa: E402
from arm_lite6_stream import LITE6  # noqa: E402
from ufactory_stream import HOME_ACC, HOME_SPEED, JointStreamer, connect  # noqa: E402

_HERE = Path(__file__).parent
MODEL_PATH = _HERE / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
# Landmark indices in MediaPipe's 478-point face mesh.
IRIS_CENTRES = (468, 473)
EYE_CORNERS = (33, 263)  # outer corners

CAMERA_LATENCY = 0.08  # s, from exposure to cv2 read(); used to look up the pose

LOOK_POSITION = np.array([0.33, 0.0, 0.32])  # flange position while tracking (m)
LOOK_YAW_DEG = 0.0  # straight-ahead direction (0 = robot +x)
YAW_LIMIT_DEG = 60.0  # gaze cone around the look direction
AZIMUTH_LIMIT_DEG = 150.0  # joint1 may turn the look pose this far either side (--max-azimuth)
AZIMUTH_MIN_RADIUS = 0.15  # m; nearer the base axis than this, a face's bearing is not used
PITCH_LIMITS_DEG = (-25.0, 40.0)  # down / up from horizontal
EYE_WIDTH_M = 0.09  # outer eye corner to corner, adult, for the face's distance
FOLLOW_DISTANCE = 0.5  # m, camera-to-face distance to keep (--distance)
TRAVEL_RADIUS = 0.12  # m, how far the camera may move from LOOK_POSITION (--travel);
# straight ahead the Lite 6 holds the camera level out to x = 0.45 m
# One Euro filter on the face position (m): the cutoff rises from FILTER_MIN_CUTOFF
# by FILTER_BETA Hz per m/s of face speed. Lower min cutoff = steadier, more lag.
FILTER_MIN_CUTOFF = 0.5  # Hz
FILTER_BETA = 4.0  # Hz per (m/s)
SPRING_HZ = 2.0  # natural frequency of the target spring; lower = smoother, more lag
RETURN_SPEED_M = 0.05  # m/s when easing back to LOOK_POSITION
# Face lost: follow its last motion, then search around there, then go home.
LOST_HOLD_S = 0.5  # s of following the face's last motion before searching
PREDICT_S = 0.5  # s of that motion to extrapolate, at most
PREDICT_MAX_SPEED = 0.5  # m/s, cap on the extrapolated face speed
SEARCH_TIME_S = 8.0  # s of searching before easing back to the front (--search-time)
SEARCH_YAW_DEG = 20.0  # figure-eight half-width, side to side
SEARCH_PITCH_DEG = 8.0  # figure-eight half-height, up and down
SEARCH_PERIOD_S = 5.0  # s per side-to-side sweep
SEARCH_RAMP_S = 1.5  # s to grow the sweep to full size
RETURN_SPEED_DEG = 15.0  # deg/s when easing back
CAM_ROLL_DEG = 91.0  # measured with --calibrate on the Kiyo bracket (2026-12-04)
CALIBRATION_YAW_DEG = 8.0
READY_POS_TOL = 0.005  # m, look pose reached when within these
READY_ROT_TOL = np.radians(3.0)
J4_HALF_RANGE = np.radians(60.0)  # cable: keep the wrist from twisting far
J6_MARGIN = np.radians(60.0)

N = 6
DT_IK = 1.0 / 200.0


# ----------------------------------------------------------------- geometry ---


def rot_z(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def camera_from_gaze(g: np.ndarray) -> np.ndarray:
    """World rotation of a level camera (OpenCV axes: x right, y down, z forward)
    looking along g."""
    z = g / np.linalg.norm(g)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def gaze_from_yaw_pitch(yaw: float, pitch: float) -> np.ndarray:
    return np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])


def wrap_angle(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def look_position(azimuth: float) -> np.ndarray:
    """LOOK_POSITION turned about the base axis by azimuth (rad)."""
    return rot_z(np.degrees(azimuth)) @ LOOK_POSITION


def clamp_gaze(g: np.ndarray, azimuth: float = 0.0) -> np.ndarray:
    """Limit the gaze to the cone around the look direction turned by azimuth."""
    yaw0 = np.radians(LOOK_YAW_DEG) + azimuth
    yaw = np.arctan2(g[1], g[0]) - yaw0
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    pitch = np.arctan2(g[2], np.hypot(g[0], g[1]))
    yaw = np.clip(yaw, -np.radians(YAW_LIMIT_DEG), np.radians(YAW_LIMIT_DEG))
    pitch = np.clip(pitch, *np.radians(PITCH_LIMITS_DEG))
    return gaze_from_yaw_pitch(yaw + yaw0, pitch)


def slerp_dir(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    ang = np.arccos(np.clip(a @ b, -1.0, 1.0))
    if ang < 1e-9:
        return b.copy()
    return (np.sin((1 - t) * ang) * a + np.sin(t * ang) * b) / np.sin(ang)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.arccos(np.clip(a @ b, -1.0, 1.0)))


class OneEuroFilter:
    """One Euro filter (Casiez et al. 2012) for a vector signal: a low-pass filter
    whose cutoff rises with the signal's speed, so it removes jitter when still
    without adding much lag when moving."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * cutoff * dt))

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return self.x.copy()
        dt = max(t - self.t, 1e-3)
        self.t = t
        self.dx += self._alpha(dt, self.d_cutoff) * ((x - self.x) / dt - self.dx)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx)
        self.x += self._alpha(dt, cutoff) * (x - self.x)
        return self.x.copy()


# -------------------------------------------------------------------- model ---


def load_model_with_camera(cam_roll_deg: float) -> mujoco.MjModel:
    # arm_lite6.load_model() includes the camera cylinder and the joint5 limit.
    model = load_model(camera=True)
    # Keep joint4 and joint6 near the angles the look pose needs, so tracking can
    # never wind the camera cable round the wrist. With a level camera the look
    # pose has joint6 at about (90 - cam_roll) deg; the Initial Position has 0.
    model.jnt_range[model.joint("joint4").id] = (-J4_HALF_RANGE, J4_HALF_RANGE)
    j6_look = np.radians((90.0 - cam_roll_deg + 180.0) % 360.0 - 180.0)
    model.jnt_range[model.joint("joint6").id] = (
        min(0.0, j6_look) - J6_MARGIN,
        max(0.0, j6_look) + J6_MARGIN,
    )
    return model


def flange_target(
    gaze: np.ndarray, R_flange_cam: np.ndarray, position: np.ndarray = LOOK_POSITION
) -> mink.SE3:
    R_world_flange = camera_from_gaze(gaze) @ R_flange_cam.T
    return mink.SE3.from_rotation_and_translation(
        mink.SO3.from_matrix(R_world_flange), position
    )


def follow_position(
    face: np.ndarray, distance: float, travel: float, look: np.ndarray = LOOK_POSITION
) -> np.ndarray:
    """Camera position that keeps `distance` from the face, on the line from the
    face back towards `look`, limited to `travel` from `look`."""
    u = face - look
    n = np.linalg.norm(u)
    if n < 1e-6:
        return look.copy()
    offset = face - distance * (u / n) - look
    n_off = np.linalg.norm(offset)
    if n_off > travel:
        offset *= travel / n_off
    return look + offset


# ---------------------------------------------------------------- IK thread ---


class GazeIK(threading.Thread):
    """Solves the IK for the current gaze at 200 Hz and feeds the streamer."""

    def __init__(self, ik, R_flange_cam, q_start, streamer, spring_hz=SPRING_HZ):
        super().__init__(daemon=True)
        self.ik = ik
        self.R_flange_cam = R_flange_cam
        self.streamer = streamer
        self.lock = threading.Lock()
        # Targets set by the camera loop, and the spring-smoothed values the IK uses.
        self.target_gaze = gaze_from_yaw_pitch(np.radians(LOOK_YAW_DEG), 0.0)
        self.target_position = LOOK_POSITION.copy()
        self.gaze, self.position = self.target_gaze.copy(), self.target_position.copy()
        self.gaze_vel, self.position_vel = np.zeros(3), np.zeros(3)
        self.spring_hz = spring_hz
        self.history = deque(maxlen=200)  # (time, q) for pose-at-capture lookups
        self.ready = False  # look pose reached; tracking may start
        self.q_look = None  # joint angles at the look pose, once reached
        self.stop_event = threading.Event()
        self.error: Exception | None = None
        ik.configuration.update(q_start)
        ik.posture_task.set_target(ik.configuration.q)
        self.history.append((time.monotonic(), ik.configuration.q[:N].copy()))

    def set_gaze(self, g: np.ndarray) -> None:
        with self.lock:
            self.target_gaze = g

    def set_target(self, g: np.ndarray, position: np.ndarray) -> None:
        with self.lock:
            self.target_gaze = g
            self.target_position = position

    def get_target(self) -> tuple[np.ndarray, np.ndarray]:
        with self.lock:
            return self.target_gaze.copy(), self.target_position.copy()

    def get_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The smoothed gaze and position the IK is currently following."""
        with self.lock:
            return self.gaze.copy(), self.position.copy()

    def _spring_step(self, dt: float) -> None:
        w = 2.0 * np.pi * self.spring_hz  # critically damped: no overshoot
        with self.lock:
            tg, tp = self.target_gaze.copy(), self.target_position.copy()
        self.gaze_vel += (w * w * (tg - self.gaze) - 2.0 * w * self.gaze_vel) * dt
        self.position_vel += (w * w * (tp - self.position) - 2.0 * w * self.position_vel) * dt
        with self.lock:
            g = self.gaze + self.gaze_vel * dt
            self.gaze = g / np.linalg.norm(g)
            self.position = self.position + self.position_vel * dt

    def q_at(self, t: float) -> np.ndarray:
        with self.lock:
            hist = list(self.history)
        for ts, q in reversed(hist):
            if ts <= t:
                return q
        return hist[0][1]

    def run(self) -> None:
        ik = self.ik
        rate = RateLimiter(frequency=1.0 / DT_IK, warn=False)
        try:
            while not self.stop_event.is_set() and not self.streamer.stop_event.is_set():
                self._spring_step(DT_IK)
                gaze, position = self.get_pose()
                T = clamp_target(flange_target(gaze, self.R_flange_cam, position))
                ik.end_effector_task.set_target(T)
                vel = mink.solve_ik(
                    ik.configuration, ik.tasks, DT_IK, "daqp", damping=1e-3,
                    limits=ik.limits,
                )
                ik.configuration.integrate_inplace(vel, DT_IK)
                q = ik.configuration.q[:N].copy()
                self.streamer.set_target(q)
                with self.lock:
                    self.history.append((time.monotonic(), q))
                if not self.ready:
                    err = ik.end_effector_task.compute_error(ik.configuration)
                    if (np.linalg.norm(err[:3]) < READY_POS_TOL
                            and np.linalg.norm(err[3:]) < READY_ROT_TOL):
                        # From now on the posture task holds the look pose, which
                        # keeps the arm from drifting while the gaze moves.
                        ik.posture_task.set_target(ik.configuration.q)
                        self.q_look = q.copy()
                        self.ready = True
                rate.sleep()
        except Exception as e:  # surface solver errors to the main thread
            self.error = e
            self.streamer.stop(f"IK error: {e}")


# ------------------------------------------------------------------- camera ---


def list_cameras() -> None:
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            ok, frame = cap.read()
            print(f"camera {i}: {frame.shape[1]}x{frame.shape[0]}" if ok else f"camera {i}: opened, no frame")
        cap.release()


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        sys.exit(
            f"Could not open camera {index}. Check --list-cameras, and that this "
            "terminal app has camera access (System Settings > Privacy & Security > "
            "Camera)."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # newest frame, not a queue of old ones
    return cap


def make_detector():
    if not MODEL_PATH.exists():
        print(f"Downloading the MediaPipe face model to {MODEL_PATH} ...")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=4,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.FaceLandmarker.create_from_options(options)


@dataclass
class Face:
    u: float  # aim point (between the irises), pixels
    v: float
    eye_px: float  # outer eye corner spacing, pixels, with landmark depth (head turn)
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 around all landmarks, for drawing
    eyes: np.ndarray  # 2x2 iris centres in pixels, for drawing


def measure_faces(result, w: int, h: int) -> list[Face]:
    faces = []
    for landmarks in result.face_landmarks:
        # x, y are normalized to the image; z (depth) uses roughly the scale of x.
        pts = np.array([(p.x * w, p.y * h, p.z * w) for p in landmarks])
        a, b = pts[IRIS_CENTRES[0]], pts[IRIS_CENTRES[1]]
        # The iris landmarks' depth barely changes as the head turns, but the eye
        # corners' does, so the corners give the spacing.
        c0, c1 = pts[EYE_CORNERS[0]], pts[EYE_CORNERS[1]]
        (x0, y0), (x1, y1) = pts[:, :2].min(axis=0), pts[:, :2].max(axis=0)
        faces.append(Face(
            u=(a[0] + b[0]) / 2, v=(a[1] + b[1]) / 2,
            eye_px=float(np.linalg.norm(c0 - c1)),
            box=(int(x0), int(y0), int(x1), int(y1)),
            eyes=np.array([a[:2], b[:2]]),
        ))
    return faces


def largest_face(faces: list[Face]) -> Face | None:
    return max(faces, key=lambda f: f.eye_px, default=None)



def project(R_wc: np.ndarray, p_cam: np.ndarray, point: np.ndarray, focal, w, h):
    pc = R_wc.T @ (point - p_cam)
    return np.array([w / 2 + focal * pc[0] / pc[2], h / 2 + focal * pc[1] / pc[2]])


def grab_gray(cap, n_flush: int = 5) -> np.ndarray:
    frame = None
    for _ in range(n_flush):  # drop buffered frames so we get one taken now
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("camera stopped delivering frames")
    return np.float32(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))


def calibrate_roll(cap, gaze_ik, model, fk_data, site, cam_roll_deg, focal, w, h):
    """Turn the camera CALIBRATION_YAW_DEG left and compare the measured image shift
    with the shift predicted for the assumed roll. Returns the corrected roll (deg)
    and the phase-correlation response (low values mean an unreliable match)."""
    R_fc = rot_z(cam_roll_deg)

    def cam_pose():
        fk_data.qpos[:N] = gaze_ik.q_at(time.monotonic())
        mujoco.mj_kinematics(model, fk_data)
        R_wf = fk_data.site_xmat[site].reshape(3, 3).copy()
        return R_wf @ R_fc, fk_data.site_xpos[site].copy()

    straight = gaze_from_yaw_pitch(np.radians(LOOK_YAW_DEG), 0.0)
    time.sleep(1.0)
    R0, p0 = cam_pose()
    img0 = grab_gray(cap)
    gaze_ik.set_gaze(gaze_from_yaw_pitch(np.radians(LOOK_YAW_DEG + CALIBRATION_YAW_DEG), 0.0))
    time.sleep(1.5)
    R1, p1 = cam_pose()
    img1 = grab_gray(cap)
    gaze_ik.set_gaze(straight)
    window = cv2.createHanningWindow(img0.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(img0, img1, window)
    far = p0 + 5.0 * straight  # a point straight ahead, far compared with the camera offset
    predicted = project(R1, p1, far, focal, w, h) - project(R0, p0, far, focal, w, h)
    measured = np.array([dx, dy])
    # If the true roll is larger by e, image axes are rotated by e and a fixed shift
    # appears rotated by -e.
    e = np.arctan2(predicted[1], predicted[0]) - np.arctan2(measured[1], measured[0])
    e = (e + np.pi) % (2 * np.pi) - np.pi
    print(f"Image shift: predicted {np.round(predicted, 1).tolist()} px, measured "
          f"{np.round(measured, 1).tolist()} px (match strength {response:.2f})")
    print(f"Shift size ratio measured/predicted: "
          f"{np.linalg.norm(measured) / np.linalg.norm(predicted):.2f} (about 1 if --hfov is right)")
    return (cam_roll_deg + np.degrees(e)) % 360.0, response


# ----------------------------------------------------------------- displays ---


class OpenCvDisplay:
    """Camera feed with overlays in an OpenCV window (plain python)."""

    window = "Lite 6 face tracking (space: pause, q: quit)"

    def show(self, frame, lines, q, face_w, p_cam, position):
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2)
        cv2.imshow(self.window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return "quit"
        if key == ord(" "):
            return "pause"
        return None

    def close(self):
        cv2.destroyAllWindows()


class MujocoDisplay:
    """MuJoCo viewer (mjpython): the arm as commanded, the estimated face position,
    the flange target, and the camera feed inset in the bottom-right corner."""

    def __init__(self, model, data, viewer, keys):
        self.model, self.data, self.viewer, self.keys = model, data, viewer, keys
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)
        viewer.cam.lookat[:] = [0.35, 0.0, 0.3]
        viewer.cam.distance = 1.6
        viewer.cam.azimuth, viewer.cam.elevation = 210.0, -20.0
        self.target_mocap = model.body("target").mocapid[0]

    def show(self, frame, lines, q, face_w, p_cam, position):
        v = self.viewer
        if not v.is_running():
            return "quit"
        with v.lock():
            self.data.qpos[:N] = q
            if position is not None:
                self.data.mocap_pos[self.target_mocap] = position
            mujoco.mj_forward(self.model, self.data)
            scn = v.user_scn
            scn.ngeom = 0
            if face_w is not None and p_cam is not None:
                mujoco.mjv_initGeom(
                    scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.08, 0, 0]),
                    face_w, np.eye(3).flatten(), np.array([1.0, 0.6, 0.2, 0.6], np.float32))
                mujoco.mjv_initGeom(
                    scn.geoms[1], mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                    np.eye(3).flatten(), np.array([1.0, 0.6, 0.2, 1.0], np.float32))
                mujoco.mjv_connector(scn.geoms[1], mujoco.mjtGeom.mjGEOM_LINE, 3.0,
                                     p_cam, face_w)
                scn.ngeom = 2
        vp = v.viewport
        if vp is not None and vp.width > 0:
            w = max(160, vp.width // 3)
            h = int(w * frame.shape[0] / frame.shape[1])
            inset = cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2RGB)
            v.set_images((mujoco.MjrRect(vp.width - w - 10, 10, w, h), inset))
        v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                     "\n".join(lines), None))
        v.sync()
        action = None
        while self.keys:
            k = self.keys.pop(0)
            if k == 32:  # space
                action = "pause"
        return action

    def close(self):
        pass


# --------------------------------------------------------------------- main ---

STOP_QUIT = "quit from the display"
STOP_CTRL_C = "Ctrl-C"


def return_to_look_pose(arm, q_look: np.ndarray) -> None:
    """Move (position mode, HOME_SPEED) back to the front-facing look pose.
    Ctrl-C stops the move where it is."""
    print(f"Returning to the front-facing look pose at {np.degrees(HOME_SPEED):.0f} deg/s "
          "(Ctrl-C to stop) ...")
    time.sleep(0.2)  # let the controller settle into position mode
    try:
        code = arm.set_servo_angle(angle=q_look.tolist(), speed=HOME_SPEED,
                                   mvacc=HOME_ACC, wait=True, is_radian=True)
        print("Back at the look pose." if code == 0 else
              f"Return move failed with code {code}; the arm stays where it is.")
    except KeyboardInterrupt:
        arm.set_state(4)  # stop the move now
        print("Return stopped; the arm stays where it is.")


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("ip", nargs="?", help="Lite 6 controller IP address")
    ap.add_argument("--dry-run", action="store_true", help="run without a robot")
    ap.add_argument("--list-cameras", action="store_true", help="list cameras and exit")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--hfov", type=float, default=74.0,
                    help="camera horizontal field of view in deg (default 74)")
    ap.add_argument("--cam-roll", type=float, default=CAM_ROLL_DEG,
                    help="camera rotation on the flange in deg (see the docstring)")
    ap.add_argument("--rate", type=float, default=100.0, help="send rate in Hz")
    ap.add_argument("--max-joint-speed", type=float, default=30.0,
                    help="per-joint speed cap in deg/s (default 30, max 180)")
    ap.add_argument("--start", choices=["home", "current"], default="home",
                    help="'home' (default): first move slowly to the Initial Position; "
                         "'current': start from where the arm is")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    ap.add_argument("--distance", type=float, default=FOLLOW_DISTANCE,
                    help=f"camera-to-face distance to keep, m (default {FOLLOW_DISTANCE})")
    ap.add_argument("--search-time", type=float, default=SEARCH_TIME_S,
                    help=f"after losing the face, how long to search for it before "
                         f"easing back to the front, s (default {SEARCH_TIME_S:.0f})")
    ap.add_argument("--max-azimuth", type=float, default=AZIMUTH_LIMIT_DEG,
                    help=f"how far joint1 may turn to follow a face round the base, "
                         f"deg either side of the front (default {AZIMUTH_LIMIT_DEG:.0f}; "
                         f"0 = stay facing the front)")
    ap.add_argument("--travel", type=float, default=TRAVEL_RADIUS,
                    help=f"how far the camera may move to keep that distance, m "
                         f"(default {TRAVEL_RADIUS}; 0 = only turn)")
    ap.add_argument("--spring-hz", type=float, default=SPRING_HZ,
                    help=f"how quickly the arm follows the face, Hz (default {SPRING_HZ}); "
                         f"lower is smoother but lags more")
    ap.add_argument("--viewer", action="store_true",
                    help="show the MuJoCo viewer (run with mjpython) instead of the "
                         "OpenCV window")
    ap.add_argument("--calibrate", action="store_true",
                    help="measure --cam-roll at the look pose, print it and stop")
    args = ap.parse_args()
    if args.list_cameras:
        list_cameras()
        sys.exit(0)
    if not args.dry_run and not args.ip:
        ap.error("give the arm's IP address, or use --dry-run")
    if not 1.0 <= args.max_joint_speed <= 180.0:
        ap.error("--max-joint-speed must be between 1 and 180 deg/s")
    if not 10.0 <= args.rate <= 250.0:
        ap.error("--rate must be between 10 and 250 Hz")
    if not 0.0 <= args.travel <= 0.15:
        ap.error("--travel must be between 0 and 0.15 m")
    if not 0.3 <= args.distance <= 2.0:
        ap.error("--distance must be between 0.3 and 2.0 m")
    return args


def main() -> None:
    args = parse_args()
    max_speed = np.radians(args.max_joint_speed)
    R_flange_cam = rot_z(args.cam_roll)

    model = load_model_with_camera(args.cam_roll)
    ik = build_ik(model, max_joint_vel=max_speed)  # includes the camera geom
    joint_ranges = model.jnt_range[:N].copy()
    fk_data = mujoco.MjData(model)  # main thread's own data for pose-at-capture
    site = model.site("attachment_site").id

    # Camera and detector first, so a camera problem stops us before the arm moves.
    cap = open_camera(args.camera, args.width, args.height)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera opened but returned no frame.")
    detector = make_detector()
    img_h, img_w = frame.shape[:2]
    focal = (img_w / 2) / np.tan(np.radians(args.hfov) / 2)
    print(f"Camera {args.camera}: {img_w}x{img_h}, hfov {args.hfov:.0f} deg")

    arm = connect(LITE6, args.ip, args.dry_run, INITIAL_POSITION)
    streamer = gaze_ik = None
    deg = lambda q: np.round(np.degrees(q), 1).tolist()  # noqa: E731
    try:
        code, angles = arm.get_servo_angle(is_radian=True)
        if code != 0:
            sys.exit(f"get_servo_angle failed with code {code}.")
        print("Arm joints now (deg):", deg(angles[:N]))
        if not args.yes and not args.dry_run:
            first = ("move at 20 deg/s to the Initial Position, then " if args.start == "home"
                     else "")
            input(
                f"The arm will {first}turn the camera forward to look along +x at "
                f"{np.round(LOOK_POSITION, 2).tolist()} m and track faces (max "
                f"{args.max_joint_speed:.0f} deg/s). Hand on the e-stop? Press Enter "
                "to start (Ctrl-C to abort) "
            )
        if args.start == "home":
            code = arm.set_servo_angle(angle=INITIAL_POSITION.tolist(), speed=HOME_SPEED,
                                       mvacc=HOME_ACC, wait=True, is_radian=True)
            if code != 0:
                sys.exit(f"Move to the Initial Position failed with code {code}.")
        code, angles = arm.get_servo_angle(is_radian=True)
        q0 = np.array(angles[:N], dtype=float)
        outside = (q0 < joint_ranges[:, 0] - 1e-3) | (q0 > joint_ranges[:, 1] + 1e-3)
        if outside.any():
            bad = [f"J{i + 1}={np.degrees(q0[i]):.1f}" for i in np.where(outside)[0]]
            sys.exit(f"Arm is outside this example's joint limits ({', '.join(bad)}); "
                     "use --start home.")

        def on_error(d):
            if d and d.get("error_code") and streamer:
                streamer.stop(f"controller error {d['error_code']}")

        def on_state(d):
            if d and d.get("state") == 4 and streamer:
                streamer.stop("controller entered state 4 (stopped)")

        arm.register_error_warn_changed_callback(on_error)
        arm.register_state_changed_callback(on_state)
        arm.set_mode(1)
        arm.set_state(0)
        time.sleep(0.1)

        streamer = JointStreamer(arm, q0, joint_ranges, args.rate, max_speed)
        gaze_ik = GazeIK(ik, R_flange_cam, q0, streamer, args.spring_hz)
        streamer.start()
        gaze_ik.start()

        straight = gaze_from_yaw_pitch(np.radians(LOOK_YAW_DEG), 0.0)
        if args.calibrate:
            if args.dry_run:
                sys.exit("--calibrate needs the real arm (the camera has to move).")
            print("Calibrating: moving to the look pose ...")
            while not gaze_ik.ready and not streamer.stop_event.is_set():
                cap.read()
                time.sleep(0.02)
            if streamer.stop_event.is_set():
                sys.exit(f"Stopped before calibrating: {streamer.stop_reason}")
            roll, response = calibrate_roll(cap, gaze_ik, model, fk_data, site,
                                            args.cam_roll, focal, img_w, img_h)
            time.sleep(1.0)  # let the camera return to straight ahead
            if response < 0.05:
                print("Weak image match: point the camera at a textured scene and retry.")
            print(f"Measured camera roll: {roll:.1f} deg. Run with --cam-roll {roll:.0f}"
                  + (" (then run --calibrate again to confirm)"
                     if abs(((roll - args.cam_roll) + 180) % 360 - 180) > 5 else ""))
            streamer.stop("calibration finished")
            return
        R_cam_fixed = camera_from_gaze(straight)  # dry run: camera treated as fixed
        face_filter = OneEuroFilter(FILTER_MIN_CUTOFF, FILTER_BETA)

        az_limit = np.radians(args.max_azimuth)

        def track(display) -> None:
            azimuth = 0.0  # rad, how far joint1 has turned the look pose
            tracking = True
            last_seen = -1e9
            last_face = None  # (face position, face velocity, camera target) when last seen
            t_prev = time.monotonic()
            while not streamer.stop_event.is_set():
                ok, frame = cap.read()
                t_cap = time.monotonic()
                if not ok:
                    streamer.stop("camera stopped delivering frames")
                    break
                dt, t_prev = t_cap - t_prev, t_cap
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t_cap * 1000)
                )
                faces = measure_faces(result, img_w, img_h)
                face = largest_face(faces)
                face_w = p_cam = None
                status = "moving to look pose"
                if gaze_ik.ready and tracking and face is not None:
                    ray = np.array([(face.u - img_w / 2) / focal,
                                    (face.v - img_h / 2) / focal, 1.0])
                    ray /= np.linalg.norm(ray)
                    if args.dry_run:
                        R_wc, p_cam = R_cam_fixed, LOOK_POSITION
                    else:
                        fk_data.qpos[:N] = gaze_ik.q_at(t_cap - CAMERA_LATENCY)
                        mujoco.mj_kinematics(model, fk_data)
                        R_wc = fk_data.site_xmat[site].reshape(3, 3) @ R_flange_cam
                        p_cam = fk_data.site_xpos[site].copy()
                    face_dist = focal * EYE_WIDTH_M / max(face.eye_px, 1.0)
                    # Face position in the world, then filtered.
                    if t_cap - last_seen > LOST_HOLD_S:
                        face_filter.reset()  # a new sighting: don't slew from the old one
                    face_w = face_filter(p_cam + face_dist * (R_wc @ ray), t_cap)
                    # Turn the look pose round the base to face the person.
                    if np.hypot(face_w[0], face_w[1]) > AZIMUTH_MIN_RADIUS:
                        bearing = np.arctan2(face_w[1], face_w[0])
                        azimuth = float(np.clip(azimuth + wrap_angle(bearing - azimuth),
                                                -az_limit, az_limit))
                    look = look_position(azimuth)
                    target_pos = (follow_position(face_w, args.distance, args.travel, look)
                                  if args.travel > 0 else look)
                    aim = face_w - target_pos  # aim from where the camera is going
                    gaze_ik.set_target(clamp_gaze(aim / np.linalg.norm(aim), azimuth),
                                       target_pos)
                    last_seen = t_cap
                    vel = face_filter.dx.copy()
                    speed = np.linalg.norm(vel)
                    if speed > PREDICT_MAX_SPEED:
                        vel *= PREDICT_MAX_SPEED / speed
                    last_face = (face_w.copy(), vel, target_pos.copy())
                    status = f"tracking, face ~{np.linalg.norm(face_w - p_cam):.2f} m"
                elif (gaze_ik.ready and tracking and last_face is not None
                      and t_cap - last_seen < LOST_HOLD_S + args.search_time):
                    # Face lost: stay put and look where it was heading, then sweep
                    # a figure-eight around that.
                    t_lost = t_cap - last_seen
                    face_p, face_v, cam_p = last_face
                    aim = face_p + face_v * min(t_lost, PREDICT_S) - cam_p
                    g = aim / np.linalg.norm(aim)
                    t_search = t_lost - LOST_HOLD_S
                    if t_search > 0:
                        amp = min(1.0, t_search / SEARCH_RAMP_S)
                        phase = 2.0 * np.pi * t_search / SEARCH_PERIOD_S
                        yaw = (np.arctan2(g[1], g[0])
                               + amp * np.radians(SEARCH_YAW_DEG) * np.sin(phase))
                        pitch = (np.arctan2(g[2], np.hypot(g[0], g[1]))
                                 + amp * np.radians(SEARCH_PITCH_DEG) * np.sin(2.0 * phase))
                        g = gaze_from_yaw_pitch(yaw, pitch)
                        status = f"face lost: searching {t_search:.0f}/{args.search_time:.0f} s"
                    else:
                        status = "face lost: holding"
                    gaze_ik.set_target(clamp_gaze(g, azimuth), cam_p)
                elif gaze_ik.ready:
                    face_filter.reset()
                    last_face = None
                    # Ease back to the front: in the turned look frame, gaze and
                    # position return to the look pose while the frame turns back.
                    gaze, position = gaze_ik.get_target()
                    to_frame = rot_z(-np.degrees(azimuth))
                    gaze, position = to_frame @ gaze, to_frame @ position
                    ang = angle_between(gaze, straight)
                    step = np.radians(RETURN_SPEED_DEG) * dt
                    new_gaze = (slerp_dir(gaze, straight, min(1.0, step / ang))
                                if ang > 1e-3 else straight)
                    back = LOOK_POSITION - position
                    n_back = np.linalg.norm(back)
                    step_m = RETURN_SPEED_M * dt
                    new_position = (LOOK_POSITION.copy() if n_back <= step_m
                                    else position + back * (step_m / n_back))
                    azimuth -= float(np.clip(azimuth, -step, step))
                    from_frame = rot_z(np.degrees(azimuth))
                    gaze_ik.set_target(from_frame @ new_gaze, from_frame @ new_position)
                    status = "paused" if not tracking else "no face: back to the front"

                for f in faces:
                    col = (0, 255, 0) if f is face else (0, 160, 255)
                    cv2.rectangle(frame, f.box[:2], f.box[2:], col, 2)
                    for x, y in f.eyes:
                        cv2.circle(frame, (int(x), int(y)), 4, col, -1)
                cv2.drawMarker(frame, (img_w // 2, img_h // 2), (255, 255, 255),
                               cv2.MARKER_CROSS, 30, 2)
                g, position = gaze_ik.get_pose()
                yaw = np.degrees(np.arctan2(g[1], g[0]))
                pitch = np.degrees(np.arctan2(g[2], np.hypot(g[0], g[1])))
                offset_cm = np.round((position - look_position(azimuth)) * 100
                                     ).astype(int).tolist()
                lines = [f"{status}   turn {np.degrees(azimuth):+.0f}  "
                         f"gaze yaw {yaw:+.0f} pitch {pitch:+.0f} deg   "
                         f"offset {offset_cm} cm",
                         f"sent {streamer.sent}  held {streamer.held}"
                         + ("   DRY RUN" if args.dry_run else "")]
                action = display.show(frame, lines, gaze_ik.q_at(time.monotonic()),
                                      face_w, p_cam, position)
                if action == "quit":
                    streamer.stop(STOP_QUIT)
                elif action == "pause":
                    tracking = not tracking

        if args.viewer:
            viz_data = mujoco.MjData(model)
            keys: list[int] = []
            try:
                viewer_cm = mujoco.viewer.launch_passive(
                    model, viz_data, key_callback=keys.append,
                    show_left_ui=False, show_right_ui=False,
                )
            except RuntimeError as e:
                streamer.stop("could not open the MuJoCo viewer")
                sys.exit(f"{e}\nOn macOS, run with mjpython when using --viewer.")
            with viewer_cm as viewer:
                track(MujocoDisplay(model, viz_data, viewer, keys))
        else:
            track(OpenCvDisplay())
        if gaze_ik.error:
            print("IK error:", gaze_ik.error)
    except KeyboardInterrupt:
        if streamer:
            streamer.stop(STOP_CTRL_C)
    finally:
        if gaze_ik:
            gaze_ik.stop_event.set()
        if streamer:
            streamer.stop("exiting")
            streamer.join(timeout=1.0)
            print(f"Stopped: {streamer.stop_reason}. Sent {streamer.sent} commands, "
                  f"held {streamer.held} ticks, max lag {streamer.max_lag * 1000:.1f} ms.")
        # Only a quit the user asked for returns the arm. After a controller error,
        # a stop (state 4) or an IK or camera failure it stays where it is.
        go_back = (streamer is not None and streamer.stop_reason in (STOP_QUIT, STOP_CTRL_C)
                   and gaze_ik is not None and gaze_ik.q_look is not None
                   and not arm.error_code and arm.state != 4)
        try:
            arm.set_mode(0)  # back to position mode; arm stays where it is
            arm.set_state(0)
            if go_back:
                return_to_look_pose(arm, gaze_ik.q_look)
        finally:
            arm.disconnect()
            cap.release()
            detector.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

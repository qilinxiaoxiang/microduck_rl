#!/usr/bin/env python3
"""Camera measurements for the R20 return leg: where the duck is relative to its start spot, from the floor.

Every head-camera frame is warped onto the floor with the joints and gravity of its capture time (duck_kin.DuckKin,
the same projection approach.py uses for the ball): a top view in metres of the floor patch the camera sees, in the
duck's foot frame (origin on the floor under the trunk, x forward, y left). Two top views of the same floor are related
by a rigid 2-D motion, and that motion is the duck's displacement in metres; no walk command or step speed enters.

  FloorView        one frame -> top view, ORB keypoints in metres, descriptors, IMU yaw
  register(a, b)   rigid fit between two views (ORB + ratio test + RANSAC similarity, scale must come out ~1):
                   the pose of b's foot frame in a's, in metres and rad
  FloorOdometry    ground-plane visual odometry: consecutive views against a keyframe, steps put into the world frame
                   with the IMU heading (Scaramuzza 2011; PX4Flow, Honegger et al. 2013: metric flow from a known height)
  StartViews       snapshot homing: the top views stored at the start spot; fix(view) is the duck's position relative
                   to the start in metres when the current view sees the stored floor patch (Franz et al. 1998 homing,
                   here on the floor so the answer is metric)
  person_floor()   a person box's foot point on the floor: range and bearing of a caller in view
  HomeFusion       the start spot as a target in ball_fusion.BallFusion (the approach's EKF): walk command x speed
                   prior and IMU heading predict, floor VO corrects the speed, start-view fixes correct the position
  The caller's feet are tracked with a plain ball_fusion.BallFusion fed person_floor() sightings.

Why the floor and not the whole picture: the floor's depth is known from the camera pose, so the match gives metres;
walls and furniture have unknown depth and would give only a direction. Masked out: the duck's own feet and bill
region (they move with the duck and would vote for zero motion), floor beyond FAR_M (too coarse) and anything above
the horizon.

Frame stamps: a7z_cam.py stamps a frame arrival - LATENCY_S (0.10 s), and the frame shows the joints of its ARRIVAL
time (CURRENT-STATE camera_delay_vs_brain_log_s = 0.0), so the state is looked up at stamp + STAMP_TO_STATE_S.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RES_M = 0.004                    # top view cell (m); the camera's footprint at 0.5 m is about 1 x 3.5 mm per pixel
X_RANGE = (-0.06, 0.90)          # foot-frame x covered by the top view
Y_RANGE = (-0.45, 0.45)
FAR_M = 0.85                     # floor further than this is not used (coarse, foreshortened)
BODY_BOX = (-0.10, 0.11, 0.10)   # x0, x1, |y| max of the duck's own feet and the bill/ball in the lowest look
EDGE_PX = 3                      # image border not used
ORB_N = 700
RATIO = 0.85                     # Lowe ratio test
RANSAC_M = 0.010                 # inlier distance (m)
MIN_INLIERS = 12
MIN_INLIER_SHARE = 0.25
SCALE_TOL = 0.08                 # the fit's scale must be within this of 1 (both views are in metres)
YAW_TOL = math.radians(25)       # the fit's rotation against the IMU's
KEY_STEP_M = 0.05                # odometry: a view this far from its keyframe becomes the new keyframe
KEY_MIN_INL = 25
STAMP_TO_STATE_S = 0.10          # a7z_cam LATENCY_S: the frame shows the state at its arrival
START_VIEW_MAX = 6


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


# --- projection --------------------------------------------------------------------------------------------------
def project_many(K, pc):
    """duck_kin.Intrinsics.project for many points at once: camera-frame points (N, 3) (x optical axis, y image
    left, z image up) -> (u, v, ok)."""
    x = pc[:, 0]
    ok = x > 1e-6
    xs = np.where(ok, x, 1.0)
    a, b = -pc[:, 1] / xs, -pc[:, 2] / xs
    r = np.hypot(a, b)
    ok &= r <= K.r_max
    if K.model == "pinhole":
        ad, bd = a, b
    elif K.model == "radtan":
        k1, k2, p1, p2, k3 = K.dist
        r2 = a * a + b * b
        rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        ad = a * rad + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
        bd = b * rad + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
    else:
        k1, k2, k3, k4 = K.dist
        th = np.arctan(r)
        t2 = th * th
        thd = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        s = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0)
        ad, bd = a * s, b * s
    return K.cx + K.fx * ad, K.cy + K.fy * bd, ok


def rays_many(K, u, v):
    """duck_kin.Intrinsics.ray for many pixels: unit camera-frame directions (N, 3) and ok (fisheye or pinhole)."""
    ad, bd = (u - K.cx) / K.fx, (v - K.cy) / K.fy
    if K.model == "pinhole":
        a, b, ok = ad, bd, np.ones_like(ad, bool)
    elif K.model == "fisheye":
        k1, k2, k3, k4 = K.dist
        rd = np.hypot(ad, bd)
        th = np.minimum(rd, 1.5)
        for _ in range(30):
            t2 = th * th
            f = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - rd
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            th = th - f / np.where(np.abs(df) > 1e-9, df, 1e-9)
        ok = (th >= 0) & (th < math.pi / 2 - 1e-6)
        s = np.where(rd > 1e-12, np.tan(np.clip(th, 0, 1.5)) / np.maximum(rd, 1e-12), 1.0)
        a, b = ad * s, bd * s
        ok &= np.hypot(a, b) <= K.r_max
    else:
        raise ValueError("rays_many: radtan not needed here")
    d = np.stack([np.ones_like(a), -a, -b], 1)
    return d / np.linalg.norm(d, axis=1, keepdims=True), ok


class TopView:
    """The floor grid and its per-frame warp. Cell (row i, column j) is foot-frame x = X1 - (i + 0.5) res (forward
    up), y = Y1 - (j + 0.5) res (left to the left)."""

    def __init__(self, kin, img_w=640, img_h=360, res=RES_M, x_range=X_RANGE, y_range=Y_RANGE, far_m=FAR_M,
                 body_box=BODY_BOX):
        self.kin, self.res, self.far_m, self.body_box = kin, res, far_m, body_box
        self.K = kin.K.scaled(img_w, img_h)
        self.w, self.h = img_w, img_h
        self.x1, self.y1 = x_range[1], y_range[1]
        self.rows = int(round((x_range[1] - x_range[0]) / res))
        self.cols = int(round((y_range[1] - y_range[0]) / res))
        i, j = np.mgrid[0:self.rows, 0:self.cols]
        self.gx = (self.x1 - (i + 0.5) * res).astype(np.float64)
        self.gy = (self.y1 - (j + 0.5) * res).astype(np.float64)
        bx0, bx1, by = body_box
        self.static_ok = (np.hypot(self.gx, self.gy) <= far_m) & ~((self.gx > bx0) & (self.gx < bx1) & (np.abs(self.gy) < by))

    def cell_to_xy(self, pts):
        """Top-view pixel coordinates (col, row) as cv2 gives them -> foot-frame (x, y) metres."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        return np.stack([self.x1 - pts[:, 1] * self.res, self.y1 - pts[:, 0] * self.res], 1)

    def maps(self, q, gb):
        pos, R = self.kin.camera_pose(q, gb)
        P = np.stack([self.gx.ravel(), self.gy.ravel(), np.zeros(self.gx.size)], 1)
        pc = (P - pos) @ R
        u, v, ok = project_many(self.K, pc)
        ok &= (u >= EDGE_PX) & (u <= self.w - EDGE_PX) & (v >= EDGE_PX) & (v <= self.h - EDGE_PX)
        ok &= self.static_ok.ravel()
        return (u.reshape(self.gx.shape).astype(np.float32) - 0.5, v.reshape(self.gx.shape).astype(np.float32) - 0.5,
                ok.reshape(self.gx.shape))

    def make(self, img, q, gb):
        """(top view uint8, valid mask uint8) of a BGR or grey frame."""
        import cv2
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mx, my, ok = self.maps(q, gb)
        top = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return top, ok.astype(np.uint8) * 255


_ORB = None
_CLAHE = None


def _orb():
    global _ORB, _CLAHE
    if _ORB is None:
        import cv2
        _ORB = cv2.ORB_create(nfeatures=ORB_N, scaleFactor=1.2, nlevels=4, edgeThreshold=15, patchSize=15,
                              fastThreshold=7)
        _CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))
    return _ORB, _CLAHE


class FloorView:
    """One frame on the floor: t, IMU yaw (rad), the top view, keypoints in foot-frame metres, ORB descriptors."""

    def __init__(self, tv, img, st, t=None, keep_top=True):
        import cv2
        self.t = st["t"] if t is None else t
        self.yaw = float(st["yaw"])
        self.head = {k: round(float(st["q"][k]), 3) for k in ("neck_pitch", "head_pitch", "head_yaw") if k in st["q"]}
        top, mask = tv.make(img, st["q"], st["gb"])
        self.valid_share = float(np.count_nonzero(mask)) / mask.size
        orb, clahe = _orb()
        m = cv2.erode(mask, np.ones((9, 9), np.uint8))
        t2 = clahe.apply(top)
        kp, des = orb.detectAndCompute(t2, m)
        self.n = len(kp)
        self.xy = tv.cell_to_xy([k.pt for k in kp]) if kp else np.zeros((0, 2))
        self.des = des
        self.top = top if keep_top else None
        self.mask = mask if keep_top else None


def register(a, b, prior_dyaw=None, yaw_tol=YAW_TOL, min_inliers=MIN_INLIERS):
    """Pose of view b's foot frame in view a's: dict(dx, dy, dyaw, inliers, matches, scale) or None.

    A floor point at p_a in a's frame lies at p_b = R(-dyaw) (p_a - d) in b's frame; the fit p_b = s R_f p_a + t_f
    (cv2.estimateAffinePartial2D on the matched keypoints in metres) gives dyaw = -angle(R_f), d = -R_f^T t_f."""
    import cv2
    if a.des is None or b.des is None or a.n < min_inliers or b.n < min_inliers:
        return None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        knn = bf.knnMatch(a.des, b.des, k=2)
    except cv2.error:
        return None
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if len(good) < min_inliers:
        return None
    pa = np.float32([a.xy[m.queryIdx] for m in good])
    pb = np.float32([b.xy[m.trainIdx] for m in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_M, maxIters=3000,
                                         confidence=0.995)
    if M is None or inl is None:
        return None
    n_in = int(inl.sum())
    if n_in < min_inliers or n_in < MIN_INLIER_SHARE * len(good):
        return None
    s = math.hypot(M[0, 0], M[1, 0])
    if abs(s - 1.0) > SCALE_TOL:
        return None
    ang = math.atan2(M[1, 0], M[0, 0])
    Rf = M[:, :2] / s
    d = -Rf.T @ M[:, 2]
    dyaw = -ang
    if prior_dyaw is not None and abs(wrap(dyaw - prior_dyaw)) > yaw_tol:
        return None
    return dict(dx=float(d[0]), dy=float(d[1]), dyaw=float(dyaw), inliers=n_in, matches=len(good), scale=round(s, 4))


class FloorOdometry:
    """Ground-plane visual odometry: the trunk's position relative to the start spot (world frame of the IMU yaw)
    from consecutive floor views. Interface of fetch_home's odometry (x, y, path, yaw, dist(), to_dict()).

    Each view is registered against the keyframe; its displacement in the keyframe's foot frame is turned into the
    world frame with the keyframe's IMU yaw. A view that does not register (blur, no floor in view, a head swing) is a
    hole: the position holds and the view becomes the keyframe, so the motion across the hole is not counted (holes
    and lost_s are reported). set_fix() moves the estimate to a start-view fix."""

    source = "camera"

    def __init__(self, x=0.0, y=0.0, yaw=None):
        self.x, self.y, self.yaw = float(x), float(y), yaw
        self.path = 0.0
        self.key = None
        self.key_xy = np.array([self.x, self.y])
        self.n_ok = self.n_hole = 0
        self.last_ok_t = None
        self.t = None
        self.fixes = []

    def add(self, view):
        self.t, self.yaw = view.t, view.yaw
        if self.key is None:
            self.key, self.key_xy, self.last_ok_t = view, np.array([self.x, self.y]), view.t
            return None
        r = register(self.key, view, prior_dyaw=wrap(view.yaw - self.key.yaw))
        if r is None:
            self.n_hole += 1
            self.key, self.key_xy = view, np.array([self.x, self.y])
            return None
        p = self.key_xy + rot(self.key.yaw) @ np.array([r["dx"], r["dy"]])
        self.path += float(math.hypot(p[0] - self.x, p[1] - self.y))
        self.x, self.y = float(p[0]), float(p[1])
        self.n_ok += 1
        self.last_ok_t = view.t
        if math.hypot(r["dx"], r["dy"]) > KEY_STEP_M or r["inliers"] < KEY_MIN_INL:
            self.key, self.key_xy = view, p.copy()
        return r

    def lost_s(self, now):
        return None if self.last_ok_t is None else now - self.last_ok_t

    def set_fix(self, x, y, t=None, **info):
        dx, dy = x - self.x, y - self.y
        self.x, self.y = float(x), float(y)
        self.key_xy = self.key_xy + np.array([dx, dy])
        self.fixes.append(dict(t=t, x=round(x, 3), y=round(y, 3), jump=round(math.hypot(dx, dy), 3), **info))

    def dist(self):
        return math.hypot(self.x, self.y)

    def home_bearing(self):
        return math.atan2(-self.y, -self.x)

    def to_dict(self):
        return dict(x=round(self.x, 3), y=round(self.y, 3), path=round(self.path, 3),
                    yaw=None if self.yaw is None else round(self.yaw, 4), vo_ok=self.n_ok, vo_holes=self.n_hole,
                    fixes=len(self.fixes))


class StartViews:
    """Floor views taken at the start spot (the trunk had not walked yet): the snapshots the return homes on."""

    def __init__(self, views=()):
        self.views = list(views)

    def add(self, view, min_new=0.3):
        """Keep a view when it sees enough floor and differs from the kept ones (another head pose)."""
        if view.n < 2 * MIN_INLIERS or len(self.views) >= START_VIEW_MAX:
            return False
        for v in self.views:
            if all(abs(view.head.get(k, 0) - v.head.get(k, 0)) < min_new for k in ("head_pitch", "neck_pitch")) and \
                    abs(view.head.get("head_yaw", 0) - v.head.get("head_yaw", 0)) < min_new:
                return False
        self.views.append(view)
        return True

    def fix(self, view):
        """The trunk's position relative to the start spot (world frame) seen by this view, or None: dict(x, y,
        dyaw_err, inliers, which)."""
        best = None
        for i, sv in enumerate(self.views):
            r = register(sv, view, prior_dyaw=wrap(view.yaw - sv.yaw))
            if r is None or (best is not None and r["inliers"] <= best["inliers"]):
                continue
            p = rot(sv.yaw) @ np.array([r["dx"], r["dy"]])
            best = dict(x=float(p[0]), y=float(p[1]), dyaw_err=round(math.degrees(wrap(r["dyaw"] - (view.yaw - sv.yaw))), 1),
                        inliers=r["inliers"], which=i)
        return best

    def save(self, path):
        """npz: top views, masks, yaws, times and head poses (keypoints are recomputed on load: ORB is deterministic)."""
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, top=np.stack([v.top for v in self.views]) if self.views else np.zeros((0, 1, 1), np.uint8),
                            mask=np.stack([v.mask for v in self.views]) if self.views else np.zeros((0, 1, 1), np.uint8),
                            yaw=np.array([v.yaw for v in self.views]), t=np.array([v.t for v in self.views]),
                            head=json.dumps([v.head for v in self.views]))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, tv):
        d = np.load(path)
        heads = json.loads(str(d["head"]))
        out = cls()
        for i in range(len(d["yaw"])):
            out.views.append(_view_from_top(tv, d["top"][i], d["mask"][i], float(d["yaw"][i]), float(d["t"][i]), heads[i]))
        return out


def _view_from_top(tv, top, mask, yaw, t, head):
    import cv2
    v = FloorView.__new__(FloorView)
    v.t, v.yaw, v.head, v.top, v.mask = t, yaw, head, top, mask
    v.valid_share = float(np.count_nonzero(mask)) / mask.size
    orb, clahe = _orb()
    kp, des = orb.detectAndCompute(clahe.apply(top), cv2.erode(mask, np.ones((9, 9), np.uint8)))
    v.n, v.des = len(kp), des
    v.xy = tv.cell_to_xy([k.pt for k in kp]) if kp else np.zeros((0, 2))
    return v


# --- the caller in view ------------------------------------------------------------------------------------------
BOTTOM_CUT_PX = 4      # a person box this close to the frame bottom has its feet out of view


def person_floor(kin, person, st, img_w=640, img_h=360):
    """Foot point of a person box (personfind.people entry, box x1 y1 x2 y2) on the floor with the joints of the frame:
    dict(x, y, range_m, bearing_body, feet_cut) in the foot frame, or None when the bottom is not on the floor ahead.
    feet_cut: the box reaches the frame bottom, so the feet are nearer than the point given (an upper bound)."""
    x1, y1, x2, y2 = [float(v) for v in person["box"]]
    cut = y2 >= img_h - BOTTOM_CUT_PX
    p = kin.pixel_to_ground(0.5 * (x1 + x2), min(y2, img_h - 0.5), st["q"], st["gb"], img_w, img_h)
    if p is None:
        return None
    return dict(x=p[0], y=p[1], range_m=math.hypot(*p), bearing_body=math.atan2(p[1], p[0]), feet_cut=bool(cut))


VO_SD = 0.004          # m per consecutive-view step (synthetic: under 1 mm; real frames add head-read and blur error)
FIX_SD = 0.015         # m, a start-view fix (synthetic 1-5 mm; real lighting, mount and gb error widen it)
FIX_GATE_D2 = 25.0     # Mahalanobis gate for a fix; two gated fixes that agree within FIX_AGREE_M re-seed
FIX_AGREE_M = 0.05


def static_target(bfm):
    """ball_fusion.BallFusion for a target that cannot move: the start spot or a standing person. BallFusion models a
    ball, which drifts (BALL_WALK_SD) and can be kicked when it lies at the feet of a walking robot (KICK_X/KICK_Y
    zone inflates its covariance); the start spot sits exactly in that zone at the start, so both terms are switched
    off for this filter's predict (module values restored after each call; nothing in ball_fusion.py is changed)."""

    class StaticTarget(bfm.BallFusion):
        def predict(self, *a, **kw):
            saved = {k: getattr(bfm, k) for k in ("BALL_WALK_SD", "KICK_X") if hasattr(bfm, k)}
            try:
                if "BALL_WALK_SD" in saved:
                    bfm.BALL_WALK_SD = 0.0
                if "KICK_X" in saved:
                    bfm.KICK_X = -1.0     # the kick-zone test (-0.02 < bx < KICK_X) can never hold
                return super().predict(*a, **kw)
            finally:
                for k, v in saved.items():
                    setattr(bfm, k, v)
    return StaticTarget


class HomeFusion:
    """Where the start spot is, as a target in the foot frame, with ball_fusion.BallFusion (the approach's filter):
    predict() per brain row with the walk command x speed prior (ball_fusion.speed_prior, fitted on the robot's
    2026-11-28 truth moves, move-scatter/moves_final.json) and the IMU heading; vo() adds the floor VO step as a speed
    reading; fix() puts a start-view fix in as a position measurement. No single source alone: between fixes the
    command and IMU carry the estimate, the VO corrects the speed, the fix corrects the position.

    The pose interface fetch_home.GoHome reads: x, y (the trunk relative to the start spot, world = IMU-yaw axes),
    yaw, path, dist(), home_bearing(), to_dict(); v_real and spin_fwd for its final-turn allowance."""

    source = "fusion"

    def __init__(self, legs=True):
        import ball_fusion as bfm
        self.bfm = bfm
        self.bf = static_target(bfm)()
        self.v_real = bfm.speed_prior({"mode": "walk", "vx": 0.25, "vtheta": 0.0})[0]
        self.spin_fwd = bfm.speed_prior({"mode": "walk", "vx": 0.0, "vtheta": 0.3})[0]
        self.legs = None
        if legs and hasattr(bfm, "LegOdometry"):
            try:
                self.legs = bfm.LegOdometry()
            except Exception:   # noqa: BLE001 - no duck_kin data: the legs source is left out
                self.legs = None
        self.path = 0.0
        self.x = self.y = 0.0
        self.yaw = None
        self.t = None
        self.n_vo = self.n_fix = self.n_fix_rej = 0
        self.fixes = []
        self.rej_fix = None

    def seed(self, t, yaw, start_xy_foot=(0.0, 0.0), sd=0.005):
        """The start spot at start_xy_foot (foot frame now) with sd (m or 2x2 cov); (0, 0) at the mark."""
        if self.bf.t is None:
            self.bf.predict(t, yaw)
        self.bf.reset(start_xy_foot, sd)
        self.yaw, self.t = float(yaw), float(t)
        self._pose()

    def predict(self, t, yaw, gyro=None, cmd=None, walking=True, acc_h=None, odo_dxy=None):
        self.bf.predict(t, yaw, gyro=gyro, cmd=cmd if walking else None, acc_h=acc_h, odo_dxy=odo_dxy)
        self.yaw, self.t = float(yaw), float(t)
        self._pose()

    def update(self, t, yaw, cmd, walking=True, st=None):
        """fetch_home.LogFollower's feed (one brain row). st (the parsed row, with acc and quat_raw when the log has
        them) adds the IMU's linear acceleration and the leg kinematics, each with ball_fusion's measured noise."""
        acc_h = odo = gyro = None
        if st is not None:
            gyro = st.get("gyro")
            if st.get("acc") is not None and st.get("quat_raw") is not None and st.get("ok", True) and \
                    hasattr(self.bfm, "linear_accel_heading"):
                try:
                    acc_h = self.bfm.linear_accel_heading(st["acc"], st["quat_raw"], yaw)
                except (TypeError, ValueError):
                    acc_h = None
            if self.legs is not None and st.get("q") is not None and st.get("gb") is not None:
                try:
                    odo = self.legs.step(st["q"], st["gb"], yaw)
                except (KeyError, TypeError, ValueError):
                    odo = None
        self.predict(t, yaw, gyro=gyro, cmd=cmd, walking=walking, acc_h=acc_h, odo_dxy=odo)

    def _pose(self):
        e = self.bf.estimate()
        if e is None or self.yaw is None:
            return
        p = -(rot(self.yaw) @ np.array([e[0], e[1]]))
        self.path += float(math.hypot(p[0] - self.x, p[1] - self.y))
        self.x, self.y = float(p[0]), float(p[1])

    def vo(self, dt, dxy_body, sd=VO_SD):
        """A floor-VO step over dt (body frame of now, m) as a reading of the forward and sideways speed."""
        if dt > 1e-3 and self.bf.observe_ground_velocity(np.asarray(dxy_body, float) / dt, sd / dt):
            self.n_vo += 1

    def fix(self, t_frame, xy_world, yaw_frame, sd=FIX_SD, **info):
        """A start-view fix: the trunk at xy_world relative to the start spot when the frame was taken. Returns
        dict(accepted, d2, why)."""
        bf = self.bf
        s_then = rot(-yaw_frame) @ (-np.asarray(xy_world, float))
        z, lag = bf.to_now(t_frame, s_then)
        if z is None or bf.m is None:
            return dict(accepted=False, d2=None, why="no filter state for the frame time")
        R = np.eye(2) * (sd ** 2 + lag ** 2)
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        y = z - bf.m[:2]
        S = H @ bf.P @ H.T + R
        d2 = float(y @ np.linalg.solve(S, y))
        rec = dict(t=t_frame, x=round(float(xy_world[0]), 3), y=round(float(xy_world[1]), 3), d2=round(d2, 2), **info)
        if d2 > FIX_GATE_D2:
            prev, self.rej_fix = self.rej_fix, (t_frame, np.asarray(xy_world, float))
            if prev is None or np.hypot(*(prev[1] - np.asarray(xy_world, float))) > FIX_AGREE_M:
                self.n_fix_rej += 1
                self.fixes.append(dict(rec, accepted=False))
                return dict(accepted=False, d2=d2, why="gated: does not fit the estimate (waiting for a second fix)")
            bf.reset(z, R)
            why = "re-seeded: two gated fixes agree"
        else:
            bf._kalman(y, H, R)
            why = ""
        self.rej_fix = None
        self.n_fix += 1
        self.fixes.append(dict(rec, accepted=True))
        self._pose()
        return dict(accepted=True, d2=d2, why=why)

    def sigma(self):
        return self.bf.sigma()

    def dist(self):
        return math.hypot(self.x, self.y)

    def home_bearing(self):
        return math.atan2(-self.y, -self.x)

    def state(self):
        """Serialisable filter state for the hand-over from --track to --go-home: start spot in the foot frame + cov."""
        e = self.bf.estimate()
        return None if e is None else dict(t=self.t, yaw=self.yaw, start_xy_foot=[e[0], e[1]], cov=e[2].tolist(),
                                           path=self.path, n_vo=self.n_vo, n_fix=self.n_fix)

    def to_dict(self):
        s = self.sigma()
        return dict(x=round(self.x, 3), y=round(self.y, 3), path=round(self.path, 3),
                    yaw=None if self.yaw is None else round(self.yaw, 4), sigma=None if s is None else round(s, 3),
                    vo=self.n_vo, fixes=self.n_fix, fixes_gated=self.n_fix_rej)


def body_to_world(odom_xy, yaw, xy):
    """Foot-frame point seen from trunk pose (odom_xy, IMU yaw) -> world frame of the start spot."""
    p = np.asarray(odom_xy, float) + rot(yaw) @ np.asarray(xy, float)
    return float(p[0]), float(p[1])

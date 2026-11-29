"""Wrist hand-eye calibration for the recorded UR12e camera mount (OpenCV axes)."""
import numpy as np

from .geometry import Cam
from .kinematics import BASE_Z

K_REAL = np.array([[307.880232, 0., 318.324815], [0., 307.489849, 183.320508], [0., 0., 1.]])
R_TOOL_CAMERA = np.array([[.92697505, .34614714, .14456633],
                          [-.37512170, .85638336, .35481157],
                          [-.00098719, -.38313144, .92369331]])
T_TOOL_CAMERA = np.array([-.07084713, -.11709855, .06012232])


def real_wrist(kin, q):
    """Compose the calibrated camera-to-tool0 transform with measured tool0 FK."""
    origin, rotation = kin.tool0_pose(q)
    return Cam(K_REAL, origin + rotation @ T_TOOL_CAMERA + [0., 0., BASE_Z],
               rotation @ R_TOOL_CAMERA, "wrist")

# Origin of the recorded work surface relative to the nominal planning table,
# independently estimated with the multi-pose fixture calibration.
SURFACE_Z = .187 - .18224726


def wrist_in_table_frame(kin, q):
    camera = real_wrist(kin, q)
    return Cam(camera.K, camera.pos - [0., 0., SURFACE_Z], camera.R, camera.name)


def side_mounts():
    import json
    from .kinematics import K_SIDE
    from .scene import DATA
    mounts = json.loads((DATA / "ur12e_side_cameras.json").read_text())
    return {name: Cam(K_SIDE, np.asarray(m["pos"]), np.asarray(m["R"]), name)
            for name, m in mounts.items()}


def photographic_pair(left, right):
    # The fixed cameras see the workshop behind the surface. Each image must
    # contain fine luminance detail there before we test the surveyed tripods.
    def texture(rgb):
        if rgb.shape != (360, 640, 3):
            return 0.
        grey = rgb[:72].astype(np.float32).mean(axis=2)
        return float(np.mean(np.abs(np.diff(grey, axis=1)) > 6.))
    return texture(left) > .12 and texture(right) > .15


def identify_rig(kin, q, keypoints, mounts):
    from .geometry import solve_fixture, wrist_cam
    from .kinematics import HOME_Q
    from .scene import wrap_pi
    side_views = [(mounts[view], points) for view, points in zip(("left", "right"), keypoints[1:])]
    fits = [solve_fixture([view]) for view in side_views]
    if any(p is None or n < 8 or err > 1.8 for p, err, n in fits):
        return None
    left, right = (fit[0] for fit in fits)
    side_difference = np.hypot(left.x-right.x, left.y-right.y)
    if side_difference > .010 or abs(wrap_pi(left.yaw-right.yaw)) > np.deg2rad(2):
        return None
    anchor, _, _ = solve_fixture(side_views, right)
    if anchor is None:
        return None
    def distance(camera):
        pose, rms, n = solve_fixture([(camera, keypoints[0])])
        if pose is None or n < 8 or rms > 3.:
            return np.inf
        return np.hypot(pose.x-anchor.x, pose.y-anchor.y)
    default_error = distance(wrist_cam(kin, q))
    corrected_error = distance(wrist_in_table_frame(kin, q))
    if default_error > .015 and corrected_error < .012:
        return anchor
    # A moving first wrist frame can be a control tick behind its encoders.
    # Accept only an independently registered stereo pair away from HOME.
    if (np.max(np.abs(q-HOME_Q)) > .02 and side_difference < .004 and
            all(n >= 10 and err < 1.4 for _, err, n in fits)):
        return anchor
    return None


def resolve_nut_sizes(frames, views, cameras):
    """Measure the top hex in calibrated images when two views label one loose nut differently."""
    import cv2
    from .scene import ALL_PARTS, KIT
    labels = ("nut_m30", "nut_m36")
    candidates = []
    for rgb, view, cam in zip(frames, views, cameras):
        if cam is None:
            continue
        for d in view.parts:
            if ALL_PARTS[d.cls] in labels and d.pose == 0 and d.score > .5:
                center = cam.on_plane_z(d.uv, .5*KIT[ALL_PARTS[d.cls]]["thickness"])
                if center is not None:
                    candidates.append((cam, d, center, rgb))
    disputed = []
    used = set()
    for camera, det, center, _ in candidates:
        if id(det) in used:
            continue
        group = [item for item in candidates if np.linalg.norm(item[2][:2]-center[:2]) < .040]
        if (len({c.name for c, *_ in group}) != len(group) or len({d.cls for _, d, *_ in group}) < 2):
            continue
        used.update(id(d) for _, d, *_ in group)
        disputed.append(center[:2].copy())
        from .nut_metric import physical_label
        measured = physical_label(group)
        if measured is not None:
            for _, detection, *_ in group:
                detection.cls = ALL_PARTS.index(measured)
            continue
        votes = []
        for cam, d, _, rgb in group:
            # The left grazing view often sees the sidewall without a resolved top face.
            if abs(cam.ray(d.uv)[2]) < .35:
                continue
            edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 35, 95)
            dist = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
            costs = []
            for label in labels:
                k = KIT[label]
                top = cam.on_plane_z(d.uv, k["thickness"])
                if top is None:
                    break
                angles = np.arange(0., 60., 5.)[:, None] + np.arange(0., 360., 60.)[None, :]
                directions = np.stack((np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))), axis=-1)
                verts = top[:2] + directions * k["across_flats"]/np.sqrt(3.)
                t = np.linspace(.12, .88, 9)
                xy = verts[:, :, None, :]*(1-t[None, None, :, None]) + np.roll(verts, 1, axis=1)[:, :, None, :]*t[None, None, :, None]
                points = np.concatenate((xy, np.full(xy.shape[:-1]+(1,), top[2])), axis=-1)
                pixels = np.rint(cam.project(points.reshape(-1, 3))).astype(int).reshape(*xy.shape)
                if (pixels.min() < 0 or pixels[...,0].max() >= dist.shape[1] or pixels[...,1].max() >= dist.shape[0]):
                    break
                errors = np.minimum(dist[pixels[...,1], pixels[...,0]], 5.).mean(axis=2)
                costs.append(float(np.sort(errors, axis=1)[:,:5].mean(axis=1).min()))
            if len(costs) == 2 and min(costs) < 1.65 and abs(costs[0]-costs[1]) > .55:
                votes.append(int(np.argmin(costs)))
        if votes and len(set(votes)) == 1:
            for _, d, *_ in group:
                d.cls = ALL_PARTS.index(labels[votes[0]])
    return disputed

"""Locate the upper rim of a held nut from a calibrated wrist image."""

import numpy as np

from .bolt_alignment import _rim, _sample



def held_center(rgb, camera, center, axis, part):
    if rgb is None or part["hole"] < 0.01 or abs(axis[2]) < 0.995:
        return None
    upper = center + np.sign(axis[2]) * axis * (part["thickness"] / 2)
    px = camera.project(upper)[0]
    if np.any(px < 45) or np.any(px > [595, 315]):
        return None
    luma = rgb.astype(np.float32).mean(axis=2)
    grid = np.arange(-4, 4.1, 0.5)
    shifts = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    jac = camera.project(upper + np.eye(3)[:2] * 0.001) - px
    image_shifts = (shifts @ jac)[:, None, :]
    angles = np.linspace(0, 2 * np.pi, 49)
    # The shaded wall changes polarity with the illumination. Use the magnitude in each
    # angular sector and require the whole rim to constrain both translation dimensions.
    scores = []
    for radius in (0.49 * part["hole"], 0.52 * part["hole"]):
        rim, normal = _rim(upper, radius, camera, angles)
        rim = rim + image_shifts
        edge = np.abs(_sample(luma, rim + 1.4 * normal) - _sample(luma, rim - 1.4 * normal))
        sectors = np.clip(edge, 0, 80).reshape(len(shifts), 8, 6).mean(axis=2)
        scores.append(np.sort(sectors, axis=1)[:, 1:6].mean(axis=1))
    scores = np.max(scores, axis=0)
    peak = int(np.argmax(scores))
    best = shifts[peak]
    far = np.linalg.norm(shifts - best, axis=1) > 2.0
    if scores[peak] < 13 or scores[peak] < scores[far].max() + 2 or np.max(np.abs(best)) >= 4.0:
        return None
    near = np.linalg.norm(shifts - best, axis=1) < 1.6
    weights = np.maximum(0.0, scores - scores[peak] + 3) * near
    delta = np.average(shifts, axis=0, weights=weights) * 0.001
    return center[:2] + delta


def _hex_edges(center, across, yaw):
    angles = yaw + np.pi/6 + np.arange(6)*np.pi/3
    corners = center + across/np.sqrt(3)*np.stack([np.cos(angles), np.sin(angles), np.zeros(6)], axis=-1)
    f = np.linspace(.15, .85, 9)[None,:,None]
    edges = (1-f)*corners[:,None] + f*np.roll(corners, -1, axis=0)[:,None]
    return edges


def _hex_fit(frames, cams, center, across, yaw, fixture=False):
    """Match visible segments of the six flat edges on a calibrated horizontal plane."""
    import cv2
    grid = np.arange(-2.5, 2.51, .5) if not fixture else np.arange(-1., 1.01, .5)
    shifts = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1,2)
    angles = np.deg2rad(np.arange(-5, 5.1, 1.)) if not fixture else np.deg2rad([-1., 0., 1.])
    world = np.stack([_hex_edges(center, across, yaw+t) for t in angles])
    totals = np.zeros((len(angles), len(shifts)))
    weight = 0.
    for rgb, cam in zip(frames, cams):
        middle = cam.project(center)[0]
        if (np.any(middle < 16) or np.any(middle > [rgb.shape[1]-16, rgb.shape[0]-16])
                or (cam.pos[2]-center[2])/np.linalg.norm(cam.pos-center) < .13):
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edge_map = cv2.Canny(gray, 32, 88)
        if fixture:
            red, green, blue = np.moveaxis(rgb.astype(float), -1, 0)
            cyan = np.minimum(green, blue)-red > 28
            edge_map[~cv2.erode(cyan.astype(np.uint8), np.ones((3,3),np.uint8)).astype(bool)] = 0
        dist = cv2.distanceTransform(255-edge_map, cv2.DIST_L2, 3)
        uv = cam.project(world.reshape(-1,3)).reshape(*world.shape[:-1],2)-.5
        jac = cam.project(center + np.eye(3)[:2]*.001)-middle
        samples = uv[:,None] + (shifts @ jac)[None,:,None,None,:]
        cost = _sample(dist, samples).clip(0, 4.).mean(axis=-1)
        # Fingers hide two edges. Four independent visible flats determine yaw and XY.
        cost = np.sort(cost, axis=-1)[:,:,:4].mean(axis=-1)
        contrast = float(np.max(cost)-np.min(cost))
        if contrast < .18:
            continue
        scale = np.clip(contrast, .4, 2.)
        totals += (cost-cost.min())/scale
        weight += 1.
    if not weight:
        return np.zeros(2), 0.
    cost = totals/weight + .025*np.sum(shifts**2,axis=1)[None,:] + .003*np.rad2deg(angles[:,None])**2
    i,j = np.unravel_index(np.argmin(cost),cost.shape)
    if np.max(np.abs(shifts[j])) >= 2.5:
        return np.zeros(2), 0.
    return .001*shifts[j], angles[i]


def pocket_alignment(frames, cameras, center, rotation, part, seat):
    """Estimate held hex and pocket errors in the same calibrated world frame."""
    axis = rotation[:,2] * np.sign(rotation[2,2])
    top = center + .5*part["thickness"]*axis
    yaw = np.arctan2(rotation[1,0], rotation[0,0])
    nut_xy, nut_yaw = _hex_fit(frames, cameras, top, part["across_flats"], yaw)
    mouth = np.r_[seat.xy,seat.top_z]
    pocket_xy, pocket_yaw = _hex_fit(frames, cameras, mouth, seat.across_flats+2*seat.chamfer,
                                     seat.flat_normal_yaw, fixture=True)
    return pocket_xy-nut_xy, pocket_yaw-nut_yaw

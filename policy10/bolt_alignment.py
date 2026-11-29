from __future__ import annotations
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None
from .geometry import K_WRIST

FY = float(K_WRIST[1,1])

def _sample(img, uv):
    h, w = img.shape
    u, v = (uv[..., 0], uv[..., 1])
    x = np.clip(np.floor(u).astype(int), 0, w - 2)
    y = np.clip(np.floor(v).astype(int), 0, h - 2)
    a, b = (np.clip(u - x, 0.0, 1.0), np.clip(v - y, 0.0, 1.0))
    value = (1 - b) * ((1 - a) * img[y, x] + a * img[y, x + 1]) + b * ((1 - a) * img[y + 1, x] + a * img[y + 1, x + 1])
    return np.where((u >= 1) & (u < w - 2) & (v >= 1) & (v < h - 2), value, 0.0)

def _rim(center, radius, camera, angles):
    ring = radius * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
    pixels = camera.project(center + ring) - 0.5
    tangent = np.diff(pixels, axis=0)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-06)
    pixels = (pixels[1:] + pixels[:-1]) / 2
    delta = pixels - (camera.project(center)[0] - 0.5)
    normal *= np.sign(np.sum(delta * normal, axis=1))[:, None]
    return (pixels, normal)

def _tip_offset(chroma, tip, radius, camera):
    azimuth = np.arctan2(*(camera.pos - tip)[[1, 0]])
    angles = azimuth + np.linspace(-1.53, 1.53, 42)
    uv, normal = _rim(tip, 0.82 * radius, camera, angles)
    offsets = np.stack(np.meshgrid(np.arange(-7, 8), np.arange(-8, 9)), axis=-1).reshape(-1, 2)
    xy = uv + offsets[:, None, :]
    inside = _sample(chroma, xy - 1.7 * normal)
    outside = _sample(chroma, xy + 1.7 * normal)
    support = np.clip((outside - inside - 20) / 60, 0, 1)
    score = np.mean(support, axis=1) - 0.0005 * np.sum(offsets ** 2, axis=1)
    idx = int(np.argmax(score))
    normals = normal[support[idx] > 0.4]
    if len(normals) < 12 or np.linalg.svd(normals, compute_uv=False)[-1] < 1.25:
        return None
    nearby = np.linalg.norm(offsets - offsets[idx], axis=1) < 2.1
    weight = np.maximum(0, score - score[idx] + 0.06) * nearby
    return np.average(offsets, axis=0, weights=weight)

def _bore_center(chroma, luma, center, diameter, chamfer, camera):
    angles = np.linspace(0, 2 * np.pi, 73)
    mm = np.arange(-2, 2.1, 0.5)
    shifts = np.stack(np.meshgrid(mm, mm), axis=-1).reshape(-1, 2)
    jacobian = camera.project(center + 0.001 * np.eye(3)[:2]) - camera.project(center)
    shift_px = (shifts @ jacobian)[:, None, :]
    scores = np.zeros(len(shifts))
    supported = False
    for radius, depth in ((diameter / 2 + chamfer, 0.0), (diameter / 2, chamfer)):
        uv, n = _rim(center - [0.0, 0.0, depth], radius, camera, angles)
        hi, lo = (uv + shift_px + 1.4 * n, uv + shift_px - 1.4 * n)
        on_fixture = (_sample(chroma, hi) > 35) & (_sample(chroma, lo) > 25)
        contrast = np.abs(_sample(luma, hi) - _sample(luma, lo))
        edge = np.clip((contrast - 8) / 30, 0, 1) * on_fixture
        idx = int(np.argmax(edge.sum(axis=1)))
        normals = n[edge[idx] > 0.2]
        if len(normals) < 10 or np.linalg.svd(normals, compute_uv=False)[-1] < 1.4:
            continue
        scores += np.mean(edge, axis=1)
        supported = True
    if not supported:
        return None
    scores -= 0.01 * np.sum(shifts ** 2, axis=1)
    weights = np.maximum(0, scores - scores.max() + 0.04)
    residual_mm = np.average(shifts, axis=0, weights=weights)
    return center[:2] + 0.0004 * residual_mm

def _head_pixel(rgb, camera, head, across_flats):
    u, v = np.round(camera.project(head)[0] - 0.5).astype(int)
    r = round(1.15 * FY * across_flats / np.linalg.norm(camera.pos - head)) + 4
    if r < 5 or r > 100 or u - r < 0 or (v - r < 0) or (u + r >= rgb.shape[1]) or (v + r >= rgb.shape[0]):
        return None
    patch = rgb[v - r:v + r + 1, u - r:u + r + 1]
    color = np.median(patch[r - 2:r + 3, r - 2:r + 3], axis=(0, 1))
    mask = (np.max(np.abs(patch - color), axis=2) <= 12).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        if cv2.pointPolygonTest(contour, (float(r), float(r)), False) < 0:
            continue
        polygon = contour.reshape(-1, 2)
        if np.any(polygon <= 0) or np.any(polygon >= 2 * r):
            return None
        xy = np.asarray([camera.on_plane_z(pixel, head[2]) for pixel in polygon + [u - r + 0.5, v - r + 0.5]])[:, :2].astype(np.float32)
        m = cv2.moments(xy)
        area = 0.5 * np.sqrt(3) * across_flats ** 2
        if not 0.72 * area < m['m00'] < 1.12 * area:
            return None
        hull = cv2.convexHull(xy)
        poly = cv2.approxPolyDP(hull, 0.055 * across_flats, True).reshape(-1, 2)
        if not 5 <= len(poly) <= 7 or cv2.contourArea(hull) > 1.25 * m['m00']:
            return None
        center = np.array([m['m10'], m['m01']]) / m['m00']
        return camera.project(np.r_[center, head[2]])[0]
    return None

def alignment_offset(rgb, camera, tip, axis, seat, part):
    if cv2 is None or rgb is None or rgb.shape != (360, 640, 3) or (axis[2] < 0.97):
        return None
    r, g, b = np.moveaxis(rgb.astype(np.float32), -1, 0)
    chroma = np.minimum(g, b) - r
    target = np.r_[seat.xy, seat.top_z]
    bore = _bore_center(chroma, (r + g + b) / 3, target, seat.diameter, seat.chamfer, camera)
    if bore is None:
        return None
    offset = _tip_offset(chroma, tip, part["diameter"] / 2, camera)
    if offset is None:
        return None
    height = (part["length"] + part["head_height"]) * axis
    head_uv = _head_pixel(rgb, camera, tip + height, part["across_flats"])
    if head_uv is None:
        return None
    tip_uv = camera.project(tip)[0] + offset
    uv = np.stack([head_uv, tip_uv])
    rays = np.array([camera.ray(pixel) for pixel in uv])
    scales = np.linalg.lstsq(np.stack((rays[0], -rays[1]), axis=1), height, rcond=None)[0]
    ends = camera.pos + scales[:, None] * rays
    if np.any(scales <= 0) or np.linalg.norm(ends[0] - ends[1] - height) > 0.0025:
        return None
    measured = (ends[1] + ends[0] - height) / 2
    if np.linalg.norm(measured - tip) > 0.007:
        return None
    return bore - measured[:2]

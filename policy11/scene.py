"""Scene model shared by perception and the planner: the kit, the fixture v3 seats, and the
estimated scene (fixture pose, parts, goals). World frame = the simulator's: table top z = 0,
robot base at (0, 0, BASE_Z). Pure numpy; no rc_engine import."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
KIT: dict = json.loads((DATA / "kit.json").read_text())
FIXTURE: dict = json.loads((DATA / "fixture_v3.json").read_text())
MM = 0.001
NOMINAL_FIXTURE = (0.594, 0.009, -math.pi / 2)
BLOCK_TOP = FIXTURE["block"]["top_z"] * MM  # 0.115
TRAY_FLOOR = FIXTURE["tray"]["floor_z"] * MM
TRAY_WALL_TOP = FIXTURE["tray"]["wall_top_z"] * MM

GOAL_PARTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36", "washer_m33")
CLUTTER_PARTS = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")
ALL_PARTS = GOAL_PARTS + CLUTTER_PARTS


def kind_of(part_id: str) -> str:
    return KIT[part_id]["kind"]


# ------------------------------------------------------------------ bolt body frame
def bolt_dims(part_id: str) -> dict:
    k = KIT[part_id]
    L, hh = k["length"], k["head_height"]
    return {"L": L, "hh": hh, "d": k["diameter"], "af": k["across_flats"],
            "head_x": 0.5 * L, "under_x": 0.5 * (L - hh), "tip_x": -0.5 * (L + hh), "full": L + hh}


def lying_radius(part_id: str) -> float:
    k = KIT[part_id]
    return 0.5 * k["across_flats"] if k["kind"] == "bolt" else 0.5 * k["thickness"]


def part_width(part_id: str) -> float:
    """Outer size the fingers close on in the default grasp (shank, across flats, outer diameter)."""
    k = KIT[part_id]
    if k["kind"] == "bolt":
        return k["diameter"]
    if k["kind"] == "nut":
        return k["across_flats"]
    return k["outer_diameter"]


def footprint(part_id: str) -> float:
    k = KIT[part_id]
    if k["kind"] == "bolt":
        return 0.5 * (k["length"] + k["head_height"])
    if k["kind"] == "nut":
        return k["across_flats"] / math.sqrt(3.0)
    return 0.5 * k["outer_diameter"]


# ------------------------------------------------------------------ fixture
@dataclass(frozen=True)
class FixturePose:
    x: float = NOMINAL_FIXTURE[0]
    y: float = NOMINAL_FIXTURE[1]
    yaw: float = NOMINAL_FIXTURE[2]

    def to_world(self, local) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        lx, ly = float(local[0]), float(local[1])
        return np.array([self.x + c * lx - s * ly, self.y + s * lx + c * ly])

    def to_local(self, world) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = float(world[0]) - self.x, float(world[1]) - self.y
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def dir_world(self, local_dir) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c * local_dir[0] - s * local_dir[1], s * local_dir[0] + c * local_dir[1]])


@dataclass(frozen=True)
class Seat:
    seat_id: str
    kind: str  # tray / hole_vertical / hex_pocket
    xy: np.ndarray
    floor_z: float
    top_z: float
    diameter: float = 0.0
    chamfer: float = 0.0
    across_flats: float = 0.0
    flat_normal_yaw: float = 0.0
    half: tuple = (0.0, 0.0)
    yaw: float = 0.0


def seats_for(pose: FixturePose) -> dict[str, Seat]:
    spec = FIXTURE
    top = spec["block"]["top_z"] * MM
    tray = spec["tray"]
    centre = pose.to_world((0.5 * sum(tray["inner_x"]) * MM, 0.5 * sum(tray["inner_y"]) * MM))
    half = (0.5 * (tray["inner_x"][1] - tray["inner_x"][0]) * MM, 0.5 * (tray["inner_y"][1] - tray["inner_y"][0]) * MM)
    seats = {"tray": Seat("tray", "tray", centre, tray["floor_z"] * MM, tray["wall_top_z"] * MM, half=half,
                          yaw=pose.yaw)}
    for b in spec["bores"]:
        seats[b["id"]] = Seat(b["id"], "hole_vertical", pose.to_world(np.array(b["xy"]) * MM), b["floor_z"] * MM, top,
                              diameter=b["diameter"] * MM, chamfer=b["mouth_chamfer"] * MM, yaw=pose.yaw)
    for p in spec["hex_pockets"]:
        seats[p["id"]] = Seat(p["id"], "hex_pocket", pose.to_world(np.array(p["xy"]) * MM), p["floor_z"] * MM, top,
                              across_flats=p["across_flats"] * MM, chamfer=p["mouth_chamfer"] * MM,
                              flat_normal_yaw=math.pi / 2 + pose.yaw, yaw=pose.yaw)
    return seats


SEAT_IDS = ("tray", "bore_m24", "bore_m16", "bore_m30", "hex_m30", "hex_m36", "hex_m24")
INTENDED = {"bore_m16": "bolt_m16x50", "bore_m24": "bolt_m24x70", "bore_m30": "bolt_m30x100",
            "hex_m24": "nut_m24", "hex_m30": "nut_m30", "hex_m36": "nut_m36"}


def fits_seat(pid: str, seat: Seat) -> bool:
    part = KIT[pid]
    if seat.kind == "tray":
        return True
    if seat.kind == "hex_pocket":
        return part["kind"] == "nut" and part["across_flats"] < seat.across_flats
    if part["kind"] == "washer":
        return part["outer_diameter"] > seat.diameter + 2 * seat.chamfer
    return (part["kind"] == "bolt" and part["diameter"] < seat.diameter < part["across_flats"]
            and part["length"] <= seat.top_z - seat.floor_z + 1e-9)


def fits_bolt_washer(bolt_id: str, washer_id: str) -> bool:
    bolt, washer = KIT[bolt_id], KIT[washer_id]
    return (bolt["kind"] == "bolt" and washer["kind"] == "washer"
            and bolt["diameter"] < washer["inner_diameter"] < bolt["across_flats"])


def washer_bore(pid: str) -> str:
    bores = (s for s in seats_for(FixturePose()).values() if s.kind == "hole_vertical" and fits_seat(pid, s))
    largest = max(bores, key=lambda s: s.diameter, default=None)
    return largest.seat_id if largest else ""


def block_corners_local() -> np.ndarray:
    (x0, x1), (y0, y1) = FIXTURE["block"]["x"], FIXTURE["block"]["y"]
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * MM


def footprint_half() -> tuple[float, float]:
    fx, fy = FIXTURE["footprint"]
    return 0.5 * fx * MM, 0.5 * fy * MM


def fixture_keypoints_local() -> dict[str, np.ndarray]:
    """12 non-coplanar 3D landmarks of fixture v3 in the fixture frame (metres): block top corners
    (z 115 mm), the tray's two outer far corners (z 22 mm), bore and hex-pocket centres at the top face."""
    (bx0, bx1), (by0, by1) = FIXTURE["block"]["x"], FIXTURE["block"]["y"]
    fx, fy = FIXTURE["footprint"]
    top = FIXTURE["block"]["top_z"]
    wall = FIXTURE["tray"]["wall_top_z"]
    pts = {
        "block_x0y0": (bx0, by0, top), "block_x1y0": (bx1, by0, top),
        "block_x1y1": (bx1, by1, top), "block_x0y1": (bx0, by1, top),
        "tray_x0y0": (-fx / 2, -fy / 2, wall), "tray_x0y1": (-fx / 2, fy / 2, wall),
    }
    for b in FIXTURE["bores"]:
        pts[b["id"]] = (b["xy"][0], b["xy"][1], top)
    for p in FIXTURE["hex_pockets"]:
        pts[p["id"]] = (p["xy"][0], p["xy"][1], top)
    return {k: np.array(v, float) * MM for k, v in pts.items()}


FIXTURE_KP_NAMES = tuple(fixture_keypoints_local())


def fixture_keypoints_world(pose: FixturePose) -> np.ndarray:
    out = []
    for name in FIXTURE_KP_NAMES:
        p = fixture_keypoints_local()[name]
        xy = pose.to_world(p[:2])
        out.append([xy[0], xy[1], p[2]])
    return np.array(out)


# ------------------------------------------------------------------ estimated scene
@dataclass
class PartEst:
    name: str
    part_id: str
    pose: str  # lying / standing / leaning / on_edge
    pos: np.ndarray  # world xyz of the body origin
    axis: np.ndarray  # bolt: unit head direction; nut / washer: unit symmetry axis
    yaw: float = 0.0  # nut: a flat-normal yaw (lying) / axis yaw (on edge); bolt: head yaw
    conf: float = 1.0
    support_z: float = 0.0

    @property
    def kind(self) -> str:
        return kind_of(self.part_id)

    def bolt_points(self) -> dict[str, np.ndarray]:
        d = bolt_dims(self.part_id)
        a = self.axis / np.linalg.norm(self.axis)
        return {"head": self.pos + a * d["head_x"], "under": self.pos + a * d["under_x"],
                "tip": self.pos + a * d["tip_x"], "centre": self.pos.copy()}


@dataclass
class GoalEst:
    part: str
    seat: str = ""
    on: str = ""
    pose: str = ""


@dataclass
class SceneEst:
    fixture: FixturePose
    parts: dict[str, PartEst]
    goals: list[GoalEst]
    obstacles: list[tuple[np.ndarray, float]] = field(default_factory=list)  # (xy, radius) of non-goal parts

    placed_centres: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def seats(self) -> dict[str, Seat]:
        return seats_for(self.fixture)

    def fixture_distance(self, xy) -> float:
        """Distance from a world xy point to the fixture footprint rectangle (0 inside)."""
        lx, ly = self.fixture.to_local(xy)
        hx, hy = footprint_half()
        return float(math.hypot(max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0)))


def yaw_of(v) -> float:
    return math.atan2(float(v[1]), float(v[0]))


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi

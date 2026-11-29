"""Classify contact opening for pad grasps calibrated under the policy's normal closing load."""
import numpy as np

# Effective openings of the empty-gripper calibration at the loaded sensor reading, in metres.
# The finger linkage deflects under load. These are not the nominal kit widths.
SHANK = {"bolt_m16x50": .00253, "bolt_m24x70": .01353, "bolt_m30x100": .01994}
FLATS = {"nut_m24": .0252, "nut_m30": .0360, "nut_m36": .0454}

def measured_size(style, reading, sensor, gap):
    bands = FLATS if style == "nut_flat" else SHANK if style in ("bolt_lying","bolt_standing","bolt_leaning") else {}
    if not bands or not np.isfinite(reading):
        return None
    effective = float(np.interp(reading, sensor, gap))
    distances = sorted((abs(effective-centre), pid) for pid,centre in bands.items())
    tolerance = .0018 if style == "nut_flat" else .0013
    return distances[0][1] if distances[0][0] <= tolerance else None

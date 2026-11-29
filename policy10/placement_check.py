"""Check a release from the current pair of calibrated side images."""
import numpy as np
from .geometry import LYING_Z, lift
from .scene import ALL_PARTS, BLOCK_TOP, FIXTURE, KIT, PartEst, bolt_dims


def triangulate(cam_a, uv_a, cam_b, uv_b):
    rays = np.stack([cam_a.ray(uv_a), -cam_b.ray(uv_b)], axis=1)
    if np.linalg.cond(rays) > 12:
        return None
    lengths = np.linalg.lstsq(rays, cam_b.pos - cam_a.pos, rcond=None)[0]
    pts = [cam_a.pos + lengths[0]*rays[:,0], cam_b.pos - lengths[1]*rays[:,1]]
    if min(lengths) <= 0 or np.linalg.norm(pts[0]-pts[1]) > .009:
        return None
    return (pts[0]+pts[1])/2


def displaced(part, goal, scene, cams, views, upright=None):
    cls = ALL_PARTS.index(part.part_id)
    pairs = [[d for d in view.parts if d.cls==cls and d.score>.5] for view in views]
    proposals=[]
    for a in pairs[0]:
        for b in pairs[1]:
            point=triangulate(cams[0],a.uv,cams[1],b.uv)
            if point is None:
                continue
            # Keep known same-class neighbours out of the search for the released instance.
            occupied=[p for p in scene.parts.values() if p.name!=part.name and p.part_id==part.part_id]
            if any(np.linalg.norm(point[:2]-scene.placed_centres.get(p.name,p.pos[:2]))<.045 for p in occupied):
                continue
            error=max(np.linalg.norm(cam.project(point)[0]-d.uv) for cam,d in zip(cams,(a,b)))
            if error < 3.:
                proposals.append((error+1.-min(a.score,b.score),point,a,b))
    proposals.sort(key=lambda item:item[0])
    if not proposals:return None
    rival=next((v for v in proposals[1:] if np.linalg.norm(v[1]-proposals[0][1])>.012),None)
    if rival is not None and rival[0]-proposals[0][0]<.8:return None
    _,anchor,a,b=proposals[0]
    lx, ly = scene.fixture.to_local(anchor[:2])
    bx = np.asarray(FIXTURE["block"]["x"]) * .001
    by = np.asarray(FIXTURE["block"]["y"]) * .001
    on_block = bx[0]+.006 < lx < bx[1]-.006 and by[0]+.006 < ly < by[1]-.006
    support = BLOCK_TOP if on_block else 0.
    if goal.seat:
        seat = scene.seats[goal.seat]
        local = (anchor[:2]-seat.xy) @ np.array([[np.cos(seat.yaw),-np.sin(seat.yaw)],
                                                [np.sin(seat.yaw),np.cos(seat.yaw)]])
        within = np.all(np.abs(local) <= np.array(seat.half)+.008) if seat.kind=="tray" else np.linalg.norm(local)<.019
        raised_nut = (seat.kind == "hex_pocket" and part.kind == "nut" and on_block
                      and anchor[2] > seat.floor_z + .5*KIT[part.part_id]["thickness"] + .011
                      and np.linalg.norm(local) > .006)
        ring_over_bore = part.kind == "washer" and seat.kind == "hole_vertical" and on_block
        support = ring_over_bore and any(g.on == part.name for g in scene.goals)
        if ring_over_bore and abs(anchor[2] - (BLOCK_TOP + KIT[part.part_id]["thickness"]/2)) < .008:
            radial = np.linalg.norm(local)
            if radial < (.0042 if support else .005):
                scene.placed_centres[part.name] = anchor[:2].copy()
            elif support and radial <= .0043:
                return None
            else:
                within = False
        above_bore = False
        if part.kind == "bolt" and seat.kind == "hole_vertical" and on_block and within:
            dims = bolt_dims(part.part_id)
            # A triangulated head can sit directly over the correct hole while
            # the shank is jammed above it or lies across the fixture surface.
            above_bore = anchor[2] > seat.top_z + dims["hh"] + .020
            if not above_bore and a.tip is not None and b.tip is not None:
                tip = triangulate(cams[0], a.tip, cams[1], b.tip)
                if tip is not None:
                    shaft = anchor - tip
                    length = np.linalg.norm(shaft)
                    above_bore = (abs(length - (dims["head_x"] - dims["tip_x"])) < .007
                                  and abs(shaft[2]) < .4 * length and tip[2] > seat.top_z - .006)
        if within and not (raised_nut or above_bore):
            if goal.pose == "standing" and seat.kind == "tray" and a.tip is not None and b.tip is not None:
                tip = triangulate(cams[0], a.tip, cams[1], b.tip)
                if tip is not None:
                    dims = bolt_dims(part.part_id)
                    shaft = anchor - tip
                    length = np.linalg.norm(shaft)
                    if (upright is not None and abs(length - (dims["head_x"] - dims["tip_x"])) < .007
                            and -shaft[2] > .96 * length
                            and abs(anchor[2] - seat.floor_z - .5*dims["hh"]) < .008):
                        upright.append(part.name)
                    if (abs(length - (dims["head_x"] - dims["tip_x"])) < .007
                            and abs(shaft[2]) < .3 * length):
                        axis = shaft / length
                        centre = anchor - axis * dims["head_x"]
                        if abs(centre[2] - seat.floor_z - LYING_Z[part.part_id]) < .012:
                            centre[2] = seat.floor_z + LYING_Z[part.part_id]
                            return PartEst(part.name, part.part_id, "lying", centre, axis,
                                           conf=.8, support_z=seat.floor_z)
            if part.kind != "bolt" or seat.kind != "hole_vertical" or anchor[2] <= seat.top_z+KIT[part.part_id]["head_height"]+.012:
                scene.placed_centres[part.name] = anchor[:2].copy()
                return None
    elif goal.on and np.linalg.norm(anchor[:2]-scene.parts[goal.on].pos[:2]) < .025:
        return None
    if not on_block and scene.fixture_distance(anchor[:2]) < .012:
        return None
    if not support-.014 < anchor[2] < support+.095:
        return None
    # Regrasp when both cameras identify the same isolated part lying off the fixture.
    if any(p.name!=part.name and p.part_id==part.part_id and np.linalg.norm(p.pos[:2]-anchor[:2]) < .055
           for p in scene.parts.values()):
        return None
    if part.kind=="bolt":
        if (a.tip is None or b.tip is None) and on_block and goal.seat and scene.seats[goal.seat].kind=="hole_vertical":
            # When the shaft is hidden by the bore, require an elevated head in both views.
            seat=scene.seats[goal.seat];dims=bolt_dims(part.part_id)
            if np.linalg.norm(anchor[:2]-seat.xy)<.014 and seat.top_z+dims["hh"]+.020<anchor[2]<seat.top_z+dims["hh"]+.065:
                axis=np.array([0.,0.,1.])
                return PartEst(part.name,part.part_id,"raised",anchor-axis*dims["head_x"],axis,conf=.65)
        if a.tip is None or b.tip is None:
            return None
        tip=triangulate(cams[0],a.tip,cams[1],b.tip)
        if tip is None:
            return None
        axis=anchor-tip
        n=np.linalg.norm(axis)
        if n<.018:
            return None
        axis/=n
        pos=anchor-axis*bolt_dims(part.part_id)["head_x"]
        if axis[2]>.58 and on_block and goal.seat and scene.seats[goal.seat].kind=="hole_vertical":
            if anchor[2]>BLOCK_TOP+KIT[part.part_id]["head_height"]+.008:
                return PartEst(part.name,part.part_id,"raised",pos,axis,conf=.75)
        if abs(axis[2])>.55:
            return None
        pos[2]=support+LYING_Z[part.part_id]
        return PartEst(part.name,part.part_id,"lying",pos,axis,conf=.75,support_z=support)
    obj=lift(a,cams[0],scene.fixture)
    if obj is None:
        return None
    return PartEst(part.name,part.part_id,obj.pose,np.r_[anchor[:2],obj.pos[2]+support],obj.axis,obj.yaw,.75,support)

def held_bolt_segment(views,cams,part,expected):
    cls=ALL_PARTS.index(part.part_id)
    wanted=bolt_dims(part.part_id)
    candidates=[]
    for v,cam in zip(views,cams):
        items=[d for d in v.parts if d.cls==cls and d.tip is not None and d.score>.52]
        close=[d for d in items if np.linalg.norm(cam.project(expected)[0]-d.tip)<26.]
        candidates.append(close)
    tips=[]
    heads=[]
    for j in range(len(cams)):
        for i in range(j):
            for a in candidates[i]:
                for b in candidates[j]:
                    t=triangulate(cams[i],a.tip,cams[j],b.tip)
                    h=triangulate(cams[i],a.uv,cams[j],b.uv)
                    if t is None or h is None:continue
                    axis=h-t
                    if abs(np.linalg.norm(axis)-(wanted["head_x"]-wanted["tip_x"]))>.007:continue
                    if axis[2]<.94*np.linalg.norm(axis) or np.linalg.norm(t-expected)>.017:continue
                    if max(np.linalg.norm(cams[i].project(t)[0]-a.tip),np.linalg.norm(cams[j].project(t)[0]-b.tip))>1.8:continue
                    tips.append(t)
                    heads.append(h)
    if not tips:return None
    med=np.median(tips,axis=0)
    if len(tips)>1 and max(np.linalg.norm(t-med) for t in tips)>.003:return None
    return med, np.median(heads, axis=0)


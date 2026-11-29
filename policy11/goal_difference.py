"""Ground underspecified instructions from changes across calibrated current/goal camera pairs."""
import re
import numpy as np
from .geometry import seated_anchor
from .scene import GoalEst, KIT

def visual_request(text):
    return bool(re.search(r"\b(where shown|as shown|goal (?:image|photo)|target seat|both parts in the fixture|"
                          r"(?:open|vacant|empty) (?:round |hex(?:agonal)? )?(?:hole|bore|pocket|recess|socket))\b",
                          text, re.I))

def local_change(diff, cam, point, radius):
    uv=cam.project(point)[0]
    depth=float((point-cam.pos) @ cam.R[:,2])
    if depth<=0 or not np.isfinite(uv).all():
        return None
    u,v=np.rint(uv).astype(int)
    rad=int(np.clip(cam.K[0,0]*radius/depth,3,16))
    if u-rad<0 or v-rad<0 or u+rad>=diff.shape[1] or v+rad>=diff.shape[0]:
        return None
    window=diff[v-rad:v+rad+1,u-rad:u+rad+1]
    y,x=np.ogrid[-rad:rad+1,-rad:rad+1]
    return float(np.mean(np.minimum(window[x*x+y*y<=rad*rad]/36.,1.)))

def difference_goals(text, cur, goal, cams, goal_cam, scene):
    if not visual_request(text):
        return None
    pairs=[(np.max(np.abs(cur[i].astype(np.int16)-goal[i].astype(np.int16)),axis=2),cams[i])
           for i in (1,2)]
    if goal_cam is not None and np.linalg.norm(goal_cam.pos-cams[0].pos)<.003 and np.max(np.abs(goal_cam.R-cams[0].R))<.006:
        pairs.append((np.max(np.abs(cur[0].astype(np.int16)-goal[0].astype(np.int16)),axis=2),cams[0]))
    def evidence(point,radius):
        v=[s for diff,cam in pairs if (s:=local_change(diff,cam,point,radius)) is not None]
        return float(np.median(v)) if len(v)>=2 else 0.
    if "both parts" in text.lower() and "fixture" in text.lower():
        result=[]
        for kind in ("bolt","nut"):
            candidates=[]
            for part in scene.parts.values():
                if part.kind!=kind:continue
                kit=KIT[part.part_id]
                origin=part.bolt_points()["head"] if kind=="bolt" else part.pos
                radius=.31*kit["across_flats"]
                origin_scores=[x for image,cam in pairs if image.std()>1. and (x:=local_change(image,cam,origin,radius)) is not None]
                removal=float(np.median(origin_scores)) if origin_scores else .5
                for name,seat in scene.seats.items():
                    anchor=seated_anchor(part.part_id,seat)
                    if anchor is None:continue
                    if kind=="bolt" and (kit["diameter"]>seat.diameter or kit["across_flats"]*1.155<seat.diameter):continue
                    if kind=="nut" and kit["across_flats"]>seat.across_flats+.001:continue
                    votes=[x for image,cam in pairs if image.std()>1. and (x:=local_change(image,cam,anchor,radius)) is not None]
                    if not votes or max(votes)<.40:continue
                    score=float(np.mean(votes))+.45*removal
                    candidates.append((score,part.name,name))
            candidates.sort(reverse=True)
            if candidates and (len(candidates)==1 or candidates[0][0]-candidates[1][0]>.035):
                result.append(GoalEst(candidates[0][1],candidates[0][2]))
        if len(result)==2:return result
    moved=[]
    for p in scene.parts.values():
        k=KIT[p.part_id]
        radius=.35*(k.get("across_flats") or k.get("outer_diameter"))
        point=p.bolt_points()["head"] if p.kind=="bolt" else p.pos
        score=evidence(point,radius)
        if score>.22:
            moved.append((score,p))
    moved.sort(key=lambda t:-t[0])
    if not moved:
        return None
    if "both" in text.lower():
        if len(moved)<2:return None
        moved=moved[:2]
    else:
        moved=[x for x in moved[:4] if x[0]>=max(.25,.55*moved[0][0])]
    selected=[]
    for _,p in moved:
        k=KIT[p.part_id]
        candidates=[]
        for name,seat in scene.seats.items():
            anchor=seated_anchor(p.part_id,seat)
            if anchor is None:continue
            if p.kind=="bolt" and (k["diameter"]>seat.diameter or k["across_flats"]*1.155<seat.diameter):continue
            if p.kind=="nut" and k["across_flats"]>seat.across_flats+.001:continue
            radius=.31*(k.get("across_flats") or k.get("outer_diameter"))
            score=evidence(anchor,radius)
            if score>.2:candidates.append((score,name))
        if not candidates:
            # Preserve visual tray and on-bolt hypotheses without inventing a matching bore.
            same=next((g for g in scene.goals if g.part==p.name and (g.seat=="tray" or g.on)),None)
            if same is None:return None
            selected.append(same)
        else:
            candidates.sort(reverse=True)
            if len(candidates)>1 and candidates[0][0]-candidates[1][0]<.07:return None
            selected.append(GoalEst(p.name,candidates[0][1]))
    for g in selected:
        if g.seat.startswith("bore_") and scene.parts[g.part].kind=="bolt":
            base=next((h for h in selected if h.seat==g.seat and scene.parts[h.part].kind=="washer"),None)
            if base:g.on=base.part
    return selected


def missing_change(cur,goal,cams,gcam,parts,fixture):
    """Locate an unexplained removed object on the table to aim a fresh wrist survey."""
    import cv2
    xx,yy=np.meshgrid(np.arange(.30,.97,.012),np.arange(-.56,.31,.012))
    xy=np.stack((xx.ravel(),yy.ravel()),axis=1)
    valid=np.ones(len(xy),bool)
    for p in parts.values():
        valid &= np.linalg.norm(xy-p.pos[:2],axis=1)>.060
    c,s=np.cos(fixture.yaw),np.sin(fixture.yaw)
    local=(xy-[fixture.x,fixture.y])@np.array([[c,-s],[s,c]])
    valid &= (np.abs(local[:,0])>.145)|(np.abs(local[:,1])>.135)
    cameras=[1,2]
    if gcam is not None and np.linalg.norm(gcam.pos-cams[0].pos)<.003 and np.max(np.abs(gcam.R-cams[0].R))<.006:cameras.append(0)
    evidence=[]
    for j in cameras:
        if float(cur[j].std())<8 or float(goal[j].std())<8:continue
        delta=np.max(np.abs(cur[j].astype(np.int16)-goal[j].astype(np.int16)),axis=2)
        response=cv2.blur(np.clip(delta/50.,0.,1.).astype(np.float32),(9,9))
        view=np.zeros(len(xy))
        for height in (.005,.018,.033):
            uv=cams[j].project(np.column_stack([xy,np.full(len(xy),height)]))
            ij=np.rint(uv).astype(int)
            inside=(ij[:,0]>=5)&(ij[:,0]<response.shape[1]-5)&(ij[:,1]>=5)&(ij[:,1]<response.shape[0]-5)
            view[inside]=np.maximum(view[inside],response[ij[inside,1],ij[inside,0]])
        evidence.append(view)
    if not evidence:return None
    ev=np.sort(evidence,axis=0)
    score=(.65*ev[-1]+.35*ev[-2]) if len(ev)>=2 else ev[-1]
    score[~valid]=0
    best=int(np.argmax(score))
    return xy[best] if score[best]>.38 else None



def occupied_part_goals(text, scene, observations, cur, target, cams, goal_cam, calibrated):
    """Select an unqualified nut or washer by its moved source and pictured destination."""
    from .lang_order import Parser
    from .scene import ALL_PARTS, CLUTTER_PARTS, fits_seat

    pools = {kind: [p for p in scene.parts.values() if p.kind == kind] for kind in ("nut", "washer")}
    if not any(len(parts) > 1 for parts in pools.values()):
        return {}
    events = Parser().parse(text).events
    views = [i for i in (1, 2) if cams[i].name in calibrated]
    if (goal_cam is not None and np.linalg.norm(goal_cam.pos-cams[0].pos) < .003
            and np.max(np.abs(goal_cam.R-cams[0].R)) < .006):
        views.append(0)
    changes = [(np.max(np.abs(cur[i].astype(np.int16)-target[i].astype(np.int16)),axis=2), cams[i])
               for i in views if min(cur[i].std(), target[i].std()) > 6]
    if len(changes) < 2:
        return {}

    def change_at(point, radius, allow_single=False):
        scores = [value for diff,cam in changes if (value := local_change(diff,cam,point,radius)) is not None]
        if len(scores) >= 2:
            return float(np.median(scores))
        return float(scores[0]) if allow_single and len(scores) == 1 and scores[0] > .65 else 0.

    locked = {}
    for kind, parts in pools.items():
        if re.search(r"\b(?:each|every|both|all) (?:of the )?" + kind + r"s?\b", text, re.I):
            continue
        refs = [e for e in events if e.ref.kind == kind]
        if len(parts) < 2 or len(refs) != 1:
            continue
        event = refs[0]
        ref, dest = event.ref, event.dest
        if (event.negated or event.exclude or event.describe or ref.count != 1
                or ref.size or ref.rel or ref.designation or ref.pose or ref.other):
            continue
        ranked = []
        for part in parts:
            kit = KIT[part.part_id]
            radius = .31 * (kit.get("across_flats") or kit["outer_diameter"])
            departure = change_at(part.pos, radius, allow_single=True)
            if departure < .23:
                continue
            visual = [g for g in scene.goals if g.part == part.name]
            seats = {o.where for o in observations if ALL_PARTS[o.cls] == part.part_id
                     and o.where in scene.seats and o.score >= .55 and o.err_px < 7}
            goals = visual + [GoalEst(part.name,seat) for seat in seats if all(g.seat != seat for g in visual)]
            for goal in goals:
                seat = scene.seats.get(goal.seat)
                if seat and not fits_seat(part.part_id,seat):
                    continue
                if dest.kind == "tray" and goal.seat != "tray":
                    continue
                if dest.kind == "pocket" and not goal.seat.startswith("hex_"):
                    continue
                if dest.kind == "hole" and not goal.seat.startswith("bore_"):
                    continue
                if dest.onto and not goal.on:
                    continue
                if dest.designation and goal.seat and not goal.seat.endswith("_m"+dest.designation.split("x")[0]):
                    continue
                votes = {o.view for o in observations if ALL_PARTS[o.cls] == part.part_id and o.where == goal.seat
                         and o.score > .65 and o.err_px < 7}
                if seat and goal.seat != "tray":
                    anchor = seated_anchor(part.part_id,seat)
                    arrival = change_at(anchor,radius) if anchor is not None else 0.
                elif goal.on and goal.on in scene.parts:
                    arrival = change_at(scene.parts[goal.on].pos,radius)
                else:
                    arrival = 0.
                if len(votes) < 2 and (arrival < .34 or not (votes or goal.on)):
                    continue
                if part.part_id in CLUTTER_PARTS and (len(votes) < 2 or change_at(part.pos,radius) < .55):
                    continue
                score = departure + .4 * arrival + .14 * min(2,len(votes))
                ranked.append((score,goal))
        ranked.sort(key=lambda item:-item[0])
        if ranked and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] > .12):
            locked[kind] = ranked[0][1]
    return locked

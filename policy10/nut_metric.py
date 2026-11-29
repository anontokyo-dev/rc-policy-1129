"""Identify loose M30/M36 nuts from their calibrated outer silhouette."""
import cv2
import numpy as np
from .scene import KIT

_LABELS=('nut_m30','nut_m36')
_ANGLES=np.arange(0, np.pi, np.pi/12)
_NORMALS=np.stack((np.cos(_ANGLES),np.sin(_ANGLES)))


def observed_widths(rgb, cam, center, uv):
    """Segment an isolated nut against its surrounding table at several luminance levels."""
    scale=.05*cam.K[0,0]/np.linalg.norm(cam.pos-center)
    if scale < 13:
        return None
    r=int(np.ceil(scale))
    x,y=np.rint(uv).astype(int)
    h,w=rgb.shape[:2]
    x0,x1=max(0,x-r),min(w,x+r+1)
    y0,y1=max(0,y-r),min(h,y+r+1)
    patch=rgb[y0:y1,x0:x1]
    if min(patch.shape[:2])<.8*scale:
        return None
    grey=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    yy,xx=np.ogrid[y0:y1,x0:x1]
    radius=np.hypot(yy-y,xx-x)/scale
    bg=grey[(radius>.72)&(radius<.99)]
    fg=grey[radius<.48]
    if len(bg)<25 or len(fg)<20:
        return None
    background=np.median(bg)
    delta=np.percentile(fg,78)-background
    if delta<20:
        return None
    options=[]
    for frac in (.28,.42,.55):
        mask=(grey>background+frac*delta).astype('uint8')
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        viable=[c for c in contours if .14*scale**2<cv2.contourArea(c)<1.7*scale**2 and
                cv2.pointPolygonTest(c, (float(x-x0),float(y-y0)),True)>-.10*scale]
        if not viable:
            continue
        c=max(viable,key=cv2.contourArea)
        xy=c.reshape(-1,2)
        if (xy.min(axis=0)<=0).any() or (xy.max(axis=0)>=[x1-x0-1,y1-y0-1]).any():
            continue
        if cv2.contourArea(c) < .79*cv2.contourArea(cv2.convexHull(c)):
            continue
        support=xy@_NORMALS
        options.append(np.ptp(support,axis=0)+.8)
    if not options:
        return None
    # A reflective edge can merge with the table at one threshold. Select the
    # largest set of consistent outlines and retain its support count.
    compatible = []
    for measured in options:
        keep = [x for x in options if np.median(np.abs(x-measured)/np.maximum(measured,1.)) < .065
                and np.max(np.abs(x-measured)/np.maximum(measured,1.)) < .17]
        compatible.append(keep)
    cluster = max(compatible, key=len)
    widths = np.median(cluster,axis=0)
    return (widths,len(cluster)) if widths.min() >= 6 else None


def physical_label(group):
    """Compare projected dimensions of both CAD prisms over one common unknown yaw."""
    losses=[]
    support=[]
    for cam,det,center,rgb in group:
        outline=observed_widths(rgb,cam,center,det.uv)
        if outline is None:
            continue
        widths, count = outline
        costs=[]
        for pid in _LABELS:
            k=KIT[pid]
            c=cam.on_plane_z(det.uv,.5*k['thickness'])
            if c is None:
                break
            angles=np.deg2rad(np.arange(0,60,3))[:,None]+np.arange(6)[None,:]*np.pi/3
            xy=c[:2]+k['across_flats']/np.sqrt(3)*np.stack((np.cos(angles),np.sin(angles)),axis=-1)
            xyz=np.c_[xy.reshape(-1,2),np.zeros(xy.shape[0]*6)]
            uv0=cam.project(xyz).reshape(len(angles),6,2)
            xyz[:,2]=k['thickness']
            uv1=cam.project(xyz).reshape(len(angles),6,2)
            target=np.ptp(np.concatenate((uv0,uv1),axis=1)@_NORMALS,axis=1)
            costs.append(np.median(np.abs(np.log(widths/target)),axis=1))
        if len(costs)==2:
            losses.append(costs)
            support.append(count)
    if not losses:
        return None
    # For a single edge threshold, a second independently calibrated camera
    # must favor the same size. Strong single-camera outlines retain their vote.
    if max(support) < 2:
        votes=[np.min(cost,axis=1) for cost in losses]
        reliable=[v for v in votes if v.min() < .15 and abs(v[0]-v[1]) > .06]
        if len(reliable)<2 or len({int(np.argmin(v)) for v in reliable})>1:
            return None
    best=np.median(np.stack(losses),axis=0).min(axis=1)
    index=int(np.argmin(best))
    if best[index] < .105 and best[1-index]-best[index] > .055:
        return _LABELS[index]
    return None

"""Postprocessing for rank.class_scores and rank.best_boxes. No dependencies."""
from math import isfinite, floor, ceil

MIN_SCORE = 0.25
SUGGEST_SCORE = 0.50
NEAR_GAP = 0.08
TEXT = {
    "CHOOSE_REGION": "어느 기구를 보려는지 사진에서 선택해 주세요.",
    "CHOOSE_NAME": "같은 위치에 이름 후보가 겹쳐요. 이름을 고르거나 영역을 좁혀 주세요.",
    "CHECK": "이 기구가 맞나요? 다른 기구라면 사진에서 영역을 지정해 주세요.",
    "SUGGEST": "선택한 기구와 이름이 맞는지 확인해 주세요.",
    "RETRY": "판단할 단서가 부족해요. 영역을 다시 잡거나 기구를 직접 골라 주세요.",
    "BAD_REGION": "기구가 들어오도록 선택 영역을 다시 잡아 주세요.",
    "MODEL_ERROR": "인식 결과를 읽지 못했어요. 다시 시도하거나 목록에서 골라 주세요.",
}
def result(state, groups=None):
    return {"state": state, "message": TEXT[state], "groups": groups or [],
            "auto_commit": False, "can_reselect": True}

def area(b):
    return max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
def intersect(a,b):
    return area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))
def contains(b,p):
    return b[0]<=p[0]<=b[2] and b[1]<=p[1]<=b[3]
def overlap(a,b):
    part=intersect(a,b)
    return part/(area(a)+area(b)-part)>=.55 or part/min(area(a),area(b))>=.8
def unit(v,n):
    if isinstance(v,(str,bytes,dict)) or len(v)!=n:
        raise ValueError("shape")
    values=[float(i) for i in v]
    if not all(isfinite(i) and 0<=i<=1 for i in values):
        raise ValueError("range")
    return values
def rect(v):
    b=unit(v,4)
    if b[0]>=b[2] or b[1]>=b[3] or not area(b):
        raise ValueError("empty box")
    return b

def select(class_scores,best_boxes,focus=None):
    """All coordinates in the current RGB input, after orientation correction.
    Explicit focus filters out boxes missing that point. Without focus the
    center only sorts suggestions; it cannot suppress peripheral alternatives.
    """
    try:
        p=(.5,.5) if focus is None else unit(focus,2)
    except (TypeError,ValueError,OverflowError):
        return result("BAD_REGION")
    high,weak=[],[]
    try:
        scores=unit(class_scores,26)
        if len(best_boxes)!=26: raise ValueError("shape")
        for i,s in enumerate(scores):
            b=unit(best_boxes[i],4)
            if s<MIN_SCORE-NEAR_GAP:continue
            b=rect(b)
            if focus is not None and not contains(b,p):continue
            (high if s>=MIN_SCORE else weak).append(
                {"yolo_id":i,"score":s,"box":b})
    except (ValueError,TypeError,IndexError,KeyError,OverflowError):
        return result("MODEL_ERROR")
    if not high:return result("RETRY")
    order=lambda a:(-a["score"],a["yolo_id"])
    high.sort(key=order)
    groups=[]
    # Complete-link grouping avoids joining two distant boxes via a third.
    for h in high:
        g=next((g for g in groups if all(overlap(h["box"],a["box"]) for a in g)),None)
        if g is None:groups.append([h])
        else:g.append(h)
    for w in sorted(weak,key=order):
        for g in groups:
            if g[0]["score"]-w["score"]<=NEAR_GAP+1e-8 and all(overlap(w["box"],a["box"]) for a in g):
                w["below_threshold"]=True
                g.append(w)
                break
    def priority(g):
        h=g[0];b=h["box"]
        d=((b[0]+b[2])*.5-p[0])**2+((b[1]+b[3])*.5-p[1])**2
        return (not contains(b,p),d,*order(h))
    groups.sort(key=priority)
    if len(groups)>1:return result("CHOOSE_REGION",groups)
    if len(groups[0])>1:return result("CHOOSE_NAME",groups)
    h=groups[0][0]
    confident=(h["score"]>=SUGGEST_SCORE and contains(h["box"],p) and area(h["box"])>=.04)
    return result("SUGGEST" if confident else "CHECK",groups)

def rerank_region(rgb,infer,region,focus=None):
    """region=(l,t,r,b); focus optional tap point. Both in original normalized
    coordinates. infer(rgb_crop) returns {'scores': ..., 'boxes': ...}.
    Return boxes in ORIGINAL coordinates. Always re-run even if no prior hit.
    rgb: H x W x 3 uint8 numpy array, EXIF applied. No recursive retries.
    """
    try:
        l,t,r,b=rect(region)
        p=unit(focus,2) if focus is not None else [(l+r)*.5,(t+b)*.5]
        if not contains((l,t,r,b),p):raise ValueError("tap outside region")
        h,w,c=rgb.shape
        if c!=3 or str(rgb.dtype)!='uint8':raise ValueError("invalid RGB")
        x0,y0,x1,y1=floor(l*w),floor(t*h),ceil(r*w),ceil(b*h)
        if min(x1-x0,y1-y0)<32:raise ValueError("too small")
    except (TypeError,ValueError,AttributeError,OverflowError):
        return result("BAD_REGION")
    try:
        raw=infer(rgb[y0:y1,x0:x1].copy())
        local=((p[0]*w-x0)/(x1-x0),(p[1]*h-y0)/(y1-y0))
        out=select(raw['scores'],raw['boxes'],local)
    except (RuntimeError,ValueError,TypeError,KeyError,OSError,AssertionError):
        return result("MODEL_ERROR")
    for g in out['groups']:
        for a in g:
            l,t,r,b=a['box']
            a['box']=[(x0+l*(x1-x0))/w,(y0+t*(y1-y0))/h,
                      (x0+r*(x1-x0))/w,(y0+b*(y1-y0))/h]
    out['region']=[x0/w,y0/h,x1/w,y1/h]
    return out

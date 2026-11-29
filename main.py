"""Vibration trend classification and onset estimation (stdlib only)."""
import json, math, os

def median(xs):
    s = sorted(xs); n = len(s)
    if n == 0: return 0.0
    return s[n//2] if n % 2 else 0.5*(s[n//2-1]+s[n//2])

def quantile(xs, q):
    s = sorted(xs); i = min(len(s)-1, max(0, int(q*len(s))))
    return s[i]

def trimmed_median(xs):
    if not xs: return 0.0
    med = median(xs)
    dev = [abs(x-med) for x in xs]
    mad = median(dev)
    if mad <= 1e-12: return med
    keep = [x for x in xs if abs(x-med) <= 3*1.4826*mad]
    return median(keep) if keep else med

def rolling_median(xs, w):
    h = w//2
    return [median(xs[max(0, i-h):min(len(xs), i+h+1)]) for i in range(len(xs))]

def med_gap(ts):
    if len(ts) < 2: return 1.0
    return median([ts[i+1]-ts[i] for i in range(len(ts)-1)]) or 1.0

def floor_cut(v):
    sv = sorted(v); n = len(sv); best = None
    for k in range(1, max(2, n-6)):
        if sv[k-1] <= 0: continue
        r = sv[k]/sv[k-1]
        if best is None or r > best[0]: best = (r, k)
    if best and best[0] >= 1.4: return sv[best[1]-1]
    return None

def constrained_rise_onset(tc, vals, L0):
    """Best onset k minimising SSE of flat pre + line-through-(t_k, pre-mean) post.
    The pre-segment baseline is the mean of vals[:k] for that k (self-consistent),
    so a biased global L0 cannot drag the onset early. L0 is unused except as
    a fallback guard; vals are the series values (raw or log)."""
    m = len(tc)
    Pt=[0.0]; Pt2=[0.0]; Py=[0.0]; Pty=[0.0]; Py2=[0.0]
    for j in range(m):
        Pt.append(Pt[-1]+tc[j]); Pt2.append(Pt2[-1]+tc[j]*tc[j])
        Py.append(Py[-1]+vals[j]); Pty.append(Pty[-1]+tc[j]*vals[j]); Py2.append(Py2[-1]+vals[j]*vals[j])
    best=None
    for k in range(6, m-6):
        if tc[k-1]-tc[0] < 10: continue
        if tc[m-1]-tc[k] < 14: continue
        n2 = m-k; tk = tc[k]
        base = Py[k]/k
        sse_pre = Py2[k] - k*base*base
        St=Pt[m]-Pt[k]; St2=Pt2[m]-Pt2[k]; Sy=Py[m]-Py[k]; Sty=Pty[m]-Pty[k]; Sy2=Py2[m]-Py2[k]
        Sd = Sy - n2*base
        Std = Sty - base*St
        Sd2 = Sy2 - 2*base*Sy + n2*base*base
        Suu = St2 - 2*tk*St + n2*tk*tk
        Suy = Std - tk*Sd
        if Suu <= 1e-12: continue
        b = Suy/Suu
        if b <= 0: continue
        sse_post = Sd2 - b*b*Suu
        sse = sse_pre + sse_post
        if best is None or sse < best[0]: best=(sse, k)
    if best is None: return None
    return tc[best[1]]


def linfit_cross(ts, xs, level):
    n = len(ts)
    if n < 2: return None
    mt = sum(ts)/n; mx = sum(xs)/n
    sxx = sum((x-mt)**2 for x in ts)
    if sxx <= 1e-12: return None
    sxy = sum((ts[i]-mt)*(xs[i]-mx) for i in range(n))
    sl = sxy/sxx
    if abs(sl) < 1e-12: return None
    return mt + (level-mx)/sl

def solve(t, v):
    n = len(t)
    fcut = floor_cut(v)
    act = [j for j, x in enumerate(v) if fcut is None or x > fcut]
    if fcut is not None:
        low = [j for j, x in enumerate(v) if x <= fcut]
        high = [j for j, x in enumerate(v) if x > fcut]
        if (low and low == list(range(low[0], low[-1]+1)) and low[0] == 0
                and len(high) >= 15 and t[high[-1]]-t[high[0]] >= 14):
            med_ratio = median([v[j] for j in high])/median([v[j] for j in low])
            dens = med_gap([t[j] for j in low])/med_gap([t[j] for j in high])
            if med_ratio < 12 and dens < 1.8:
                act = list(range(n)); fcut = None
    ta = [t[j] for j in act]; va = [v[j] for j in act]
    if len(ta) < 15: return ("insufficient_data", None)
    if ta[-1]-ta[0] < 14: return ("insufficient_data", None)
    y = [math.log10(x) for x in va]
    # noise scale: smallest robust scale over lags 1..3 (kills alternating levels)
    sig = None
    for lag in (1, 2, 3):
        d = sorted(abs(y[i+lag]-y[i]) for i in range(len(y)-lag))
        if d:
            s = d[len(d)//4]/0.45
            sig = s if sig is None else min(sig, s)
    if sig is None: sig = 0.01
    sig = max(0.005, min(0.5, sig))
    delta = max(2.5*sig, 0.06)
    keep = [True]*len(y)
    for i in range(len(y)):
        left = y[max(0, i-3):i]; right = y[i+1:i+4]
        if len(left) >= 2 and len(right) >= 2:
            lm = median(left); rm = median(right)
            if abs(y[i]-lm) > 0.4 and abs(y[i]-rm) > 0.4 and abs(lm-rm) < 0.2:
                keep[i] = False
    tc = [ta[i] for i in range(len(ta)) if keep[i]]
    yc = [y[i] for i in range(len(y)) if keep[i]]
    vc = [10**yy for yy in yc]
    m = len(tc)
    if m < 15: return ("insufficient_data", None)
    ys = rolling_median(yc, 5)
    raws = rolling_median(vc, 5)
    gap = med_gap(tc)
    # ---- spike detection (global loose runs, local-baseline validation) ----
    B = quantile(ys, 0.40)
    elev = [s > B+delta for s in ys]
    runs = []; i = 0
    biggap = max(7.0, 3*gap)
    while i < m:
        if elev[i]:
            j = i
            while j+1 < m and elev[j+1] and tc[j+1]-tc[j] <= biggap: j += 1
            runs.append((i, j)); i = j+1
        else: i += 1
    for (a, b) in runs:
        cnt = b-a+1; span = tc[b]-tc[a]
        if cnt < 3 or span < 2 or span > 10 or a < 3: continue
        local = median(ys[max(0, a-8):a])
        run_med = median(ys[a:b+1])
        if run_med < local + 0.12: continue
        mid = (a+b)//2
        first = median(ys[a:mid+1]); second = median(ys[mid+1:b+1]) if b > mid else first
        if second < local + 0.4*(first-local): continue
        rec_thr = local + 0.4*(run_med - local)
        after = ys[b+1:b+11]
        rec = sum(1 for s in after if s <= rec_thr)
        if rec < 4 or (after and median(after) > rec_thr): continue
        # onset: walk back to last reading at/below local+0.06
        s = a
        while s > 0 and ys[s-1] > local + 0.06:
            s -= 1
        onset = (tc[s-1]+tc[s])/2 if s > 0 else tc[0]
        pre = [x for x in ta if x < onset]; post = [x for x in ta if x >= onset]
        if len(pre) >= 6 and pre[-1]-pre[0] >= 10 and len(post) >= 7 and post[-1]-post[0] >= 14:
            return ("spike_recovery", onset)
    # ---- raw split (free intercept) for L0 / post segment ----
    S1 = [0.0]; S2 = [0.0]; T1 = [0.0]; T2 = [0.0]; TY = [0.0]
    for i in range(m):
        S1.append(S1[-1]+vc[i]); S2.append(S2[-1]+vc[i]*vc[i])
        T1.append(T1[-1]+tc[i]); T2.append(T2[-1]+tc[i]*tc[i]); TY.append(TY[-1]+tc[i]*vc[i])
    best = None
    for k in range(6, m-6):
        if tc[k-1]-tc[0] < 10: continue
        if tc[m-1]-tc[k] < 14: continue
        if m-k < 7: continue
        sse_pre = S2[k]-S1[k]*S1[k]/k
        n2 = m-k
        st = T1[m]-T1[k]; sty = S1[m]-S1[k]; stt = T2[m]-T2[k]
        sty2 = TY[m]-TY[k]; syy = S2[m]-S2[k]
        sxx = stt-st*st/n2; sxy = sty2-st*sty/n2; syyc = syy-sty*sty/n2
        sse_post = syyc-(sxy*sxy/sxx if sxx > 1e-12 else 0.0)
        tot = sse_pre+sse_post
        if best is None or tot < best[0]: best = (tot, k)
    kraw = best[1] if best else None
    L0a = trimmed_median(yc[:max(kraw, m//4)]) if kraw else trimmed_median(yc)
    L0b = median(yc[:max(6, m//2)])
    L0 = min(L0a, L0b)
    k10 = max(3, m//5)
    L1 = median(yc[-k10:])
    mag = L1-L0
    if mag > max(2*sig, 0.055) and mag >= 0.07:
        # midcross first (first persistent midpoint crossing)
        def find_cross(level):
            for i in range(m-6):
                if ys[i] > level:
                    nxt = ys[i:i+7]
                    if len(nxt) >= 7 and sum(1 for s in nxt if s > level) >= 6 and median(nxt) > level:
                        later = ys[i+7:i+17]
                        if len(later) >= 4 and median(later) > level:
                            return i
            return None
        M = 0.5*(L0+L1)
        mc = find_cross(M)
        # refine L0 from the pre-midcross readings (mostly pre-change)
        if mc is not None and mc >= 6:
            L0 = median(yc[:mc])
            mag = L1-L0
        # 75% anchor (with refined L0); recompute midcross too
        thr75 = L0+0.75*(L1-L0)
        i75 = None
        for i in range(m-6):
            if ys[i] > thr75:
                nxt = ys[i:i+7]
                later = ys[i+7:i+17]
                if len(nxt) >= 7 and median(nxt) > thr75 and len(later) >= 4 and median(later) > thr75:
                    i75 = i; break
        M = 0.5*(L0+L1)
        mc = find_cross(M)
        if i75 is not None:
            s0 = mc if mc is not None else i75
            # For a very slow rise the persistent midcross fires late, leaving
            # too little rise inside the post-midcross window for the C-A
            # shape test to see; start the segment at the first persistent
            # quarter-crossing instead (a step is still flat after it, so the
            # test keeps separating rise from step).
            qc = find_cross(L0 + 0.25*(L1-L0))
            if qc is not None:
                s0 = qc
            seg = ys[s0:]
            third = max(3, len(seg)//3)
            A = median(seg[:third]); C = median(seg[-third:])
            is_rise = (C - A) > max(2.5*sig, 0.07)
            if is_rise:
                # iterative first-departure + line extrapolation
                thr = L0 + max(2.5*sig, 0.05)
                c0 = None
                for i in range(m-4):
                    if ys[i] > thr and median(ys[i:i+5]) > thr:
                        c0 = i; break
                if c0 is None and kraw is not None:
                    c0 = kraw
                onset = None
                # Fit the change-point on wider (11-reading) rolling medians:
                # the 5-reading smoothing leaves fast wandering wiggles that
                # carve sharp false SSE minima (e.g. an early wandering dip
                # read as the onset of a very slow rise); the wider median
                # suppresses them while barely moving a genuine slow rise.
                ys11 = rolling_median(yc, 11)
                raws11 = rolling_median(vc, 11)
                r_on = constrained_rise_onset(tc, raws11, 10**L0)
                l_on = constrained_rise_onset(tc, ys11, L0)
                e = [c for c in (r_on, l_on) if c is not None]
                if e: onset = sum(e)/len(e)
                if onset is None and kraw is not None:
                    onset = (tc[kraw-1]+tc[kraw])/2
                if onset is not None:
                    onset = min(max(onset, tc[0]), tc[-1])
                    pre = [x for x in ta if x < onset]; postt = [x for x in ta if x >= onset]
                    if len(pre) >= 6 and pre[-1]-pre[0] >= 10 and len(postt) >= 7 and postt[-1]-postt[0] >= 14:
                        return ("sustained_rise", onset)
            else:
                # step: midcross if it agrees with the 75% anchor, else anchor-based
                t75 = tc[i75] - 1.5*gap
                if mc is not None:
                    mc_on = (tc[mc-1]+tc[mc])/2 if mc > 0 else tc[0]
                    onset = mc_on if abs(mc_on - t75) <= 3 else t75
                else:
                    onset = t75
                onset = min(max(onset, tc[0]), tc[-1])
                pre = [x for x in ta if x < onset]; postt = [x for x in ta if x >= onset]
                if len(pre) >= 6 and pre[-1]-pre[0] >= 10 and len(postt) >= 7 and postt[-1]-postt[0] >= 14:
                    return ("step_stable", onset)
    # ---- rule C ----
    for j in range(2, 6):
        if m-j-1 < 0: continue
        tail = ys[-j:]; base = median(ys[:-j])
        if all(s > base+delta for s in tail) and ys[-j-1] <= base+delta and min(tail) > base+0.5*delta:
            t_first = tc[-j]
            pos = None
            for ii, x in enumerate(ta):
                if x >= t_first-1e-9: pos = ii; break
            if pos is None or pos == 0: continue
            if ta[-1]-(ta[pos-1]+t_first)/2 < 7:
                tmed = median(tail); earlier = False
                for a in range(0, m-j-3):
                    if abs(median(ys[a:a+4])-tmed) <= delta:
                        earlier = True; break
                if not earlier:
                    return ("insufficient_data", None)
    return ("no_change", None)

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    for name in sorted(names):
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            label, onset = solve(data["timestamps"], data["values"])
        except Exception:
            label, onset = ("no_change", None)
        if label not in ("sustained_rise", "step_stable", "spike_recovery"):
            onset = None
        if onset is not None:
            onset = round(float(onset), 4)
        out = {"label": label, "onset_time": onset}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem+".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out)+"\n")

if __name__ == "__main__":
    main()

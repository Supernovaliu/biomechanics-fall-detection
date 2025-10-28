
import os, argparse, glob, numpy as np, pandas as pd, math, re

FALL_ACTIVITY_IDS = {1,2,3,4}
ADL_ACTIVITY_IDS = {6,7,8,9,10,11}

def sliding_windows(times: np.ndarray, win_len: float, hop: float):
    if len(times) == 0:
        return []
    t0, tN = float(times[0]), float(times[-1])
    windows = []
    w = t0
    while w + win_len <= tN + 1e-6:
        windows.append((w, w + win_len))
        w += hop
    return windows

def clip01(x):
    return max(0.0, min(1.0, float(x)))

def aggregate_fkh(df, t0, t1):
    sub = df[(df['t']>=t0)&(df['t']<t1)]
    out = {}
    if len(sub)==0:
        out['fkh_missing']=1.0
        return out

    # Core stats
    h_ratio = sub['h_ratio'].values
    out['h_ratio_min'] = float(np.nanmin(h_ratio))
    out['delta_h_ratio'] = float(np.nanmax(h_ratio)-np.nanmin(h_ratio))
    asp = (sub['h']/(sub['w']+1e-6)).values
    out['aspect_ratio_median'] = float(np.nanmedian(asp))
    vy = sub['vy_hs'].values; ay = sub['ay_hs2'].values
    out['vy_max_abs'] = float(np.nanmax(np.abs(vy)))
    out['ay_min'] = float(np.nanmin(ay))
    torso = sub['torso_angle'].values
    out['torso_angle_95th'] = float(np.nanpercentile(torso,95))
    out['torso_persist'] = float(np.nanmean(torso>65.0))
    out['torso_rms'] = float(np.sqrt(np.nanmean(torso**2)))
    hh = sub['head_hip_gap'].values
    out['head_hip_gap_min'] = float(np.nanmin(hh))
    com_sp = sub['com_speed_hs'].values
    immobile = (com_sp < 0.05).astype(float)
    if len(sub)>1:
        dt = float(np.median(np.diff(sub['t'].values)))
    else:
        dt = 0.1
    out['immobility_seconds'] = float(np.sum(immobile)*dt)
    out['com_speed_median'] = float(np.nanmedian(com_sp))

    # Composite (no unconditional immobility boost)
    TH_VY_MAX_HS = 2.2
    one_minus_hmin = clip01(1.0 - out['h_ratio_min'])
    torso95 = clip01(out['torso_angle_95th']/90.0)
    vy_scaled = clip01(out['vy_max_abs']/TH_VY_MAX_HS)

    # Collapse (height drop + vertical speed), Posture (near-horizontal)
    S_collapse = 0.55*one_minus_hmin + 0.45*vy_scaled
    S_posture  = torso95

    out['S_collapse'] = float(S_collapse)
    out['S_posture'] = float(S_posture)
    out['S_fall'] = float(0.6*S_collapse + 0.4*S_posture)
    return out

def detect_walking(df, t0, t1):
    sub = df[(df['t']>=t0)&(df['t']<t1)]
    if len(sub)==0: return False
    com_med = float(np.nanmedian(sub['com_speed_hs']))
    torso_var = float(np.nanvar(sub['torso_angle']))
    # Slightly relaxed threshold to avoid missing true walking
    return (com_med>0.07) and (torso_var<500)

def aggregate_gait(df, t0, t1):
    sub = df[(df['t']>=t0)&(df['t']<t1)]
    out = {}
    if len(sub)==0:
        out['gait_missing']=1.0
        out['S_gait']=0.0
        return out
    com_med = float(np.nanmedian(sub['com_speed_hs']))
    out['gait_speed_norm'] = com_med
    ta = sub['torso_angle'].values
    out['trunk_sway_rms'] = float(np.sqrt(np.nanmean(ta**2))) if ta.size else 0.0
    out['com_x_std'] = float(np.nanstd((sub['com_x']/(sub['h']+1e-6)).values))
    sway_scaled = clip01(out['trunk_sway_rms']/45.0)
    var_scaled  = clip01(out['com_x_std']/0.05)
    speed_term  = 1.0 - clip01(out['gait_speed_norm']/0.6)
    out['S_gait'] = 0.5*sway_scaled + 0.3*var_scaled + 0.2*speed_term
    return out

def fuse_features(f1: dict, f2: dict, mode: str = "concat"):
    if mode=="avg":
        keys = set(f1.keys()).intersection(f2.keys())
        out = {k: float(np.nanmean([f1.get(k,np.nan), f2.get(k,np.nan)])) for k in keys}
        for k in set(f1.keys()).difference(keys): out["c1_"+k]=f1[k]
        for k in set(f2.keys()).difference(keys): out["c2_"+k]=f2[k]
        return out
    elif mode=="avg_union":
        keys = set(f1.keys()) | set(f2.keys())
        out = {}
        for k in keys:
            v1 = f1.get(k, np.nan); v2 = f2.get(k, np.nan)
            vals = [v for v in (v1, v2) if isinstance(v,(int,float)) and not (isinstance(v,float) and math.isnan(v))]
            out[k] = float(np.mean(vals)) if vals else np.nan
        return out
    else:
        out = { "c1_"+k: v for k,v in f1.items() }
        out.update({ "c2_"+k: v for k,v in f2.items() })
        return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primitives_dir", default="out/primitives")
    ap.add_argument("--out_csv", default="out/windows_features.csv")
    ap.add_argument("--win_len", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=0.5)
    ap.add_argument("--fuse", choices=["concat","avg","avg_union"], default="avg_union")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.primitives_dir, "*_primitives.csv")))
    if not files:
        print("[warn] no primitives found"); return

    def parse_key(name):
        m = re.search(r"S(\d+)_A(\d+)_T(\d+)_(cam\d)_primitives", name)
        if not m: return None
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4))

    buckets = {}
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        key = parse_key(name)
        if not key: 
            continue
        s,a,t,cam = key
        buckets.setdefault((s,a,t), {})[cam] = f

    rows = []
    for (s,a,t), cams in buckets.items():
        df1 = pd.read_csv(cams.get('cam1', "")) if 'cam1' in cams else pd.DataFrame()
        df2 = pd.read_csv(cams.get('cam2', "")) if 'cam2' in cams else pd.DataFrame()
        if df1.empty and df2.empty:
            continue
        times = None
        if not df1.empty: times = df1['t'].values
        if times is None and not df2.empty: times = df2['t'].values
        if times is None or len(times)==0:
            continue
        wins = sliding_windows(times, args.win_len, args.hop)
        for (t0,t1) in wins:
            f1 = aggregate_fkh(df1, t0, t1) if not df1.empty else {'fkh_missing':1.0}
            g1 = aggregate_gait(df1, t0, t1) if not df1.empty and detect_walking(df1, t0, t1) else {'S_gait':0.0}
            f2 = aggregate_fkh(df2, t0, t1) if not df2.empty else {'fkh_missing':1.0}
            g2 = aggregate_gait(df2, t0, t1) if not df2.empty and detect_walking(df2, t0, t1) else {'S_gait':0.0}
            cam1 = { **{f"fkh_{k}":v for k,v in f1.items()}, **{f"gait_{k}":v for k,v in g1.items()} }
            cam2 = { **{f"fkh_{k}":v for k,v in f2.items()}, **{f"gait_{k}":v for k,v in g2.items()} }
            fused = fuse_features(cam1, cam2, mode=args.fuse)
            fused.update({'subject':s,'activity':a,'trial':t,'t0':t0,'t1':t1})
            rows.append(fused)

    if not rows:
        print("[warn] no windows produced; check primitives and time length.")
        return
    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"[windows] wrote {args.out_csv}  (rows={len(out_df)})")

if __name__ == "__main__":
    main()

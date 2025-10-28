
import os, argparse, numpy as np, pandas as pd, math

def ema_smooth(arr, alpha=0.2):
    out = np.zeros_like(arr, dtype=np.float32)
    m = None
    for i, v in enumerate(arr):
        m = v if m is None else alpha*v + (1-alpha)*m
        out[i] = m
    return out

def compute_bbox(landmarks):
    xs = landmarks[:,0]; ys = landmarks[:,1]
    x1, x2 = np.nanmin(xs), np.nanmax(xs)
    y1, y2 = np.nanmin(ys), np.nanmax(ys)
    w = max(1.0, x2 - x1); h = max(1.0, y2 - y1)
    cx = (x1 + x2)/2.0; cy = (y1 + y2)/2.0
    return cx, cy, w, h

def trunk_angle_deg(lm):
    try:
        L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
        sh_mid = (lm[L_SH,:2] + lm[R_SH,:2]) / 2.0
        hip_mid = (lm[L_HIP,:2] + lm[R_HIP,:2]) / 2.0
        v = sh_mid - hip_mid
        v = v / (np.linalg.norm(v) + 1e-6)
        cosang = np.clip(np.dot(v, np.array([0.0,-1.0])), -1.0, 1.0)
        return float(np.degrees(np.arccos(cosang)))
    except Exception:
        return np.nan

def head_hip_gap(lm):
    NOSE = 0; L_HIP, R_HIP = 23, 24
    return float(lm[NOSE,1] - 0.5*(lm[L_HIP,1] + lm[R_HIP,1]))

def com_proxy(lm):
    idx = [11,12,23,24,25,26]  # shoulders, hips, knees
    return np.nanmean(lm[idx,:2], axis=0)

def process_npz(npz_path, out_dir, fps=10.0):
    dat = np.load(npz_path)
    lms = dat['landmarks']      # (T,33,3)
    times = dat['times']        # (T,)
    s,a,t = int(dat['subject']), int(dat['activity']), int(dat['trial'])
    cam = str(dat['cam'])

    T = lms.shape[0]
    if T == 0:
        return None
    cx = np.zeros(T); cy = np.zeros(T); w = np.zeros(T); h = np.zeros(T)
    torso = np.zeros(T); hhgap = np.zeros(T); comx = np.zeros(T); comy = np.zeros(T)
    valid = np.ones(T, dtype=np.float32)

    for i in range(T):
        lm = lms[i]
        if np.isnan(lm).all():
            valid[i] = 0.0
            cx[i]=cy[i]=w[i]=h[i]=np.nan
            torso[i]=hhgap[i]=comx[i]=comy[i]=np.nan
            continue
        cx[i],cy[i],w[i],h[i] = compute_bbox(lm)
        torso[i] = trunk_angle_deg(lm)
        hhgap[i] = head_hip_gap(lm)
        com = com_proxy(lm)
        comx[i], comy[i] = com[0], com[1]

    # Interpolate missing simple columns
    def interp_nan(x):
        s = pd.Series(x)
        return s.interpolate(limit_direction='both').values
    for arr in [cx, cy, w, h, torso, hhgap, comx, comy]:
        tmp = interp_nan(arr)
        arr[:] = tmp

    # Running median height for normalisation
    med_h = pd.Series(h).rolling(window=31, min_periods=1, center=True).median().values
    h_ratio = h / (med_h + 1e-6)

    # Smoothing and derivatives with constant dt = 1/fps (robust vs weird timestamps)
    dt = 1.0/float(fps)
    cx_s = ema_smooth(cx); cy_s = ema_smooth(cy)
    comx_s = ema_smooth(comx); comy_s = ema_smooth(comy)

    vy = np.gradient(cy_s, dt) / (med_h + 1e-6)      # heights/sec (image y downwards)
    ay = np.gradient(vy, dt)                          # heights/sec^2
    com_speed = np.hypot(np.gradient(comx_s, dt), np.gradient(comy_s, dt)) / (med_h + 1e-6)

    df = pd.DataFrame({
        't': times.astype(float),
        'valid': valid.astype(float),
        'cx': cx, 'cy': cy, 'w': w, 'h': h, 'h_ratio': h_ratio,
        'torso_angle': torso, 'head_hip_gap': hhgap,
        'com_x': comx, 'com_y': comy,
        'vy_hs': vy, 'ay_hs2': ay, 'com_speed_hs': com_speed,
        'subject': s, 'activity': a, 'trial': t, 'cam': cam
    })
    base = os.path.splitext(os.path.basename(npz_path))[0]
    out_csv = os.path.join(out_dir, f"{base}_primitives.csv")
    df.to_csv(out_csv, index=False)
    print(f"[primitives] {out_csv}  (frames={T})")
    return out_csv

def main():
    import glob
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose_dir", default="out/pose", help="folder with NPZ pose files from 01_extract_pose.py")
    ap.add_argument("--out_dir", default="out/primitives", help="folder to write per-trial CSV primitives")
    ap.add_argument("--fps", type=float, default=10.0, help="constant fps used for derivatives")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.pose_dir, "*.npz")))
    if not files:
        print("[warn] no NPZ files in pose_dir")
        return

    for f in files:
        process_npz(f, args.out_dir, fps=args.fps)

if __name__ == "__main__":
    main()

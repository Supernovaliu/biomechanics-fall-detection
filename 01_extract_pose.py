
import os, re, cv2, argparse, numpy as np, pandas as pd, time, sys, warnings
from typing import List, Tuple

IMG_EXTS = (".jpg",".jpeg",".png",".bmp",".tiff")

def list_image_files_sorted(folder: str) -> List[str]:
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)]
    files.sort()  # simple lexicographic order is sufficient for sequential frames
    return files

def downsample_indices(n: int, curr_fps: float, target_fps: float) -> List[int]:
    if curr_fps <= 0: curr_fps = target_fps
    step = max(1, int(round(curr_fps / target_fps)))
    return list(range(0, n, step))

def extract_pose_sequence(img_files: List[str], target_fps: float, curr_fps: float) -> Tuple[np.ndarray, np.ndarray, Tuple[int,int]]:
    """Returns (T,33,3) landmarks array, (T,) times in seconds, and (H,W)"""
    try:
        import mediapipe as mp
    except Exception as e:
        raise RuntimeError(
            "Failed to import mediapipe. Install with: pip install mediapipe "
            "and ensure protobuf compatibility (e.g., protobuf==3.20.3)."
        ) from e

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                        enable_segmentation=False, min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)

    # Determine frame size from first frame
    if not img_files:
        return np.zeros((0,33,3),dtype=np.float32), np.zeros((0,),dtype=np.float32), (0,0)

    first = cv2.imread(img_files[0])
    if first is None:
        return np.zeros((0,33,3),dtype=np.float32), np.zeros((0,),dtype=np.float32), (0,0)
    H, W = first.shape[:2]

    sel_idx = downsample_indices(len(img_files), curr_fps, target_fps)
    times = np.array([i/target_fps for i in range(len(sel_idx))], dtype=np.float32)  # start at 0, uniform dt

    lms = np.zeros((len(sel_idx), 33, 3), dtype=np.float32)
    for k, i in enumerate(sel_idx):
        img = cv2.imread(img_files[i])
        if img is None:
            lms[k,:,:] = np.nan
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = pose.process(img_rgb)
        if not res.pose_landmarks:
            lms[k,:,:] = np.nan
            continue
        pts = []
        for lm in res.pose_landmarks.landmark:
            pts.append([lm.x*W, lm.y*H, lm.visibility])
        lms[k,:,:] = np.asarray(pts, dtype=np.float32)
    try:
        pose.close()
    except Exception:
        pass
    return lms, times, (H,W)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="manifest.csv produced by 00_make_manifest.py")
    ap.add_argument("--out_dir", default="out/pose", help="output directory for NPZ files")
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--activities", type=int, nargs="*", default=None)
    ap.add_argument("--target_fps", type=float, default=10.0)
    ap.add_argument("--curr_fps", type=float, default=18.0, help="approx fps of source frames; used only for downsampling")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.manifest)
    if args.subjects is not None:
        df = df[df['subject'].isin(args.subjects)]
    if args.activities is not None:
        df = df[df['activity'].isin(args.activities)]

    for _, r in df.iterrows():
        s,a,t = int(r['subject']), int(r['activity']), int(r['trial'])
        for cam_name in ['cam1_dir','cam2_dir']:
            cam_dir = str(r.get(cam_name,''))
            if not cam_dir or not os.path.isdir(cam_dir):
                print(f"[skip] S{s:02d} A{a:02d} T{t:02d} {cam_name} missing: {cam_dir}")
                continue
            img_files = list_image_files_sorted(cam_dir)
            if not img_files:
                print(f"[skip] no images in {cam_dir}")
                continue
            lms, times, (H,W) = extract_pose_sequence(img_files, target_fps=args.target_fps, curr_fps=args.curr_fps)
            out_path = os.path.join(args.out_dir, f"S{s:02d}_A{a:02d}_T{t:02d}_{cam_name.replace('_dir','')}.npz")
            np.savez_compressed(out_path, landmarks=lms, times=times, H=H, W=W, subject=s, activity=a, trial=t, cam=cam_name)
            print(f"[pose] saved {out_path}  (frames={len(times)}, size={W}x{H})")

if __name__ == "__main__":
    main()

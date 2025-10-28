
import os, argparse, pandas as pd

FALL_ACTIVITY_IDS = {1,2,3,4}
ADL_ACTIVITY_IDS = {6,7,8,9,10,11}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", default="out/windows_features.csv")
    ap.add_argument("--out_csv", default="out/windows_labeled.csv")
    ap.add_argument("--fall_start", type=float, default=3.0, help="heuristic fall-phase start (s) within 10s falls")
    ap.add_argument("--fall_end", type=float, default=8.0, help="heuristic fall-phase end (s) within 10s falls")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    if df.empty:
        print("[warn] input is empty; nothing to label")
        return

    labels = []
    for _, r in df.iterrows():
        a = int(r['activity'])
        if a in FALL_ACTIVITY_IDS:
            overlap = max(0.0, min(r['t1'], args.fall_end) - max(r['t0'], args.fall_start))
            labels.append(1 if overlap >= 0.25 else 0)
        else:
            labels.append(0)
    df['label'] = labels
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"[label] wrote {args.out_csv}  (rows={len(df)})")

if __name__ == "__main__":
    main()

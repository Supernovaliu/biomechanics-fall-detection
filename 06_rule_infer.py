
import os, argparse, pandas as pd, numpy as np, math

def rule_decision_row(row):
    sfall = [v for k,v in row.items() if isinstance(v,(float,int)) and str(k).endswith('fkh_S_fall')]
    torso = [v for k,v in row.items() if isinstance(v,(float,int)) and str(k).endswith('fkh_torso_persist')]
    vymax = [v for k,v in row.items() if isinstance(v,(float,int)) and str(k).endswith('fkh_vy_max_abs')]
    hmin  = [v for k,v in row.items() if isinstance(v,(float,int)) and str(k).endswith('fkh_h_ratio_min')]
    dh    = [v for k,v in row.items() if isinstance(v,(float,int)) and str(k).endswith('fkh_delta_h_ratio')]

    def safe_avg(arr):
        arr = [x for x in arr if pd.notna(x)]
        return float(np.nanmean(arr)) if arr else float('nan')

    S_fall = safe_avg(sfall)
    torso_persist = safe_avg(torso)
    vy_max = safe_avg(vymax)
    h_ratio_min = safe_avg(hmin)
    height_drop = 1.0 - h_ratio_min if not math.isnan(h_ratio_min) else safe_avg(dh)

    return int((not math.isnan(S_fall) and S_fall >= 0.70) and
               (not math.isnan(torso_persist) and torso_persist >= 0.60) and
               ((not math.isnan(height_drop) and height_drop >= 0.40) or
                (not math.isnan(vy_max) and vy_max >= 2.2)))

def main():
    from sklearn.metrics import classification_report, confusion_matrix
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", default="out/windows_features.csv")
    ap.add_argument("--out_csv", default="out/rule_predictions.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    df['rule_pred'] = df.apply(rule_decision_row, axis=1)
    df.to_csv(args.out_csv, index=False)
    print(f"[rule] wrote {args.out_csv} (rows={len(df)})")

    if 'label' in df.columns:
        print(classification_report(df['label'], df['rule_pred'], digits=3))
        print(confusion_matrix(df['label'], df['rule_pred']))

if __name__ == "__main__":
    main()

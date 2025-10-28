

import argparse, json, os
import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import classification_report, confusion_matrix

META_COLS = {'subject','activity','trial','t0','t1','label'}

def window_rule_flags(df, rule_type='sfall', rule_sfall=0.55,
                      rule_hmin=0.60, rule_torso_persist=0.35, rule_vy=2.0):
    """Return a 0/1 numpy array of window-level rule decisions; handle missing columns gracefully."""
    n = len(df)
    rule = np.zeros(n, dtype=int)
    if rule_type == 'sfall':
        col = 'fkh_S_fall'
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            rule = (df[col].values >= float(rule_sfall)).astype(int)
        else:
            print(f"[warn] Missing numeric column '{col}' for sfall rule; rule will be all zeros.")
    else:
        needed = ['fkh_h_ratio_min','fkh_torso_persist','fkh_vy_max_abs']
        missing = [c for c in needed if c not in df.columns or not pd.api.types.is_numeric_dtype(df[c])]
        if missing:
            print(f"[warn] Missing columns for composite rule: {', '.join(missing)}; rule will be all zeros.")
        else:
            cond = (
                (df['fkh_h_ratio_min'].values <= float(rule_hmin)) &
                (df['fkh_torso_persist'].values >= float(rule_torso_persist)) &
                (df['fkh_vy_max_abs'].values >= float(rule_vy))
            )
            rule = cond.astype(int)
    return rule

def aggregate_events(df, pred_col='yhat', rule_col=None):
    """Aggregate to event level per (subject, activity, trial). Returns DataFrame with columns:
       ['subject','activity','trial','event_true','event_ml','event_rule','event_fused']"""
    g = df.groupby(['subject','activity','trial'], as_index=False)
    evt_true = g['label'].max().rename(columns={'label':'event_true'}) if 'label' in df.columns else None

    # ML event = OR over yhat windows
    if pred_col not in df.columns:
        raise KeyError(f"Prediction column not found: {pred_col}")
    evt_ml = g[pred_col].max().rename(columns={pred_col:'event_ml'})

    # Rule event = OR over rule window flags (if provided)
    if rule_col is not None and rule_col in df.columns:
        evt_rule = g[rule_col].max().rename(columns={rule_col:'event_rule'})
    else:
        evt_rule = g[pred_col].max()  # placeholder to retain shape
        evt_rule = evt_rule.rename(columns={pred_col:'event_rule'})
        evt_rule['event_rule'] = 0  # force zeros

    evt = evt_ml.merge(evt_rule, on=['subject','activity','trial'], how='inner')
    evt['event_fused'] = ((evt['event_ml'] == 1) | (evt['event_rule'] == 1)).astype(int)

    if evt_true is not None:
        evt = evt_true.merge(evt, on=['subject','activity','trial'], how='inner')

    return evt

def event_metrics_text(evt, mode='event_ml'):
    """Return text with confusion, report, FA/ADL, and per-subject recall for a given mode ('event_ml','event_rule','event_fused')."""
    lines = []
    if 'event_true' in evt.columns:
        y_true = evt['event_true'].astype(int).values
        y_pred = evt[mode].astype(int).values
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        rep = classification_report(y_true, y_pred, zero_division=0)
        num_adl = int((y_true==0).sum())
        fa = int(((y_true==0) & (y_pred==1)).sum())
        fa_per_adl = fa/num_adl if num_adl>0 else 0.0
        lines.append(f"{mode}: confusion [[TN,FP],[FN,TP]] =\n{cm}")
        lines.append(f"\n{mode}: classification report:\n{rep}")
        lines.append(f"{mode}: false alarms per ADL event = {fa_per_adl:.4f}\n")
        # per-subject summary
        per_sub = evt.groupby('subject').apply(
            lambda d: pd.Series({
                "events": len(d),
                "fall_events": int((d['event_true']==1).sum()),
                "adl_events": int((d['event_true']==0).sum()),
                "TP": int(((d['event_true']==1)&(d[mode]==1)).sum()),
                "FN": int(((d['event_true']==1)&(d[mode]==0)).sum()),
                "TN": int(((d['event_true']==0)&(d[mode]==0)).sum()),
                "FP": int(((d['event_true']==0)&(d[mode]==1)).sum()),
                "fall_recall": ( ( (d['event_true']==1)&(d[mode]==1) ).sum() / max(1, (d['event_true']==1).sum()) )
            })
        ).reset_index()
        lines.append(f"{mode}: per-subject summary:\n{per_sub.to_string(index=False)}\n")
    else:
        # unlabeled case: just output counts per subject
        counts = evt.groupby('subject')[mode].sum().rename('num_predicted_events').reset_index()
        lines.append(f"{mode}: per-subject predicted event counts:\n{counts.to_string(index=False)}\n")
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="final_model.joblib")
    ap.add_argument("--meta", required=True, help="final_model_meta.json")
    ap.add_argument("--in_csv", required=True, help="windows_features.csv or windows_labeled.csv")
    ap.add_argument("--out_csv", default="out/predictions.csv", help="window-level predictions CSV")
    ap.add_argument("--threshold", type=float, default=None, help="override decision threshold; default uses meta['threshold']")
    ap.add_argument("--event_csv", default=None, help="optional path to save event-level metrics (txt)")
    ap.add_argument("--pred_col", default="yhat", help="column to use for ML event aggregation (default: yhat)")

    # Physics rule options
    ap.add_argument("--use_rule", action="store_true", help="enable physics rule for event fallback (ML OR Rule)")
    ap.add_argument("--rule_type", choices=["sfall","composite"], default="sfall")
    ap.add_argument("--rule_sfall", type=float, default=0.55)
    ap.add_argument("--rule_hmin", type=float, default=0.60)
    ap.add_argument("--rule_torso_persist", type=float, default=0.35)
    ap.add_argument("--rule_vy", type=float, default=2.0)

    args = ap.parse_args()

    # Load model & meta
    pipe = load(args.model)
    with open(args.meta, "r", encoding="utf-8") as f:
        meta = json.load(f)

    feat_list = meta.get("selected_features", [])
    thr = args.threshold if args.threshold is not None else float(meta.get("threshold", 0.5))

    # Load data
    df = pd.read_csv(args.in_csv)
    missing = [f for f in feat_list if f not in df.columns]
    if missing:
        raise SystemExit("[error] Input CSV missing required features: " + ", ".join(missing))

    # Window-level predictions
    X = df[feat_list].values
    p1 = pipe.predict_proba(X)[:,1]
    yhat = (p1 >= thr).astype(int)

    out = df.copy()
    out['p1'] = p1
    out['yhat'] = yhat
    out['thr'] = thr

    # Window-level classification report if labels exist
    if 'label' in df.columns:
        rep = classification_report(df['label'].values, yhat, zero_division=0)
        cm = confusion_matrix(df['label'].values, yhat, labels=[0,1])
        print("Window-level confusion [[TN,FP],[FN,TP]]:\n", cm)
        print("\nWindow-level classification report:\n", rep)

    # Window-level physics rule flags (optional)
    rule_col = None
    if args.use_rule:
        rule_flags = window_rule_flags(out, rule_type=args.rule_type,
                                       rule_sfall=args.rule_sfall,
                                       rule_hmin=args.rule_hmin,
                                       rule_torso_persist=args.rule_torso_persist,
                                       rule_vy=args.rule_vy)
        out['rule_flag'] = rule_flags
        rule_col = 'rule_flag'
        print(f"[rule] Enabled '{args.rule_type}' rule with parameters:",
              f"sfall>={args.rule_sfall}" if args.rule_type=='sfall' else
              f"hmin<={args.rule_hmin}, torso_persist>={args.rule_torso_persist}, vy>={args.rule_vy}")

    # Save window-level predictions
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True) if os.path.dirname(args.out_csv) else None
    out.to_csv(args.out_csv, index=False)
    print(f"[pred] wrote {args.out_csv} (rows={len(out)})")

    # Event-level aggregation & metrics
    evt = aggregate_events(out, pred_col=args.pred_col, rule_col=rule_col)

    # Always print ML-only; if rule is enabled, also print Rule-only and Fused OR
    text_blocks = []
    text_blocks.append(event_metrics_text(evt, mode='event_ml'))
    if args.use_rule:
        text_blocks.append(event_metrics_text(evt, mode='event_rule'))
        text_blocks.append(event_metrics_text(evt, mode='event_fused'))
    text = "\n".join(text_blocks)

    if args.event_csv:
        os.makedirs(os.path.dirname(args.event_csv), exist_ok=True) if os.path.dirname(args.event_csv) else None
        with open(args.event_csv, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[event] wrote {args.event_csv}")
    else:
        print(text)

if __name__ == "__main__":
    main()

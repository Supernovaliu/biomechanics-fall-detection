

import argparse, json, os, math
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, fbeta_score
from sklearn.model_selection import StratifiedKFold

# Helpers
META_COLS = {'subject','activity','trial','t0','t1','label'}

def build_sgkf_splits(df, n_splits=4, random_state=42):
    """Stratified by group label, grouped by (s,a,t). If StratifiedGroupKFold not available, round-robin fallback."""
    groups = df[['subject','activity','trial']].astype(str).agg('-'.join, axis=1).values
    grp_df = df.groupby(['subject','activity','trial'])['label'].max().reset_index(name='grp_label')
    pos_groups = grp_df[grp_df['grp_label']==1][['subject','activity','trial']].astype(str).agg('-'.join, axis=1).tolist()
    neg_groups = grp_df[grp_df['grp_label']==0][['subject','activity','trial']].astype(str).agg('-'.join, axis=1).tolist()
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        y_strat = df.groupby(['subject','activity','trial'])['label'].transform('max').values
        n_pos = int((grp_df['grp_label']==1).sum())
        n_splits = min(n_splits, max(2, n_pos))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(sgkf.split(df.values, y_strat, groups=groups))
    except Exception:
        # manual fallback: ensure positives are spread
        import numpy as np
        rng = np.random.RandomState(random_state)
        rng.shuffle(pos_groups); rng.shuffle(neg_groups)
        baskets = [[] for _ in range(n_splits)]
        for i,g in enumerate(pos_groups): baskets[i % n_splits].append(g)
        for i,g in enumerate(neg_groups): baskets[i % n_splits].append(g)
        g2idx = {}
        for gi, g in enumerate(groups):
            g2idx.setdefault(g, []).append(gi)
        splits = []
        all_groups = set(groups)
        for k in range(n_splits):
            test_g = set(baskets[k])
            train_g = list(all_groups - test_g)
            te_idx = np.concatenate([g2idx[g] for g in test_g]) if test_g else np.array([], dtype=int)
            tr_idx = np.concatenate([g2idx[g] for g in train_g]) if train_g else np.array([], dtype=int)
            splits.append((tr_idx, te_idx))
    return splits, groups

def choose_features(feat_freq_csv, top_n=None, min_freq=None):
    if not os.path.isfile(feat_freq_csv):
        raise SystemExit(f"[error] Feature frequency CSV not found: {feat_freq_csv}. Run 08_feature_select_sgkf.py first.")
    freq = pd.read_csv(feat_freq_csv)
    if 'feature' not in freq.columns or 'freq' not in freq.columns:
        raise SystemExit("[error] feature_selection_frequency.csv must have columns: feature,freq.")
    df = freq.sort_values(['freq','feature'], ascending=[False, True]).copy()
    if min_freq is not None:
        df = df[df['freq'] >= float(min_freq)]
    if top_n is not None:
        df = df.head(int(top_n))
    return df['feature'].tolist()

def compute_event_metrics(df_pred, prob_col='p1', thr=0.5):
    """Aggregate window predictions to event level and compute metrics."""
    df = df_pred.copy()
    df['pred'] = (df[prob_col] >= thr).astype(int)
    g = df.groupby(['subject','activity','trial'])
    event_true = g['label'].max()
    event_pred = g['pred'].max()
    y_true = event_true.values
    y_pred = event_pred.values
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    # False alarms per ADL event
    num_adl = int((y_true==0).sum())
    fa = int(((y_true==0) & (y_pred==1)).sum())
    fa_per_adl = fa / num_adl if num_adl>0 else 0.0
    return cm, rep, fa_per_adl, event_true.reset_index(name='event_label'), event_pred.reset_index(name='event_pred')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="windows_labeled.csv (must include 'label')")
    ap.add_argument("--feat_freq_csv", required=True, help="feature_selection_frequency.csv from 08_feature_select_sgkf.py")
    ap.add_argument("--top_n", type=int, default=12, help="take top-N features by frequency")
    ap.add_argument("--min_freq", type=float, default=None, help="or require selection frequency ≥ this value (0..1)")
    ap.add_argument("--n_splits", type=int, default=4, help="outer CV splits")
    ap.add_argument("--beta", type=float, default=2.0, help="F_beta for threshold tuning")
    ap.add_argument("--out_dir", default="out/final")
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.in_csv)
    if 'label' not in df.columns:
        raise SystemExit("[error] input needs a 'label' column")

    # pick features
    selected_feats = choose_features(args.feat_freq_csv, top_n=args.top_n, min_freq=args.min_freq)
    if not selected_feats:
        raise SystemExit("[error] No features selected. Check your feature_selection_frequency.csv or adjust --top_n/--min_freq.")
    # keep numeric only & intersect with columns present
    selected_feats = [f for f in selected_feats if f in df.columns and pd.api.types.is_numeric_dtype(df[f])]

    # data matrices
    X_all = df[selected_feats].values
    y_all = df['label'].values.astype(int)

    # Build SGKF or fallback
    splits, groups = build_sgkf_splits(df, n_splits=args.n_splits, random_state=args.random_state)

    # model
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=False)),
        ('clf', RandomForestClassifier(n_estimators=300, random_state=args.random_state, class_weight='balanced'))
    ])

    # CV predictions for threshold tuning
    oof = np.zeros(len(df), dtype=float)
    oof_labels = np.zeros(len(df), dtype=int)

    fold_metrics = []
    agg_cm = np.array([[0,0],[0,0]], dtype=int)

    for fold, (tr, te) in enumerate(splits, start=1):
        Xtr, ytr = X_all[tr], y_all[tr]
        Xte, yte = X_all[te], y_all[te]
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:,1]
        oof[te] = proba
        oof_labels[te] = yte
        # default 0.5 metrics per fold
        yhat = (proba >= 0.5).astype(int)
        rep = classification_report(yte, yhat, output_dict=True, zero_division=0)
        cm = confusion_matrix(yte, yhat, labels=[0,1])
        agg_cm += cm
        fold_metrics.append({
            "fold": fold,
            "support_0": int((yte==0).sum()),
            "support_1": int((yte==1).sum()),
            "precision_1": rep['1']['precision'],
            "recall_1": rep['1']['recall'],
            "f1_1": rep['1']['f1-score'],
            "accuracy": rep['accuracy']
        })

    # Tune threshold on OOF probs for F_beta
    # Sweep over unique probs + grid for robustness
    uniq = np.unique(oof)
    grid = np.linspace(0.05, 0.95, 181)
    cand = np.unique(np.concatenate([uniq, grid]))
    best_thr, best_f = 0.5, -1
    for thr in cand:
        yhat = (oof >= thr).astype(int)
        f = fbeta_score(oof_labels, yhat, beta=args.beta, zero_division=0)
        if f > best_f:
            best_f = f; best_thr = float(thr)

    # Window-level overall at tuned threshold
    yhat_all = (oof >= best_thr).astype(int)
    overall_rep = classification_report(oof_labels, yhat_all, output_dict=True, zero_division=0)
    overall_cm = confusion_matrix(oof_labels, yhat_all, labels=[0,1])

    # Event-level metrics at tuned threshold
    pred_df = df[['subject','activity','trial','t0','t1','label']].copy()
    pred_df['p1'] = oof
    cm_evt, rep_evt, fa_per_adl, evt_true_df, evt_pred_df = compute_event_metrics(pred_df, prob_col='p1', thr=best_thr)

    # Retrain final model on ALL data with selected feats
    pipe.fit(X_all, y_all)

    # Save artifacts
    from joblib import dump
    model_path = os.path.join(args.out_dir, "final_model.joblib")
    dump(pipe, model_path)

    # Metadata
    meta = {
        "selected_features": selected_feats,
        "threshold": best_thr,
        "beta": args.beta,
        "cv_window_report": overall_rep,
        "cv_window_confusion": overall_cm.tolist(),
        "cv_event_report": rep_evt,
        "cv_event_confusion": cm_evt.tolist(),
        "false_alarms_per_adl_event": fa_per_adl,
        "fold_metrics_default_thr_0.5": fold_metrics
    }
    with open(os.path.join(args.out_dir, "final_model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Save OOF predictions
    oof_csv = os.path.join(args.out_dir, "oof_predictions.csv")
    out = df[['subject','activity','trial','t0','t1','label']].copy()
    out['p1'] = oof
    out['pred_thr'] = best_thr
    out['yhat'] = yhat_all
    out.to_csv(oof_csv, index=False)

    # Save event-level per-trial table
    evt_tbl = evt_true_df.merge(evt_pred_df, on=['subject','activity','trial'], how='left')
    evt_tbl.to_csv(os.path.join(args.out_dir, "event_level_table.csv"), index=False)

    print(f"[done] Final model saved to {model_path}")
    print(f"       Tuned threshold (F_beta, beta={args.beta}): {best_thr:.3f}")
    print("       CV window-level metrics at tuned threshold:")
    print(json.dumps(overall_rep, indent=2))
    print("       CV event-level confusion matrix [ [TN,FP],[FN,TP] ]:")
    print(cm_evt)
    print(f"       False alarms per ADL event: {fa_per_adl:.4f}")
    print(f"       OOF predictions: {oof_csv}")
    print(f"       Metadata: {os.path.join(args.out_dir, 'final_model_meta.json')}")

if __name__ == "__main__":
    main()

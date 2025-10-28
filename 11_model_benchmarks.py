

import argparse, json, os, numpy as np, pandas as pd
from collections import defaultdict

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, fbeta_score
from sklearn.model_selection import StratifiedKFold

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier  # optional
from sklearn.naive_bayes import GaussianNB          # optional

def build_sgkf(df, n_splits=4, random_state=42):
    groups = df[['subject','activity','trial']].astype(str).agg('-'.join, axis=1).values
    grp_df = df.groupby(['subject','activity','trial'])['label'].max().reset_index(name='grp_label')
    n_pos = int((grp_df['grp_label']==1).sum())
    n_splits = min(n_splits, max(2, n_pos))
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        y_strat = df.groupby(['subject','activity','trial'])['label'].transform('max').values
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(sgkf.split(df.values, y_strat, groups=groups))
    except Exception:
        # Fallback: spread positive groups round-robin
        pos_groups = grp_df[grp_df['grp_label']==1][['subject','activity','trial']].astype(str).agg('-'.join, axis=1).tolist()
        neg_groups = grp_df[grp_df['grp_label']==0][['subject','activity','trial']].astype(str).agg('-'.join, axis=1).tolist()
        rng = np.random.RandomState(random_state)
        rng.shuffle(pos_groups); rng.shuffle(neg_groups)
        baskets = [[] for _ in range(n_splits)]
        for i,g in enumerate(pos_groups): baskets[i % n_splits].append(g)
        for i,g in enumerate(neg_groups): baskets[i % n_splits].append(g)
        g2idx = {}
        for i,g in enumerate(groups):
            g2idx.setdefault(g, []).append(i)
        all_groups = set(groups)
        splits = []
        for k in range(n_splits):
            test_g = set(baskets[k])
            train_g = list(all_groups - test_g)
            te_idx = np.concatenate([g2idx[g] for g in test_g]) if test_g else np.array([], dtype=int)
            tr_idx = np.concatenate([g2idx[g] for g in train_g]) if train_g else np.array([], dtype=int)
            splits.append((tr_idx, te_idx))
    return splits

def features_from_meta(meta_path, override_path=None):
    if override_path:
        feats = [ln.strip() for ln in open(override_path, 'r', encoding='utf-8') if ln.strip()]
        return feats
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    feats = meta.get('selected_features', [])
    if not feats:
        raise SystemExit("[error] No 'selected_features' in meta JSON and --features not provided.")
    return feats

def event_summary(df_win, pred_col='yhat', thr=0.5):
    # Aggregate to events
    df = df_win.copy()
    if pred_col != 'yhat':
        df['yhat'] = (df['p1'] >= thr).astype(int) if pred_col=='p1' else df[pred_col].astype(int)
    g = df.groupby(['subject','activity','trial'], as_index=False)
    evt_true = g['label'].max().rename(columns={'label':'event_true'}) if 'label' in df.columns else None
    evt_pred = g['yhat'].max().rename(columns={'yhat':'event_pred'})
    evt = evt_pred if evt_true is None else evt_true.merge(evt_pred, on=['subject','activity','trial'], how='inner')
    # Metrics
    if 'event_true' in evt.columns:
        y_true = evt['event_true'].astype(int).values
        y_pred = evt['event_pred'].astype(int).values
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        rep = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
        num_adl = int((y_true==0).sum())
        fa = int(((y_true==0) & (y_pred==1)).sum())
        fa_per_adl = fa/num_adl if num_adl>0 else 0.0
    else:
        cm = np.array([[0,0],[0,0]])
        rep = {}
        fa_per_adl = 0.0
    # Per-subject
    if 'event_true' in evt.columns:
        per_sub = evt.groupby('subject').apply(
            lambda d: pd.Series({
                "events": len(d),
                "fall_events": int((d['event_true']==1).sum()),
                "adl_events": int((d['event_true']==0).sum()),
                "TP": int(((d['event_true']==1)&(d['event_pred']==1)).sum()),
                "FN": int(((d['event_true']==1)&(d['event_pred']==0)).sum()),
                "TN": int(((d['event_true']==0)&(d['event_pred']==0)).sum()),
                "FP": int(((d['event_true']==0)&(d['event_pred']==1)).sum()),
                "fall_recall": ((d['event_true']==1)&(d['event_pred']==1)).sum() / max(1, (d['event_true']==1).sum())
            })
        ).reset_index()
    else:
        per_sub = pd.DataFrame()
    return cm, rep, fa_per_adl, per_sub, evt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--meta", required=True, help="final_model_meta.json (for selected feature list)")
    ap.add_argument("--features", default=None, help="optional text file with feature names to use (one per line)")
    ap.add_argument("--n_splits", type=int, default=4)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--out_dir", default="out/bench")
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.in_csv)
    feat_cols = features_from_meta(args.meta, args.features)
    # ensure presence
    missing = [f for f in feat_cols if f not in df.columns]
    if missing:
        raise SystemExit("[error] Missing features in input CSV: " + ", ".join(missing))

    X_all = df[feat_cols].values
    y_all = df['label'].astype(int).values

    splits = build_sgkf(df, n_splits=args.n_splits, random_state=args.random_state)

    # Define models
    models = {
        "logistic_l2": Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=False)),
            ('clf', LogisticRegression(C=1.0, penalty='l2', solver='saga', class_weight='balanced', max_iter=500, n_jobs=None))
        ]),
        "svc_linear": Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=False)),
            ('clf', SVC(kernel='linear', probability=True, class_weight='balanced'))
        ]),
        "svc_rbf": Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=False)),
            ('clf', SVC(kernel='rbf', probability=True, class_weight='balanced', gamma='scale', C=2.0))
        ]),
        "random_forest": Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=False)),
            ('clf', RandomForestClassifier(n_estimators=300, random_state=args.random_state, class_weight='balanced'))
        ]),
        "extra_trees": Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=False)),
            ('clf', ExtraTreesClassifier(n_estimators=400, random_state=args.random_state))
        ]),
        "hist_gboost": Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=False)),  # harmless
            ('clf', HistGradientBoostingClassifier(max_depth=None, learning_rate=0.1))
        ]),
        # Optional light baselines (uncomment if desired)
        # "knn": Pipeline([
        #     ('imputer', SimpleImputer(strategy='median')),
        #     ('scaler', StandardScaler(with_mean=False)),
        #     ('clf', KNeighborsClassifier(n_neighbors=15, weights='distance'))
        # ]),
        # "gaussian_nb": Pipeline([
        #     ('imputer', SimpleImputer(strategy='median')),
        #     ('scaler', StandardScaler(with_mean=False)),
        #     ('clf', GaussianNB())
        # ]),
    }

    summary_rows = []
    per_model_subject_tables = {}

    for name, pipe in models.items():
        print(f"\n=== Model: {name} ===")
        oof = np.zeros(len(df), dtype=float)
        y_true = np.zeros(len(df), dtype=int)
        for fold, (tr, te) in enumerate(splits, start=1):
            Xtr, ytr = X_all[tr], y_all[tr]
            Xte, yte = X_all[te], y_all[te]
            pipe.fit(Xtr, ytr)
            proba = pipe.predict_proba(Xte)[:,1]
            oof[te] = proba
            y_true[te] = yte

        # threshold sweep to maximise F_beta
        uniq = np.unique(oof)
        grid = np.linspace(0.05, 0.95, 181)
        cand = np.unique(np.concatenate([uniq, grid]))
        best_thr, best_f = 0.5, -1
        for thr in cand:
            yhat = (oof >= thr).astype(int)
            f = fbeta_score(y_true, yhat, beta=args.beta, zero_division=0)
            if f > best_f:
                best_f = f; best_thr = float(thr)

        # window-level report
        yhat = (oof >= best_thr).astype(int)
        rep = classification_report(y_true, yhat, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true, yhat, labels=[0,1])

        # event-level
        win_df = df[['subject','activity','trial','t0','t1','label']].copy()
        win_df['p1'] = oof; win_df['yhat'] = yhat
        cm_evt, rep_evt, fa_per_adl, per_sub, evt_df = event_summary(win_df, pred_col='yhat', thr=best_thr)

        summary_rows.append({
            "model": name,
            "thr": best_thr,
            "win_precision_1": rep['1']['precision'],
            "win_recall_1": rep['1']['recall'],
            "win_f1_1": rep['1']['f1-score'],
            "win_accuracy": rep['accuracy'],
            "evt_TN": int(cm_evt[0,0]), "evt_FP": int(cm_evt[0,1]),
            "evt_FN": int(cm_evt[1,0]), "evt_TP": int(cm_evt[1,1]),
            "evt_FA_per_ADL": fa_per_adl
        })
        per_model_subject_tables[name] = per_sub

    # Save outputs
    summary = pd.DataFrame(summary_rows).sort_values(["evt_TP","evt_FN","evt_FP","win_f1_1"], ascending=[False, True, True, False])
    out_csv = os.path.join(args.out_dir, "benchmark_summary.csv")
    summary.to_csv(out_csv, index=False)
    print("\n[Summary saved]", out_csv)
    print(summary.to_string(index=False))

    # Per-subject tables
    for name, tbl in per_model_subject_tables.items():
        tbl.to_csv(os.path.join(args.out_dir, f"per_subject_{name}.csv"), index=False)

if __name__ == "__main__":
    main()

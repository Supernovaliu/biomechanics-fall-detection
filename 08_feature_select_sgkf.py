

import argparse, json, os, math
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import fbeta_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

# Try to import StratifiedGroupKFold; if not available, fallback to manual splitter
def has_stratified_group_kfold():
    try:
        from sklearn.model_selection import StratifiedGroupKFold  # noqa
        return True
    except Exception:
        return False

def make_folds_manual(df, n_splits=4, random_state=42):
    """Round-robin split of positive groups across folds, then fill with negatives."""
    rng = np.random.RandomState(random_state)
    df = df.copy()
    df['group'] = df[['subject','activity','trial']].astype(str).agg('-'.join, axis=1)
    grp = df.groupby('group')['label'].max().reset_index(name='grp_label')
    pos_groups = grp[grp['grp_label'] == 1]['group'].tolist()
    neg_groups = grp[grp['grp_label'] == 0]['group'].tolist()
    rng.shuffle(pos_groups); rng.shuffle(neg_groups)

    folds = [[] for _ in range(n_splits)]
    for i, g in enumerate(pos_groups):
        folds[i % n_splits].append(g)
    for i, g in enumerate(neg_groups):
        folds[i % n_splits].append(g)

    group_to_idx = {g: df.index[df['group']==g].values for g in grp['group']}
    splits = []
    all_groups = set(grp['group'])
    for k in range(n_splits):
        test_groups = set(folds[k])
        train_groups = list(all_groups - test_groups)
        test_idx  = np.concatenate([group_to_idx[g] for g in test_groups]) if test_groups else np.array([], dtype=int)
        train_idx = np.concatenate([group_to_idx[g] for g in train_groups]) if train_groups else np.array([], dtype=int)
        splits.append((train_idx, test_idx))
    return splits

# === Filters & ranking ===

def variance_threshold(X, thr=1e-8):
    return np.nanvar(X, axis=0) > thr

def missingness_mask(X, max_missing=0.3):
    frac_missing = np.mean(~np.isfinite(X), axis=0)
    return frac_missing <= max_missing

def correlation_filter(X, feat_names, thr=0.95):
    """Return a boolean mask keeping columns after removing highly correlated pairs (upper triangle greedy)."""
    # Impute temporary for corr calc
    Xtmp = np.where(np.isfinite(X), X, np.nan)
    # column-wise median for NaN
    col_med = np.nanmedian(Xtmp, axis=0)
    Xtmp = np.where(np.isfinite(Xtmp), Xtmp, col_med[None, :])
    corr = np.corrcoef(Xtmp, rowvar=False)
    to_drop = set()
    for i in range(corr.shape[0]):
        if i in to_drop: 
            continue
        for j in range(i+1, corr.shape[1]):
            if j in to_drop: 
                continue
            if not np.isfinite(corr[i,j]):
                continue
            if abs(corr[i,j]) > thr:
                # Drop the feature with the larger average absolute correlation (rough heuristic)
                ai = np.nanmean(np.abs(corr[i,:]))
                aj = np.nanmean(np.abs(corr[j,:]))
                if aj >= ai:
                    to_drop.add(j)
                else:
                    to_drop.add(i)
                    break
    keep_mask = np.ones(X.shape[1], dtype=bool)
    if to_drop:
        idx = np.array(sorted(list(to_drop)))
        keep_mask[idx] = False
    return keep_mask

def fisher_score(X, y):
    """Return Fisher score per column for binary y in {0,1}."""
    y = y.astype(int)
    X0 = X[y==0]
    X1 = X[y==1]
    if X0.size == 0 or X1.size == 0:
        return np.zeros(X.shape[1])
    mu  = np.nanmean(X, axis=0)
    mu0 = np.nanmean(X0, axis=0)
    mu1 = np.nanmean(X1, axis=0)
    p0  = X0.shape[0]/X.shape[0]; p1 = 1-p0
    var0 = np.nanvar(X0, axis=0) + 1e-12
    var1 = np.nanvar(X1, axis=0) + 1e-12
    num = p0*(mu0-mu)**2 + p1*(mu1-mu)**2
    den = p0*var0 + p1*var1
    return num/den

def mutual_info_rank(X, y, random_state=42):
    from sklearn.feature_selection import mutual_info_classif
    # impute NaNs with median for MI estimation
    Xtmp = X.copy()
    col_med = np.nanmedian(Xtmp, axis=0)
    inds = ~np.isfinite(Xtmp)
    Xtmp[inds] = np.take(col_med, np.where(inds)[1])
    mi = mutual_info_classif(Xtmp, y, random_state=random_state)
    return mi

# === SFS ===

def evaluate_subset_cv(X, y, groups, feat_idx, beta=2.0, n_splits=4, random_state=42):
    """Inner CV on training fold only; returns mean F_beta over splits."""
    # Guard for small group counts
    uniq_groups = np.unique(groups)
    n_splits = min(n_splits, len(uniq_groups)) if len(uniq_groups) >= 2 else 2
    gkf = GroupKFold(n_splits=n_splits)
    scores = []
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=False)),
        ('clf', RandomForestClassifier(n_estimators=300, random_state=random_state, class_weight='balanced'))
    ])
    for tr_idx, te_idx in gkf.split(X, y, groups):
        Xtr, Xte = X[tr_idx][:, feat_idx], X[te_idx][:, feat_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        pipe.fit(Xtr, ytr)
        yhat = pipe.predict(Xte)
        score = fbeta_score(yte, yhat, beta=beta, zero_division=0)
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.0

def sequential_forward_selection(X, y, groups, candidate_idx, beta=2.0, k_max=12, inner_splits=4, random_state=42, min_gain=1e-3):
    selected = []
    best_score = 0.0
    while len(selected) < k_max and len(selected) < len(candidate_idx):
        best_gain = 0.0
        best_feat = None
        base_idx = np.array(selected, dtype=int) if selected else np.array([], dtype=int)
        for c in candidate_idx:
            if c in selected:
                continue
            trial_idx = np.append(base_idx, c) if base_idx.size else np.array([c], dtype=int)
            score = evaluate_subset_cv(X, y, groups, trial_idx, beta=beta, n_splits=inner_splits, random_state=random_state)
            gain = score - best_score
            if gain > best_gain + 1e-9:
                best_gain = gain
                best_feat = c
        if best_feat is None or best_gain < min_gain:
            break
        selected.append(best_feat)
        best_score += best_gain
    return selected, best_score

# Optional VIF (using ridge R^2 as approximation to avoid statsmodels)
def vif_filter(X, thr=10.0):
    from sklearn.linear_model import Ridge
    keep = np.ones(X.shape[1], dtype=bool)
    # simple one-pass approximation: mark vars with very high R^2 when predicted from others
    for j in range(X.shape[1]):
        mask = np.ones(X.shape[1], dtype=bool); mask[j] = False
        X_other = X[:, mask]
        xj = X[:, j]
        # Impute
        med_other = np.nanmedian(X_other, axis=0); X_other = np.where(np.isfinite(X_other), X_other, med_other[None,:])
        med_xj = np.nanmedian(xj); xj = np.where(np.isfinite(xj), xj, med_xj)
        # Fit ridge
        if X_other.shape[1] == 0:
            continue
        reg = Ridge(alpha=1e-3)
        reg.fit(X_other, xj)
        xj_hat = reg.predict(X_other)
        ss_res = np.sum((xj - xj_hat)**2)
        ss_tot = np.sum((xj - np.mean(xj))**2) + 1e-12
        R2 = 1.0 - ss_res/ss_tot
        vif = 1.0/(1.0 - max(0.0, min(0.999999, R2)))
        if vif > thr:
            keep[j] = False
    return keep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="windows_labeled.csv (with 'label')")
    ap.add_argument("--out_dir", default="out/featselect")
    ap.add_argument("--n_splits", type=int, default=4, help="outer SGKF folds; <= #positive groups")
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--topk_filter", type=int, default=20, help="keep top-K univariate features before SFS")
    ap.add_argument("--k_max", type=int, default=12, help="max features SFS will select")
    ap.add_argument("--beta", type=float, default=2.0, help="F_beta emphasis on recall")
    ap.add_argument("--use_mi", action="store_true", help="use mutual information instead of Fisher for ranking")
    ap.add_argument("--apply_vif", action="store_true", help="apply approximate VIF>10 filter before ranking")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.in_csv)
    if 'label' not in df.columns:
        raise SystemExit("[error] 'label' column missing. Run 04_label_windows.py first.")

    FEATURE_EXCLUDE = {'subject','activity','trial','t0','t1','label'}
    feat_cols = [c for c in df.columns if c not in FEATURE_EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]
    X_all = df[feat_cols].values
    y_all = df['label'].values.astype(int)
    groups_all = df[['subject','activity','trial']].astype(str).agg('-'.join, axis=1).values

    # Build stratified-by-group splits
    splits = []
    if has_stratified_group_kfold():
        from sklearn.model_selection import StratifiedGroupKFold
        grp_df = df.groupby(['subject','activity','trial'])['label'].max().reset_index(name='grp_label')
        n_pos = int((grp_df['grp_label'] == 1).sum())
        n_splits = min(args.n_splits, max(2, n_pos))
        y_strat = df.groupby(['subject','activity','trial'])['label'].transform('max').values
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=args.random_state)
        for tr, te in sgkf.split(X_all, y_strat, groups=groups_all):
            splits.append((tr, te))
    else:
        print("[warn] StratifiedGroupKFold not available. Using manual round-robin split.")
        splits = make_folds_manual(df, n_splits=args.n_splits, random_state=args.random_state)

    selection_counts = Counter()
    fold_reports = []
    per_fold_selected = {}

    agg_cm = np.array([[0,0],[0,0]], dtype=int)

    for fold, (tr_idx, te_idx) in enumerate(splits, start=1):
        Xtr, ytr, gtr = X_all[tr_idx], y_all[tr_idx], groups_all[tr_idx]
        Xte, yte = X_all[te_idx], y_all[te_idx]

        # --- filters on training only ---
        miss_mask = missingness_mask(Xtr, max_missing=0.3)
        var_mask  = variance_threshold(Xtr, thr=1e-10)
        keep_mask = miss_mask & var_mask
        Xtr_f = Xtr[:, keep_mask]; Xte_f = Xte[:, keep_mask]
        feats_f = [f for f,k in zip(feat_cols, keep_mask) if k]

        corr_mask = correlation_filter(Xtr_f, feats_f, thr=0.95)
        Xtr_f = Xtr_f[:, corr_mask]; Xte_f = Xte_f[:, corr_mask]
        feats_f = [f for f,k in zip(feats_f, corr_mask) if k]

        if args.apply_vif and Xtr_f.shape[1] >= 3:
            vif_mask = vif_filter(Xtr_f, thr=10.0)
            Xtr_f = Xtr_f[:, vif_mask]; Xte_f = Xte_f[:, vif_mask]
            feats_f = [f for f,k in zip(feats_f, vif_mask) if k]

        # --- univariate ranking ---
        if args.use_mi:
            scores = mutual_info_rank(Xtr_f, ytr, random_state=args.random_state)
        else:
            scores = fisher_score(Xtr_f, ytr)

        order = np.argsort(scores)[::-1]  # descending
        topk = min(args.topk_filter, len(order))
        cand_idx = order[:topk].tolist()

        # --- SFS ---
        selected_local_idx, best_score = sequential_forward_selection(
            Xtr_f, ytr, gtr, cand_idx, beta=args.beta, k_max=args.k_max, inner_splits=min(4, len(np.unique(gtr))), random_state=args.random_state, min_gain=1e-3
        )
        selected_feats = [feats_f[i] for i in selected_local_idx]
        per_fold_selected[f"fold_{fold}"] = selected_feats
        for f in selected_feats:
            selection_counts[f] += 1

        # --- fit final model on selected features & evaluate ---
        if selected_local_idx:
            sel_idx_arr = np.array(selected_local_idx, dtype=int)
            pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler(with_mean=False)),
                ('clf', RandomForestClassifier(n_estimators=300, random_state=args.random_state, class_weight='balanced'))
            ])
            pipe.fit(Xtr_f[:, sel_idx_arr], ytr)
            yhat = pipe.predict(Xte_f[:, sel_idx_arr])
        else:
            # fallback: use all filtered features if SFS selected nothing
            pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler(with_mean=False)),
                ('clf', RandomForestClassifier(n_estimators=300, random_state=args.random_state, class_weight='balanced'))
            ])
            pipe.fit(Xtr_f, ytr)
            yhat = pipe.predict(Xte_f)

        rep = classification_report(yte, yhat, output_dict=True, zero_division=0)
        cm = confusion_matrix(yte, yhat, labels=[0,1])
        agg_cm += cm
        fold_reports.append({
            "fold": fold,
            "support_0": int((yte==0).sum()),
            "support_1": int((yte==1).sum()),
            "precision_1": rep['1']['precision'],
            "recall_1": rep['1']['recall'],
            "f1_1": rep['1']['f1-score'],
            "accuracy": rep['accuracy'],
            "selected_k": len(selected_feats),
            "selected_feats": selected_feats
        })
        print(f"[fold {fold}] selected {len(selected_feats)} features, F1_1={rep['1']['f1-score']:.3f}, Acc={rep['accuracy']:.3f}")

    # --- selection frequency ---
    total_folds = len(splits)
    rows = []
    for feat, cnt in selection_counts.items():
        rows.append({"feature": feat, "selected_in": int(cnt), "freq": cnt/total_folds})
    freq_df = pd.DataFrame(rows).sort_values(["freq","feature"], ascending=[False, True])

    # --- save artifacts ---
    os.makedirs(args.out_dir, exist_ok=True)
    freq_csv = os.path.join(args.out_dir, "feature_selection_frequency.csv")
    freq_df.to_csv(freq_csv, index=False)

    with open(os.path.join(args.out_dir, "per_fold_selected.json"), "w", encoding="utf-8") as f:
        json.dump(per_fold_selected, f, indent=2)

    report_df = pd.DataFrame(fold_reports)
    report_csv = os.path.join(args.out_dir, "fold_reports.csv")
    report_df.to_csv(report_csv, index=False)

    with open(os.path.join(args.out_dir, "aggregate_confusion_matrix.txt"), "w", encoding="utf-8") as f:
        f.write(str(agg_cm))

    print(f"[done] Saved:\n - {freq_csv}\n - {report_csv}\n - per_fold_selected.json\n - aggregate_confusion_matrix.txt")
    print(freq_df.head(20).to_string(index=False))

if __name__ == "__main__":
    main()

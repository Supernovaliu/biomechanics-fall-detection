

import os, argparse, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix

def has_stratified_group_kfold():
    try:
        from sklearn.model_selection import StratifiedGroupKFold  # noqa
        return True
    except Exception:
        return False

def make_folds_manual(df, n_splits=4, random_state=42):
    """
    Manual fallback: distribute positive groups round-robin across folds, then fill with negative groups.
    Returns a list of (train_idx, test_idx).
    """
    rng = np.random.RandomState(random_state)
    df = df.copy()
    df['group'] = df[['subject','activity','trial']].astype(str).agg('-'.join, axis=1)
    # group-level label (any positive window in group => 1)
    grp = df.groupby('group')['label'].max().reset_index(name='grp_label')

    pos_groups = grp[grp['grp_label'] == 1]['group'].tolist()
    neg_groups = grp[grp['grp_label'] == 0]['group'].tolist()
    rng.shuffle(pos_groups); rng.shuffle(neg_groups)

    folds = [[] for _ in range(n_splits)]
    # spread positives first
    for i, g in enumerate(pos_groups):
        folds[i % n_splits].append(g)
    # then fill with negatives
    for i, g in enumerate(neg_groups):
        folds[i % n_splits].append(g)

    # map groups to indices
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="windows_labeled.csv")
    ap.add_argument("--n_splits", type=int, default=4, help="Use <= number of positive groups")
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    if 'label' not in df.columns:
        raise SystemExit("[error] 'label' column missing. Run 04_label_windows.py first.")

    # Features & vectors
    FEATURE_EXCLUDE = {'subject','activity','trial','t0','t1','label'}
    feat_cols = [c for c in df.columns if c not in FEATURE_EXCLUDE]
    X = df[feat_cols].values
    y = df['label'].values
    groups = df[['subject','activity','trial']].astype(str).agg('-'.join, axis=1).values
    # Group-level stratification label (repeat per-sample)
    y_strat = df.groupby(['subject','activity','trial'])['label'].transform('max').values

    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=False)),
        ('clf', RandomForestClassifier(n_estimators=300, random_state=args.random_state, class_weight='balanced'))
    ])

    splits = []
    if has_stratified_group_kfold():
        from sklearn.model_selection import StratifiedGroupKFold
        # cap n_splits to number of positive groups
        grp_df = df.groupby(['subject','activity','trial'])['label'].max().reset_index(name='grp_label')
        n_pos = int((grp_df['grp_label'] == 1).sum())
        n_splits = min(args.n_splits, max(2, n_pos))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=args.random_state)
        for tr, te in sgkf.split(X, y_strat, groups=groups):
            splits.append((tr, te))
    else:
        print("[warn] StratifiedGroupKFold not available. Using manual round-robin split.")
        splits = make_folds_manual(df, n_splits=args.n_splits, random_state=args.random_state)

    y_true_all=[]; y_pred_all=[]
    for fold, (tr, te) in enumerate(splits, start=1):
        # Guard: ensure test fold has at least 1 positive
        if np.sum(y[te]==1)==0:
            print(f"[warn] fold {fold} has no positive samples in test; skipping metrics.")
            continue
        pipe.fit(X[tr], y[tr])
        yhat = pipe.predict(X[te])
        print(f"\n[fold {fold}]")
        print(classification_report(y[te], yhat, digits=3))
        y_true_all.extend(list(y[te]))
        y_pred_all.extend(list(yhat))

    if y_true_all:
        print("\n[Overall]")
        print(classification_report(y_true_all, y_pred_all, digits=3))
        from sklearn.metrics import confusion_matrix
        print("Confusion matrix:")
        print(confusion_matrix(y_true_all, y_pred_all))
    else:
        print("[info] No valid folds with positives were evaluated. Check your labeled data and splits.")

if __name__ == "__main__":
    main()

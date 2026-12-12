"""Group-by-trajectory train/validation/test split (70/15/15 of trajectories)."""

from sklearn.model_selection import GroupShuffleSplit

from features import GROUP_COLUMN


def group_split(df, seed=42, test_size=0.15, val_size=0.15):
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trval_idx, test_idx = next(outer.split(df, groups=df[GROUP_COLUMN]))
    trval, test = df.iloc[trval_idx], df.iloc[test_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=val_size / (1.0 - test_size), random_state=seed)
    tr_idx, val_idx = next(inner.split(trval, groups=trval[GROUP_COLUMN]))
    return trval.iloc[tr_idx].copy(), trval.iloc[val_idx].copy(), test.copy()

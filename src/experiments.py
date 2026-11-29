"""MODEL SELECTION HARNESS: every candidate sees the same training matrix and is scored on the same origins.

WHY a zoo: a result is only credible if alternatives were tried fairly. Boosting (LightGBM/XGBoost/CatBoost), bagging (RF/ExtraTrees), linear (Ridge) and AdaBoost
share this harness. Ratio target and sqrt(scale) weights are identical for all models, so differences come from the model, not the setup.
"""
import time, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from . import model as M

EXP = Path("data/exp")
CATS = ["fam", "reg", "chan", "cust", "pt", "size"]


def load_data():
    p = pd.read_parquet("data/clean/panel.parquet")
    mc = pd.read_csv("data/clean/macro_clean.csv")
    ms = pd.read_csv("data/clean/sku_master_clean.csv")
    te = pd.read_csv("data/raw/test.csv")
    pr = pd.read_csv("data/clean/series_profile.csv")
    return M.Data(p, ms, mc, te, pr)


def make_set(d, cutoff, max_rows=300000, origin_step=2, seed=0, hmax=19):
    """train matrix (targets <= cutoff) + prediction frame at origin=cutoff with actuals (when known)."""
    X = M.build_train(d, cutoff, max_rows=max_rows, origin_step=origin_step, seed=seed)
    parts = []
    for h in range(1, min(hmax, M.T_HIST - 1 - cutoff) + 1):
        f = d.sample(cutoff, h, with_target=False)
        f["t"] = cutoff + h
        f["actual"] = d.Yact[cutoff + h]
        parts.append(f)
    P = pd.concat(parts, ignore_index=True)
    P = P[P.active & P.actual.notna()].reset_index(drop=True)
    return X, P


def cached_set(d, cutoff, **kw):
    f = EXP / f"set_{cutoff}_{kw.get('max_rows', 300000)}_{kw.get('origin_step', 2)}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    out = make_set(d, cutoff, **kw)
    pickle.dump(out, open(f, "wb"))
    return out


def cols_of(X, drop=()):
    return [c for c in M.feature_cols(X) if c not in drop]


def wape(a, f):
    return float(np.abs(a - f).sum() / a.sum())


def bias(a, f):
    return float((f - a).sum() / a.sum())


# ---------------------------------------------------------------- model fitters: return predictor(Xte)->ratio
def fit_lgb(X, params=None, rounds=200, objective="l1", drop=()):
    import lightgbm as lgb
    cols = cols_of(X, drop)
    p = dict(M.PARAMS); p["objective"] = objective
    if params:
        p.update(params)
    rounds = p.pop("n_estimators", rounds)
    ds = lgb.Dataset(X[cols].astype(np.float32), X.y.values, weight=np.sqrt(X.scale.values),
                     categorical_feature=[c for c in CATS if c in cols])
    m = lgb.train(p, ds, num_boost_round=rounds)
    fn = lambda T: np.clip(m.predict(T[cols].astype(np.float32)), 0, None)
    fn.booster, fn.cols = m, cols
    return fn


def fit_xgb(X, params=None, rounds=300, objective="reg:absoluteerror", drop=()):
    import xgboost as xgb
    cols = cols_of(X, drop)
    p = dict(objective=objective, tree_method="hist", max_depth=7, eta=0.08, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=20, reg_lambda=5.0, max_bin=64, nthread=1, verbosity=0)
    if params:
        p.update(params)
    rounds = p.pop("n_estimators", rounds)
    dm = xgb.DMatrix(X[cols].astype(np.float32), X.y.values, weight=np.sqrt(X.scale.values))
    m = xgb.train(p, dm, num_boost_round=rounds)
    return lambda T: np.clip(m.predict(xgb.DMatrix(T[cols].astype(np.float32))), 0, None)


def fit_cat(X, params=None, rounds=400, loss="MAE", drop=(), max_rows=150000):
    from catboost import CatBoostRegressor, Pool
    cols = cols_of(X, drop)
    Xs = X.sample(min(len(X), max_rows), random_state=0) if len(X) > max_rows else X
    cat_idx = [i for i, c in enumerate(cols) if c in CATS]
    def prep(df):
        a = df[cols].copy()
        for c in CATS:
            if c in a:
                a[c] = a[c].astype(int)
        return a
    p = dict(loss_function=loss, depth=7, learning_rate=0.08, l2_leaf_reg=5, iterations=rounds, thread_count=1,
             verbose=0, random_seed=0, border_count=64, allow_writing_files=False)
    if params:
        p.update(params)
    m = CatBoostRegressor(**p)
    m.fit(Pool(prep(Xs), Xs.y.values, weight=np.sqrt(Xs.scale.values), cat_features=cat_idx))
    return lambda T: np.clip(m.predict(prep(T)), 0, None)


def _fillna(df, cols):
    return df[cols].astype(np.float32).fillna(-1.0)


def fit_et(X, n=120, max_rows=120000, drop=()):
    from sklearn.ensemble import ExtraTreesRegressor
    cols = cols_of(X, drop)
    Xs = X.sample(min(len(X), max_rows), random_state=0)
    m = ExtraTreesRegressor(n_estimators=n, min_samples_leaf=15, max_features=0.5, n_jobs=1, random_state=0)
    m.fit(_fillna(Xs, cols), Xs.y.values, sample_weight=np.sqrt(Xs.scale.values))
    return lambda T: np.clip(m.predict(_fillna(T, cols)), 0, None)


def fit_rf(X, n=80, max_rows=100000, drop=()):
    from sklearn.ensemble import RandomForestRegressor
    cols = cols_of(X, drop)
    Xs = X.sample(min(len(X), max_rows), random_state=0)
    m = RandomForestRegressor(n_estimators=n, min_samples_leaf=20, max_features=0.4, max_depth=18, n_jobs=1, random_state=0)
    m.fit(_fillna(Xs, cols), Xs.y.values, sample_weight=np.sqrt(Xs.scale.values))
    return lambda T: np.clip(m.predict(_fillna(T, cols)), 0, None)


def fit_ridge(X, drop=()):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    cols = cols_of(X, drop)
    num = [c for c in cols if c not in CATS]
    A = _fillna(X, num); mu, sd = A.mean(), A.std().replace(0, 1)
    def design(df):
        a = ((_fillna(df, num) - mu) / sd)
        oh = pd.get_dummies(df[CATS].astype(int).astype("category"), dtype=np.float32) if False else None
        return a
    # one-hot of low-cardinality categoricals
    levels = {c: sorted(X[c].unique()) for c in ("fam", "reg", "chan", "pt")}
    def full(df):
        a = design(df)
        for c, lv in levels.items():
            for v in lv:
                a[f"{c}_{v}"] = (df[c].values == v).astype(np.float32)
        return a
    m = Ridge(alpha=10.0).fit(full(X), X.y.values, sample_weight=np.sqrt(X.scale.values))
    return lambda T: np.clip(m.predict(full(T)), 0, None)


def fit_ada(X, n=60, max_rows=50000, drop=()):
    from sklearn.ensemble import AdaBoostRegressor
    from sklearn.tree import DecisionTreeRegressor
    cols = cols_of(X, drop)
    Xs = X.sample(min(len(X), max_rows), random_state=0)
    m = AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=6, min_samples_leaf=30), n_estimators=n,
                          learning_rate=0.5, random_state=0)
    m.fit(_fillna(Xs, cols), Xs.y.values, sample_weight=np.sqrt(Xs.scale.values))
    return lambda T: np.clip(m.predict(_fillna(T, cols)), 0, None)


ZOO = {
    "lgb_l1": lambda X: fit_lgb(X),
    "lgb_huber": lambda X: fit_lgb(X, objective="huber", params=dict(alpha=0.9)),
    "lgb_l2": lambda X: fit_lgb(X, objective="regression"),
    "lgb_tweedie": lambda X: fit_lgb(X, objective="tweedie", params=dict(tweedie_variance_power=1.3)),
    "lgb_poisson": lambda X: fit_lgb(X, objective="poisson"),
    "xgb_mae": lambda X: fit_xgb(X),
    "xgb_tweedie": lambda X: fit_xgb(X, objective="reg:tweedie", params=dict(tweedie_variance_power=1.3)),
    "cat_mae": lambda X: fit_cat(X),
    "extratrees": lambda X: fit_et(X),
    "randomforest": lambda X: fit_rf(X),
    "ridge": lambda X: fit_ridge(X),
    "adaboost": lambda X: fit_ada(X),
}

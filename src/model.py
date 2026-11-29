"""STAGE 3b - FEATURES FOR A DIRECT MULTI-HORIZON MODEL (no leakage).

WHY direct multi-horizon: at 19 months ahead the latest actuals are unknown for most future months, so one model predicts h = 1..19 months ahead from information
available at the forecast ORIGIN only (plus things known in advance: calendar, macro, lifecycle). Horizon h is a feature.
WHY a ratio target (demand / trailing-12-month mean): one model then serves large and small series. Training rows are weighted by sqrt(scale).
WHY these feature groups: seasonal lags/profiles (demand repeats yearly), recent level and order size (current run-rate), ordering-cycle phase (is this an order month?),
growth trend, lifecycle (age, months to EOL), static attributes, macro YoY changes (small effect), event flags (early buying).
WHY L1 objective: the median minimises total absolute error, which is exactly WAPE.
Indexing: month 0 = 2019-01, 93 = 2026-10, 112 = 2028-05.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

START = pd.Period("2019-01", "M")
T_HIST = 94           # 2019-01..2026-10
T_ALL = 113           # .. 2028-05
HMAX = 19
CAT = ["fam", "reg", "chan", "cust", "pt", "size"]


def midx(date):
    return (pd.Period(date, "M") - START).n


def macro_features(macro):
    """yoy change of each indicator at lags 0/3/6 + two lagged levels, indexed by month index (0..112)."""
    m = macro.copy()
    m["i"] = m.Date.map(midx)
    m = m.set_index("i").sort_index()
    inds = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    yoy = m[inds].diff(12)
    feats = {}
    for L in (0, 3, 6):
        sh = yoy.shift(L)
        for c in inds:
            feats[f"mac_{c[:6]}_{L}"] = sh[c]
    feats["mac_ev_lvl"] = m["EV_Adoption_Index"].shift(3)
    feats["mac_pmi_lvl"] = m["ISM_Manufacturing_PMI"].shift(3)
    return pd.DataFrame(feats).reindex(range(T_ALL))


class Data:
    """Holds the series x month matrices and static attributes."""

    def __init__(self, panel, master, macro, test, profile):
        self.series = profile[["SKU_ID", "Region"]].copy().reset_index(drop=True)
        key = {k: i for i, k in enumerate(zip(self.series.SKU_ID, self.series.Region))}
        self.key = key
        S = len(self.series)
        pm = panel.copy()
        pm["t"] = pm.Date.map(midx)
        pm["s"] = [key[k] for k in zip(pm.SKU_ID, pm.Region)]
        self.Y = np.full((T_HIST, S), np.nan, dtype=np.float32)      # training target (unconstrained, one-offs capped)
        self.Yact = np.full((T_HIST, S), np.nan, dtype=np.float32)   # actual unconstrained demand (backtest truth)
        self.Y[pm.t.values, pm.s.values] = pm.Demand_Train.values
        act = pm.Demand_Unconstrained.fillna(pm.Demand_Train)
        self.Yact[pm.t.values, pm.s.values] = act.values
        self.first = np.array([np.nanargmax(~np.isnan(self.Y[:, i])) if (~np.isnan(self.Y[:, i])).any() else 0 for i in range(S)])
        # static
        last = pm.sort_values("t").groupby("s").last()
        st = pd.DataFrame(index=range(S))
        mm = master.set_index("SKU_ID")
        st["fam"] = self.series.SKU_ID.map(mm.Product_Family).astype("category").cat.codes
        st["reg"] = self.series.Region.astype("category").cat.codes
        cust = pd.concat([test[["SKU_ID", "Region", "Customer_Name", "Sales_Channel"]].rename(
            columns={"Customer_Name": "c", "Sales_Channel": "ch"}),
            ])
        lastc = last.reindex(range(S))
        st["cust"] = lastc.Customer_Name.astype("category").cat.codes.values
        st["chan"] = lastc.Sales_Channel.astype("category").cat.codes.values
        st["pt"] = self.series.SKU_ID.map(mm.Powertrain_Application).astype("category").cat.codes
        st["size"] = self.series.SKU_ID.map(mm.Size_Class).astype("category").cat.codes
        self.static = st
        self.fam_name = self.series.SKU_ID.map(mm.Product_Family).values
        self.reg_name = self.series.Region.values
        self.launch = self.series.SKU_ID.map(mm.Launch_Date).map(midx).values
        eol = self.series.SKU_ID.map(mm.EOL_Date)
        self.eol = np.array([midx(x) if isinstance(x, str) else 999 for x in eol])
        self.macro = macro_features(macro)
        self.precompute()

    def with_macro(self, macro):
        """shallow copy that uses a different macro table (for what-if scenarios)."""
        import copy
        d2 = copy.copy(self)
        d2.macro = macro_features(macro)
        return d2

    # ---------------------------------------------------------------- origin-level stats
    def precompute(self):
        Y = pd.DataFrame(self.Y)
        self.m3 = Y.rolling(3, min_periods=2).mean().values
        self.m6 = Y.rolling(6, min_periods=3).mean().values
        self.m12 = Y.rolling(12, min_periods=3).mean().values
        self.m24 = Y.rolling(24, min_periods=6).mean().values
        self.sd12 = Y.rolling(12, min_periods=3).std().values
        self.nz12 = (Y > 0).astype(float).rolling(12, min_periods=3).mean().values
        # ordering cycle: median of the last 3 gaps between non-zero months
        T, S = self.Y.shape
        pos = np.nan_to_num(self.Y, nan=0) > 0
        I = np.where(pos, np.arange(T)[:, None], -1)
        L1 = np.maximum.accumulate(I, axis=0)
        cols = np.arange(S)

        def prev(Lx):
            out = np.full_like(Lx, -1)
            v = Lx >= 1
            r, c = np.where(v)
            out[r, c] = L1[Lx[r, c] - 1, c]
            return out
        L2 = prev(L1)
        L3 = prev(L2)
        L4 = prev(L3)
        g = np.stack([np.where(L2 >= 0, L1 - L2, np.nan), np.where(L3 >= 0, L2 - L3, np.nan),
                      np.where(L4 >= 0, L3 - L4, np.nan)])
        with np.errstate(all="ignore"):
            cyc = np.nanmedian(g, axis=0)
        self.cyc = np.clip(np.nan_to_num(cyc, nan=1.0), 1, 4)
        self.last_nz = L1
        # family x region aggregates (for denoised seasonal profile)
        g = pd.Series(list(zip(self.fam_name, self.reg_name)))
        self.gid = pd.factorize(g)[0]
        G = self.gid.max() + 1
        Yz = np.nan_to_num(self.Y, nan=0.0)
        self.agg = np.zeros((T, G), dtype=np.float64)
        for gi in range(G):
            self.agg[:, gi] = Yz[:, self.gid == gi].sum(axis=1)
        self._prof_cache = {}
        # extras: size of recent non-zero orders, family x region growth
        Ynz = Y.where(Y > 0)
        self.mnz6 = Ynz.rolling(6, min_periods=1).mean().values
        self.mnz12 = Ynz.rolling(12, min_periods=1).mean().values
        self.mnz3 = Ynz.rolling(3, min_periods=1).mean().values
        A = pd.DataFrame(self.agg)
        r12 = A.rolling(12, min_periods=12).sum()
        with np.errstate(all="ignore"):
            self.gyoy = (r12 / r12.shift(12)).replace([np.inf, -np.inf], np.nan).values
            self.g3 = (A.rolling(3).sum() / A.rolling(12).sum() * 4).replace([np.inf, -np.inf], np.nan).values
        lastv = np.full_like(self.Y, np.nan)
        r, c = np.where(self.last_nz >= 0)
        lastv[r, c] = self.Y[self.last_nz[r, c], c]
        self.lastnz_val = lastv

    def profiles(self, o):
        """seasonal profile (ratio to the mean) per calendar month, from data in [36, o]; series-level & group-level."""
        if o in self._prof_cache:
            return self._prof_cache[o]
        ts = np.arange(36, o + 1)
        mon = ts % 12
        sub = self.Y[36:o + 1]
        S = sub.shape[1]
        sp = np.full((12, S), np.nan)
        with np.errstate(all="ignore"):
            tot = np.nanmean(sub, axis=0)
            for c in range(12):
                sp[c] = np.nanmean(sub[mon == c], axis=0) / np.maximum(tot, 1e-3)
        # group level, detrended by centred 12m mean
        a = pd.DataFrame(self.agg[:o + 1])
        ratio = (a / a.rolling(12, center=True, min_periods=12).mean()).values[36:o + 1]
        gp = np.full((12, a.shape[1]), np.nan)
        with np.errstate(all="ignore"):
            for c in range(12):
                gp[c] = np.nanmean(ratio[mon == c], axis=0)
        self._prof_cache[o] = (sp, gp)
        return sp, gp

    # ---------------------------------------------------------------- samples
    def sample(self, o, h, with_target=True):
        """feature frame (S rows) for origin o, horizon h."""
        t = o + h
        S = self.Y.shape[1]
        # scale = trailing-12m mean at the origin; targets and level features are divided by it so one model fits all sizes
        scale = np.maximum(np.nan_to_num(self.m12[o], nan=0.0), 1.0)
        f = {}
        f["h"] = np.full(S, h, dtype=np.float32)
        f["log_scale"] = np.log(scale)
        for nm, a in (("m3", self.m3), ("m6", self.m6), ("m24", self.m24)):
            f[nm] = a[o] / scale
        f["sd12"] = self.sd12[o] / scale
        f["nz12"] = self.nz12[o]
        f["y0"] = self.Y[o] / scale
        f["y1"] = (self.Y[o - 1] / scale) if o >= 1 else np.nan
        f["y2"] = (self.Y[o - 2] / scale) if o >= 2 else np.nan
        k = int(np.ceil(h / 12))
        sl = []
        for j in range(3):
            tt = t - 12 * (k + j)
            sl.append(self.Y[tt] / scale if tt >= 0 else np.full(S, np.nan))
        f["sl1"], f["sl2"], f["sl3"] = sl
        f["sl_mean"] = np.nanmean(np.stack(sl), axis=0)
        # same-month value in neighbouring months of last year (smooths random zeros)
        for d, nm in ((-1, "sl1m"), (1, "sl1p")):
            tt = t - 12 * k + d
            f[nm] = self.Y[tt] / scale if 0 <= tt <= o else np.full(S, np.nan)
        cyc = self.cyc[o]
        l1 = self.last_nz[o]
        sp, gp = self.profiles(o)
        f["sprof"] = sp[t % 12]
        f["gprof"] = gp[t % 12][self.gid]
        f["mnz3"] = self.mnz3[o] / scale
        f["mnz6"] = self.mnz6[o] / scale
        f["mnz12"] = self.mnz12[o] / scale
        f["lastnz_val"] = self.lastnz_val[o] / scale
        f["gyoy"] = self.gyoy[o][self.gid]
        f["g3"] = self.g3[o][self.gid]
        f["cyc"] = cyc
        f["since_order"] = o - l1
        # ordering-cycle phase: given the last order month and the cycle length (1/2/3), is the target month an order month?
        f["on_cycle"] = ((t - l1) % cyc == 0).astype(np.float32)
        f["month"] = np.full(S, (t % 12) + 1, dtype=np.float32)
        f["trend"] = self.m3[o] / np.maximum(self.m12[o], 1e-3)
        f["age"] = np.clip(t - self.launch, -1, 150)
        f["to_eol"] = np.where(self.eol < 999, self.eol - t, 99)
        f["early_buy"] = np.full(S, float(midx("2022-11") <= t <= midx("2022-12")), dtype=np.float32)
        f["post_dip"] = np.full(S, float(midx("2023-01") <= t <= midx("2023-02")), dtype=np.float32)
        f["tidx"] = np.full(S, t, dtype=np.float32)
        for c in self.static.columns:
            f[c] = self.static[c].values
        mac = self.macro.iloc[t]
        for c, v in mac.items():
            f[c] = np.full(S, v, dtype=np.float32)
        df = pd.DataFrame(f)
        active = (t >= self.launch) & (t <= self.eol) & (o >= self.first)  # has history at the origin
        df["active"] = active
        if with_target:
            y = self.Y[t] if t < T_HIST else np.full(S, np.nan)
            df["y"] = np.clip(y / scale, 0, 8)
        df["scale"] = scale
        df["s"] = np.arange(S)
        return df


def build_train(d, cutoff, origin_step=2, max_rows=450000, seed=0, min_target=36):
    """training samples: origin o, horizon h with target month <= cutoff."""
    rng = np.random.default_rng(seed)
    parts = []
    for o in range(30, cutoff, origin_step):
        for h in range(1, HMAX + 1):
            t = o + h
            if t > cutoff or t < min_target:
                continue
            df = d.sample(o, h)
            df = df[df.active & df.y.notna() & (df.nz12 > 0)]
            parts.append(df)
    X = pd.concat(parts, ignore_index=True)
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed, weights=np.sqrt(X.scale)).reset_index(drop=True)
    return X


FEATS_DROP = ["y", "scale", "s", "active"]


def feature_cols(X):
    return [c for c in X.columns if c not in FEATS_DROP]


# objective=l1: the median minimises absolute error = WAPE. Hand-picked defaults; Optuna later showed they were already near-optimal.
PARAMS = dict(objective="l1", learning_rate=0.08, num_leaves=48, min_data_in_leaf=60, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, max_bin=63, verbose=-1, num_threads=1)


def fit(X, rounds=220, objective="l1", alpha=None, drop=()):
    cols = [c for c in feature_cols(X) if c not in drop]
    p = dict(PARAMS)
    p["objective"] = objective
    if alpha is not None:
        p["alpha"] = alpha
    ds = lgb.Dataset(X[cols].astype(np.float32), X.y.values, weight=X.scale.values ** 0.5,
                     categorical_feature=[c for c in CAT if c in cols], free_raw_data=True)
    m = lgb.train(p, ds, num_boost_round=rounds)
    m._cols = cols
    return m


def predict_origin(d, models, o, hmax=HMAX):
    """predict origin o for horizons 1..hmax with dict of models {name: model}; returns long frame."""
    rows = []
    for h in range(1, hmax + 1):
        t = o + h
        df = d.sample(o, h, with_target=False)
        out = pd.DataFrame({"s": df.s, "t": t, "h": h, "scale": df.scale, "active": df.active})
        for nm, m in models.items():
            out[nm] = np.clip(m.predict(df[m._cols].astype(np.float32)), 0, None) * df.scale.values
        # baselines
        out["snaive"] = np.nan_to_num(df.sl1.values, nan=np.nan) * df.scale.values
        rows.append(out)
    return pd.concat(rows, ignore_index=True)

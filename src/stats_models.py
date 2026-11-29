"""Classical per-series models (statsforecast): AutoETS, AutoTheta, TSB, ADIDA.
WHY included: the standard non-ML benchmark. They lose clearly (0.36-0.50 vs 0.285) because they ignore ordering-cycle phase and drivers."""
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoTheta, CrostonSBA, TSB, ADIDA, SeasonalWindowAverage


def run_stats(d, o, hmax=19, which=("ets", "theta", "tsb", "adida")):
    T, S = d.Y.shape
    rows = []
    for s in range(S):
        y = d.Y[: o + 1, s]
        idx = np.where(~np.isnan(y))[0]
        if len(idx) < 14:
            continue
        a = idx[0]
        yy = np.nan_to_num(y[a:], nan=0.0)
        ds = pd.period_range(pd.Period("2019-01", "M") + a, periods=len(yy), freq="M").to_timestamp()
        rows.append(pd.DataFrame({"unique_id": s, "ds": ds, "y": yy.astype(float)}))
    df = pd.concat(rows, ignore_index=True)
    models = []
    if "ets" in which: models.append(AutoETS(season_length=12, model="ZZZ"))
    if "theta" in which: models.append(AutoTheta(season_length=12))
    if "tsb" in which: models.append(TSB(alpha_d=0.2, alpha_p=0.2))
    if "adida" in which: models.append(ADIDA())
    sf = StatsForecast(models=models, freq="MS", n_jobs=1)
    fc = sf.forecast(df=df, h=hmax).reset_index()
    fc["t"] = fc.ds.map(lambda x: (x.year - 2019) * 12 + x.month - 1)
    fc = fc.rename(columns={"unique_id": "s"})
    return fc

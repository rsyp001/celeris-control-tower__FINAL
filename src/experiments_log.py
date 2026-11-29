"""Append-only log of every experiment decision (data/clean/experiments_log.csv)."""
import json
from pathlib import Path
import pandas as pd

LOG = Path("data/clean/experiments_log.csv")


def log_row(phase, change, rec, decision, heldout=None, note=""):
    row = dict(phase=phase, change=change, baseline=rec["m2"], candidate=rec["m1"], paired_wape_diff=round(rec["diff"], 5),
               ci95_lo=round(rec["ci_lo"], 5), ci95_hi=round(rec["ci_hi"], 5), origin_wins=f'{rec["origin_wins_m1"]}/{rec["n_origins"]}',
               wape_candidate=round(rec["wape_m1"], 4), wape_baseline=round(rec["wape_m2"], 4),
               bias_candidate=round(rec["bias_m1"], 4), bias_baseline=round(rec["bias_m2"], 4),
               band_diffs=json.dumps({k: round(v, 4) for k, v in rec["bands"].items()}),
               heldout_diff=None if heldout is None else round(heldout, 5), decision=decision, note=note)
    df = pd.DataFrame([row])
    df.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return row

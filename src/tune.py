"""HYPER-PARAMETER TUNING WITHOUT LEAKAGE.

WHY validation origins 50 and 56 with targets limited to month <= 69: tuning data ends BEFORE the first reporting origin, so the final backtest cannot be
influenced by tuning. Optuna (TPE) searches the space; trial 0 is the hand-picked default so we can see if tuning really helps (it helped very little).
"""
import sys, json, time, warnings
import numpy as np
import optuna
from . import experiments as E

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
VAL_ORIGINS = (50, 56)     # targets limited to t <= 69  -> no overlap with reporting origins 69/75/81
T_LIMIT = 69


def val_sets(d):
    out = []
    for o in VAL_ORIGINS:
        X, P = E.cached_set(d, o, max_rows=200000)
        P = P[P.t <= T_LIMIT].reset_index(drop=True)
        out.append((X, P))
    return out


def objective_factory(name, sets):
    def obj(trial):
        if name == "lgb":
            p = dict(num_leaves=trial.suggest_int("num_leaves", 15, 127), learning_rate=trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
                     min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 20, 300), feature_fraction=trial.suggest_float("feature_fraction", 0.4, 1.0),
                     bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0), bagging_freq=1,
                     lambda_l1=trial.suggest_float("lambda_l1", 0, 10), lambda_l2=trial.suggest_float("lambda_l2", 0, 30),
                     max_bin=trial.suggest_categorical("max_bin", [63, 127, 255]), n_estimators=trial.suggest_int("n_estimators", 100, 450))
            fit = lambda X: E.fit_lgb(X, params=p)
        elif name == "xgb":
            p = dict(max_depth=trial.suggest_int("max_depth", 3, 10), eta=trial.suggest_float("eta", 0.03, 0.2, log=True),
                     subsample=trial.suggest_float("subsample", 0.5, 1.0), colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                     min_child_weight=trial.suggest_int("min_child_weight", 1, 60), reg_lambda=trial.suggest_float("reg_lambda", 0, 30),
                     reg_alpha=trial.suggest_float("reg_alpha", 0, 5), n_estimators=trial.suggest_int("n_estimators", 100, 450))
            fit = lambda X: E.fit_xgb(X, params=p)
        else:
            p = dict(depth=trial.suggest_int("depth", 4, 9), learning_rate=trial.suggest_float("learning_rate", 0.04, 0.15, log=True),
                     l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 20), iterations=trial.suggest_int("iterations", 150, 450))
            fit = lambda X: E.fit_cat(X, params=p, max_rows=100000)
        w = []
        for X, P in sets:
            pr = fit(X)(P) * P.scale.values
            w.append(E.wape(P.actual.values, pr))
        return float(np.mean(w))
    return obj


def main(name, n_trials, budget_s):
    d = E.load_data()
    sets = val_sets(d)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    # seed the search with the current hand-picked defaults as trial 0
    if name == "lgb":
        study.enqueue_trial(dict(num_leaves=48, learning_rate=0.08, min_data_in_leaf=60, feature_fraction=0.8, bagging_fraction=0.8,
                                 lambda_l1=0.0, lambda_l2=5.0, max_bin=63, n_estimators=200))
    t0 = time.time()
    study.optimize(objective_factory(name, sets), n_trials=n_trials, timeout=budget_s)
    best = dict(best_params=study.best_params, best_val_wape=study.best_value, default_val_wape=study.trials[0].value,
                n_trials=len(study.trials), seconds=round(time.time() - t0))
    json.dump(best, open(E.EXP / f"best_{name}.json", "w"), indent=2)
    study.trials_dataframe().to_csv(E.EXP / f"trials_{name}.csv", index=False)
    print(name, json.dumps(best), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

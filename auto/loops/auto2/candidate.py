"""AUTO2 start: NX3-HI as frozen (NX3's XGBoost news model; trade at confidence |e|/cut >= 1.5, 3 buys and 3
shorts a day). The harness trades score >= 1 / <= -1, so score = e / (1.5 * cut)."""

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Original input columns
_ORIG_INPUTS = [
    "n_articles", "lm_neg", "lm_pos", "lm_net", "fb_pos", "fb_neg", "fb_max_neg",
    "fb_max_pos", "fb_neu", "head_len", "f_earnings", "f_guidance",
    "f_analyst_up", "f_analyst_down", "f_offering", "f_merger", "f_fda",
    "f_contract", "f_legal", "f_bankruptcy", "f_dividend", "f_executive",
    "time_bucket", "novelty", "r1", "r5", "r20", "vol20", "log_dv",
    "log_px", "spy_r1", "spy_r5", "mins_open", "r_open", "r_react",
    "rv30", "spy_open",
]

# Engineered features that help capture the entry price jump and its non‑linear effects,
# plus volatility‑scaled returns and early‑day signals
_NEW_FEATURES = [
    "entry_gap",          # (entry / prev_ac) - 1
    "entry_gap_vol",      # entry_gap / vol20
    "entry_gap_sq",       # entry_gap squared
    "entry_gap_nov",      # entry_gap * novelty
    "novelty_sq",         # novelty squared
    "early_entry_gap",    # entry_gap weighted by early‑day flag
    "pre_open",           # binary flag: mins_open < 30
    "pre_open_gap",       # entry_gap * pre_open
    "r1_vol",             # r1 / vol20
    "r5_vol",             # r5 / vol20
    "r20_vol",            # r20 / vol20
]

# Full list of inputs used by the model
INPUTS = _ORIG_INPUTS + _NEW_FEATURES

# News‑only columns (zeroed for the placebo twin)
_NEWS_ORIG = _ORIG_INPUTS[:23]          # first 23 are news‑related in the original design
NEWS = _NEWS_ORIG + _NEW_FEATURES

# Baseline (placebo) columns – never include news features
BASE = [
    "r1", "r5", "r20", "vol20", "log_dv", "log_px",
    "spy_r1", "spy_r5", "mins_open", "r_open", "r_react",
    "rv30", "spy_open",
]

# More aggressive fire‑quantile and tighter bar for trade selection
FIRE_Q, Z_CLIP, HOLD_SCALE = 0.95, 6.0, 1.5 ** 0.5
BAR = 1.0  # tighter scaling for the final score


def _add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered entry‑gap, volatility‑scaled returns and early‑day features."""
    df = df.copy()
    # basic gap
    df["entry_gap"] = df["entry"] / df["prev_ac"] - 1.0
    # volatility‑scaled gap (protect against zero vol)
    df["entry_gap_vol"] = np.where(df["vol20"] > 0,
                                   df["entry_gap"] / df["vol20"],
                                   0.0)
    # non‑linear terms
    df["entry_gap_sq"] = df["entry_gap"] ** 2
    df["entry_gap_nov"] = df["entry_gap"] * df["novelty"]
    # additional engineered features
    df["novelty_sq"] = df["novelty"] ** 2
    # early‑day flag: treat news arriving within first 30 minutes as pre‑open
    early_flag = (df["mins_open"] < 30).astype(float)
    df["early_entry_gap"] = df["entry_gap"] * early_flag

    # explicit pre‑open flag and interaction
    df["pre_open"] = early_flag
    df["pre_open_gap"] = df["entry_gap"] * df["pre_open"]

    # volatility‑scaled returns (guard against zero vol)
    vol = df["vol20"].replace(0, np.nan)
    df["r1_vol"] = df["r1"] / vol
    df["r5_vol"] = df["r5"] / vol
    df["r20_vol"] = df["r20"] / vol
    df[["r1_vol", "r5_vol", "r20_vol"]] = df[["r1_vol", "r5_vol", "r20_vol"]].fillna(0.0)

    return df


def zlabel(f):
    v = f["vol20"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = f["mret"].to_numpy(float) / (v * HOLD_SCALE)
    z[~(v > 0)] = np.nan
    return np.clip(z, -Z_CLIP, Z_CLIP)


def no_news(X):
    X0 = X.copy()
    for i, k in enumerate(INPUTS):
        if k in NEWS:
            X0[:, i] = 0.0
    return X0


class NewsModel:
    """NX3's design: a baseline fitted on placebo (no‑news) events, a news model on real events' label minus the
    baseline; effect = news(x) - news(x with the news inputs at 0); fires at the training 90th percentile."""
    def __init__(self, train, learner):
        # augment training data with engineered features
        train = _add_engineered(train)

        z = zlabel(train)
        t = train.assign(z=z)[np.isfinite(z)]

        pl, re = t[t["kind"] == "placebo"], t[t["kind"] == "real"]
        # baseline model uses only BASE columns
        self.base = learner(pl[BASE].to_numpy(float), pl["z"].to_numpy(float))

        X_real = re[INPUTS].to_numpy(float)
        # train news model on residual (real label – baseline prediction)
        residual = re["z"].to_numpy(float) - self.base.predict(re[BASE].to_numpy(float))
        self.news = learner(X_real, residual)

        # cut is the FIRE_Q‑quantile of absolute effect on the training real set
        self.cut = float(np.quantile(np.abs(self.effect(X_real)), FIRE_Q))
        self.real_X = X_real

    def effect(self, X):
        """Predicted news effect for a set of rows (X must follow INPUTS order)."""
        return self.news.predict(X) - self.news.predict(no_news(X))


def xgb_learner(X, y):
    import xgboost as xgb
    return xgb.XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,          # finer granularity than the original 50
        objective="reg:pseudohubererror",
        huber_slope=1.0,
        tree_method="hist",
        random_state=20261024,
        n_jobs=4,
    ).fit(X, y)


def fit(train):
    """Fit the model on the supplied training DataFrame."""
    return NewsModel(train, xgb_learner)


def score(model, frame):
    """Return the scaled effect score for each row in *frame*."""
    frame = _add_engineered(frame)
    return model.effect(frame[INPUTS].to_numpy(float)) / (BAR * model.cut)

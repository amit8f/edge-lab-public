"""AUTO4 updated: added log_vol20, pre_open × entry_jump interaction, and asymmetric scaling thresholds."""
import numpy as np

# ----- Feature definitions -----
INPUTS = [
    "n_articles", "lm_neg", "lm_pos", "lm_net", "fb_pos", "fb_neg", "fb_max_neg", "fb_max_pos", "fb_neu",
    "head_len", "f_earnings", "f_guidance", "f_analyst_up", "f_analyst_down", "f_offering", "f_merger", "f_fda",
    "f_contract", "f_legal", "f_bankruptcy", "f_dividend", "f_executive", "time_bucket", "pre_open",
    "novelty", "r1", "r5",
    "r20", "vol20", "log_vol20", "log_dv", "log_px", "spy_r1", "spy_r5", "mins_open", "r_open", "r_react",
    "rv30", "spy_open",
    "entry_jump",          # gap between entry price and previous adjusted close
    "entry_jump_vol",      # gap scaled by 20‑day volatility
    "entry_jump_abs",      # absolute gap
    "entry_jump_vol_abs",  # absolute gap scaled by volatility
    "pre_open_entry_jump", # interaction of pre‑open flag with entry jump
    "neglect_interaction"  # r_react * r20 interaction for neglect effect
]
# News‑specific inputs (zeroed for the no‑news baseline)
NEWS = INPUTS[:23] + [
    "entry_jump", "entry_jump_vol", "entry_jump_abs", "entry_jump_vol_abs",
    "pre_open_entry_jump", "neglect_interaction"
]
# Baseline inputs (no news features, unchanged) – now include time‑of‑day signals
BASE = [
    "r1", "r5", "r20", "vol20", "log_vol20", "log_dv", "log_px", "spy_r1", "spy_r5",
    "mins_open", "r_open", "r_react", "rv30", "spy_open",
    "time_bucket", "novelty", "pre_open",
]

# Stricter firing threshold: only top 10% absolute effects trigger trades
FIRE_Q, Z_CLIP, HOLD_SCALE = 0.90, 3.0, 1.5 ** 0.5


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
        z = zlabel(train)
        t = train.assign(z=z)[np.isfinite(z)]
        pl, re = t[t["kind"] == "placebo"], t[t["kind"] == "real"]
        # baseline on placebo
        self.base = learner(pl[BASE].to_numpy(float), pl["z"].to_numpy(float))
        # news model on residuals
        X = re[INPUTS].to_numpy(float)
        residual = re["z"].to_numpy(float) - self.base.predict(re[BASE].to_numpy(float))
        self.news = learner(X, residual)

        # asymmetric scaling thresholds
        eff = self.effect(X)  # signed effects on training real data
        pos = eff[eff > 0]
        neg = -eff[eff < 0]   # absolute values of negative effects
        # fallback to 1.0 if no examples of a side (should not happen)
        self.pos_cut = float(np.quantile(np.abs(pos), FIRE_Q)) if pos.size else 1.0
        self.neg_cut = float(np.quantile(np.abs(neg), FIRE_Q)) if neg.size else 1.0

        self.real_X = X

    def effect(self, X):
        """Raw effect (signed) of news on a set of inputs."""
        return self.news.predict(X) - self.news.predict(no_news(X))

    def scaled_effect(self, X):
        """Scale positive and negative effects with separate thresholds."""
        raw = self.effect(X)
        # avoid division by zero
        pos_scale = self.pos_cut if self.pos_cut != 0 else 1.0
        neg_scale = self.neg_cut if self.neg_cut != 0 else 1.0
        return np.where(raw >= 0, raw / pos_scale, raw / neg_scale)


def lgbm_learner(X, y):
    import lightgbm as lgb
    return lgb.LGBMRegressor(
        n_estimators=800,
        num_leaves=31,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=50,
        objective="huber",
        alpha=1.0,
        random_state=20261024,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
        n_jobs=4,
    ).fit(X, y)


def _add_features(df):
    """Add derived features to dataframe."""
    df = df.copy()
    # entry jump relative to previous adjusted close
    df["entry_jump"] = df["entry"] / df["prev_ac"] - 1.0
    df["entry_jump_vol"] = df["entry_jump"] / (df["vol20"] + 1e-9)
    df["entry_jump_abs"] = np.abs(df["entry_jump"])
    df["entry_jump_vol_abs"] = np.abs(df["entry_jump_vol"])
    # Neglect interaction: big jumps after weak past 20 days perform best
    df["neglect_interaction"] = df["r_react"] * df["r20"]
    # Pre‑open flag: news released before market open (within first 30 minutes)
    df["pre_open"] = (df["mins_open"] < 30).astype(float)
    # Interaction of pre‑open with entry jump
    df["pre_open_entry_jump"] = df["pre_open"] * df["entry_jump"]
    # Log‑scaled volatility
    df["log_vol20"] = np.log1p(df["vol20"])
    return df


def fit(train):
    # add gap and interaction features used only by the news model
    train = _add_features(train)
    return NewsModel(train, lgbm_learner)


def score(model, frame):
    # compute the same derived features for scoring data
    frame = _add_features(frame)
    return model.scaled_effect(frame[INPUTS].to_numpy(float))

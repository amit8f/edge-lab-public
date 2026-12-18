import numpy as np

INPUTS = ["n_articles", "lm_neg", "lm_pos", "lm_net", "fb_pos", "fb_neg", "fb_max_neg", "fb_max_pos", "fb_neu",
          "head_len", "f_earnings", "f_guidance", "f_analyst_up", "f_analyst_down", "f_offering", "f_merger", "f_fda",
          "f_contract", "f_legal", "f_bankruptcy", "f_dividend", "f_executive", "time_bucket", "novelty", "r1", "r5",
          "r20", "vol20", "log_dv", "log_px", "spy_r1", "spy_r5", "mins_open", "r_open", "r_react", "rv30", "spy_open"]
INPUTS += ["jump", "jump_vol"]
NEWS = INPUTS[:23] + ["jump", "jump_vol"]
BASE = ["r1", "r5", "r20", "vol20", "log_dv", "log_px", "spy_r1", "spy_r5", "mins_open", "r_open", "r_react", "rv30",
        "spy_open"]
FIRE_Q, Z_CLIP, HOLD_SCALE = 0.90, 6.0, 1.5 ** 0.5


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


def add_features(f):
    f = f.copy()
    e, p, v = f["entry"].to_numpy(float), f["prev_ac"].to_numpy(float), f["vol20"].to_numpy(float)
    j = np.divide(e, p, out=np.ones_like(e), where=p != 0) - 1.0
    jv = np.divide(j, v, out=np.zeros_like(j), where=v > 0)
    j[~np.isfinite(j)], jv[~np.isfinite(jv)] = 0, 0
    f["jump"], f["jump_vol"] = j, jv
    return f


class NewsModel:
    def __init__(self, train, learner):
        z = zlabel(train)
        t = train.assign(z=z)[np.isfinite(z)]
        pl, re = t[t["kind"] == "placebo"], t[t["kind"] == "real"]
        self.base = learner(pl[BASE].to_numpy(float), pl["z"].to_numpy(float))
        X = re[INPUTS].to_numpy(float)
        self.news = learner(X, re["z"].to_numpy(float) - self.base.predict(re[BASE].to_numpy(float)))
        self.cut = float(np.quantile(np.abs(self.effect_raw(X)), FIRE_Q))
        self.real_X = X

    def effect_raw(self, X):
        return self.news.predict(X) - self.news.predict(no_news(X))


def xgb_learner(X, y):
    import xgboost as xgb
    return xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=50, objective="reg:pseudohubererror", huber_slope=1.0, tree_method="hist",
                            random_state=20261024, n_jobs=4).fit(X, y)


BAR = 1.5


def fit(train):
    return NewsModel(add_features(train), xgb_learner)


def score(model, frame):
    f = add_features(frame)
    X = f[INPUTS].to_numpy(float)
    s = model.effect_raw(X) / (BAR * model.cut)
    
    # Penalize intraday buys (-1 <= s < 0 or s > 0 with mins_open > 90) and earnings shorts
    mins = f["mins_open"].to_numpy(float)
    earn = f["f_earnings"].to_numpy(float)
    
    # Reduce buy score for midday/late news
    is_buy = s > 0
    intraday_buy = is_buy & (mins > 90)
    s = np.where(intraday_buy, s * 0.5, s)
    
    # Reduce short score for earnings news
    is_short = s < 0
    earnings_short = is_short & (earn > 0)
    s = np.where(earnings_short, s * 0.5, s)
    
    return s

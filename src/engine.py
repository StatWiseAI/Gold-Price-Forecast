# ============================================================
# engine.py — gold price data prep, features, forecast
# ============================================================
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

CANON = {"data": "date", "ultimo": "close", "abertura": "open", "maxima": "high",
         "minima": "low", "vol": "volume", "var%": "change_pct",
         "date": "date", "close": "close", "adj close": "close"}


class DataError(ValueError):
    pass


def read_any(file_obj, name):
    if str(name).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(file_obj)
    return pd.read_csv(file_obj)


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    import unicodedata
    ren = {}
    for c in df.columns:
        cl = unicodedata.normalize("NFKD", str(c)).encode("ascii", "ignore").decode()
        cl = re.sub(r"[\s_]+", "", cl).lower()
        if cl in CANON:
            ren[c] = CANON[cl]
    df = df.rename(columns=ren)
    if "date" not in df.columns or "close" not in df.columns:
        raise DataError("Need at least a date column and a close price column "
                        "(the example file uses Brazilian headers: Data/Último — they are mapped automatically).")
    if "high" not in df.columns and "close" in df.columns:
        df["high"] = df["close"]
    if "low" not in df.columns and "close" in df.columns:
        df["low"] = df["close"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed", dayfirst=True)
    if df["date"].isna().all():
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    for c in ("close", "open", "high", "low", "volume", "change_pct"):
        if c in df.columns:
            v = df[c]
            if v.dtype == object:
                v = v.astype(str).str.replace("%", "", regex=False).str.replace(",", ".", regex=False)
                v = v.replace({"nan": None, "": None})
            df[c] = pd.to_numeric(v, errors="coerce")
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    if len(df) < 200:
        raise DataError(f"At least ~200 daily rows are needed for a reliable forecast (found {len(df)}).")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["return"] = out["close"].pct_change()
    for lag in (1, 5, 21, 63):
        out[f"lag_{lag}"] = out["close"].shift(lag)
        out[f"ret_lag_{lag}"] = out["return"].shift(lag)
    out["ma21"] = out["close"].rolling(21).mean()
    out["vol21"] = out["return"].rolling(21).std() * np.sqrt(252)
    out["month"] = out["date"].dt.month
    out["dow"] = out["date"].dt.dayofweek
    return out


FEATURES = ["lag_1", "lag_5", "lag_21", "lag_63", "ret_lag_1", "ret_lag_5", "ret_lag_21",
            "ret_lag_63", "ma21", "vol21", "month", "dow"]


def train(df: pd.DataFrame):
    d = add_features(df).dropna(subset=FEATURES)
    X, y = d[FEATURES], np.log(d["close"] / d["close"].shift(1)).fillna(0)  # predict next-day log return
    cut = int(len(d) * 0.8)
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=42, n_jobs=-1)
    rf.fit(X[:cut], y[:cut])
    pred = rf.predict(X[cut:])
    return {
        "model": rf,
        "r2": r2_score(y[cut:], pred),
        "mae": mean_absolute_error(y[cut:], pred),
        "directional": float(((pred >= 0) == (y[cut:].to_numpy() >= 0)).mean()),
        "resid_std": float((y[cut:] - pred).std()),
        "importance": pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False),
        "n_train": cut, "n_test": len(d) - cut,
    }


def forecast(df: pd.DataFrame, model, horizon: int = 90, resid_std: float = 0.01):
    """Recursive 90-trading-day forecast from the last known close."""
    hist = df.copy()
    fdates = pd.bdate_range(hist["date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon)
    closes, lowers, uppers = [], [], []
    last_close = float(hist["close"].iloc[-1])
    cum_lo, cum_hi = 0.0, 0.0
    for i, d in enumerate(fdates):
        row = add_features(hist).iloc[-1]
        step_ret = float(model.predict(pd.DataFrame([row[FEATURES]]))[0])
        new_close = last_close * np.exp(step_ret)
        hist = pd.concat([hist, pd.DataFrame({"date": [d], "close": [new_close],
                                              "open": [new_close], "high": [new_close],
                                              "low": [new_close]})], ignore_index=True)
        cum_lo += step_ret - 1.96 * resid_std
        cum_hi += step_ret + 1.96 * resid_std
        closes.append(new_close)
        lowers.append(last_close * np.exp(cum_lo))
        uppers.append(last_close * np.exp(cum_hi))
        last_close = new_close
    return pd.DataFrame({"date": fdates, "close": closes, "lower": lowers, "upper": uppers})


def yearly_returns(df: pd.DataFrame) -> pd.Series:
    y = df.set_index("date")["close"].resample("YE").last()
    return (y.pct_change() * 100).dropna().round(1)

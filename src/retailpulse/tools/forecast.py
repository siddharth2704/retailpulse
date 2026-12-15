"""Daily demand forecasting with backtest-based model selection.

Two candidates are compared on a holdout of the most recent days:
  * seasonal naive (repeat the last observed week) - the baseline to beat
  * Holt-Winters exponential smoothing (damped additive trend, weekly season)
The winner by WAPE is refit on the full history and used for the forecast.
The band is approximate: +/- 1.96 x the std of the winner's holdout errors.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

SEASON = 7


def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    denom = np.abs(actual).sum()
    return float(np.abs(actual - pred).sum() / denom) if denom else float("nan")


def seasonal_naive(train: pd.Series, horizon: int) -> np.ndarray:
    last = train.to_numpy()[-SEASON:]
    return np.resize(last, horizon)


def holt_winters(train: pd.Series, horizon: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            train.astype(float), trend="add", damped_trend=True, seasonal="add",
            seasonal_periods=SEASON, initialization_method="estimated",
        ).fit(optimized=True)
    return np.asarray(model.forecast(horizon), dtype=float)


@dataclass
class ForecastResult:
    model: str
    holdout_days: int
    wape_holt_winters: float
    wape_seasonal_naive: float
    history_last_28: float
    forecast_total: float
    forecast: list[dict]

    def summary(self) -> str:
        better = "beats" if self.model == "holt_winters" else "did not beat"
        return (
            f"Model chosen: {self.model} (Holt-Winters {better} the seasonal-naive baseline on a "
            f"{self.holdout_days}-day holdout; WAPE {self.wape_holt_winters:.1%} vs "
            f"{self.wape_seasonal_naive:.1%}). Forecast total over {len(self.forecast)} days: "
            f"{self.forecast_total:,.0f} (last 28 days actual: {self.history_last_28:,.0f})."
        )

    def to_dict(self) -> dict:
        return asdict(self)


def forecast_daily(series: pd.Series, horizon: int, holdout: int = 28) -> ForecastResult:
    """series: daily values indexed by date, no gaps."""
    s = series.asfreq("D").fillna(0.0)
    if len(s) < holdout + 4 * SEASON:
        raise ValueError(f"Need at least {holdout + 4 * SEASON} days of history, got {len(s)}.")
    train, test = s.iloc[:-holdout], s.iloc[-holdout:]
    preds = {"holt_winters": holt_winters(train, holdout), "seasonal_naive": seasonal_naive(train, holdout)}
    scores = {k: wape(test.to_numpy(), v) for k, v in preds.items()}
    best = min(scores, key=lambda k: scores[k])

    resid_sd = float(np.std(test.to_numpy() - preds[best]))
    fut = holt_winters(s, horizon) if best == "holt_winters" else seasonal_naive(s, horizon)
    fut = np.clip(fut, 0, None)
    idx = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    rows = [
        {"date": d.date().isoformat(), "value": round(float(v), 1),
         "lower": round(max(0.0, float(v) - 1.96 * resid_sd), 1), "upper": round(float(v) + 1.96 * resid_sd, 1)}
        for d, v in zip(idx, fut, strict=False)
    ]
    return ForecastResult(
        model=best, holdout_days=holdout,
        wape_holt_winters=round(scores["holt_winters"], 4),
        wape_seasonal_naive=round(scores["seasonal_naive"], 4),
        history_last_28=round(float(s.iloc[-28:].sum()), 1),
        forecast_total=round(float(fut.sum()), 1),
        forecast=rows,
    )

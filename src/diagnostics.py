"""Métricas de previsão temporal e análise formal de resíduos macroeconômicos.

Implementa:
- Métricas: MAE, RMSE, MAPE (%) e sMAPE (%);
- Testes formais de resíduos: Ljung-Box (autocorrelação), ARCH-LM (heterocedasticidade),
  Jarque-Bera e Shapiro-Wilk (normalidade), ACF/PACF e detecção de choques/outliers.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, pacf


def evaluate_forecast_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Calcula MAE, RMSE, MAPE (%) e sMAPE (%) para previsões fora da amostra."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yt - yp
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom_mape = np.where(np.abs(yt) > 1e-9, np.abs(yt), np.nan)
    mape = float(np.nanmean(abs_err / denom_mape) * 100.0)
    denom_smape = np.clip(np.abs(yt) + np.abs(yp), 1e-9, None)
    smape = float(np.mean(2.0 * abs_err / denom_smape) * 100.0)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 2),
        "smape_pct": round(smape, 2),
    }


def analyze_residuals(
    dates: pd.Series | np.ndarray,
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    lb_lags: tuple[int, ...] = (6, 12),
    top_n_shocks: int = 8,
) -> dict[str, Any]:
    """Executa bateria completa de diagnóstico de resíduos e identifica maiores choques."""
    dt = pd.to_datetime(dates)
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    resid = yt - yp
    n = len(resid)

    mean_err = float(np.mean(resid))
    std_err = float(np.std(resid, ddof=1)) if n > 1 else 0.0
    z_scores = (resid - mean_err) / max(std_err, 1e-9)

    # Ljung-Box para autocorrelação residual (H0: ruído branco / sem autocorrelação)
    valid_lags = [lag for lag in lb_lags if lag < max(2, n - 2)]
    lb_results: dict[str, dict[str, float]] = {}
    if valid_lags:
        lb_df = acorr_ljungbox(resid, lags=valid_lags, return_df=True)
        for lag in valid_lags:
            lb_results[f"lag_{lag}"] = {
                "stat": round(float(lb_df.loc[lag, "lb_stat"]), 4),
                "p_valor": round(float(lb_df.loc[lag, "lb_pvalue"]), 4),
                "ruido_branco_5pct": bool(lb_df.loc[lag, "lb_pvalue"] >= 0.05),
            }

    # Teste ARCH-LM para heterocedasticidade condicional (H0: homocedasticidade)
    arch_lags = min(6, max(1, n // 5))
    arch_stat, arch_p = np.nan, np.nan
    if n >= 15:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arch_stat, arch_p, _, _ = het_arch(resid, nlags=arch_lags)

    # Normalidade (Jarque-Bera e Shapiro-Wilk)
    jb_stat, jb_p = stats.jarque_bera(resid) if n >= 5 else (np.nan, np.nan)
    sw_stat, sw_p = stats.shapiro(resid[:5000]) if n >= 3 else (np.nan, np.nan)

    # ACF e PACF para gráficos de diagnóstico
    nlags_plot = min(18, max(2, (n // 2) - 2))
    acf_vals = acf(resid, nlags=nlags_plot, fft=True) if n >= 8 else np.array([1.0])
    pacf_vals = pacf(resid, nlags=nlags_plot, method="ywm") if n >= 8 else np.array([1.0])

    resid_df = pd.DataFrame(
        {
            "data": dt,
            "ano_mes": pd.Series(dt).dt.strftime("%Y-%m").values,
            "y_real": yt,
            "y_previsto": yp,
            "residuo": resid,
            "abs_residuo": np.abs(resid),
            "z_score": z_scores,
        }
    )
    top_shocks = (
        resid_df.sort_values("abs_residuo", ascending=False)
        .head(top_n_shocks)
        .reset_index(drop=True)
    )

    return {
        "n_obs": int(n),
        "media_residuo_vies": round(mean_err, 4),
        "desvio_padrao": round(std_err, 4),
        "assimetria": round(float(stats.skew(resid)), 4) if n >= 3 else np.nan,
        "curtose_excesso": round(float(stats.kurtosis(resid)), 4) if n >= 4 else np.nan,
        "ljung_box": lb_results,
        "arch_lm": {
            "lags": int(arch_lags),
            "stat": round(float(arch_stat), 4) if not np.isnan(arch_stat) else None,
            "p_valor": round(float(arch_p), 4) if not np.isnan(arch_p) else None,
            "homocedastico_5pct": bool(arch_p >= 0.05) if not np.isnan(arch_p) else None,
        },
        "jarque_bera": {
            "stat": round(float(jb_stat), 4) if not np.isnan(jb_stat) else None,
            "p_valor": round(float(jb_p), 4) if not np.isnan(jb_p) else None,
        },
        "shapiro_wilk": {
            "stat": round(float(sw_stat), 4) if not np.isnan(sw_stat) else None,
            "p_valor": round(float(sw_p), 4) if not np.isnan(sw_p) else None,
            "normal_5pct": bool(sw_p >= 0.05) if not np.isnan(sw_p) else None,
        },
        "acf": acf_vals.tolist(),
        "pacf": pacf_vals.tolist(),
        "resid_df": resid_df,
        "top_shocks": top_shocks,
    }

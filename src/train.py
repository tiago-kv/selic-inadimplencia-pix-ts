"""Treinamento, validação temporal (expanding window + holdout) e comparação de modelos.

Compara 4 famílias de modelos sob validação estritamente causal (zero data leakage):
1. Baseline: Seasonal Naive (y_{t} = y_{t-12})
2. Econométrico: SARIMAX (com exógenas defasadas em >=12m para inadimplência; tendência+sazonalidade no Pix)
3. Estrutural Aditivo: Prophet (com fallback automático para ETS/Holt-Winters se CmdStan indisponível)
4. Machine Learning Temporal: LightGBM recursivo multi-step (prevendo 1ª diferença para extrapolar tendência)

Avalia duas tarefas reais:
- Tarefa A: Inadimplência PF (BCB 21084) com exógenas macroeconômicas (Selic, Juro Real, Desocupação)
- Tarefa B: Volume de transações do Pix (bilhões/mês) e Valor financeiro (R$ trilhões/mês)

Uso:
    python -m src.train
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import (
    MACRO_PROCESSED_CSV,
    METRICS_JSON_PATH,
    PIX_PROCESSED_CSV,
    PROJECT_ROOT,
    REPORTS_DIR,
    TEST_HORIZON_MONTHS,
)
from src.diagnostics import analyze_residuals, evaluate_forecast_metrics

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)


def _check_prophet_available() -> bool:
    try:
        from prophet import Prophet  # noqa: F401

        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Modelos individuais (todos estritamente causais para horizonte h passos)
# ---------------------------------------------------------------------------


def forecast_seasonal_naive(y_train: np.ndarray, horizon: int, season_len: int = 12) -> np.ndarray:
    """Baseline sazonal ingênuo: repete os últimos `season_len` meses observados no treino."""
    y = np.asarray(y_train, dtype=np.float64)
    if len(y) < season_len:
        return np.repeat(y[-1], horizon)
    tail = y[-season_len:]
    reps = int(np.ceil(horizon / season_len))
    return np.tile(tail, reps)[:horizon]


def forecast_sarimax(
    y_train: np.ndarray,
    horizon: int,
    exog_train: np.ndarray | None = None,
    exog_future: np.ndarray | None = None,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 12),
    trend: str | None = None,
) -> tuple[np.ndarray, Any]:
    """Ajusta SARIMAX no treino e prevê h meses à frente (retornando previsão e objeto ajustado)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            endog=np.asarray(y_train, dtype=np.float64),
            exog=exog_train,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False, maxiter=200)
        preds = np.asarray(fitted.forecast(steps=horizon, exog=exog_future), dtype=np.float64)
    return preds, fitted


def forecast_prophet_or_ets(
    dates_train: pd.Series,
    y_train: np.ndarray,
    dates_future: pd.Series,
    exog_train_df: pd.DataFrame | None = None,
    exog_future_df: pd.DataFrame | None = None,
    seasonality_mode: str = "additive",
    changepoint_prior_scale: float = 0.08,
    use_prophet: bool = True,
) -> tuple[np.ndarray, str]:
    """Prevê via Prophet (com regressores defasados se informados), com fallback seguro para ETS."""
    if use_prophet and _check_prophet_available():
        try:
            from prophet import Prophet

            train_p = pd.DataFrame(
                {"ds": pd.to_datetime(dates_train).values, "y": np.asarray(y_train, dtype=np.float64)}
            )
            fut_p = pd.DataFrame({"ds": pd.to_datetime(dates_future).values})

            m = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                seasonality_mode=seasonality_mode,
                changepoint_prior_scale=changepoint_prior_scale,
            )
            if exog_train_df is not None and exog_future_df is not None:
                for col in exog_train_df.columns:
                    train_p[col] = exog_train_df[col].to_numpy(dtype=np.float64)
                    fut_p[col] = exog_future_df[col].to_numpy(dtype=np.float64)
                    m.add_regressor(col)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(train_p)
                fc = m.predict(fut_p)
            return fc["yhat"].to_numpy(dtype=np.float64), "prophet"
        except Exception:
            pass

    # Fallback estatístico robusto: ETS / Holt-Winters amortecido
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        seas_mode = "mul" if seasonality_mode == "multiplicative" and np.all(y_train > 0) else "add"
        ets = ExponentialSmoothing(
            np.asarray(y_train, dtype=np.float64),
            trend="add",
            damped_trend=(seasonality_mode == "additive"),
            seasonal=seas_mode,
            seasonal_periods=12,
        ).fit(optimized=True)
        preds = np.asarray(ets.forecast(len(dates_future)), dtype=np.float64)
    return preds, "ets_holt_winters"


def forecast_lightgbm_recursive(
    dates_train: pd.Series,
    y_train: np.ndarray,
    dates_future: pd.Series,
    exog_train_df: pd.DataFrame | None = None,
    exog_future_df: pd.DataFrame | None = None,
    predict_diff: bool = True,
    lags: tuple[int, ...] = (1, 2, 3, 6, 12),
) -> np.ndarray:
    """LightGBM temporal estritamente causal com previsão multi-step recursiva.

    Quando ``predict_diff=True``, prevê a 1ª diferença Δy_t e reconstrói
    ``y_hat[t] = y_hat[t-1] + d_hat[t]``, resolvendo a limitação clássica de
    árvores em extrapolar tendências crescentes (ex.: volume do Pix).
    """
    y_hist = list(np.asarray(y_train, dtype=np.float64))
    dt_train = pd.to_datetime(dates_train).reset_index(drop=True)
    dt_future = pd.to_datetime(dates_future).reset_index(drop=True)
    max_lag = max(lags)

    def _build_row(t_idx: int, dt_val: pd.Timestamp, history: list[float], exog_row: np.ndarray | None) -> list[float]:
        mes = float(dt_val.month)
        feats: list[float] = [
            np.sin(2.0 * np.pi * mes / 12.0),
            np.cos(2.0 * np.pi * mes / 12.0),
            1.0 if int(dt_val.month) == 12 else 0.0,
        ]
        # Lags de variação recente e nível passado (100% causal: só usa índices < t_idx)
        for lag in lags:
            feats.append(history[t_idx - lag])
        feats.append(float(np.mean(history[t_idx - 3 : t_idx])))
        feats.append(float(np.mean(history[t_idx - 6 : t_idx])))
        feats.append(history[t_idx - 1] - history[t_idx - 2])
        feats.append(history[t_idx - 1] - history[t_idx - 4])
        if exog_row is not None:
            feats.extend(exog_row.tolist())
        return feats

    X_rows: list[list[float]] = []
    y_targets: list[float] = []
    exog_tr_arr = exog_train_df.to_numpy(dtype=np.float64) if exog_train_df is not None else None
    exog_fu_arr = exog_future_df.to_numpy(dtype=np.float64) if exog_future_df is not None else None

    for t in range(max_lag, len(y_hist)):
        ex_r = exog_tr_arr[t] if exog_tr_arr is not None else None
        X_rows.append(_build_row(t, dt_train.iloc[t], y_hist, ex_r))
        target_val = (y_hist[t] - y_hist[t - 1]) if predict_diff else y_hist[t]
        y_targets.append(float(target_val))

    X_tr = np.asarray(X_rows, dtype=np.float64)
    y_tr = np.asarray(y_targets, dtype=np.float64)

    model = LGBMRegressor(
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=max(4, len(X_tr) // 18),
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)

    # Previsão recursiva passo a passo (alimenta apenas suas próprias previsões no histórico)
    preds: list[float] = []
    for h in range(len(dt_future)):
        t_cur = len(y_hist)
        ex_r = exog_fu_arr[h] if exog_fu_arr is not None else None
        row = np.asarray([_build_row(t_cur, dt_future.iloc[h], y_hist, ex_r)], dtype=np.float64)
        pred_step = float(model.predict(row)[0])
        next_level = (y_hist[-1] + pred_step) if predict_diff else pred_step
        y_hist.append(next_level)
        preds.append(next_level)

    return np.asarray(preds, dtype=np.float64)


# ---------------------------------------------------------------------------
# Validação Expanding-Window (TimeSeriesSplit) + Holdout Final
# ---------------------------------------------------------------------------


def _build_macro_exog_lag12(macro_df: pd.DataFrame) -> pd.DataFrame:
    """Cria exógenas defasadas em 12 meses (100% conhecidas na origem para horizonte <= 12m)."""
    df = macro_df.copy()
    df["selic_lag12"] = df["selic_aa"].shift(12)
    df["juro_real_lag12"] = df["juro_real_aa"].shift(12)
    df["desocupacao_lag12"] = df["desocupacao_pct"].shift(12)
    return df.dropna(subset=["selic_lag12", "juro_real_lag12", "desocupacao_lag12"]).reset_index(drop=True)


def run_benchmark_for_series(
    df: pd.DataFrame,
    target_col: str,
    exog_cols: list[str] | None,
    horizon: int = TEST_HORIZON_MONTHS,
    cv_folds: int = 4,
    cv_horizon: int = 6,
    sarimax_order: tuple[int, int, int] = (1, 1, 1),
    sarimax_seasonal: tuple[int, int, int, int] = (1, 0, 0, 12),
    sarimax_trend: str | None = None,
    prophet_seasonality_mode: str = "additive",
    prophet_cps: float = 0.08,
    use_prophet: bool = True,
) -> dict[str, Any]:
    """Executa expanding-window CV + avaliação holdout final para os 4 modelos em uma série."""
    n = len(df)
    train_df = df.iloc[:-horizon].copy().reset_index(drop=True)
    test_df = df.iloc[-horizon:].copy().reset_index(drop=True)

    # 1. Expanding-Window Cross-Validation estritamente dentro do conjunto de treino
    cv_scores: dict[str, list[float]] = {
        "seasonal_naive": [],
        "sarimax": [],
        "prophet_or_ets": [],
        "lightgbm_ts": [],
    }
    n_tr = len(train_df)
    min_train_len = max(30, n_tr - cv_folds * cv_horizon)
    fold_origins = [
        min_train_len + f * cv_horizon
        for f in range(cv_folds)
        if (min_train_len + (f + 1) * cv_horizon) <= n_tr
    ]

    for origin in fold_origins:
        f_tr = train_df.iloc[:origin]
        f_va = train_df.iloc[origin : origin + cv_horizon]
        y_f_tr = f_tr[target_col].to_numpy(dtype=np.float64)
        y_f_va = f_va[target_col].to_numpy(dtype=np.float64)
        ex_f_tr = f_tr[exog_cols] if exog_cols else None
        ex_f_va = f_va[exog_cols] if exog_cols else None

        p_naive = forecast_seasonal_naive(y_f_tr, cv_horizon)
        p_sar, _ = forecast_sarimax(
            y_f_tr,
            cv_horizon,
            exog_train=ex_f_tr.to_numpy(dtype=np.float64) if ex_f_tr is not None else None,
            exog_future=ex_f_va.to_numpy(dtype=np.float64) if ex_f_va is not None else None,
            order=sarimax_order,
            seasonal_order=sarimax_seasonal,
            trend=sarimax_trend,
        )
        p_pro, _ = forecast_prophet_or_ets(
            f_tr["data"],
            y_f_tr,
            f_va["data"],
            exog_train_df=ex_f_tr,
            exog_future_df=ex_f_va,
            seasonality_mode=prophet_seasonality_mode,
            changepoint_prior_scale=prophet_cps,
            use_prophet=use_prophet,
        )
        p_lgb = forecast_lightgbm_recursive(
            f_tr["data"],
            y_f_tr,
            f_va["data"],
            exog_train_df=ex_f_tr,
            exog_future_df=ex_f_va,
            predict_diff=True,
        )

        cv_scores["seasonal_naive"].append(evaluate_forecast_metrics(y_f_va, p_naive)["rmse"])
        cv_scores["sarimax"].append(evaluate_forecast_metrics(y_f_va, p_sar)["rmse"])
        cv_scores["prophet_or_ets"].append(evaluate_forecast_metrics(y_f_va, p_pro)["rmse"])
        cv_scores["lightgbm_ts"].append(evaluate_forecast_metrics(y_f_va, p_lgb)["rmse"])

    # 2. Ajuste final no treino completo e previsão no holdout de 12 meses intocado
    y_train = train_df[target_col].to_numpy(dtype=np.float64)
    y_test = test_df[target_col].to_numpy(dtype=np.float64)
    ex_tr_df = train_df[exog_cols] if exog_cols else None
    ex_te_df = test_df[exog_cols] if exog_cols else None

    pred_naive = forecast_seasonal_naive(y_train, horizon)
    pred_sarimax, sarimax_fit = forecast_sarimax(
        y_train,
        horizon,
        exog_train=ex_tr_df.to_numpy(dtype=np.float64) if ex_tr_df is not None else None,
        exog_future=ex_te_df.to_numpy(dtype=np.float64) if ex_te_df is not None else None,
        order=sarimax_order,
        seasonal_order=sarimax_seasonal,
        trend=sarimax_trend,
    )
    pred_prophet, prophet_label = forecast_prophet_or_ets(
        train_df["data"],
        y_train,
        test_df["data"],
        exog_train_df=ex_tr_df,
        exog_future_df=ex_te_df,
        seasonality_mode=prophet_seasonality_mode,
        changepoint_prior_scale=prophet_cps,
        use_prophet=use_prophet,
    )
    pred_lgb = forecast_lightgbm_recursive(
        train_df["data"],
        y_train,
        test_df["data"],
        exog_train_df=ex_tr_df,
        exog_future_df=ex_te_df,
        predict_diff=True,
    )

    preds_map = {
        "seasonal_naive": pred_naive,
        "sarimax": pred_sarimax,
        prophet_label: pred_prophet,
        "lightgbm_ts": pred_lgb,
    }
    cv_key_map = {
        "seasonal_naive": "seasonal_naive",
        "sarimax": "sarimax",
        prophet_label: "prophet_or_ets",
        "lightgbm_ts": "lightgbm_ts",
    }

    rows: list[dict[str, Any]] = []
    for name, pred in preds_map.items():
        m = evaluate_forecast_metrics(y_test, pred)
        cv_list = cv_scores[cv_key_map[name]]
        rows.append(
            {
                "modelo": name,
                "cv_rmse_medio": round(float(np.mean(cv_list)), 4) if cv_list else None,
                "holdout_mae": m["mae"],
                "holdout_rmse": m["rmse"],
                "holdout_mape_pct": m["mape_pct"],
                "holdout_smape_pct": m["smape_pct"],
            }
        )

    results_df = pd.DataFrame(rows).sort_values("holdout_rmse").reset_index(drop=True)
    champion = str(results_df.iloc[0]["modelo"])

    # Diagnóstico de resíduos:
    # - In-sample 1-step-ahead do SARIMAX (após burn-in de 14 meses) para mapear choques históricos;
    # - Out-of-sample (holdout 12 meses) do modelo campeão.
    burn_in = min(14, max(2, len(train_df) // 5))
    insample_pred = np.asarray(sarimax_fit.fittedvalues, dtype=np.float64)[burn_in:]
    insample_diag = analyze_residuals(
        train_df["data"].iloc[burn_in:],
        y_train[burn_in:],
        insample_pred,
        lb_lags=(6, 12),
        top_n_shocks=8,
    )
    holdout_diag = analyze_residuals(
        test_df["data"],
        y_test,
        preds_map[champion],
        lb_lags=(4, 6),
        top_n_shocks=5,
    )

    forecast_df = pd.DataFrame(
        {
            "data": test_df["data"],
            "ano_mes": test_df["ano_mes"],
            "y_real": y_test,
            **{f"pred_{k}": v for k, v in preds_map.items()},
        }
    )

    return {
        "target": target_col,
        "train_period": f"{train_df['ano_mes'].iloc[0]} -> {train_df['ano_mes'].iloc[-1]}",
        "test_period": f"{test_df['ano_mes'].iloc[0]} -> {test_df['ano_mes'].iloc[-1]}",
        "train_n": int(len(train_df)),
        "test_n": int(len(test_df)),
        "cv_folds_executados": int(len(fold_origins)),
        "champion_model": champion,
        "results_df": results_df,
        "forecast_df": forecast_df,
        "train_df": train_df,
        "test_df": test_df,
        "insample_sarimax_diagnostics": insample_diag,
        "holdout_champion_diagnostics": holdout_diag,
    }


def run_all_benchmarks(
    macro_csv: Path = MACRO_PROCESSED_CSV,
    pix_csv: Path = PIX_PROCESSED_CSV,
    metrics_out_path: Path = METRICS_JSON_PATH,
    horizon: int = TEST_HORIZON_MONTHS,
    use_prophet: bool = True,
) -> dict[str, Any]:
    """Executa os benchmarks completos para Inadimplência PF, Inadimplência PJ e Pix (Qtd + Valor)."""
    macro_raw = pd.read_csv(macro_csv, parse_dates=["data"]).sort_values("data").reset_index(drop=True)
    pix_df = pd.read_csv(pix_csv, parse_dates=["data"]).sort_values("data").reset_index(drop=True)

    macro_model_df = _build_macro_exog_lag12(macro_raw)
    exog_cols = ["selic_lag12", "juro_real_lag12", "desocupacao_lag12"]

    pf_res = run_benchmark_for_series(
        macro_model_df,
        target_col="inadimplencia_pf",
        exog_cols=exog_cols,
        horizon=horizon,
        cv_folds=4,
        cv_horizon=6,
        sarimax_order=(1, 1, 1),
        sarimax_seasonal=(1, 0, 0, 12),
        prophet_seasonality_mode="additive",
        prophet_cps=0.05,
        use_prophet=use_prophet,
    )

    pj_res = run_benchmark_for_series(
        macro_model_df,
        target_col="inadimplencia_pj",
        exog_cols=exog_cols,
        horizon=horizon,
        cv_folds=4,
        cv_horizon=6,
        sarimax_order=(1, 1, 1),
        sarimax_seasonal=(1, 0, 0, 12),
        prophet_seasonality_mode="additive",
        prophet_cps=0.05,
        use_prophet=use_prophet,
    )

    pix_qtd_res = run_benchmark_for_series(
        pix_df,
        target_col="pix_qtd_bilhoes",
        exog_cols=None,
        horizon=horizon,
        cv_folds=3,
        cv_horizon=6,
        sarimax_order=(1, 1, 1),
        sarimax_seasonal=(0, 1, 1, 12),
        sarimax_trend="c",
        prophet_seasonality_mode="multiplicative",
        prophet_cps=0.15,
        use_prophet=use_prophet,
    )

    pix_val_res = run_benchmark_for_series(
        pix_df,
        target_col="pix_valor_trilhoes",
        exog_cols=None,
        horizon=horizon,
        cv_folds=3,
        cv_horizon=6,
        sarimax_order=(1, 1, 1),
        sarimax_seasonal=(0, 1, 1, 12),
        sarimax_trend="c",
        prophet_seasonality_mode="multiplicative",
        prophet_cps=0.15,
        use_prophet=use_prophet,
    )

    def _serialize_task(res: dict[str, Any]) -> dict[str, Any]:
        ins = res["insample_sarimax_diagnostics"]
        hld = res["holdout_champion_diagnostics"]
        return {
            "target": res["target"],
            "train_period": res["train_period"],
            "test_period": res["test_period"],
            "train_n": res["train_n"],
            "test_n": res["test_n"],
            "cv_folds": res["cv_folds_executados"],
            "champion_model": res["champion_model"],
            "model_comparison": res["results_df"].to_dict(orient="records"),
            "insample_sarimax_diagnostics": {
                "n_obs": ins["n_obs"],
                "media_residuo_vies": ins["media_residuo_vies"],
                "desvio_padrao": ins["desvio_padrao"],
                "ljung_box": ins["ljung_box"],
                "arch_lm": ins["arch_lm"],
                "jarque_bera": ins["jarque_bera"],
                "shapiro_wilk": ins["shapiro_wilk"],
                "top_shocks": ins["top_shocks"][
                    ["ano_mes", "y_real", "y_previsto", "residuo", "z_score"]
                ].round(4).to_dict(orient="records"),
            },
            "holdout_champion_diagnostics": {
                "n_obs": hld["n_obs"],
                "media_residuo_vies": hld["media_residuo_vies"],
                "desvio_padrao": hld["desvio_padrao"],
                "ljung_box": hld["ljung_box"],
            },
        }

    payload = {
        "inadimplencia_pf": _serialize_task(pf_res),
        "inadimplencia_pj": _serialize_task(pj_res),
        "pix_qtd_bilhoes": _serialize_task(pix_qtd_res),
        "pix_valor_trilhoes": _serialize_task(pix_val_res),
    }

    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return {
        "payload": payload,
        "inadimplencia_pf": pf_res,
        "inadimplencia_pj": pj_res,
        "pix_qtd_bilhoes": pix_qtd_res,
        "pix_valor_trilhoes": pix_val_res,
    }


if __name__ == "__main__":
    out = run_all_benchmarks()
    for key in ("inadimplencia_pf", "inadimplencia_pj", "pix_qtd_bilhoes", "pix_valor_trilhoes"):
        r = out[key]
        print(f"\n=== {key.upper()} ({r['test_period']}) | Campeão: {r['champion_model']} ===")
        print(r["results_df"].to_string(index=False))
    print(f"\nMétricas salvas em: {METRICS_JSON_PATH.relative_to(PROJECT_ROOT).as_posix()}")

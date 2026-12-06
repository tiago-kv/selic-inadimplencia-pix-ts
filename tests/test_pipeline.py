"""Testes automatizados do pipeline temporal (sem acesso a APIs externas).

Valida com séries sintéticas leves:
1. Portabilidade estrita (nenhum caminho absoluto C:\\Users ou segredo hardcoded em src/);
2. Engenharia de features macro (equação de Fisher, alinhamento mensal, metadados JSON);
3. Estacionariedade (ADF/KPSS) e recuperação de lag sintético exato via CCF;
4. Garantia estrita contra data leakage temporal em features causais;
5. Benchmark completo (Seasonal Naive, SARIMAX, ETS/Prophet e LightGBM recursivo),
   métricas de erro (MAE, RMSE, MAPE, sMAPE) e diagnóstico formal de resíduos (Ljung-Box,
   ARCH-LM, Jarque-Bera e Shapiro-Wilk).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT
from src.diagnostics import analyze_residuals, evaluate_forecast_metrics
from src.features import (
    build_causal_ml_features,
    build_processed_datasets,
    compute_cross_correlation_lags,
    compute_fisher_real_rate,
    run_stationarity_tests,
)
from src.train import (
    _build_macro_exog_lag12,
    forecast_lightgbm_recursive,
    forecast_seasonal_naive,
    run_benchmark_for_series,
)


def _make_synthetic_macro_df(n_months: int = 96, injected_lag: int = 6) -> pd.DataFrame:
    """Cria painel macro sintético onde Δinadimplência responde a ΔSelic com lag conhecido."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2018-01-01", periods=n_months, freq="MS")
    t = np.arange(n_months, dtype=float)

    selic = 8.0 + 4.5 * np.sin(2.0 * np.pi * t / 48.0) + rng.normal(0.0, 0.25, n_months)
    ipca_12m = 4.5 + 1.2 * np.cos(2.0 * np.pi * t / 36.0) + rng.normal(0.0, 0.15, n_months)
    juro_real = compute_fisher_real_rate(pd.Series(selic), pd.Series(ipca_12m)).to_numpy()
    desocupacao = 9.0 + 1.5 * np.sin(2.0 * np.pi * t / 60.0) + rng.normal(0.0, 0.1, n_months)

    d_selic = np.diff(selic, prepend=selic[0])
    d_inad = np.zeros(n_months, dtype=float)
    for i in range(injected_lag, n_months):
        d_inad[i] = 0.55 * d_selic[i - injected_lag] + rng.normal(0.0, 0.04)
    inad_pf = 3.5 + np.cumsum(d_inad)
    inad_pj = 2.2 + 0.6 * np.cumsum(d_inad) + rng.normal(0.0, 0.03, n_months)

    return pd.DataFrame(
        {
            "data": dates,
            "ano_mes": dates.strftime("%Y-%m"),
            "mes": dates.month.astype(int),
            "selic_aa": np.round(selic, 4),
            "ipca_mensal_pct": np.round(ipca_12m / 12.0, 4),
            "ipca_12m_pct": np.round(ipca_12m, 4),
            "juro_real_aa": np.round(juro_real, 4),
            "desocupacao_pct": np.round(desocupacao, 4),
            "inadimplencia_total": np.round(0.55 * inad_pf + 0.45 * inad_pj, 4),
            "inadimplencia_pf": np.round(inad_pf, 4),
            "inadimplencia_pj": np.round(inad_pj, 4),
        }
    )


def test_portability_no_hardcoded_local_paths() -> None:
    """Garante que nenhum arquivo em src/ contenha caminhos locais absolutos ou tokens."""
    src_dir = PROJECT_ROOT / "src"
    py_files = list(src_dir.glob("*.py"))
    assert len(py_files) >= 5
    forbidden = ("C:\\Users", "C:/Users", "/Users/", "ghp_", "hf_")
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Padrão proibido '{token}' encontrado em {py_file.name}"


def test_fisher_real_rate_exact_formula() -> None:
    """Valida a equação exata de Fisher: (1 + 0.15) / (1 + 0.05) - 1 = 9.5238%."""
    real = compute_fisher_real_rate(pd.Series([15.0, 10.0]), pd.Series([5.0, 10.0]))
    assert np.isclose(real.iloc[0], 9.5238095, atol=1e-4)
    assert np.isclose(real.iloc[1], 0.0, atol=1e-6)


def test_build_processed_datasets_synthetic(tmp_path: Path) -> None:
    """Testa ETL completo de data/raw sintético -> data/processed CSVs + metadata JSON."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)

    dates = pd.date_range("2024-01-01", periods=18, freq="MS")
    ano_mes = dates.strftime("%Y-%m")
    for fname, col, base in [
        ("bcb_sgs_selic_aa.csv", "selic_aa", 11.0),
        ("bcb_sgs_inadimplencia_total.csv", "inadimplencia_total", 3.3),
        ("bcb_sgs_inadimplencia_pj.csv", "inadimplencia_pj", 2.4),
        ("bcb_sgs_inadimplencia_pf.csv", "inadimplencia_pf", 4.1),
        ("ibge_ipca_mensal.csv", "ipca_mensal_pct", 0.4),
        ("ibge_ipca_12m.csv", "ipca_12m_pct", 4.5),
        ("ibge_desocupacao.csv", "desocupacao_pct", 7.2),
    ]:
        pd.DataFrame({"ano_mes": ano_mes, col: base + np.linspace(0, 0.5, 18)}).to_csv(
            raw_dir / fname, index=False
        )

    pd.DataFrame(
        {
            "ano_mes": ano_mes,
            "dias_observados": 30,
            "pix_qtd_total": np.linspace(4.5e9, 6.2e9, 18),
            "pix_qtd_bilhoes": np.linspace(4.5, 6.2, 18),
            "pix_valor_total_brl": np.linspace(1.8e12, 2.7e12, 18),
            "pix_valor_trilhoes": np.linspace(1.8, 2.7, 18),
            "pix_ticket_medio_brl": np.full(18, 415.0),
            "pix_pico_diario_qtd": np.linspace(1.8e8, 2.5e8, 18),
        }
    ).to_csv(raw_dir / "bcb_pix_mensal.csv", index=False)

    macro_out, pix_out = build_processed_datasets(raw_dir=raw_dir, processed_dir=proc_dir)

    assert macro_out.exists() and pix_out.exists()
    macro_df = pd.read_csv(macro_out)
    pix_df = pd.read_csv(pix_out)
    meta = json.loads((proc_dir / "metadata_atualizacao.json").read_text(encoding="utf-8"))

    assert len(macro_df) == 18
    assert {"selic_aa", "juro_real_aa", "spread_pf_pj", "d_selic_aa", "inadimplencia_pf"} <= set(macro_df.columns)
    assert len(pix_df) == 18
    assert {"pix_qtd_bilhoes", "pix_valor_trilhoes", "eh_dezembro", "pix_qtd_yoy_pct"} <= set(pix_df.columns)
    assert meta["macro_mensal"]["linhas"] == 18 and meta["pix_mensal"]["linhas"] == 18


def test_ccf_recovers_injected_lag_and_stationarity() -> None:
    """Garante que a CCF em 1ª diferença recupera o lag exato injetado (6 meses)."""
    df = _make_synthetic_macro_df(n_months=120, injected_lag=6)
    stat_df = run_stationarity_tests(df, ["selic_aa", "inadimplencia_pf"])
    assert len(stat_df) == 4  # Nível e 1ª Diferença para cada série
    assert set(stat_df["transformacao"]) == {"Nível", "1ª Diferença"}

    ccf_df = compute_cross_correlation_lags(df, x_col="selic_aa", y_col="inadimplencia_pf", max_lag=12, use_diff=True)
    peak_row = ccf_df.loc[ccf_df["correlacao_r"].idxmax()]
    assert int(peak_row["lag_meses"]) == 6
    assert float(peak_row["correlacao_r"]) > 0.70
    assert bool(peak_row["significativo_95"]) is True


def test_causal_features_zero_future_leakage() -> None:
    """Alterar valores futuros em t+1 NÃO pode alterar nenhuma feature na linha t."""
    df = _make_synthetic_macro_df(n_months=60)
    feat_orig = build_causal_ml_features(
        df,
        target_col="inadimplencia_pf",
        target_lags=(1, 3, 6),
        exog_lags={"selic_aa": (1, 6)},
    )

    df_mutated = df.copy()
    df_mutated.iloc[-5:, df_mutated.columns.get_loc("inadimplencia_pf")] = 999.0
    df_mutated.iloc[-5:, df_mutated.columns.get_loc("selic_aa")] = 999.0
    feat_mut = build_causal_ml_features(
        df_mutated,
        target_col="inadimplencia_pf",
        target_lags=(1, 3, 6),
        exog_lags={"selic_aa": (1, 6)},
    )

    # Todas as linhas anteriores ao corte mutado devem ser idênticas bit a bit
    pd.testing.assert_frame_equal(feat_orig.iloc[:-5], feat_mut.iloc[:-5])

    with pytest.raises(ValueError):
        build_causal_ml_features(df, target_col="inadimplencia_pf", target_lags=(0, 1))
    with pytest.raises(ValueError):
        build_causal_ml_features(df, target_col="inadimplencia_pf", exog_lags={"selic_aa": (0,)})


def test_benchmark_models_metrics_and_residual_diagnostics() -> None:
    """Executa o benchmark causal completo em base sintética + valida métricas e diagnóstico de resíduos."""
    df = _make_synthetic_macro_df(n_months=90, injected_lag=12)
    model_df = _build_macro_exog_lag12(df)
    exog_cols = ["selic_lag12", "juro_real_lag12", "desocupacao_lag12"]

    res = run_benchmark_for_series(
        model_df,
        target_col="inadimplencia_pf",
        exog_cols=exog_cols,
        horizon=6,
        cv_folds=2,
        cv_horizon=4,
        use_prophet=False,
    )

    assert len(res["results_df"]) == 4
    assert set(res["results_df"]["modelo"]) == {"seasonal_naive", "sarimax", "ets_holt_winters", "lightgbm_ts"}
    assert len(res["forecast_df"]) == 6
    assert res["champion_model"] in {"seasonal_naive", "sarimax", "ets_holt_winters", "lightgbm_ts"}
    assert (res["results_df"]["holdout_rmse"] >= 0).all()

    rng = np.random.default_rng(7)
    n_obs = 60
    dates = pd.date_range("2020-01-01", periods=n_obs, freq="MS")
    y_true = 10.0 + rng.normal(0.0, 0.2, n_obs)
    y_pred = np.full(n_obs, 10.0)
    diag = analyze_residuals(dates, y_true, y_pred, lb_lags=(6, 12), top_n_shocks=5)

    assert diag["n_obs"] == n_obs
    assert "lag_6" in diag["ljung_box"] and "lag_12" in diag["ljung_box"]
    assert diag["arch_lm"]["p_valor"] is not None
    assert diag["shapiro_wilk"]["p_valor"] is not None
    assert len(diag["top_shocks"]) == 5

    m = evaluate_forecast_metrics(np.array([10.0, 20.0]), np.array([11.0, 19.0]))
    assert m["mae"] == 1.0 and m["rmse"] == 1.0
    assert len(forecast_seasonal_naive(np.arange(24.0), horizon=6)) == 6
    p_lgb = forecast_lightgbm_recursive(
        model_df["data"].iloc[:-6],
        model_df["inadimplencia_pf"].iloc[:-6].to_numpy(),
        model_df["data"].iloc[-6:],
        predict_diff=True,
    )
    assert len(p_lgb) == 6 and np.all(np.isfinite(p_lgb))

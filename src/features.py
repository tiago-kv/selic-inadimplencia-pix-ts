"""Alinhamento mensal, estacionariedade (ADF/KPSS), defasagens (CCF) e features causais.

Constrói os datasets processados leves (< 100 KB) em ``data/processed/``:
- ``macro_mensal.csv``: Selic, Juro Real (Fisher), Inadimplência Total/PF/PJ, IPCA e Desocupação;
- ``pix_mensal.csv``: Quantidade (bilhões), Volume (R$ trilhões), Ticket Médio e calendário;
- ``metadata_atualizacao.json``: resumo versionável da última atualização (usado pelo GitHub Actions).

Uso:
    python -m src.features
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss

from src.config import (
    MACRO_PROCESSED_CSV,
    MAX_CCF_LAG,
    PIX_PROCESSED_CSV,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    UPDATE_METADATA_JSON,
)


def compute_fisher_real_rate(selic_aa: pd.Series, ipca_12m_pct: pd.Series) -> pd.Series:
    """Calcula a taxa de juros real ex-post anualizada pela equação exata de Fisher."""
    return (((1.0 + selic_aa / 100.0) / (1.0 + ipca_12m_pct / 100.0)) - 1.0) * 100.0


def build_processed_datasets(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> tuple[Path, Path]:
    """Alinha séries brutas de data/raw/ em frequência mensal e salva CSVs leves em data/processed/."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Carrega séries macroeconômicas (BCB SGS + IBGE SIDRA)
    macro_sources = [
        ("bcb_sgs_selic_aa.csv", "selic_aa"),
        ("bcb_sgs_inadimplencia_total.csv", "inadimplencia_total"),
        ("bcb_sgs_inadimplencia_pj.csv", "inadimplencia_pj"),
        ("bcb_sgs_inadimplencia_pf.csv", "inadimplencia_pf"),
        ("ibge_ipca_mensal.csv", "ipca_mensal_pct"),
        ("ibge_ipca_12m.csv", "ipca_12m_pct"),
        ("ibge_desocupacao.csv", "desocupacao_pct"),
    ]

    macro_df: pd.DataFrame | None = None
    for fname, col in macro_sources:
        fpath = raw_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"Arquivo bruto não encontrado: {fpath.name}. Execute 'python -m src.download_data' primeiro."
            )
        part = pd.read_csv(fpath)[["ano_mes", col]].drop_duplicates(subset=["ano_mes"], keep="last")
        macro_df = part if macro_df is None else macro_df.merge(part, on="ano_mes", how="inner")

    assert macro_df is not None
    macro_df = macro_df.sort_values("ano_mes").reset_index(drop=True)
    macro_df["data"] = pd.to_datetime(macro_df["ano_mes"] + "-01")
    macro_df["ano"] = macro_df["data"].dt.year.astype(int)
    macro_df["mes"] = macro_df["data"].dt.month.astype(int)
    macro_df["mes_sin"] = np.sin(2.0 * np.pi * macro_df["mes"] / 12.0).round(6)
    macro_df["mes_cos"] = np.cos(2.0 * np.pi * macro_df["mes"] / 12.0).round(6)

    # Taxa de juros real ex-post (Fisher) e spread PF - PJ
    macro_df["juro_real_aa"] = compute_fisher_real_rate(
        macro_df["selic_aa"], macro_df["ipca_12m_pct"]
    ).round(4)
    macro_df["spread_pf_pj"] = (
        macro_df["inadimplencia_pf"] - macro_df["inadimplencia_pj"]
    ).round(4)

    # Primeiras diferenças (para estacionariedade e análise de transmissão monetária)
    for col in (
        "selic_aa",
        "juro_real_aa",
        "inadimplencia_total",
        "inadimplencia_pf",
        "inadimplencia_pj",
        "desocupacao_pct",
    ):
        macro_df[f"d_{col}"] = macro_df[col].diff().round(4)

    macro_cols = [
        "data",
        "ano_mes",
        "ano",
        "mes",
        "mes_sin",
        "mes_cos",
        "selic_aa",
        "ipca_mensal_pct",
        "ipca_12m_pct",
        "juro_real_aa",
        "desocupacao_pct",
        "inadimplencia_total",
        "inadimplencia_pf",
        "inadimplencia_pj",
        "spread_pf_pj",
        "d_selic_aa",
        "d_juro_real_aa",
        "d_inadimplencia_total",
        "d_inadimplencia_pf",
        "d_inadimplencia_pj",
        "d_desocupacao_pct",
    ]
    macro_out = processed_dir / MACRO_PROCESSED_CSV.name
    macro_df[macro_cols].to_csv(macro_out, index=False, encoding="utf-8")

    # 2. Carrega e enriquece série mensal do Pix (BCB SPI)
    pix_raw_path = raw_dir / "bcb_pix_mensal.csv"
    if not pix_raw_path.exists():
        raise FileNotFoundError(
            f"Arquivo bruto não encontrado: {pix_raw_path.name}. Execute 'python -m src.download_data' primeiro."
        )
    pix_df = pd.read_csv(pix_raw_path).sort_values("ano_mes").reset_index(drop=True)
    pix_df["data"] = pd.to_datetime(pix_df["ano_mes"] + "-01")
    pix_df["ano"] = pix_df["data"].dt.year.astype(int)
    pix_df["mes"] = pix_df["data"].dt.month.astype(int)
    pix_df["mes_sin"] = np.sin(2.0 * np.pi * pix_df["mes"] / 12.0).round(6)
    pix_df["mes_cos"] = np.cos(2.0 * np.pi * pix_df["mes"] / 12.0).round(6)
    pix_df["eh_dezembro"] = (pix_df["mes"] == 12).astype(int)
    pix_df["pix_qtd_bilhoes"] = pix_df["pix_qtd_bilhoes"].round(6)
    pix_df["pix_valor_trilhoes"] = pix_df["pix_valor_trilhoes"].round(6)
    pix_df["pix_ticket_medio_brl"] = pix_df["pix_ticket_medio_brl"].round(2)
    pix_df["pix_qtd_yoy_pct"] = (pix_df["pix_qtd_bilhoes"].pct_change(12) * 100.0).round(2)
    pix_df["pix_valor_yoy_pct"] = (pix_df["pix_valor_trilhoes"].pct_change(12) * 100.0).round(2)

    pix_cols = [
        "data",
        "ano_mes",
        "ano",
        "mes",
        "mes_sin",
        "mes_cos",
        "eh_dezembro",
        "dias_observados",
        "pix_qtd_total",
        "pix_qtd_bilhoes",
        "pix_valor_total_brl",
        "pix_valor_trilhoes",
        "pix_ticket_medio_brl",
        "pix_pico_diario_qtd",
        "pix_qtd_yoy_pct",
        "pix_valor_yoy_pct",
    ]
    pix_out = processed_dir / PIX_PROCESSED_CSV.name
    pix_df[pix_cols].to_csv(pix_out, index=False, encoding="utf-8")

    # 3. Metadados leves versionáveis (para acompanhamento do workflow update_data.yml)
    update_meta = {
        "atualizado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "macro_mensal": {
            "linhas": int(len(macro_df)),
            "inicio": str(macro_df["ano_mes"].min()),
            "fim": str(macro_df["ano_mes"].max()),
            "tamanho_kb": round(macro_out.stat().st_size / 1024.0, 2),
        },
        "pix_mensal": {
            "linhas": int(len(pix_df)),
            "inicio": str(pix_df["ano_mes"].min()),
            "fim": str(pix_df["ano_mes"].max()),
            "tamanho_kb": round(pix_out.stat().st_size / 1024.0, 2),
        },
    }
    meta_out = processed_dir / UPDATE_METADATA_JSON.name
    meta_out.write_text(
        json.dumps(update_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return macro_out, pix_out


def run_stationarity_tests(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Executa testes ADF (H0: raiz unitária) e KPSS (H0: estacionária) em nível e 1ª diferença."""
    rows: list[dict[str, Any]] = []
    for col in columns:
        series_lvl = pd.to_numeric(df[col], errors="coerce").dropna()
        series_diff = series_lvl.diff().dropna()

        for modo, s in [("Nível", series_lvl), ("1ª Diferença", series_diff)]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf_res = adfuller(s, autolag="AIC")
                adf_stat, adf_p = float(adf_res[0]), float(adf_res[1])
                kpss_stat, kpss_p, _, _ = kpss(s, regression="c", nlags="auto")

            if adf_p < 0.05 and kpss_p >= 0.05:
                diag = "Estacionária"
            elif adf_p >= 0.05 and kpss_p < 0.05:
                diag = "Não estacionária"
            else:
                diag = "Mista / Limítrofe"

            rows.append(
                {
                    "serie": col,
                    "transformacao": modo,
                    "n": int(len(s)),
                    "adf_stat": round(float(adf_stat), 4),
                    "adf_p": round(float(adf_p), 4),
                    "kpss_stat": round(float(kpss_stat), 4),
                    "kpss_p": round(float(kpss_p), 4),
                    "diagnostico": diag,
                }
            )
    return pd.DataFrame(rows)


def compute_cross_correlation_lags(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    max_lag: int = MAX_CCF_LAG,
    use_diff: bool = True,
) -> pd.DataFrame:
    """Calcula correlação cruzada entre X_{t-k} e Y_t para lags k = 0..max_lag.

    Por padrão usa 1ª diferença (use_diff=True) para eliminar tendência estocástica
    e evitar correlação espúria entre séries macroeconômicas integradas I(1).
    """
    x = pd.to_numeric(df[x_col], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")
    if use_diff:
        x = x.diff()
        y = y.diff()

    rows: list[dict[str, Any]] = []
    for lag in range(0, max_lag + 1):
        pair = pd.DataFrame({"x_lag": x.shift(lag), "y": y}).dropna()
        n = len(pair)
        if n < 10:
            continue
        r, p_val = stats.pearsonr(pair["x_lag"], pair["y"])
        ci_95 = 1.96 / np.sqrt(n)
        rows.append(
            {
                "lag_meses": int(lag),
                "n_obs": int(n),
                "correlacao_r": round(float(r), 4),
                "p_valor": round(float(p_val), 5),
                "banda_95": round(float(ci_95), 4),
                "significativo_95": bool(abs(r) > ci_95 and p_val < 0.05),
            }
        )
    return pd.DataFrame(rows)


def build_causal_ml_features(
    df: pd.DataFrame,
    target_col: str,
    target_lags: tuple[int, ...] = (1, 2, 3, 6, 12),
    rolling_windows: tuple[int, ...] = (3, 6),
    exog_lags: dict[str, tuple[int, ...]] | None = None,
) -> pd.DataFrame:
    """Constrói matriz de features temporais 100% causais (zero vazamento de t ou t+k).

    Todos os lags do target usam shift(>=1) e médias móveis usam shift(1).rolling(w),
    garantindo que nenhuma observação contemporânea ou futura entre nos preditores.
    """
    out = pd.DataFrame(index=df.index)
    out["mes_sin"] = np.sin(2.0 * np.pi * df["mes"].astype(float) / 12.0)
    out["mes_cos"] = np.cos(2.0 * np.pi * df["mes"].astype(float) / 12.0)
    out["trend_idx"] = np.arange(len(df), dtype=float)

    y = pd.to_numeric(df[target_col], errors="coerce")
    for lag in target_lags:
        if lag < 1:
            raise ValueError("Lags do target devem ser estritamente >= 1 para evitar data leakage.")
        out[f"{target_col}_lag{lag}"] = y.shift(lag)

    y_past = y.shift(1)
    for w in rolling_windows:
        out[f"{target_col}_ma{w}"] = y_past.rolling(window=w).mean()
        out[f"{target_col}_std{w}"] = y_past.rolling(window=w).std()

    if exog_lags:
        for col, lags in exog_lags.items():
            s = pd.to_numeric(df[col], errors="coerce")
            for lag in lags:
                if lag < 1:
                    raise ValueError(f"Lag exógeno em '{col}' deve ser >= 1 para evitar leakage.")
                out[f"{col}_lag{lag}"] = s.shift(lag)

    return out


if __name__ == "__main__":
    macro_p, pix_p = build_processed_datasets()
    print(
        f"Datasets processados gerados:\n"
        f"  - {macro_p.relative_to(PROJECT_ROOT).as_posix()} ({macro_p.stat().st_size / 1024:.1f} KB)\n"
        f"  - {pix_p.relative_to(PROJECT_ROOT).as_posix()} ({pix_p.stat().st_size / 1024:.1f} KB)"
    )

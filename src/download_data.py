"""Coleta portátil e idempotente das APIs públicas do Banco Central (SGS/Olinda) e IBGE (SIDRA).

Baixa com retry exponencial, timeout configurável e validação TLS nativa (truststore):
- BCB SGS: Selic mensal anualizada (4189) e Inadimplência Total/PJ/PF (21082, 21083, 21084);
- BCB Olinda OData: Estatísticas mensais de transações do Pix (quantidade e volume em R$);
- IBGE SIDRA: IPCA mensal (1737/v63), IPCA 12m (1737/v2265) e Desocupação PNAD (6381/v4099).

Uso:
    python -m src.download_data
    python -m src.download_data --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import (
    BCB_PIX_ODATA_URL,
    BCB_SGS_BASE_URL,
    BCB_SGS_SERIES,
    IBGE_SIDRA_DESOCUPACAO_URL,
    IBGE_SIDRA_IPCA_12M_URL,
    IBGE_SIDRA_IPCA_MENSAL_URL,
    MACRO_START_DATE,
    PIX_START_YYYYMM,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    RAW_METADATA_JSON,
)

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass


REQUEST_TIMEOUT_SECONDS = 45


def create_resilient_session() -> requests.Session:
    """Cria sessão HTTP com retry exponencial para instabilidades temporárias de APIs públicas."""
    session = requests.Session()
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "selic-inadimplencia-pix-ts/1.0 (estudo-portfolio)",
            "Accept": "application/json",
        }
    )
    return session


def _atomic_write_csv(df: pd.DataFrame, dest_path: Path) -> tuple[int, str]:
    """Salva DataFrame em CSV de forma atômica (.part -> rename) e retorna (bytes, sha256)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".csv.part")
    try:
        df.to_csv(tmp_path, index=False, encoding="utf-8")
        tmp_path.replace(dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    raw_bytes = dest_path.read_bytes()
    return len(raw_bytes), hashlib.sha256(raw_bytes).hexdigest()


def _sgs_date_windows(start_str: str = MACRO_START_DATE) -> list[tuple[str, str]]:
    """Quebra o intervalo em janelas de até 9 anos para respeitar limites da API BCB SGS."""
    start_dt = datetime.strptime(start_str, "%d/%m/%Y").date()
    today = date.today()
    windows: list[tuple[str, str]] = []
    cur = start_dt
    while cur <= today:
        end_year = min(cur.year + 8, today.year)
        end_dt = date(end_year, 12, 31)
        if end_dt > today:
            end_dt = today
        windows.append((cur.strftime("%d/%m/%Y"), end_dt.strftime("%d/%m/%Y")))
        cur = date(end_dt.year + 1, 1, 1)
    return windows


def fetch_bcb_sgs_series(
    session: requests.Session,
    series_name: str,
    code: int,
) -> pd.DataFrame:
    """Baixa uma série mensal do BCB SGS em janelas seguras e retorna DataFrame padronizado."""
    url = BCB_SGS_BASE_URL.format(code=code)
    records: list[dict[str, Any]] = []

    for d_ini, d_fim in _sgs_date_windows(MACRO_START_DATE):
        resp = session.get(
            url,
            params={"formato": "json", "dataInicial": d_ini, "dataFinal": d_fim},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list):
            records.extend(payload)

    if not records:
        raise RuntimeError(f"BCB SGS série {code} ({series_name}) retornou vazia.")

    df = pd.DataFrame(records)
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y", errors="coerce")
    df[series_name] = pd.to_numeric(
        df["valor"].astype(str).str.replace(",", ".", regex=False), errors="coerce"
    )
    df = (
        df.dropna(subset=["data", series_name])
        .drop_duplicates(subset=["data"], keep="last")
        .sort_values("data")
        .reset_index(drop=True)
    )
    df["ano_mes"] = df["data"].dt.strftime("%Y-%m")
    return df[["ano_mes", "data", series_name]]


def fetch_bcb_pix_monthly(session: requests.Session) -> pd.DataFrame:
    """Baixa série diária oficial do SPI/BCB (PixLiquidadosAtual) e agrega por mês completo.

    Nota de unidade oficial do BCB (validada via Media):
    - Quantidade: número absoluto de transações liquidadas no SPI;
    - Total: volume financeiro em milhares de reais (multiplicado por 1.000 para BRL).
    """
    url = f"{BCB_PIX_ODATA_URL}?$format=json"
    resp = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    resp.raise_for_status()
    all_rows = resp.json().get("value", [])

    if not all_rows:
        raise RuntimeError("API Olinda SPI (PixLiquidadosAtual) não retornou registros.")

    raw_df = pd.DataFrame(all_rows)
    raw_df["data"] = pd.to_datetime(raw_df["Data"], errors="coerce")
    raw_df["qtd"] = pd.to_numeric(raw_df["Quantidade"], errors="coerce")
    # 'Total' no endpoint SPI é publicado em milhares de R$ (Total * 1000 / Quantidade == Media)
    raw_df["valor_brl"] = pd.to_numeric(raw_df["Total"], errors="coerce") * 1000.0
    raw_df = raw_df.dropna(subset=["data", "qtd", "valor_brl"]).drop_duplicates(
        subset=["data"], keep="last"
    )
    raw_df["ano_mes"] = raw_df["data"].dt.strftime("%Y-%m")

    monthly = (
        raw_df.groupby("ano_mes", as_index=False)
        .agg(
            dias_observados=("data", "nunique"),
            pix_qtd_total=("qtd", "sum"),
            pix_valor_total_brl=("valor_brl", "sum"),
            pix_pico_diario_qtd=("qtd", "max"),
        )
        .sort_values("ano_mes")
        .reset_index(drop=True)
    )

    # Mantém apenas meses fechados (>= 28 dias observados, descartando mês parcial inicial/corrente)
    monthly = monthly[
        (monthly["ano_mes"] >= f"{PIX_START_YYYYMM[:4]}-{PIX_START_YYYYMM[4:6]}")
        & (monthly["dias_observados"] >= 28)
    ].reset_index(drop=True)

    monthly["pix_qtd_bilhoes"] = monthly["pix_qtd_total"] / 1e9
    monthly["pix_valor_trilhoes"] = monthly["pix_valor_total_brl"] / 1e12
    monthly["pix_ticket_medio_brl"] = (
        monthly["pix_valor_total_brl"] / monthly["pix_qtd_total"]
    )
    return monthly[
        [
            "ano_mes",
            "dias_observados",
            "pix_qtd_total",
            "pix_qtd_bilhoes",
            "pix_valor_total_brl",
            "pix_valor_trilhoes",
            "pix_ticket_medio_brl",
            "pix_pico_diario_qtd",
        ]
    ]


def fetch_ibge_sidra_series(
    session: requests.Session,
    url: str,
    col_name: str,
    min_yyyymm: str = "201201",
) -> pd.DataFrame:
    """Baixa série mensal da API SIDRA do IBGE e converte D3C (YYYYMM) + V em DataFrame."""
    resp = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    resp.raise_for_status()
    rows = resp.json()
    if not isinstance(rows, list) or len(rows) < 2:
        raise RuntimeError(f"Resposta inválida da API SIDRA IBGE ({col_name}): {url}")

    # Índice 0 na API SIDRA contém metadados das colunas
    data_rows = rows[1:]
    parsed: list[dict[str, Any]] = []
    for r in data_rows:
        period_code = str(r.get("D3C") or "").strip()
        val_raw = str(r.get("V") or "").strip().replace(",", ".")
        if len(period_code) != 6 or period_code < min_yyyymm:
            continue
        try:
            val_num = float(val_raw)
        except ValueError:
            continue
        parsed.append(
            {
                "ano_mes": f"{period_code[:4]}-{period_code[4:6]}",
                col_name: val_num,
            }
        )

    df = (
        pd.DataFrame(parsed)
        .drop_duplicates(subset=["ano_mes"], keep="last")
        .sort_values("ano_mes")
        .reset_index(drop=True)
    )
    if df.empty:
        raise RuntimeError(f"Série IBGE SIDRA '{col_name}' vazia após parsing.")
    return df


def download_all_sources(force: bool = False) -> dict[str, Any]:
    """Executa coleta completa e idempotente de BCB SGS, BCB Olinda Pix e IBGE SIDRA."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta_files: dict[str, Any] = {}

    with create_resilient_session() as session:
        # 1. BCB SGS
        for name, code in BCB_SGS_SERIES.items():
            dest = RAW_DATA_DIR / f"bcb_sgs_{name}.csv"
            rel = dest.relative_to(PROJECT_ROOT).as_posix()
            if dest.exists() and not force:
                df = pd.read_csv(dest)
                size_b = dest.stat().st_size
                sha = hashlib.sha256(dest.read_bytes()).hexdigest()
                print(f"[BCB SGS {code}] Já existe ({rel}, {len(df)} meses). Use --force para atualizar.")
            else:
                print(f"[BCB SGS {code}] Coletando '{name}'...")
                df = fetch_bcb_sgs_series(session, name, code)
                size_b, sha = _atomic_write_csv(df, dest)
                print(
                    f"[BCB SGS {code}] OK -> {rel} ({len(df)} meses | "
                    f"{df['ano_mes'].min()} a {df['ano_mes'].max()})"
                )
            meta_files[f"bcb_sgs_{name}"] = {
                "fonte": "BCB SGS",
                "codigo": code,
                "arquivo_local": rel,
                "linhas": int(len(df)),
                "inicio": str(df["ano_mes"].min()),
                "fim": str(df["ano_mes"].max()),
                "tamanho_bytes": int(size_b),
                "sha256": sha,
            }

        # 2. BCB Olinda Pix
        pix_dest = RAW_DATA_DIR / "bcb_pix_mensal.csv"
        pix_rel = pix_dest.relative_to(PROJECT_ROOT).as_posix()
        if pix_dest.exists() and not force:
            pix_df = pd.read_csv(pix_dest)
            size_b = pix_dest.stat().st_size
            sha = hashlib.sha256(pix_dest.read_bytes()).hexdigest()
            print(f"[BCB Olinda Pix] Já existe ({pix_rel}, {len(pix_df)} meses).")
        else:
            print("[BCB Olinda Pix] Coletando EstatisticasTransacoesPix...")
            pix_df = fetch_bcb_pix_monthly(session)
            size_b, sha = _atomic_write_csv(pix_df, pix_dest)
            print(
                f"[BCB Olinda Pix] OK -> {pix_rel} ({len(pix_df)} meses | "
                f"{pix_df['ano_mes'].min()} a {pix_df['ano_mes'].max()})"
            )
        meta_files["bcb_pix_mensal"] = {
            "fonte": "BCB Olinda OData (Pix_DadosAbertos)",
            "endpoint": BCB_PIX_ODATA_URL,
            "arquivo_local": pix_rel,
            "linhas": int(len(pix_df)),
            "inicio": str(pix_df["ano_mes"].min()),
            "fim": str(pix_df["ano_mes"].max()),
            "tamanho_bytes": int(size_b),
            "sha256": sha,
        }

        # 3. IBGE SIDRA (IPCA mensal, IPCA 12m, PNAD Desocupação)
        ibge_specs = [
            ("ibge_ipca_mensal", IBGE_SIDRA_IPCA_MENSAL_URL, "ipca_mensal_pct"),
            ("ibge_ipca_12m", IBGE_SIDRA_IPCA_12M_URL, "ipca_12m_pct"),
            ("ibge_desocupacao", IBGE_SIDRA_DESOCUPACAO_URL, "desocupacao_pct"),
        ]
        for key, url, col_name in ibge_specs:
            dest = RAW_DATA_DIR / f"{key}.csv"
            rel = dest.relative_to(PROJECT_ROOT).as_posix()
            if dest.exists() and not force:
                df = pd.read_csv(dest)
                size_b = dest.stat().st_size
                sha = hashlib.sha256(dest.read_bytes()).hexdigest()
                print(f"[IBGE SIDRA] Já existe ({rel}, {len(df)} meses).")
            else:
                print(f"[IBGE SIDRA] Coletando '{col_name}'...")
                df = fetch_ibge_sidra_series(session, url, col_name)
                size_b, sha = _atomic_write_csv(df, dest)
                print(
                    f"[IBGE SIDRA] OK -> {rel} ({len(df)} meses | "
                    f"{df['ano_mes'].min()} a {df['ano_mes'].max()})"
                )
            meta_files[key] = {
                "fonte": "IBGE SIDRA",
                "url": url,
                "arquivo_local": rel,
                "linhas": int(len(df)),
                "inicio": str(df["ano_mes"].min()),
                "fim": str(df["ano_mes"].max()),
                "tamanho_bytes": int(size_b),
                "sha256": sha,
            }

    metadata = {
        "atualizado_em_utc": datetime.now(timezone.utc).isoformat(),
        "fontes": ["BCB SGS", "BCB Olinda Pix", "IBGE SIDRA"],
        "arquivos": meta_files,
    }
    RAW_METADATA_JSON.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Metadados brutos registrados em: {RAW_METADATA_JSON.relative_to(PROJECT_ROOT).as_posix()}")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Coleta dados macroeconômicos (BCB SGS, BCB Olinda Pix e IBGE SIDRA)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebaixa todas as séries mesmo que já existam em data/raw/.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_all_sources(force=args.force)

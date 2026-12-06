"""Configurações centrais, caminhos relativos (pathlib) e códigos oficiais BCB/IBGE."""

from __future__ import annotations

from pathlib import Path

# Caminhos 100% relativos à raiz do repositório (portabilidade Windows/Linux/CI)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Artefatos processados leves (< 100 KB, versionáveis para GitHub Actions update_data.yml)
MACRO_PROCESSED_CSV = PROCESSED_DATA_DIR / "macro_mensal.csv"
PIX_PROCESSED_CSV = PROCESSED_DATA_DIR / "pix_mensal.csv"
UPDATE_METADATA_JSON = PROCESSED_DATA_DIR / "metadata_atualizacao.json"
RAW_METADATA_JSON = RAW_DATA_DIR / "metadata_coleta.json"
METRICS_JSON_PATH = REPORTS_DIR / "model_metrics.json"

# Códigos oficiais da API SGS do Banco Central do Brasil (séries mensais nativas)
BCB_SGS_SERIES: dict[str, int] = {
    "selic_aa": 4189,             # Taxa Selic acumulada no mês anualizada (base 252, % a.a.)
    "inadimplencia_total": 21082, # Inadimplência carteira de crédito Total (>90d, %)
    "inadimplencia_pj": 21083,    # Inadimplência carteira de crédito PJ (>90d, %)
    "inadimplencia_pf": 21084,    # Inadimplência carteira de crédito PF (>90d, %)
}

BCB_SGS_BASE_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"

# API Olinda (OData) do SPI/BCB — Pix Liquidados (série diária desde nov/2020, agregada para mensal)
# Observação de unidade oficial: 'Total' é reportado em milhares de R$ (validado via Total*1000 / Quantidade == Media).
BCB_PIX_ODATA_URL = (
    "https://olinda.bcb.gov.br/olinda/servico/SPI/versao/v1/odata/PixLiquidadosAtual"
)

# API SIDRA do IBGE (IPCA tabela 1737 e PNAD Contínua Mensal desocupação tabela 6381)
IBGE_SIDRA_IPCA_MENSAL_URL = (
    "https://apisidra.ibge.gov.br/values/t/1737/n1/all/v/63/p/all/d/v63%202"
)
IBGE_SIDRA_IPCA_12M_URL = (
    "https://apisidra.ibge.gov.br/values/t/1737/n1/all/v/2265/p/all/d/v2265%202"
)
IBGE_SIDRA_DESOCUPACAO_URL = (
    "https://apisidra.ibge.gov.br/values/t/6381/n1/all/v/4099/p/all/d/v4099%201"
)

# Parâmetros de coleta e horizonte de avaliação temporal
MACRO_START_DATE = "01/01/2012"
PIX_START_YYYYMM = "202011"
TEST_HORIZON_MONTHS = 12
MAX_CCF_LAG = 18

# Selic, Inadimplência e Pix — Séries Temporais, Transmissão Monetária e DataOps (BCB + IBGE)

[![CI — Testes de Pipeline Temporal](https://github.com/tiago-kv/selic-inadimplencia-pix-ts/actions/workflows/ci.yml/badge.svg)](https://github.com/tiago-kv/selic-inadimplencia-pix-ts/actions/workflows/ci.yml)
[![Atualização Mensal BCB/IBGE (DataOps)](https://github.com/tiago-kv/selic-inadimplencia-pix-ts/actions/workflows/update_data.yml/badge.svg)](https://github.com/tiago-kv/selic-inadimplencia-pix-ts/actions/workflows/update_data.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)
![Dados Oficiais](https://img.shields.io/badge/Dados-BCB%20SGS%20%7C%20Olinda%20SPI%20%7C%20IBGE%20SIDRA-059669.svg)

Projeto ponta a ponta de **Econometria Aplicada, Séries Temporais e Engenharia de Dados (DataOps)** utilizando **100% dados públicos oficiais em tempo real** via APIs do **Banco Central do Brasil (SGS e Olinda SPI)** e do **IBGE (SIDRA)**.

O estudo responde a três perguntas centrais para áreas de **Risco de Crédito, Tesouraria e Meios de Pagamento**:
1. **Transmissão Monetária (Lags):** Quantos meses após um choque na **Taxa Selic** a inadimplência (>90 dias) de **Pessoa Física (PF)** e **Pessoa Jurídica (PJ)** acelera?
2. **Previsão Out-of-Sample:** Qual arquitetura vence em validação estritamente causal (**Seasonal Naive**, **SARIMAX com exógenas defasadas**, **Prophet multiplicativo/aditivo** ou **LightGBM recursivo**)?
3. **Diagnóstico de Resíduos:** Os erros atendem aos pressupostos estatísticos (Ljung-Box, ARCH-LM, Shapiro-Wilk) e quais **choques macroeconômicos e regulatórios** reais explicam os desvios extremos?

---

## Principais Resultados Executivos

| Pergunta de Negócio | Achado Quantificado (Dados Oficiais BCB + IBGE) |
| :--- | :--- |
| **Q1 — Defasagem ótima da Selic (CCF em 1ª diferença estacionária)** | **PF responde ~6 meses antes que PJ:** pico de $\Delta\text{Selic}_{t-k} \to \Delta\text{Inadimplência PF}$ em **8 meses** ($r = +0{,}323$, $p = 0{,}00002$; janela forte 5–9m) vs **14 meses em PJ** ($r = +0{,}323$, $p = 0{,}00003$; janela 10–15m). |
| **Q2 — Campeão em Crédito (Holdout 12m: `2025-11` → `2026-10`)** | **SARIMAX com exógenas defasadas em 12m** vence em ambas as carteiras: **MAPE 2,24% (RMSE 0,149 p.p.) em PF** e **MAPE 2,94% (RMSE 0,100 p.p.) em PJ** — redução de **~88% no erro** vs *Seasonal Naive* em PF (`23,08%`). |
| **Q2 — Campeão no Pix (Holdout 12m: `2025-12` → `2026-11`)** | **Prophet multiplicativo** vence em quantidade e valor: **MAPE 2,73% (RMSE 0,229 bi)** em transações e **MAPE 2,13% (RMSE R$ 0,080 tri)** em volume financeiro, acompanhando a expansão até **7,28 bi tx** e **R$ 3,26 tri/mês** (`2026-11`). |
| **Q3 — Diagnóstico de Resíduos & Choques Reais** | Todas as 4 séries passam em **Ljung-Box no holdout** ($p \in [0{,}12; 0{,}67]$), **ARCH-LM** ($p \in [0{,}12; 0{,}96]$) e **Shapiro-Wilk** ($p \in [0{,}056; 0{,}770]$). Os maiores outliers ($|z| > 2$) capturam **Auxílio Emergencial/moratória (jun/2020)**, **efeito Americanas >90d (abr/2023)**, **Res. CMN 4.966 / IFRS 9 (jan/2025)** e **episódio IN RFB / fake news do Pix (jan/2025)**. |

---

## 1. Ciclos Monetários, Lags de Transmissão (PF vs PJ) e Sazonalidade do Pix

### Ciclos da Taxa Selic, Juro Real Ex-Post (Fisher) e Inadimplência (2012–2026)
![Ciclos Selic e Inadimplência](reports/figures/01_eda_ciclos_selic_inadimplencia.png)

### Função de Correlação Cruzada (CCF) em 1ª Diferença Estacionária — Sem Correlação Espúria
Os testes **ADF e KPSS** confirmam que as séries em nível são integradas $I(1)$. Ao diferenciar ($\Delta\text{Selic}$ com `ADF p = 0,0016`), elimina-se a tendência estocástica e revela-se a assimetria real entre famílias e empresas:
![CCF Lags Selic PF vs PJ](reports/figures/02_eda_lags_selic_pf_pj.png)

### Expansão Estrutural e Sazonalidade de Calendário do Pix (2020–2026)
Agregado a partir de **2.224 dias liquidados no SPI** (`73 meses fechados`, descartando meses parciais com `< 28` dias observados). O Pix exibe sazonalidade marcante: queda média em **janeiro (`-10,1%` MoM)** e saltos em **março (`+14,4%`)** e **dezembro (`+12,3%`, 13º salário)**.
![Crescimento e Sazonalidade do Pix](reports/figures/03_eda_pix_crescimento_sazonalidade.png)

---

## 2. Benchmark Causal de Modelos (*Expanding-Window CV* + *Holdout* 12 Meses)

Para garantir **zero *data leakage***:
- Todas as exógenas macroeconômicas (`selic_lag12`, `juro_real_lag12`, `desocupacao_lag12`) são defasadas em **12 meses**, sendo 100% conhecidas na origem do *holdout* de 12 meses.
- O **LightGBM** opera em modo **recursivo multi-step** prevendo a 1ª diferença ($\Delta y_t$) para extrapolar tendências sem jamais consultar valores reais do período de teste.

### Carteira de Crédito — Inadimplência PF e PJ (`2025-11` → `2026-10`)

| Série | Modelo | CV RMSE (Expanding) | Holdout MAE | Holdout RMSE | Holdout MAPE (%) | Holdout sMAPE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Inadimplência PF** | **SARIMAX (Campeão)** | **0,2385** | **0,1264** | **0,1491** | **2,24%** | **2,27%** |
| Inadimplência PF | LightGBM recursivo ($\Delta y$) | 0,2739 | 0,6533 | 0,7511 | 11,34% | 12,24% |
| Inadimplência PF | Prophet | 0,4057 | 1,0976 | 1,1199 | 19,49% | 21,66% |
| Inadimplência PF | Seasonal Naive (baseline) | 0,4889 | 1,2800 | 1,2920 | 23,08% | 26,21% |
| **Inadimplência PJ** | **SARIMAX (Campeão)** | **0,2133** | **0,0889** | **0,0996** | **2,94%** | **2,88%** |
| Inadimplência PJ | Prophet | 0,4411 | 0,0986 | 0,1166 | 3,29% | 3,37% |
| Inadimplência PJ | Seasonal Naive (baseline) | 0,3893 | 0,4908 | 0,4981 | 15,74% | 17,13% |
| Inadimplência PJ | LightGBM recursivo ($\Delta y$) | 0,1556 | 0,4187 | 0,5014 | 12,95% | 14,23% |

![Previsão Out-of-Sample Inadimplência](reports/figures/04_model_previsao_inadimplencia.png)

### Meios de Pagamento — Pix Quantidade e Volume Financeiro (`2025-12` → `2026-11`)

| Série | Modelo | CV RMSE (Expanding) | Holdout MAE | Holdout RMSE | Holdout MAPE (%) | Holdout sMAPE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Pix Quantidade (bi)** | **Prophet Multiplicativo (Campeão)** | 0,3580 | **0,1922** | **0,2288** | **2,73%** | **2,69%** |
| Pix Quantidade (bi) | SARIMAX `(1,1,1)(0,1,1,12)` | 0,4130 | 0,2452 | 0,2921 | 3,50% | 3,42% |
| Pix Quantidade (bi) | LightGBM recursivo ($\Delta y$) | **0,2833** | 0,3948 | 0,4636 | 5,66% | 5,45% |
| Pix Quantidade (bi) | Seasonal Naive (baseline) | 1,3874 | 1,1221 | 1,1328 | 16,22% | 17,69% |
| **Pix Valor (R$ tri)** | **Prophet Multiplicativo (Campeão)** | 0,0974 | **0,0652** | **0,0802** | **2,13%** | **2,15%** |
| Pix Valor (R$ tri) | SARIMAX `(1,1,1)(0,1,1,12)` | **0,0934** | 0,0762 | 0,1062 | 2,50% | 2,52% |
| Pix Valor (R$ tri) | LightGBM recursivo ($\Delta y$) | 0,1183 | 0,1213 | 0,1712 | 3,97% | 4,13% |
| Pix Valor (R$ tri) | Seasonal Naive (baseline) | 0,6388 | 0,6413 | 0,6486 | 21,16% | 23,73% |

![Previsão Out-of-Sample Pix](reports/figures/05_model_previsao_pix.png)

> **Lição de Arquitetura:** Não existe "bala de prata" em séries temporais. Na **inadimplência**, a dinâmica depende de choques macroeconômicos exógenos — logo **SARIMAX** domina com folga. No **Pix**, a série é guiada por tendência de adoção estrutural + sazonalidade multiplicativa de calendário — cenário em que **Prophet** se destaca.

---

## 3. Diagnóstico Formal de Resíduos e Choques Macroeconômicos

| Série | LB Holdout $p$(6) | LB In-Sample $p$(12) | ARCH-LM $p$(6) | Shapiro-Wilk $p$ | Principal Choque Estrutural Detectado ($|z| > 2$) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Inadimplência PF** | **0,1200** ✓ | 0,0265 | **0,4172** ✓ | **0,7698** ✓ | `2020-06` (`-0,28 p.p.`, Auxílio/Moratória) e `2025-01` (`+0,27 p.p.`, Res. CMN 4.966) |
| **Inadimplência PJ** | **0,6739** ✓ | **0,1820** ✓ | **0,1231** ✓ | **0,0564** ✓ | `2023-12` (`-0,35 p.p.`, renegociação) e `2023-04` (`+0,25 p.p.`, pós-Americanas >90d) |
| **Pix Quantidade** | **0,5790** ✓ | **0,1055** ✓ | **0,7592** ✓ | **0,1763** ✓ | `2025-01` (`-0,29 bi`, `z = -3,05`, episódio IN RFB / *fake news* do Pix) |
| **Pix Valor (R$)** | **0,5163** ✓ | **0,9281** ✓ | **0,9609** ✓ | **0,0666** ✓ | `2024-04` (`+R$ 0,19 tri`, `z = +3,31`) e `2025-01` (`-R$ 0,12 tri`) |

![Diagnóstico de Resíduos Crédito](reports/figures/06_diagnostico_residuos_inadimplencia.png)
![Diagnóstico de Resíduos Pix e Placar Final](reports/figures/07_diagnostico_residuos_pix.png)

---

## 4. Fontes Oficiais, Arquitetura e Automação DataOps

### Fontes Públicas Consultadas via API (Zero Download Manual)
- **BCB SGS (`api.bcb.gov.br`):** `4189` (Selic mensal anualizada base 252), `21082` (Inadimplência Total >90d), `21083` (Inadimplência PJ), `21084` (Inadimplência PF).
- **BCB Olinda SPI (`olinda.bcb.gov.br`):** `PixLiquidadosAtual` (liquidações diárias oficiais do SPI desde nov/2020, agregadas em meses fechados com $\ge 28$ dias).
- **IBGE SIDRA (`apisidra.ibge.gov.br`):** Tabela `1737` (`v/63` IPCA mensal, `v/2265` IPCA 12 meses) e Tabela `6381` (`v/4099` PNAD Contínua — Taxa de Desocupação).

### Estrutura do Repositório
```text
selic-inadimplencia-pix-ts/
├── .github/workflows/
│   ├── ci.yml                     # CI: pytest em Python 3.11 com séries sintéticas e anti-leakage
│   └── update_data.yml            # DataOps: cron mensal (dia 5, 10h UTC) atualizando data/processed/
├── data/
│   ├── raw/                       # Ignorado no Git (cache bruto de coleta via API)
│   └── processed/                 # CSVs mensais leves (< 30 KB) versionados para o cron DataOps
│       ├── macro_mensal.csv       # 176 meses (2012-03 -> 2026-10)
│       ├── pix_mensal.csv         # 73 meses fechados (2020-11 -> 2026-11)
│       └── metadata_atualizacao.json
├── notebooks/
│   ├── 01_eda.ipynb               # Ciclos monetários, ADF/KPSS, CCF (lags) e sazonalidade do Pix
│   └── 02_model.ipynb             # Benchmark dos 4 modelos + diagnóstico formal de resíduos
├── reports/
│   ├── figures/                   # 7 gráficos executivos 300 DPI (01 a 07)
│   └── model_metrics.json         # Métricas CV/Holdout e p-valores de diagnóstico
├── src/
│   ├── config.py                  # Caminhos 100% portáteis via pathlib e códigos oficiais BCB/IBGE
│   ├── download_data.py           # Ingestão idempotente com truststore TLS e retry/backoff
│   ├── features.py                # Alinhamento mensal, Fisher, ADF/KPSS, CCF e features causais
│   ├── diagnostics.py             # MAE/RMSE/MAPE/sMAPE + Ljung-Box, ARCH-LM, JB/Shapiro e choques
│   └── train.py                   # Expanding-window CV + holdout 12m (Naive, SARIMAX, Prophet/ETS, LGBM)
├── tests/
│   └── test_pipeline.py           # Suíte pytest (portabilidade, Fisher, CCF sintético, anti-leakage, modelos)
├── DECISOES.md                    # Registro das decisões econométricas, ML e DataOps
├── PLANO_EXECUCAO.md              # Escopo, perguntas de negócio e critérios de aceite
├── RELATORIO_ENTREGA.md           # Relatório final consolidado de entrega e auditoria
└── requirements.txt               # Dependências fixadas (Python 3.11)
```

---

## 5. Como Reproduzir Localmente

```bash
# 1. Clonar e criar ambiente virtual isolado (Python 3.11)
git clone https://github.com/tiago-kv/selic-inadimplencia-pix-ts.git
cd selic-inadimplencia-pix-ts
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Atualizar dados oficiais das APIs BCB/IBGE e reconstruir bases tratadas
python -m src.download_data --force
python -m src.features

# 4. Rodar benchmark completo de séries temporais e diagnóstico de resíduos
python -m src.train

# 5. Executar testes automatizados (sem dependência de rede)
pytest -v
```

> **Automação no GitHub:** o workflow [`.github/workflows/update_data.yml`](.github/workflows/update_data.yml) executa mensalmente no dia 5 às 10h UTC (ou sob demanda via *Actions → Run workflow*), coleta automaticamente as novas competências do BCB/IBGE e faz *commit* em `data/processed/` apenas se houver novos dados publicados.

# Plano de Execução — Impacto Defasado da Selic na Inadimplência e Previsão do Pix

## 1. Contexto de Negócio (Finanças, Crédito e Meios de Pagamento)
No Brasil, decisões de política monetária do Copom (taxa Selic) levam meses para se propagar integralmente à carteira de crédito bancário, afetando de maneira distinta famílias (**Pessoa Física — PF**) e empresas (**Pessoa Jurídica — PJ**). Em paralelo, o **Pix** redesenhou estruturalmente os meios de pagamento brasileiros, exigindo previsões confiáveis de volumetria (quantidade e volume financeiro) para planejamento de infraestrutura financeira, liquidez e tesouraria.

---

## 2. Três Perguntas de Negócio
1. **Q1 — Qual a defasagem (*lag* ótimo em meses) entre choques na taxa Selic (nominal e real) e a alta na inadimplência PF vs PJ?** Existe diferença de velocidade e intensidade da transmissão monetária entre famílias e empresas?
2. **Q2 — Qual família de modelos prevê melhor a inadimplência e a trajetória do Pix fora da amostra?** Sob validação temporal rigorosa (*expanding window* + holdout final de 12 meses), como se comparam `Seasonal Naive` (baseline), `SARIMAX` (com exógenas defasadas), `Prophet` (ou `ETS / Holt-Winters`) e `LightGBM` temporal?
3. **Q3 — O que a análise de resíduos revela sobre choques macroeconômicos não capturados pelos modelos?** Os erros remanescentes comportam-se como ruído branco (Ljung-Box), ou expõem quebras estruturais e eventos exógenos (ex.: crise 2015–2016, pandemia COVID-19, programa Desenrola Brasil, sazonalidade de 13º salário no Pix)?

---

## 3. Códigos Oficiais das APIs Públicas (BCB e IBGE)

| Fonte | Endpoint Oficial | Código / Tabela | Série Mensal |
|---|---|---|---|
| **BCB SGS** | `api.bcb.gov.br/dados/serie/bcdata.sgs.{id}/dados?formato=json` | **`4189`** | Taxa Selic acumulada no mês anualizada (base 252, % a.a.) |
| **BCB SGS** | `api.bcb.gov.br/dados/serie/bcdata.sgs.{id}/dados?formato=json` | **`21082`** | Inadimplência da carteira de crédito — Total (>90 dias, %) |
| **BCB SGS** | `api.bcb.gov.br/dados/serie/bcdata.sgs.{id}/dados?formato=json` | **`21083`** | Inadimplência da carteira de crédito — **PJ** (>90 dias, %) |
| **BCB SGS** | `api.bcb.gov.br/dados/serie/bcdata.sgs.{id}/dados?formato=json` | **`21084`** | Inadimplência da carteira de crédito — **PF** (>90 dias, %) |
| **BCB Olinda (Pix)** | `olinda.bcb.gov.br/olinda/servico/Pix_DadosAbertos/versao/v1/odata/EstatisticasTransacoesPix` | **`EstatisticasTransacoesPix`** | Quantidade (`QUANTIDADE`) e Volume financeiro (`VALOR`, R$) consolidados por `AnoMes` |
| **IBGE SIDRA** | `apisidra.ibge.gov.br/values/t/1737/n1/all/v/63,2265/p/all` | **Tabela `1737`** (`v/63`, `v/2265`) | IPCA variação mensal (%) e IPCA acumulado 12 meses (%) |
| **IBGE SIDRA** | `apisidra.ibge.gov.br/values/t/6381/n1/all/v/4099/p/all` | **Tabela `6381`** (`v/4099`) | PNAD Contínua Mensal — Taxa de desocupação (%) |

---

## 4. Estratégia Rigorosa de Validação Temporal (Zero *Data Leakage*)
1. **Estacionariedade antes de correlação cruzada:** séries macroeconômicas em nível frequentemente geram correlação espúria. Aplicaremos testes formais **ADF** e **KPSS** e estimaremos a função de correlação cruzada (**CCF**) sobre as séries estacionarizadas (`1ª diferença`) para identificar o *lag* real entre $\Delta\text{Selic}_{t-k}$ e $\Delta\text{Inadimplência}_{t}$.
2. **Sem vazamento em features temporais:** todos os *lags* e médias móveis usam estritamente `shift(>=1)` (somente passado conhecido); transformadores/escalonadores ajustam-se apenas dentro de cada janela de treino.
3. **Sem vazamento em variáveis exógenas futuras:** na previsão *out-of-sample* de horizonte $h = 12$ meses (`SARIMAX` e `LightGBM`), as exógenas (Selic, Juro Real, IPCA, Desocupação) entram **defasadas** (lags conhecidos na origem ou previsão recursiva causal do alvo no LightGBM), jamais usando valores contemporâneos futuros indisponíveis no momento da previsão.
4. **Avaliação em duas camadas:** validação cruzada temporal `TimeSeriesSplit` (*expanding window*) + avaliação final no **holdout de 12 meses mais recentes** com métricas **MAE**, **RMSE**, **MAPE** e **sMAPE**, seguida de análise formal de resíduos (**Ljung-Box**, **ACF/PACF**, **ARCH-LM**, **Jarque-Bera**).

---

## 5. Critérios de Aceite por Papel
- **Papel 1 (Arquitetura):** estrutura padrão criada, `.gitignore` bloqueando `.venv/` e `data/raw/*` (permitindo CSVs agregados leves `< 2 MB` em `data/processed/`), Git na `main` com Commit 1 antes de pacotes/dados.
- **Papel 2 (Dados + Séries Temporais):** `.venv` Python 3.11 + kernel `macro-ts-venv`, APIs BCB/IBGE coletadas com retry/timeout + metadados JSON, `01_eda.ipynb` e `02_model.ipynb` executados sem erro e figuras de 300 DPI inspecionadas visualmente em `reports/figures/`.
- **Papel 3 (QA + DataOps):** `tests/test_pipeline.py` 100% verde com séries sintéticas (incluindo guarda de portabilidade e anti-leakage temporal), `.github/workflows/ci.yml` + `.github/workflows/update_data.yml` (cron mensal), `README.md` executivo e `RELATORIO_ENTREGA.md`.

# Relatório de Entrega — Projeto 3 (`selic-inadimplencia-pix-ts`)

**Repositório:** `selic-inadimplencia-pix-ts` (branch `main`, isolado em ambiente Python 3.11)  
**Tema:** Finanças e Economia — Impacto Defasado da Taxa Selic na Inadimplência de Crédito (PF e PJ) e Previsão de Volume/Transações do Pix  
**Fontes Públicas Oficiais:** Banco Central do Brasil (API SGS + API OData Olinda SPI) e IBGE (API SIDRA)

---

## 1. Resumo das Etapas Concluídas (Papéis 1, 2 e 3)

1. **Papel 1 — Arquiteto de Dados e Séries Temporais:**
   - Criada estrutura modular padrão (`.github/workflows/`, `data/raw/`, `data/processed/`, `notebooks/`, `src/`, `reports/figures/`, `tests/`).
   - Governança Git definida em `.gitignore` (bloqueando `.venv/`, `.env`, `data/raw/*`, `*.parquet`, modelos pesados `*.pkl`/`*.joblib`, e versionando exclusivamente os CSVs mensais leves < 30 KB em `data/processed/` para o workflow agendado do GitHub Actions).
   - Registrados `PLANO_EXECUCAO.md` e `DECISOES.md`, com commit inicial limpo na branch `main`.
2. **Papel 2 — Engenheiro de Dados, Econometrista e Cientista de Séries Temporais:**
   - Ambiente isolado `.venv` (Python `3.11.8`) e kernel Jupyter dedicado `macro-ts-venv` (`--sys-prefix`), com 16 dependências fixadas em `requirements.txt` (incluindo `prophet==1.5.0` validado com `cmdstanpy` no Windows e *fallback* automático ETS/Holt-Winters).
   - Pipeline de ingestão idempotente (`src/download_data.py`) com `truststore.inject_into_ssl()` (TLS seguro nativo) e alinhamento temporal (`src/features.py`) consolidando:
     - `data/processed/macro_mensal.csv` (**20,7 KB**, **176 meses**, `2012-03` → `2026-10`);
     - `data/processed/pix_mensal.csv` (**8,5 KB**, **73 meses fechados**, `2020-11` → `2026-11`, filtrando meses parciais com `< 28` dias a partir de 2.224 liquidações diárias do SPI).
   - Executados de ponta a ponta `notebooks/01_eda.ipynb` e `notebooks/02_model.ipynb` no kernel `macro-ts-venv`, gerando e inspecionando visualmente **7 figuras executivas 300 DPI** (`01` a `07`) em `reports/figures/` e salvando `reports/model_metrics.json`.
3. **Papel 3 — Engenheiro de QA, Automação DataOps e Documentação:**
   - Criada suíte `tests/test_pipeline.py` (6 testes unitários e de integração com séries sintéticas, **6 passed em 11,26s**, sem dependência de rede), validando portabilidade (zero `C:\Users`), equação de Fisher, ETL completo, recuperação exata de lag sintético via CCF, garantia anti-*data leakage* bit a bit, benchmark dos 4 modelos e diagnóstico formal de resíduos.
   - Configurados dois workflows no GitHub Actions: `.github/workflows/ci.yml` (testes `pytest -v` em Python 3.11) e `.github/workflows/update_data.yml` (`cron: "0 10 5 * *"` + `workflow_dispatch`, coletando BCB/IBGE e commitando atualizações em `data/processed/` quando houver nova competência).
   - Redigido `README.md` executivo de portfólio com badges, tabelas comparativas, todas as 7 figuras embarcadas e guia de reprodução portátil.

---

## 2. Respostas Quantificadas às 3 Perguntas de Negócio

### Pergunta 1 — Transmissão Monetária (Lags Ótimos Selic → Inadimplência PF vs PJ)
Testes **ADF + KPSS** confirmaram não estacionariedade $I(1)$ em nível e estacionariedade na 1ª diferença (`ΔSelic`: `ADF p = 0,0016`). Estimando a **Correlação Cruzada (CCF)** na 1ª diferença (eliminando correlação espúria):
- **Pessoa Física (`21084`):** pico em **lag = 8 meses** ($r = +0{,}3228$, $p = 0{,}00002$, banda 95% $\pm 0{,}1517$), com janela de transmissão forte entre **5 e 9 meses**.
- **Pessoa Jurídica (`21083`):** pico em **lag = 14 meses** ($r = +0{,}3228$, $p = 0{,}00003$, banda 95% $\pm 0{,}1545$), com janela forte entre **10 e 15 meses**.
- **Conclusão executiva:** famílias sentem o aperto monetário **~6 meses mais rápido** que empresas, refletindo prazos mais curtos de crédito rotativo/CDC frente à rolagem corporativa. No **Pix**, a série alcançou **7,28 bi transações** e **R$ 3,26 tri** em `2026-11`, com forte sazonalidade de calendário (queda em jan `-10,1%` MoM; saltos em mar `+14,4%` e dez `+12,3%`).

### Pergunta 2 — Benchmark Causal Out-of-Sample (Holdout 12 Meses)
Todas as exógenas macro (`selic_lag12`, `juro_real_lag12`, `desocupacao_lag12`) têm defasagem de 12 meses (zero vazamento futuro); o LightGBM prevê $\Delta y_t$ recursivamente.

| Série | Holdout | Campeão | RMSE Campeão | MAPE Campeão | MAPE Saz. Naive | Redução de Erro vs Baseline |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Inadimplência PF (%)** | `2025-11` → `2026-10` | **SARIMAX** | `0,1491 p.p.` | **2,24%** | `23,08%` | **−88,5%** (RMSE) |
| **Inadimplência PJ (%)** | `2025-11` → `2026-10` | **SARIMAX** | `0,0996 p.p.` | **2,94%** | `15,74%` | **−80,0%** (RMSE) |
| **Pix Quantidade (bi)** | `2025-12` → `2026-11` | **Prophet** | `0,2288 bi` | **2,73%** | `16,22%` | **−79,8%** (RMSE) |
| **Pix Valor (R$ tri)** | `2025-12` → `2026-11` | **Prophet** | `R$ 0,0802 tri` | **2,13%** | `21,16%` | **−87,6%** (RMSE) |

### Pergunta 3 — Diagnóstico Formal de Resíduos e Choques Macroeconômicos
- **Ruído branco no holdout (Ljung-Box lag 6):** PF `p = 0,120`, PJ `p = 0,674`, Pix Qtd `p = 0,579`, Pix Valor `p = 0,516` — todos aprovados a 5%.
- **Homocedasticidade (ARCH-LM lag 6) e Normalidade (Shapiro-Wilk):** todas as 4 séries aprovadas (`ARCH-LM p ∈ [0,123; 0,961]`; `Shapiro-Wilk p ∈ [0,056; 0,770]`).
- **Principais choques estruturais reais revelados ($|z| > 2$):**
  - `2020-06` (`-0,28 p.p.`, `z = -3,20`, PF): Auxílio Emergencial + moratória pandêmica derrubando inadimplência;
  - `2023-04` (`+0,25 p.p.`, `z = +2,19`, PJ): contágio corporativo >90 dias pós-caso Americanas;
  - `2025-01` (`+0,27 p.p.`, `z = +3,01`, PF): entrada em vigor da Resolução CMN nº 4.966/2021 (IFRS 9);
  - `2025-01` (`-0,29 bi`, `z = -3,05`, Pix Qtd): episódio de desinformação sobre a IN RFB ("taxação do Pix").

---

## 3. Auditoria de Qualidade e Governança

- **Portabilidade:** 0 ocorrências de `C:\Users`, `C:/Users` ou tokens hardcoded em `src/` (validado por teste automatizado).
- **Isolamento:** `.venv/` e `data/raw/*` 100% ignorados no Git; nenhum arquivo pesado (> 1,5 MB) rastreado; Projetos 1 (`srag-analise-hospitalar-sql`) e 2 (`prf-gravidade-acidentes-ml`) permaneceram totalmente intocados.
- **Testes automatizados:** `pytest -v` → **6 passed, 0 failed**.

---

## 4. Comandos Manuais para Publicar no GitHub (`tiago-kv`)

> Nenhum `git push` foi executado automaticamente. Quando quiser publicar o repositório `selic-inadimplencia-pix-ts` no seu GitHub, crie o repositório vazio em `https://github.com/new` (nome `selic-inadimplencia-pix-ts`, sem README/gitignore) e execute:

```powershell
cd C:\Users\conta\Downloads\Estudos\selic-inadimplencia-pix-ts
git remote add origin https://github.com/tiago-kv/selic-inadimplencia-pix-ts.git
git branch -M main
git push -u origin main
```

Após o `git push`, acesse a aba **Actions** do repositório no GitHub:
1. O workflow **CI — Testes de Pipeline Temporal** rodará automaticamente validando o `pytest -v`.
2. Em **Atualização Mensal BCB/IBGE (DataOps)**, você pode clicar em **Run workflow** para testar a coleta automática sob demanda (além do agendamento automático todo dia 5 às 10h UTC).

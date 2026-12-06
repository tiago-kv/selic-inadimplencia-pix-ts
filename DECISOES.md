# Registro de Decisões Técnicas — Selic, Inadimplência e Pix (Séries Temporais)

Este documento registra o **porquê** das escolhas técnicas de engenharia de dados, econometria, Machine Learning temporal e automação DataOps para defesa em entrevistas.

---

## 1. Arquitetura Portátil e Governança de Dados Leves para GitHub Actions
- **Decisão:** Bloquear `.venv/`, `.env`, `data/raw/*` e modelos pesados no `.gitignore`, mas **versionar os CSVs mensais agregados leves (`data/processed/macro_mensal.csv` ~21 KB e `pix_mensal.csv` ~8,5 KB)** usando exclusivamente `pathlib` (caminhos relativos) no código.
- **Por quê:** Ao contrário de microdados de centenas de milhares de linhas (Projetos 1 e 2), séries macroeconômicas mensais têm ~73 a ~176 linhas (< 30 KB no total). Versionar a camada tratada leve permite que o workflow agendado (`.github/workflows/update_data.yml`) atualize automaticamente a base oficial no GitHub todo mês com rastreabilidade completa via `git diff`.

## 2. Escolha das Séries Oficiais e Descoberta do Endpoint SPI do Pix
- **Decisão:** Utilizar a API SGS do BCB (`4189` Selic mensal anualizada base 252; `21082`/`21083`/`21084` Inadimplência >90 dias Total/PJ/PF), a API SIDRA do IBGE (`1737` IPCA mensal `v/63` e 12m `v/2265`; `6381` PNAD Contínua Desocupação `v/4099`) e o endpoint oficial OData **SPI (`PixLiquidadosAtual`)** do BCB Olinda em vez do endpoint `EstatisticasTransacoesPix`.
- **Por quê:**
  1. `EstatisticasTransacoesPix` expõe milhões de combinações desagregadas por faixa etária/região/natureza e sofre *timeout* HTTP 500 recorrente. O endpoint oficial `SPI/versao/v1/odata/PixLiquidadosAtual?$format=json` retorna toda a série diária liquidada do Sistema de Pagamentos Instantâneos desde nov/2020 (2.224 dias) em uma única chamada rápida (< 1s, 282 KB).
  2. **Auditoria de unidade:** validou-se matematicamente que o campo `Total` é reportado em **milhares de reais** (`Total * 1000 / Quantidade == Media` até os centavos). Meses parciais em andamento (< 28 dias observados) são filtrados antes da agregação mensal para evitar falsas quedas artificiais na ponta da série.
  3. **Juro Real Ex-Post (Equação de Fisher):** derivado como `((1 + Selic/100) / (1 + IPCA_12m/100) - 1) * 100`, capturando o aperto monetário real acima da inflação.

## 3. Prevenção de Correlação Espúria e Evidência Empírica dos Lags (Q1)
- **Decisão:** Aplicar **ADF + KPSS** em nível e 1ª diferença, e estimar a **Correlação Cruzada (CCF)** estritamente sobre as **1ªs diferenças estacionárias** ($\Delta\text{Selic}_{t-k}$ vs $\Delta\text{Inadimplência}_t$).
- **Achado empírico:** Em nível, as séries são não estacionárias $I(1)$. Na 1ª diferença estacionária (`ADF p = 0,0016` para $\Delta\text{Selic}$):
  - **Pessoa Física (`21084`):** pico estatisticamente significativo em **lag = 8 meses** ($r = +0{,}323$, $p = 0{,}00002$, banda 95% $\pm 0{,}152$), com janela forte entre **5 e 9 meses**.
  - **Pessoa Jurídica (`21083`):** pico em **lag = 14 meses** ($r = +0{,}323$, $p = 0{,}00003$, banda 95% $\pm 0{,}155$), com janela entre **10 e 15 meses**.
  - **Leitura econômica:** famílias (crédito rotativo, cheque especial, CDC curto) sentem o choque da Selic **~6 meses antes** das empresas (capital de giro e rolagem corporativa com prazos mais longos).

## 4. Validação Temporal Estritamente Causal (Zero *Data Leakage*)
- **Decisão:** Adotar *expanding-window cross-validation* dentro do conjunto de treino + *holdout* final intocado de **12 meses** (`2025-11` → `2026-10` no crédito; `2025-12` → `2026-11` no Pix).
- **Regra anti-vazamento em exógenas:** Todas as variáveis exógenas do `SARIMAX`, `Prophet` e `LightGBM` (`selic_lag12`, `juro_real_lag12`, `desocupacao_lag12`) são defasadas em **12 meses**. Como o horizonte de previsão é de 12 meses, todos os valores de entrada do *holdout* já eram 100% conhecidos na origem da previsão — eliminando o erro comum de alimentar exógenas contemporâneas futuras no conjunto de teste.
- **Regra anti-vazamento no ML:** `LightGBM` opera em modo **recursivo multi-step** prevendo a **1ª diferença ($\Delta y_t$)** e reconstruindo $\hat{y}_t = \hat{y}_{t-1} + \widehat{\Delta y}_t$, sem nunca acessar valores reais do *holdout* e contornando a incapacidade estrutural de árvores em extrapolar tendências crescentes (como o Pix).

## 5. Estratégia Prophet + Fallback ETS/Holt-Winters e Seleção de Modelos (Q2)
- **Decisão:** Utilizar `prophet==1.5.0` (validado nativamente via `cmdstanpy` no Windows e Linux) com *fallback* automático transparente para `ExponentialSmoothing` (ETS/Holt-Winters via `statsmodels`) caso o binário do CmdStan esteja indisponível em algum ambiente restrito.
- **Achado empírico — "No Free Lunch" em Séries Temporais:**
  - **Crédito (PF e PJ):** **SARIMAX com exógenas macro defasadas** vence com folga (**2,24% MAPE em PF** e **2,94% em PJ**, contra `23,08%` e `15,74%` do *Seasonal Naive*), porque o choque de Selic rumo a 15% em 2024–2025 impulsionou uma mudança de regime em 2025–2026 invisível a modelos univariados.
  - **Pix (Quantidade e Valor):** **Prophet multiplicativo** vence em ambas as séries (**2,73% MAPE em Qtd** e **2,13% em Valor**, contra `16,22%` e `21,16%` do *Seasonal Naive*), capturando com precisão a tendência estrutural de adoção e a sazonalidade proporcional de calendário (queda em jan `-10,1%`, saltos em mar `+14,4%` e dez `+12,3%`).

## 6. Diagnóstico Formal de Resíduos e Interpretação de Choques Reais (Q3)
- **Decisão:** Submeter os resíduos *in-sample* (1-step-ahead após *burn-in*) e *out-of-sample* (holdout 12m) aos testes **Ljung-Box**, **ARCH-LM**, **Shapiro-Wilk** e **Jarque-Bera**, conectando os maiores $|z| \ge 2$ à linha do tempo econômica brasileira.
- **Achados:**
  - **Ruído branco no holdout:** todas as 4 séries passam em Ljung-Box fora da amostra ($p \in [0{,}12; 0{,}67]$ em lag 6).
  - **Homocedasticidade e normalidade:** ARCH-LM ($p \in [0{,}12; 0{,}96]$) e Shapiro-Wilk ($p \in [0{,}056; 0{,}770]$) confirmam estabilidade da variância e normalidade em todas as séries.
  - **Choques estruturais reais identificados pelos resíduos:**
    1. **Jun/2020 (`-0,28 p.p.`, `z = -3,20` em PF):** Auxílio Emergencial + moratória de parcelas na pandemia derrubaram a inadimplência muito abaixo do previsto pelos fundamentos.
    2. **Abr/2023 (`+0,25 p.p.`, `z = +2,19` em PJ):** Contágio corporativo pós-caso Americanas (estouro >90 dias) sob Selic a 13,75%.
    3. **Jan/2025 (`+0,27 p.p.`, `z = +3,01` em PF):** Entrada em vigor da **Resolução CMN nº 4.966/2021** (novo marco contábil IFRS 9 de inadimplência/provisão no SFN).
    4. **Jan/2025 (`-0,29 bi`, `z = -3,05` em Pix Qtd):** Episódio de desinformação sobre a IN RFB nº 2.219/2024 ("taxação do Pix"), gerando queda anômala pontual seguida de recuperação imediata.

## 7. Automação DataOps e Segurança TLS
- **Decisão:** Configurar `truststore.inject_into_ssl()` na coleta HTTP (`src/download_data.py`) para respeitar o repositório nativo de certificados do sistema operacional sem desabilitar verificação SSL, e criar dois workflows no GitHub Actions: `ci.yml` (testes sintéticos rápidos em `pytest`) e `update_data.yml` (`cron` dia 5 de cada mês às 10h UTC + `workflow_dispatch`) com *commit* condicional apenas quando houver alteração real em `data/processed/`.

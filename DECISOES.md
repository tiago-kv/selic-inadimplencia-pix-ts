# Registro de Decisões Técnicas — Selic, Inadimplência e Pix (Séries Temporais)

Este documento registra o **porquê** das escolhas técnicas de engenharia de dados, econometria, Machine Learning temporal e automação DataOps para defesa em entrevistas.

---

## 1. Arquitetura Portátil e Governança de Dados Leves para GitHub Actions
- **Decisão:** Bloquear `.venv/`, `.env`, `data/raw/*` e modelos pesados no `.gitignore`, mas **versionar os CSVs mensais agregados leves (`data/processed/macro_mensal.csv` e `pix_mensal.csv`, < 100 KB)** usando exclusivamente `pathlib` (caminhos relativos) no código.
- **Por quê:** Ao contrário de microdados de centenas de milhares de linhas (Projetos 1 e 2), séries macroeconômicas mensais têm ~70 a ~175 linhas (< 100 KB). Versionar a camada tratada leve permite que o workflow agendado (`.github/workflows/update_data.yml`) atualize automaticamente a base oficial no GitHub todos os meses com rastreabilidade via `git diff`.

## 2. Escolha das Séries Oficiais (BCB SGS + BCB Olinda Pix + IBGE SIDRA)
- **Decisão:** Utilizar `4189` (Selic mensal anualizada base 252) em vez da série diária `432`, combinada com inadimplência >90 dias Total/PJ/PF (`21082`, `21083`, `21084`), estatísticas oficiais do Pix via API OData Olinda (`EstatisticasTransacoesPix`), IPCA (`1737`, `v/63` e `v/2265`) e taxa de desocupação PNAD Contínua Mensal (`6381`, `v/4099`).
- **Por quê:** Todas as séries nascem em granularidade mensal nativa, evitando distorções de agregação diária e permitindo derivar a **Taxa de Juros Real Ex-Post** via equação de Fisher: $(1 + \text{Selic}) / (1 + \text{IPCA}_{12m}) - 1$.

## 3. Prevenção de Correlação Espúria e *Data Leakage* Temporal
- **Decisão:** Aplicar testes **ADF + KPSS** e estimar a **Correlação Cruzada (CCF)** sobre a **1ª diferença estacionária** ($\Delta\text{Selic}_{t-k}$ vs $\Delta\text{Inadimplência}_t$), usando validação *expanding window* (`TimeSeriesSplit`) + holdout final de 12 meses e apenas *lags* causais (sem exógenas futuras contemporâneas).
- **Por quê:** Em economia, duas séries com tendência tendem a apresentar correlação ilusória em nível; diferenciar remove a tendência estocástica e revela a transmissão monetária genuína.

# Trader ES (BTCUSDT 15m)

Projeto completo em Python 3.11+ para neuroevolução (Evolution Strategies) de uma política long/short para BTCUSDT no timeframe de 15 minutos. O código usa apenas `numpy/pandas/pydantic/tqdm/matplotlib` e implementa ES + MLP totalmente em `numpy`.

## Estrutura

- `trader_es/`
  - `config.py` – configurações e validação com Pydantic.
  - `data.py` – carregamento do CSV e geração dos splits walk-forward.
  - `feature_schema.py` – schema central das features do CSV enriched.
  - `features.py` – normalização (StandardScaler) usada no treino.
  - `infer.py` – inferência/backtest usando modelo + scaler salvos.
  - `env.py` – simulador anti-leak (decisão no candle t, execução no open t+1) e backtest.
  - `metrics.py` – métricas financeiras (retorno, drawdown, sharpe, trades, custos).
  - `model.py` – MLP 64x32 com ReLU em numpy.
  - `es.py` – Evolution Strategies clássico (ruído gaussiano, gradiente estimado).
  - `walk_forward.py` – laço de treino/validação 180d/30d com passo de 30d, relatórios e salvamento do melhor modelo.
  - `run.py` – CLI principal (`python -m trader_es.run ...`).
- `tests/` – testes mínimos para métricas e execução t+1.

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Dados

- Espera um CSV enriquecido com cabeçalho: `BTCUSDT-15m-nn-features.csv` (features prontas).
- Ordem das features de entrada:
  `[ret_1, ret_5, delta_sma75, delta_ema13, slope_sma75, slope_ema13, rsi, delta_rsi, atr_pct]`.

## Execução

```bash
python -m trader_es.run \
  --data BTCUSDT-15m-nn-features.csv \
  --out runs/run_001 \
  --seed 42 \
  --strategy walk_forward \
  --fee_rate 0.0004 \
  --slippage 0.0005 \
  --train_days 180 \
  --val_days 30 \
  --step_days 30 \
  --generations 50 \
  --pop_size 256 \
  --sigma 0.05 \
  --lr 0.02 \
  --lambda_dd 0.5 \
  --mu_trades 0.5 \
  --nu_cost 1.0

python -m trader_es.run \
  --data BTCUSDT-15m-nn-features.csv \
  --out runs/run_002 \
  --seed 42 \
  --fee_rate 0.0001 \
  --slippage 0.0003 \
  --train_days 180 \
  --val_days 30 \
  --step_days 30 \
  --generations 500 \
  --pop_size 256 \
  --sigma 0.05 \
  --lr 0.02 \
  --lambda_dd 0.5 \
  --mu_trades 0.5 \
  --nu_cost 1.0
```

Use `--warm_start` para iniciar cada fold com o melhor indivíduo do fold anterior.
Use `--resume` para retomar do último fold concluído (requer `checkpoint.json`).
Use `--init_model` para iniciar o fold 1 a partir de um modelo salvo (`.npz`).

Atalhos via Makefile:

```bash
make train-btc15m
make infer-btc15m
```

- `--features col1,col2,...` permite escolher colunas (por padrão: log returns + indicadores presentes).
- `--processes N` habilita paralelismo opcional no ES.

### Nova estratégia: Long Survival (long-only, sem walk-forward)

Treina em todo o dataset, sem splits, com posição única (USDT ou 100% BTC). Normalização usa média/desvio do dataset inteiro (sem olhar candle t+1 para decidir/execução continua no open t+1).

```bash
python -m trader_es.run \
  --strategy long_survival \
  --data BTCUSDT-15m-nn-features.csv \
  --out runs/ls_001 \
  --start_cash 1000 \
  --generations 50 \
  --pop_size 256 \
  --sigma 0.05 \
  --lr 0.02 \
  --alpha_survival 2.0 \
  --beta_profit 1.0 \
  --mu_trades 0.5 \
  --nu_cost 1.0 \
  --penalty_bust 2.0 \
  --policy_mode softmax_sample \
  --temperature 1.0 \
  --cooldown_steps 0 \
  --bust_floor_pct 0.10
```

Saídas em `--out`:

- `best_model.npz` – pesos do melhor indivíduo pelo fitness survival+profit.
- `report.json` – fitness final, sobrevivência, trades, custos e estatísticas de normalização.
- `artifacts/scaler.json` – StandardScaler salvo.
- `artifacts/features.json` – ordem das features usada.
- `equity_curve.csv` – curva de equity em USDT (força SELL final).
- `plot.png` – gráfico opcional da curva.

#### Logs long_survival
- Cada geração imprime resumo compacto:
  ```
  [ES-LS] gen 3/50 raw_mean=0.1234 raw_std=0.0456 best=0.2010
          bust=4/32 bust_step[min/med/p95]=10/35/80 survivors=20/32 surv_usdt[mean/max]=1105.2/1250.0
          best_usdt=1230.5 best_steps=95 best_trades=4 best_cost=2.5
          earliest_busts=[(2, 900.0, '2020-01-01T00:30Z'), ...]
  ```
- Além do log no stdout, salva `progress.csv` em `--out` com uma linha por geração (`gen,raw_mean,raw_std,bust_count,...`).
- Inicialização das heads tem viés para HOLD (bias +1.0) para evitar flip-flop inicial; use `--policy_mode softmax_sample` e `--temperature` para amostrar ações e aumentar diversidade.
- Bust ocorre quando a equity cai para `bust_floor_pct * start_cash` (default 10%). Ajuste via `--bust_floor_pct`.

## Troubleshooting
- Trades só contam quando ocorre BUY ou SELL; HOLD (ou ações inválidas mascaradas) não incrementam `trades`.
- Taxas (`fee_rate + slippage`) só são cobradas em BUY/SELL executados. Ações inválidas tratadas como HOLD não pagam taxa.
- Se `raw_std` dos rewards ficar muito baixo, confira os logs de contagem média de ações para identificar políticas degeneradas.

## Saídas (em `--out`)

- `best_model.npz` – pesos do melhor modelo (fold de validação com maior retorno).
- `report.json` – métricas por fold e agregadas.
- `artifacts/scaler.json` – StandardScaler salvo.
- `artifacts/features.json` – ordem das features usada.
- `equity_curve.csv` – curva de equity do melhor fold.
- `plot.png` – gráfico opcional da curva de equity (se matplotlib disponível).

## Lógica do backtest

- Ação é decidida com features do candle `t`; execução da posição acontece no `open` do candle `t+1`.
- Custos (`fee_rate + slippage`) aplicados ao mudar de posição.
- Retorno por candle: posição ativa \* (close-open)/open menos custo da troca.

## Testes rápidos

```bash
pytest
```

## Inferência (backtest)

```bash
trader-es-infer \
  --data BTCUSDT-15m-nn-features.csv \
  --model runs/run_001/best_model.npz \
  --artifacts runs/run_001/artifacts \
  --strategy walk_forward
```

## Reprodutibilidade

- Use `--seed` para fixar o gerador de ruído do ES e o init da MLP.

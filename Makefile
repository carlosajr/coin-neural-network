DATA?=BTCUSDT-15m-nn-features.csv
OUT?=runs/run_007
GENERATIONS?=10000
PROCESSES?=10
TRAIN_DAYS?=360
VAL_DAYS?=30
STEP_DAYS?=60

train:
	trader-es --data $(DATA) --out $(OUT) --warm_start --strategy walk_forward --generations $(GENERATIONS) --processes $(PROCESSES) --train_days $(TRAIN_DAYS) --val_days $(VAL_DAYS) --step_days $(STEP_DAYS)

train-reuse:
	trader-es --data $(DATA) --out $(OUT) --warm_start --strategy walk_forward --generations $(GENERATIONS) --processes $(PROCESSES) --train_days $(TRAIN_DAYS) --val_days $(VAL_DAYS) --step_days $(STEP_DAYS) --init_model runs/run_001/best_model.npz

train-resume:
	trader-es --data $(DATA) --out $(OUT) --warm_start --strategy walk_forward --generations $(GENERATIONS) --processes $(PROCESSES) --train_days $(TRAIN_DAYS) --val_days $(VAL_DAYS) --step_days $(STEP_DAYS) --resume

infer-btc15m:
	trader-es-infer --data $(DATA) --model $(OUT)/best_model.npz --artifacts $(OUT)/artifacts --strategy walk_forward

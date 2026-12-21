PY ?= python3

data:
	$(PY) -m roadmap_predictor.cli build-data

tune:
	$(PY) -m roadmap_predictor.cli tune

backtest:
	$(PY) -m roadmap_predictor.cli backtest

learn:
	$(PY) -m roadmap_predictor.cli learn

report:
	$(PY) -m roadmap_predictor.cli report

test:
	$(PY) -m pytest -q

# Judging: `judge-queue` exports items without a verdict to results/judge_queue/;
# verdicts go to data/labels/*.jsonl (see docs/method.md).
all: data backtest learn report

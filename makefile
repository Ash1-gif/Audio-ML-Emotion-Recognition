# ─────────────────────────────────────────────────────────────
# Makefile — common commands for the emotion recognition project
# ─────────────────────────────────────────────────────────────

.PHONY: install test lint clean download-data run-baseline run-hybrid run-all

# ── Environment ──

install:
	pip install -e .
	pip install -r requirements.txt

install-dev:
	pip install -e ".[dev]"
	pip install pytest pytest-cov ruff black

# ── Data ──

download-data:
	python scripts/download_data.py --dataset all

verify-data:
	python scripts/download_data.py --verify-only

# ── Experiments ──

run-baseline:
	python main.py --experiment baseline

run-wav2vec2:
	python main.py --experiment wav2vec2

run-hubert:
	python main.py --experiment hubert

run-hybrid:
	python main.py --experiment hybrid

run-all:
	python main.py --experiment all --compare

# ── Notebooks ──

lab:
	jupyter lab notebooks/

# ── Tests ──

test:
	pytest tests/ -v

test-fast:
	pytest tests/ -v -m "not slow and not gpu"

test-coverage:
	pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

# ── Code quality ──

lint:
	ruff check src/ tests/ main.py

format:
	black src/ tests/ main.py scripts/

# ── Outputs ──

clean-outputs:
	find outputs/ -name "*.png" -delete
	find outputs/ -name "*.csv" -delete
	find outputs/ -name "*.json" -delete
	@echo "Output files cleaned."

clean-checkpoints:
	find models/ -name "*.pt" -delete
	find models/ -name "*.joblib" -delete
	@echo "Checkpoints cleaned."

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@echo "Build artifacts cleaned."
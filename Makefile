.PHONY: run test test-model train-nlu export-nlu train-time export-time bench golden lint

export NLU_MODEL_DIR ?= $(CURDIR)/out/onnx
UV := uv

# Run the trained models on a text: make run TEXT="me lembra de pagar a luz amanhã às 9". No TEXT: an interactive prompt.
# ARGS="--json", "--device cpu", "--now 2026-11-25T16:00", "--verbose" (see src/nlu/run.py)
run:
	$(UV) run python -m nlu.run $(ARGS) $(if $(TEXT),"$(TEXT)")

# Unit tests: no model, no download (about 10 s)
test:
	$(UV) run pytest -m "not model"

# Parity with the golden fixture, speed and memory (needs make train-nlu export-nlu)
test-model:
	$(UV) run pytest -m model

# Fine-tune the joint model (intent, slots, split). The first run installs torch (about 5 GB). Output: out/joint
train-nlu:
	$(UV) run --group train python -m nlu.train

# Export to ONNX: out/onnx/joint.onnx and joint.int8.onnx
export-nlu:
	$(UV) run --group train python -m nlu.export

# Fine-tune the time-phrase tagger. TIME_FREEZE_LAYERS=6 trains only the top layers (less GPU memory)
train-time:
	$(UV) run --group train python -m nlu.time_train

# Export the tagger: out/onnx/time.int8.onnx
export-time:
	$(UV) run --group train python -m nlu.time_export

# Load time, RAM, speed and accuracy, per device; then the time parser
bench:
	$(UV) run python -m nlu.bench $(ARGS)
	@if [ -f "$(NLU_MODEL_DIR)/time.int8.onnx" ]; then $(UV) run python -m nlu.time_bench; else echo "no time.int8.onnx: make train-time export-time"; fi

# Refresh tests/fixtures/golden.json after a new training
golden:
	$(UV) run python -m nlu.golden

lint:
	$(UV) run ruff check src tests

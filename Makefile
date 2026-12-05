IMAGE := voiceaudit
ENVFILE := $(if $(wildcard .env),--env-file .env,)
LLM := $(if $(wildcard .env),--llm,)

.PHONY: run build serve test eval bench local

# Build and audit the sample calls end to end. Offline: no key needed.
run: build
	docker run --rm $(IMAGE)

build:
	docker build -q -t $(IMAGE) .

# Dashboard on http://localhost:8000 (uses Gemini only if .env has a key).
serve: build
	docker run --rm -p 127.0.0.1:8000:8000 $(ENVFILE) $(IMAGE) voiceaudit serve --host 0.0.0.0 --db /tmp/voiceaudit.db $(LLM)

test: build
	docker run --rm $(IMAGE) pytest -q -p no:cacheprovider

eval: build
	docker run --rm $(IMAGE) sh -c "python scripts/evaluate.py && python scripts/evaluate_calls.py --sweep && python scripts/evaluate_calls.py --data data/dev.txt"

bench: build
	docker run --rm $(IMAGE) python scripts/benchmark.py

# Without Docker (needs uv).
local:
	uv run --frozen voiceaudit audit

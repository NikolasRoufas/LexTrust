PY ?= python
.PHONY: install test lint data verify baselines evaluate
install:   ; $(PY) -m pip install -e ".[models,dev]"
test:      ; $(PY) -m pytest -q tests
lint:      ; ruff check lextrust tests scripts experiments examples
data:      ; lextrust download && lextrust build && lextrust validate
verify:    ; $(PY) scripts/verify_build.py
baselines: ; lextrust train --model tfidf
evaluate:  ; lextrust evaluate

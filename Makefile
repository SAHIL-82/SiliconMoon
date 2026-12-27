# SiliconMoon. The EDA tools are found on PATH, in $OSS_CAD_SUITE or in ~/oss-cad-suite.
#
# Agents: the Stage-0 governor reads this file. It lets `make` through because every target below that
# starts a solver goes through an engine, and the engines lint first and stop at the first warning.

PYTHON ?= python3
PORT   ?= 8765
ARGS   ?=
PY     := .venv/bin/python3

.PHONY: help setup lint test reports report-wave report-formal report-accel report-ppa dashboard benchmark

help:
	@echo "make setup      .venv, packages, and this checkout's paths in the MCP configs (run it in every clone)"
	@echo "make lint       Stage-0 lint of all benchmark RTL, which also opens the gate for agents"
	@echo "make test       the whole test suite"
	@echo "make reports    run all four engines and write the dashboard's data and the walkthrough (-j3 is faster)"
	@echo "make dashboard  show it on http://127.0.0.1:$(PORT)/"
	@echo "make benchmark  A/B ablation into work/eval/ (ARGS=--readme renews the tables in README.md)"

setup:
	@$(PYTHON) -c 'import sys; sys.exit("Python 3.12 or later is needed: make setup PYTHON=python3.12" if sys.version_info < (3, 12) else 0)'
	test -x $(PY) || $(PYTHON) -m venv .venv
	$(PY) -m pip install --quiet --disable-pip-version-check -r requirements.txt
	$(PY) mcp-app/server.py --register
	@$(PY) benchmarks/bench.py lint || { echo "The packages are installed, but the EDA tools are not working yet: see Requirements in README.md"; exit 1; }

$(PY):
	@echo "There is no .venv yet: run make setup"; exit 1

lint: $(PY)
	$(PY) benchmarks/bench.py lint

test: $(PY)
	$(PY) -m pytest -q $(ARGS)

# The engines do not depend on each other, so `make -j3 reports` runs three of them at a time.
reports: report-wave report-formal report-accel report-ppa
	$(PY) mcp-app/server.py --walkthrough

report-wave: $(PY)
	$(PY) benchmarks/bench.py report

# The shipped CPU has a bug, so there the only right outcome is exit status 1: refuted.
report-formal: $(PY)
	$(PY) engines/cpu_formal/cegar_loop.py cpu_ooo_pipeline --variant shipped; test $$? -eq 1
	$(PY) engines/cpu_formal/cegar_loop.py cpu_ooo_pipeline --variant golden
	$(PY) engines/cpu_formal/tcb.py certify work/cpu_formal/cpu_ooo_pipeline/golden/proof_graph.json

report-accel: $(PY)
	$(PY) engines/accel_opt/two_loop.py

report-ppa: $(PY)
	$(PY) engines/ppa_postsilicon/fix_auditor.py report

dashboard: $(PY)
	$(PY) mcp-app/server.py --preview --port $(PORT)

benchmark: lint
	$(PY) eval/run_benchmark.py $(ARGS)

.PHONY: setup test check smoke core extension report slides

setup:            ## install the package with development tools
	pip install -r requirements.txt && pip install -e . --no-deps

test:             ## unit and behavioural tests (offline, synthetic data)
	pytest

check:            ## lint, formatting and ground-truth quarantine
	ruff check . && ruff format --check . && selftrain check-quarantine

smoke:            ## full pipeline on synthetic data, about a minute
	selftrain suite configs/suites/smoke.yaml --results build/smoke

core:             ## T1: threshold sweep and matched controls, 3 seeds
	selftrain suite configs/suites/core.yaml

extension:        ## T2: filter shootout, 3 seeds
	selftrain suite configs/suites/extension.yaml

report:           ## rebuild every table and figure from results/raw
	selftrain report

slides:           ## rebuild the presentation from results
	python scripts/build_slides.py

# Reproduce the results: train your GAT, run the GraphAny baseline, print one comparison.
#
# Prerequisites (see SETUP.md):
#   git clone --recurse-submodules <this repo>
#   your own Python env for train_gat_reddit2.py
#   a separate conda env for GraphAny, built from third_party/GraphAny/environment.yaml
SHELL := /bin/bash

CONFIG            ?= config.yaml
GRAPHANY_ENV_FILE ?= graphany.env

.PHONY: reproduce train graphany compare check-submodule

reproduce: train graphany compare

check-submodule:
	@test -f third_party/GraphAny/graphany/run.py || { \
	  echo "GraphAny submodule is empty. Run: git submodule update --init --recursive" >&2; \
	  exit 1; }

train:
	python train_gat_reddit2.py --config $(CONFIG)

graphany: check-submodule
	bash scripts/run_graphany.sh $(GRAPHANY_ENV_FILE)

compare:
	python scripts/compare.py --config $(CONFIG) --graphany-dir results/graphany

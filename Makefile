# Two pixi environments from one pixi.toml / pixi.lock:
#   default   -> train_gat_reddit2.py
#   graphpfn  -> train_graphpfn_reddit2.py
#
# First time (maintainer):   make lock && make install && make check
# Anyone reproducing:        make install && make check && make reproduce
SHELL := /bin/bash

PIXI       ?= pixi
GAT_CONFIG ?= config.yaml
PFN_CONFIG ?= config_graphpfn.yaml
# --locked: refuse to run if pixi.lock is missing or out of date with pixi.toml,
# so everyone runs exactly the locked versions.
RUN := $(PIXI) run --locked

.PHONY: help lock install check train-gat train-graphpfn reproduce shell-gat shell-graphpfn clean-envs

help:  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

lock:  ## solve both environments and write pixi.lock (maintainer; commit the result)
	$(PIXI) lock

install:  ## create both environments exactly as pinned in pixi.lock
	$(PIXI) install --locked -e default
	$(PIXI) install --locked -e graphpfn

check:  ## confirm each env imports its packages, sees the GPU, and has one torch
	$(RUN) -e default python -c "import torch, torch_geometric, pyg_lib; \
	print(f'gat:      torch {torch.__version__} | cuda {torch.version.cuda} | gpu {torch.cuda.is_available()} | pyg {torch_geometric.__version__}')"
	$(RUN) -e graphpfn python -c "import torch, dgl, graphpfn, torch_geometric, pyg_lib; \
	print(f'graphpfn: torch {torch.__version__} | cuda {torch.version.cuda} | gpu {torch.cuda.is_available()} | dgl {dgl.__version__}')"
	@if $(PIXI) list -e graphpfn | grep -qE '^torch[[:space:]]'; then \
	  echo "ERROR: the graphpfn env has a PyPI 'torch' next to conda 'pytorch'. Check [workspace.conda-pypi-map]." >&2; \
	  exit 1; \
	fi
	@echo "OK: graphpfn env has a single (conda) torch"

train-gat:  ## train the GAT
	$(RUN) -e default python train_gat_reddit2.py --config $(GAT_CONFIG)

train-graphpfn:  ## fine-tune GraphPFN
	$(RUN) -e graphpfn python train_graphpfn_reddit2.py --config $(PFN_CONFIG)

reproduce: train-gat train-graphpfn  ## run both

shell-gat:  ## interactive shell in the GAT env
	$(PIXI) shell -e default

shell-graphpfn:  ## interactive shell in the GraphPFN env
	$(PIXI) shell -e graphpfn

clean-envs:  ## delete installed environments (pixi.lock is kept)
	rm -rf .pixi/envs
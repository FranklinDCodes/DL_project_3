#! /bin/bash


conda create -n gnn -c pyg -c dglteam/label/th24_cu118 -c pytorch -c nvidia -c conda-forge \
    python=3.11 "pytorch=2.4" "pytorch-cuda=11.8" "dgl=2.4" \
    pytorch-sparse pytorch-scatter "mkl<2024.1" pandas pyyaml

conda activate gnn
python -c "import torch; print(torch.__version__, torch.version.cuda)"   # expect 2.4.x 11.8

pip install torch_geometric
pip install --no-deps graphpfn

pip install delu einops huggingface-hub optuna scikit-learn pydantic




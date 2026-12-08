#! /bin/bash

#SBATCH --account=bs-fgdoane42
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/out.log
#SBATCH --error=logs/out.log

source ../gnn_env/bin/activate

python -u src/main.py --config $1 2>&1 | while IFS= read -r line; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $line"
done

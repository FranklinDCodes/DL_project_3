#! /bin/bash

#SBATCH --account=bs-fgdoane42
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/out.log
#SBATCH --error=logs/out.log

conda activate gnn

python -u src/fine_tune.py --config $1 2>&1 | while IFS= read -r line; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $line"
done

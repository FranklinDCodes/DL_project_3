#! /bin/bash

#SBATCH --account=bs-fgdoane42
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/lora_test.log
#SBATCH --error=logs/out.log

conda activate gnn

python -u src/lora.py 2>&1 | while IFS= read -r line; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $line"
done

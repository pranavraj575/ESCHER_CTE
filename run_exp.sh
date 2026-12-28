#!/usr/bin/env bash

#SBATCH --partition=cpu_epyc7282
#SBATCH --time=180:00:00
#SBATCH --exclude=marvel-0-29
#SBATCH --cpus-per-task=32

source ~/.bashrc
conda activate ESCHER_CTE

bash $1
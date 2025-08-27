#!/bin/bash -l
#SBATCH --job-name="gral_timeseries"
#SBATCH --account="em05"
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-core=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=debug
#SBATCH --constraint=mc


/users/lconstan/pyenv/bin/python /users/lconstan/gramm-gral-python-package/examples/extract_fields_timeserie.py

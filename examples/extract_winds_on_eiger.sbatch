#!/bin/bash -l
#SBATCH --job-name="gralcat_winds"
#SBATCH --account="em05-0"
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-core=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=normal
#SBATCH --constraint=mc


/users/lconstan/pyenv/bin/python -m pygg.catalogue /users/lconstan/gramm-gral-python-package/examples/config_match2obs.yaml --catalogue gral_winds

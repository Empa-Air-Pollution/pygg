#!/bin/bash -l
#SBATCH --job-name="gral_catalogue"
#SBATCH --account="em05"
#SBATCH --time=24:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-core=1
#SBATCH --ntasks-per-node=36
#SBATCH --cpus-per-task=1
#SBATCH --partition=normal
#SBATCH --constraint=mc
#SBATCH --hint=nomultithread

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

#source /users/lconstan/gramgral/gg/bin/activate

python /users/lconstan/gramgral/gramm-gral-python-package/examples/create_gral_catalogue.py
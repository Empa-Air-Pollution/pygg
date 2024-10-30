#!/bin/bash -l
#SBATCH --job-name="concentration_map"
#SBATCH --account="em05"
#SBATCH --time=02:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-core=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=normal
#SBATCH --constraint=mc

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

export EASYBUILD_PREFIX=/store/empa/em05/easybuild

export ECCODES_DEFINITION_PATH=/apps/dom/UES/jenkins/7.0.UP03/21.09/dom-mc/software/ecCodes/2.23.0-CrayGNU-21.09/share/eccodes/definitions

module load daint-mc
module load EasyBuild-custom

module load cray-python

module load matplotlib
module load numpy
module load ecCodes
module load PROJ

# easybuilds
module load GEOS
module load GDAL


source /users/lconstan/gramgral/gg/bin/activate

python /users/lconstan/gramgral/gramm-gral-python-package/plots/concentration_map.py
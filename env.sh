#!/bin/bash

# Initialize conda for this shell
source "$HOME/miniconda3/etc/profile.d/conda.sh"

# Activate environment
conda activate nerfstudio

# Environment variables
export PYTHONPATH="$PYTHONPATH:$HOME/nerfstudio/submodules/simple-knn"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

echo "Activated: $CONDA_DEFAULT_ENV"
echo "PYTHONPATH: $PYTHONPATH"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
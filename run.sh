#!/bin/bash

# Usage: ./run.sh [--c|--v|--t|--a]
arg="${1:-"--a"}"


# Configuration variables
rootDir="Rec-Sys-Challenge-Github-Repo" # Where the root of the implementation is located
embeddingsDir="./results/embeddings"   # Directory to store embeddings
#dataDir="data"                         # Directory where source data is located
dataDir="/home/jovyan/shared/194.035-2025S/data/group_project/data_new"
python="python"                         # Use "python" or "python3" depending on your environment
export PYTHONPATH="$rootDir"

# Run the create_embeddings script
run_create() {
    $python -m baseline.aggregated_features_baseline.create_embeddings \
        --data-dir "$dataDir" \
        --embeddings-dir "$embeddingsDir"
}

# Rrun the validate_embeddings script
run_validate() {
    $python -m validator.run \
        --data-dir "$dataDir" \
        --embeddings-dir "$embeddingsDir"
}

# Run the training_pipeline script insatlling neptune before
run_train() {
    pip install -U 'neptune>=1.0' &&
    $python -m training_pipeline.train \
        --data-dir "$dataDir" \
        --embeddings-dir "$embeddingsDir" \
        --tasks churn propensity_category propensity_sku \
        --log-name ./results/logs/baseline_run \
        --accelerator gpu \
        --devices 1 \
        --disable-relevant-clients-check
}

case "$arg" in
  --c)
    run_create
    ;;
  --v)
    run_validate
    ;;
  --t)
    run_train
    ;;
  --a)
    run_create
    run_validate
    run_train
    ;;
  *)
    echo "Invalid option: $arg"
    echo "Usage: $0 [--c|--v|--t|--a]"
    exit 1
    ;;
esac
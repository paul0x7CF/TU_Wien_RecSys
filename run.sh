#!/bin/bash

# Configuration variables
rootDir="Rec-Sys-Challenge-Github-Repo"
embeddingsDir="../results/embeddings"  # Directory to store embeddings
dataDir="data"                         # Directory where source data is located
python="python"                       # Use "python" or "python3" depending on your environment

# Change into the project directory and run the embeddings script
cd "$rootDir" && $python -m baseline.aggregated_features_baseline.create_embeddings --data-dir "../$dataDir" --embeddings-dir "$embeddingsDir"

Add your Documentation here. The description can be found on [TUWEL](https://tuwel.tuwien.ac.at/mod/page/view.php?id=2495021)

The folder Rec-Sys-Challenge-Github-Repo contains the [Synerise RecSys Challenge 2025 Githuib-Repo](https://github.com/Synerise/recsys2025) (accessed 20. 4. 2025)

# Recommender System Challenge - Group 11



## Project Setup 

The project is executed from the following directory:
/home/jovyan/groups/194.035-2025S/Group_11/Group_Project

A modular approach is used. Each calculator is implemented as a separate Python file located in:

Rec-Sys-Challenge-Github-Repo/baseline/aggregated_features_baseline/calculators/

Start by making sure that a folder named 'data' exists in the root directory and contains the necessary data.

Then execute the script 'run.sh' :

chmod +x run.sh

## Directory Structure

After running the embedding creation step, the generated files (such as client_ids and embeddings) will be stored in:

Group_11/Group_Project/results/baseline/

During training, logs are automatically saved as .csv files in the following directory:

results/logs/

Later, these logs are used by the evaluation script to compute metrics and provide a summarized overview.



## Model Training 

To begin training, first navigate to the repository directory:
cd Rec-Sys-Challenge-Github-Repo

Then run the following command:

PYTHONPATH=./Rec-Sys-Challenge-Github-Repo \
  python -m training_pipeline.train \
    --data-dir ./data \
    --embeddings-dir ./results/baseline \
    --tasks churn propensity_category propensity_sku \
    --log-name ./results/logs/baseline_run \
    --accelerator gpu \
    --devices 1 \
    --disable-relevant-clients-check


## Running Validation

The model can be validated by running the following command from the root directory:

PYTHONPATH=./Rec-Sys-Challenge-Github-Repo \
python -m validator.run \
  --data-dir ./data \
  --embeddings-dir ./results/baseline

```python

```

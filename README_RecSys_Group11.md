Add your Documentation here. The description can be found on [TUWEL](https://tuwel.tuwien.ac.at/mod/page/view.php?id=2495021)

The folder Rec-Sys-Challenge-Github-Repo contains the [Synerise RecSys Challenge 2025 Githuib-Repo](https://github.com/Synerise/recsys2025) (accessed 20. 4. 2025)

# Recommender System Challenge - Group 11



## Project Setup 


The project is executed from the following directory:
`/home/jovyan/groups/194.035-2025S/Group_11/Group_Project`



Start by making sure that a folder named 'data' exists in the root directory and contains the necessary data.


## Directory Structure

A modular approach is used. Each calculator is implemented as a separate Python file located in:

`Rec-Sys-Challenge-Github-Repo/baseline/aggregated_features_baseline/calculators/`

After running the embedding creation step, the generated files (such as client_ids and embeddings) will be stored in:

`Group_11/Group_Project/results/embeddings/`

During training, logs are automatically saved as .csv files in the following directory:

`results/logs/`

Later, these logs are used by the evaluation script to compute metrics and provide a summarized overview.


The project is executed from the following directory:
`/home/jovyan/groups/194.035-2025S/Group_11/Group_Project`


### Note

Follow these steps if there are some problems with running the code from the shared directory, or you are not running on an enviroment simular to the provided jupyterhub one.
- add the data folder in the root directory `/Group_project/data` (can alternatively also be a symlink)
- adjust the `data-dir` argument in the following commands to `./data`

## Approach

Our approach is based on the baseline implementation provided by the challenge authors, which uses Feature Aggregation.

A modular approach is used. We provide different Components that play an interlocking role and allow us to combine different types of generic components with different parameters in order to generate the desired features. First we have Calculators, which get a list of events of the same type and some additional parameters and generate the features according to their specification. Then we have modifiers, which execute a calculator for a subset of the events. And as the last component, transformators, which apply transformations to the feature vectors resulting from a caclulator.

The Calculators can be viewed in the following directory, modifiers and transformatos are provided in the subsequent subdirectories.

`Rec-Sys-Challenge-Github-Repo/baseline/aggregated_features_baseline/calculators/`

The baseline implementation only allowed for Calculators that used a single event type (per instance), we extended this approach to potentially provide multiple event types which allows us to caclualte cross event metrics (e.g. proportion of items in shopping cart and actually bought).

After developing the different components, we used combinations of the individual parts with varying paramters and chose the combination where the created embeddings provided the best results (along those evaluated).

## Automatically Run The Scripts

Go to the root directory `./Group_Project`

Make sure you have the right to run the script: `chmod +x run.sh`

Run the script: `./run.sh [--c|--v|--t|--a]`
* `--c` — Create embeddings only
* `--v` — Validate embeddings only
* `--t` — Train model only
* `--a` — Run **all** steps (create → validate → train)
* *No argument* defaults to `--a` (all steps)
  
The scripts from the Manually section will now run automatically. <br>
**The data path is predefined as:**<br>`"/home/jovyan/shared/194.035-2025S/data/group_project/data_new"`

## Manually Run The Scripts


To begin training, first navigate to the root repository directory:
`./Group_Project`

### Create Embeddings

The Embeddings can be created by running the following command from the root directory:

```python
PYTHONPATH=./Rec-Sys-Challenge-Github-Repo \
  python -m baseline.aggregated_features_baseline.create_embeddings \
    --data-dir "/home/jovyan/shared/194.035-2025S/data/group_project/data_new" \
    --embeddings-dir ./results/embeddings
```


### Running Validation

The model can be validated by running the following command from the root directory:

```python
PYTHONPATH=./Rec-Sys-Challenge-Github-Repo \
    python -m validator.run \
      --data-dir "/home/jovyan/shared/194.035-2025S/data/group_project/data_new" \
      --embeddings-dir ./results/embeddings
```

### Model Training 



Then run the following command:

```python
PYTHONPATH=./Rec-Sys-Challenge-Github-Repo \  
  python -m training_pipeline.train \
    --data-dir "/home/jovyan/shared/194.035-2025S/data/group_project/data_new" \
    --embeddings-dir ./results/embeddings \
    --tasks churn propensity_category propensity_sku \
    --log-name ./results/logs/baseline_run \
    --accelerator gpu \
    --devices 1 \
    --disable-relevant-clients-check
```
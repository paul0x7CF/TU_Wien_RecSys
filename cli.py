import click
import subprocess
from environment import rootDir, python, dataDir, embeddingsDir, accelerator, devices

def run_shell(cmd):
    subprocess.run(cmd, shell=True, check=True)

@click.group()
def cli():
    pass

@cli.command()
def embeddings():
    run_shell(f"cd {rootDir} && {python} -m baseline.aggregated_features_baseline.create_embeddings --data-dir {dataDir} --embeddings-dir {embeddingsDir}")

@cli.command()
@click.option("--name", default=None, help="The name of the experiment")
def train(name):
    if name == None:
      dateString = subprocess.check_output("date +%Y-%m-%d_%H-%M-%S", shell=True).decode().strip()
      name = "exp_" + dateString
    
    run_shell(f"cd {rootDir} && {python} -m training_pipeline.train --data-dir {dataDir} --embeddings-dir {embeddingsDir} --tasks churn propensity_category propensity_sku --log-name {name} --accelerator {accelerator} --devices {devices} --disable-relevant-clients-check")
    
@cli.command()
def validate():
    run_shell(f"cd {rootDir} && {python} -m validator.run --data-dir {dataDir} --embeddings-dir {embeddingsDir}")

if __name__ == '__main__':
    cli()
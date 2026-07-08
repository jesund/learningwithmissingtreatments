# Semi-Synthetic Experiments

## Data Sources

Download the required datasets and place them in the `data/` folder:

1. **Project STAR**: Download from [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=hdl:1902.1/10766)
   - File: `STAR_Students.sav`

2. **Voting (Gerber et al. 2008)**: Download from [ISPS Yale](https://isps.yale.edu/research/data/d001) (data file D001F01)
   - File: `GerberGreenLarimer_APSR_2008_social_pressure.csv`

## Reproducing the Experiments

Each iteration may be run with the following commands:

```bash
python -m run_experiment_mccar <model> <rper> <seed> <dataset> <mode>
python -m run_experiment <model> <rper> <seed> <dataset> <mode>
```
The first command runs an experiment with missingness following the MAR assumptions. The second command runs an experiment with missingness following MCCAR assumptions. Each command takes the following parameters:

- `model`:  `MTRNET`, `DRMART2`, `DRCC`, `DRMCCAR`, or `RISK`
- rper: Treatment missingness rate (float: 0.1-0.9)
- seed: Random seed (int: 0-9)
- dataset: `star` or `gerber`
- mode: Randomness source:
    - `r`: Missingness generation
    - `split`: Train-test split
    - `model`: Model initialization/random seed

For example, to run `DRCC` on the Gerber dataset with 10\% missingness in the MCCAR setting and varying missing treatments, we run:

```
python -m run_experiment_mccar DRCC 0.1 0 gerber r
python -m run_experiment_mccar DRCC 0.1 1 gerber r
python -m run_experiment_mccar DRCC 0.1 2 gerber r
python -m run_experiment_mccar DRCC 0.1 3 gerber r
python -m run_experiment_mccar DRCC 0.1 4 gerber r
python -m run_experiment_mccar DRCC 0.1 5 gerber r
python -m run_experiment_mccar DRCC 0.1 6 gerber r
python -m run_experiment_mccar DRCC 0.1 7 gerber r
python -m run_experiment_mccar DRCC 0.1 8 gerber r
python -m run_experiment_mccar DRCC 0.1 9 gerber r
```

All plots and tables can be reproduced using `plots.ipynb`.
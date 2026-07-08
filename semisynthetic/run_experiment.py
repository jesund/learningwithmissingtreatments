"""
Run an experiment
"""

import os
import argparse

from loguru import logger

import pandas as pd
import numpy as np

from src.preprocessing.gerber import preprocess_gerber
from src.preprocessing.star import preprocess_star

from src.models.MTRNET.tuning import get_MTRNET_preds
from src.models.DRTMAR import get_DRTMART_two_split_preds
from src.models.DRCC import get_DRCC_preds
from src.models.DRMCCAR import get_DRMCCAR_preds
from src.models.RiskModel import get_risk_preds
from src.models.IPW import get_IPW_preds
from src.models.OutcomeMAR import get_Outcome_MAR


MODEL_LOOKUP = {
    'MTRNET': get_MTRNET_preds,
    'DRTMART2': get_DRTMART_two_split_preds,
    'DRCC': get_DRCC_preds,
    'DRMCCAR': get_DRMCCAR_preds,
    'RISK': get_risk_preds,
    'IPW': get_IPW_preds,
    'Outcome': get_Outcome_MAR
}

DATASET_LOOKUP = {
    'gerber': (preprocess_gerber, 'classification'),
    'star': (preprocess_star, 'regression'),
}

def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument('model', type=str, help='model to train')
    parser.add_argument('rper', type=float, help='Percentage of missing treatments')
    parser.add_argument('seed', type=int, help='Random seed for reproducibility')
    parser.add_argument('dataset', type=str, help='Name of the dataset to use')
    parser.add_argument('mode', choices=['r', 'split', 'model'], help='Randomness mode')
    
    return parser.parse_args()


def run_experiment(model, observation_level, seed, dataset, mode):
    
    logger.info(f"Experiment with model {model}, missingness {observation_level}, seed {seed}, mode {mode}, on dataset {dataset}")
    
    preprocess_func, task = DATASET_LOOKUP[dataset]

    r_missingness_seed = seed if mode == 'r' else 1
    train_test_split_seed = seed if mode == 'split' else 1
    model_seed = seed if mode == 'model' else 1

    if not os.path.exists(f'results/{dataset}/{mode}/{model}/r_{str(observation_level)}_{str(seed)}.csv'):
        X_train, X_test, y_train, y_test = preprocess_func(observed_level=observation_level,
            r_missingness_seed=r_missingness_seed, train_test_split_seed=train_test_split_seed)
        
        # initial results dataframe
        df = pd.DataFrame()
        df['Y'] = y_test
        df['A'] = X_test['A']
        df['R'] = X_test['R']
        
        # get predictions
        model_func = MODEL_LOOKUP[model]
        df['preds'] = model_func(X_train, X_test, y_train, model_seed, task)
            
        logger.info("Saving Results!")
        if model == 'RISK':
                        
            # treat those in the middle
            dfc = df.copy()
            dfc['preds'] = abs(dfc['preds'] - np.median(dfc['preds']))
            # and now those closest to the median are ranked lowest, so we need to reverse the order
            dfc['preds'] = dfc['preds'].max() - dfc['preds']
            os.makedirs(f"results/{dataset}/{mode}/RISK_MED", exist_ok=True)
            dfc.to_csv(f"results/{dataset}/{mode}/RISK_MED/r_{str(observation_level)}_{str(seed)}.csv")
            
            # treat those with the lowest predicted outcomes
            dfc = df.copy()
            dfc['preds'] = dfc['preds'].max() - dfc['preds']
            os.makedirs(f"results/{dataset}/{mode}/RISK_HIGH", exist_ok=True)
            dfc.to_csv(f"results/{dataset}/{mode}/RISK_HIGH/r_{str(observation_level)}_{str(seed)}.csv")
                
        else:
            os.makedirs(f"results/{dataset}/{mode}/{model}", exist_ok=True)
            # keep index as an additional sanity check that results are comparable
            df.to_csv(f"results/{dataset}/{mode}/{model}/r_{str(observation_level)}_{str(seed)}.csv")
        
    
    else:
        logger.info("existing file found.. not running experiment")
    

if __name__ == '__main__':
    
    # Parse command line arguments
    args = parse_arguments()
    
    run_experiment(args.model, args.rper, args.seed, args.dataset, args.mode)
    
    logger.info("Experiment complete!")
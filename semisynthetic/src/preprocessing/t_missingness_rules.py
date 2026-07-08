"""
This file contiains the treatment missingness rules used in the experiments
"""

import pandas as pd
import numpy as np 

def incremental_sampling(df, rps, level, seed = 1):
    """
    Incrementally sample data based on the r propensity score (rps) of each observation.
    """
    n = len(df)
    
    # set random seed
    np.random.seed(seed)
    
    # Normalize probabilities and sample indices
    probs = rps.astype(np.float64) / np.sum(rps.astype(np.float64))
    all_indices = np.random.choice(n, size=n, p=probs, replace=False)
        
    return all_indices[:int(level * n)]

def generate_continuous_missingness(df, q):
        
    # ensure non-zero
    y_thres = np.quantile(df['Y'], q)
    score = (df['Y'] < y_thres)*(df['gktyears'] + 1) + .1
    
    return score

def generate_binary_missingness(df, q):
    
    # use observed level as a weight
    score = q*(df['Y'])*(df['age'] - df['age'].min() + 1) + .1
        
    return score

def generate_continuous_missingness_mccar(df, observed_level):
        
    # ensure non-zero
    thres = np.quantile(df['gktyears'], observed_level)
    score = .8*(df['gktyears'] < thres) + .1
    
    return score

def generate_binary_missingness_mccar(df, q):
    
    thres = np.quantile(df['age'], q)
    score = .8*(df['age'] < thres) + .1
        
    return score


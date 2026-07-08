"""
This file preprocess the gerber (social pressure and voting) dataset

# Gerber columns that 
# - p2004_mean: Mean voting history in Primary 2004 on Neighbors Mailer
# - g2004_mean: Mean voting history in General 2004 on Neighbors Mailer
# - numberofnames: Number of names on Neighbors mailer, if assigned to Neighbors
# - cluster: id number for geographic cluster
"""

import pandas as pd
import numpy as np

from src.preprocessing.t_missingness_rules import (incremental_sampling, 
                                                   generate_binary_missingness,
                                                   generate_binary_missingness_mccar)

from sklearn.model_selection import train_test_split


def preprocess_gerber(observed_level = 1, r_missingness_seed = 1, 
                      train_test_split_seed = 1):

    raw = pd.read_csv("data/GerberGreenLarimer_APSR_2008_social_pressure.csv")
    df = raw[raw['treatment'].isin([' Control', ' Neighbors'])].copy() 

    # Change yob to age 
    df['age'] = 2006 - df['yob']

    # create treatment and outcome variables
    df['A'] = np.where(df['treatment'] == ' Neighbors', 1, 0)

    assert df['A'].sum() == 38201, "n_treated should be 38201"

    df['Y'] = np.where(df['voted'] == 'Yes', 1, 0)

    assert df['Y'].sum() == 71168, "total votes should be 71168"

    # drop treatment, hh_id, cluster, voted, yob
    df = df.drop(['hh_id', 'treatment', 'cluster', 'voted', 'yob', 'p2004_mean', 'g2004_mean', 'numberofnames'], axis = 1)

    # convert categorical to dummy variables
    df = pd.get_dummies(df, drop_first=True)

    # reset index
    df = df.reset_index(drop = True)

    # generate treatment missingness
    rps = generate_binary_missingness(df, observed_level)

    sampled_indices = incremental_sampling(df, rps, observed_level, seed = r_missingness_seed)
    df['R'] = 0
    df.loc[sampled_indices, 'R'] = 1

    # get splits
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop('Y', axis = 1), df['Y'], test_size=0.2, random_state=train_test_split_seed, 
        stratify = df['Y']
    )

    return X_train, X_test, y_train, y_test



def preprocess_gerber_mccar(observed_level = 1, r_missingness_seed = 1, 
                                train_test_split_seed = 1):

    raw = pd.read_csv("data/GerberGreenLarimer_APSR_2008_social_pressure.csv")
    df = raw[raw['treatment'].isin([' Control', ' Neighbors'])].copy() 

    # Change yob to age 
    df['age'] = 2006 - df['yob']

    # create treatment and outcome variables
    df['A'] = np.where(df['treatment'] == ' Neighbors', 1, 0)

    assert df['A'].sum() == 38201, "n_treated should be 38201"

    df['Y'] = np.where(df['voted'] == 'Yes', 1, 0)

    assert df['Y'].sum() == 71168, "total votes should be 71168"

    # drop treatment, hh_id, cluster, voted, yob
    df = df.drop(['hh_id', 'treatment', 'cluster', 'voted', 'yob', 'p2004_mean', 'g2004_mean', 'numberofnames'], axis = 1)

    # convert categorical to dummy variables
    df = pd.get_dummies(df, drop_first=True)

    # reset index
    df = df.reset_index(drop = True)

    # generate treatment missingness
    rps = generate_binary_missingness_mccar(df, observed_level)

    sampled_indices = incremental_sampling(df, rps, observed_level, seed = r_missingness_seed)
    df['R'] = 0
    df.loc[sampled_indices, 'R'] = 1

    # get splits
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop('Y', axis = 1), df['Y'], test_size=0.2, random_state=train_test_split_seed, 
        stratify = df['Y']
    )

    return X_train, X_test, y_train, y_test

     


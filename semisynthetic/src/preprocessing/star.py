
import pandas as pd
import numpy as np

from src.preprocessing.t_missingness_rules import (incremental_sampling,
                                                   generate_continuous_missingness_mccar,
                                                   generate_continuous_missingness)

from sklearn.model_selection import train_test_split


def preprocess_star(observed_level = 1, r_missingness_seed = 1, 
                    train_test_split_seed = 1):

    df = pd.read_spss("data/STAR_Students.sav")

    excluded_prefixes = ['g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'g7', 'g8', 'hs']

    filtered_columns = [
        column for column in df.columns
        if not column.endswith('x') and not any(column.startswith(prefix) for prefix in excluded_prefixes)
    ]

    df_k = df[filtered_columns]
    df_k = df_k.loc[df_k['flaggk'] == 'YES']
    df_k = df_k[df_k['gkclasstype'] != 'REGULAR + AIDE CLASS']

    class_mapping = {'REGULAR CLASS': 0, 'SMALL CLASS': 1}
    df_k['A'] = df_k['gkclasstype'].map(class_mapping)

    df_k = df_k.dropna(subset=['gktreadss', 'gktmathss', 'gktlistss', 'gkwordskillss'])
    df_k['Y'] = df_k['gktreadss']+df_k['gktmathss']+df_k['gktlistss']+df_k['gkwordskillss']

    cols = ['gender', 'race', 'birthmonth', 'gksurban', 'gktgen', 'gktrace', 
            'gktyears', 'gkpresent', 'gkabsent', 'Y', 'A',
            'gkthighdegree', 'gktcareer', 'gkfreelunch', 'gkrepeat', 'gkspeced', 'gkspecin']

    df = df_k[cols]

    df.loc[:, 'gkpresent'] = df['gkpresent'].fillna(df['gkpresent'].median(skipna=True))
    df.loc[:, 'gkabsent'] = df['gkabsent'].fillna(df['gkabsent'].median(skipna=True))
    
    df = pd.get_dummies(df, 
                        columns=df.select_dtypes(include=['category']).columns, 
                        drop_first = True)

    # reset index
    df = df.reset_index(drop = True)

    # generate treatment missingness
    rps = generate_continuous_missingness(df, observed_level)
    
    sampled_indices = incremental_sampling(df, rps, observed_level, seed = r_missingness_seed)
    df['R'] = 0
    df.loc[sampled_indices, 'R'] = 1

    # # # get splits
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop('Y', axis = 1), df['Y'], test_size=0.2, random_state=train_test_split_seed, 
    )
    
    return X_train, X_test, y_train, y_test 


def preprocess_star_mccar(observed_level = 1, r_missingness_seed = 1, 
                    train_test_split_seed = 1):

    df = pd.read_spss("data/STAR_Students.sav")

    excluded_prefixes = ['g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'g7', 'g8', 'hs']

    filtered_columns = [
        column for column in df.columns
        if not column.endswith('x') and not any(column.startswith(prefix) for prefix in excluded_prefixes)
    ]

    df_k = df[filtered_columns]
    df_k = df_k.loc[df_k['flaggk'] == 'YES']
    df_k = df_k[df_k['gkclasstype'] != 'REGULAR + AIDE CLASS']

    class_mapping = {'REGULAR CLASS': 0, 'SMALL CLASS': 1}
    df_k['A'] = df_k['gkclasstype'].map(class_mapping)

    df_k = df_k.dropna(subset=['gktreadss', 'gktmathss', 'gktlistss', 'gkwordskillss'])
    df_k['Y'] = df_k['gktreadss']+df_k['gktmathss']+df_k['gktlistss']+df_k['gkwordskillss']

    cols = ['gender', 'race', 'birthmonth', 'gksurban', 'gktgen', 'gktrace', 
            'gktyears', 'gkpresent', 'gkabsent', 'Y', 'A',
            'gkthighdegree', 'gktcareer', 'gkfreelunch', 'gkrepeat', 'gkspeced', 'gkspecin']

    df = df_k[cols]

    df.loc[:, 'gkpresent'] = df['gkpresent'].fillna(df['gkpresent'].median(skipna=True))
    df.loc[:, 'gkabsent'] = df['gkabsent'].fillna(df['gkabsent'].median(skipna=True))
    
    df = pd.get_dummies(df, 
                        columns=df.select_dtypes(include=['category']).columns, 
                        drop_first = True)

    # reset index
    df = df.reset_index(drop = True)

    # generate treatment missingness
    rps = generate_continuous_missingness_mccar(df, observed_level)
    
    sampled_indices = incremental_sampling(df, rps, observed_level, seed = r_missingness_seed)
    df['R'] = 0
    df.loc[sampled_indices, 'R'] = 1

    # # # get splits
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop('Y', axis = 1), df['Y'], test_size=0.2, random_state=train_test_split_seed, 
    )
    
    return X_train, X_test, y_train, y_test 
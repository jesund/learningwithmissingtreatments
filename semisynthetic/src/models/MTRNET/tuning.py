"""
Script to tune and get predictions from MTRNET
"""
import pandas as pd
import numpy as np 


from src.models.MTRNET.mtrnet import MTRNet, MTRNet_pred
from sklearn.preprocessing import StandardScaler

import optuna
from sklearn.model_selection import train_test_split

from src.metrics import calculate_aupec

def tune_MTRNet(data_train, X_val, A_val, y_val, model_seed, y_cont):
    
    def objective(trial):

        # Hyperparameter search grid from original Kuzmanovic et al paper
        alpha_grid = [10**(k/2) for k in np.linspace(-4,2,9)]
        beta_grid = [10**(k/2) for k in np.linspace(-4,2,9)]
        
        if len(data_train) > 10000:
            bsize = [trial.suggest_categorical('b_size', [1000,2500,5000])]
        else:
            bsize = [trial.suggest_categorical('b_size', [100, 300, 500, 1000, 1500])]

        hyperparams = {
            'layer_size_rep': [trial.suggest_categorical('layer_size_rep', [50, 100, 200])],
            'layer_size_hyp': [trial.suggest_categorical('layer_size_hyp', [50, 100, 200])],
            'lr': [trial.suggest_categorical('lr', [0.01, 0.005, 0.001, 0.0005, 0.0001])],
            'drop': [trial.suggest_categorical('drop', [0.1, 0.2, 0.3])],
            'n_iter': [trial.suggest_categorical('n_iter', [100, 200, 300])],
            'b_size': bsize,
            'alpha': [trial.suggest_categorical('alpha', alpha_grid)],
            'beta': [trial.suggest_categorical('beta', beta_grid)],
            'lam': [trial.suggest_categorical('lam', [0.0005, 0.0001, 0.00005])]
        }
        
        mod = MTRNet(data_train=data_train.to_numpy(), y_cont=y_cont, 
                            seed=model_seed, hyperparams=hyperparams)
                
        preds = MTRNet_pred(X_val, mod.eval(), y_cont=y_cont) 
        
        # policy value
        score = calculate_aupec(y_val, A_val, preds)
                
        return score
    
    y_val = y_val.to_numpy().flatten()
    A_val = A_val.to_numpy().flatten()
    
    if len(data_train) > 10000: n_trials = 50
    else: n_trials = 100
    
    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=model_seed),
        direction='maximize')
    study.optimize(objective, n_trials=n_trials) 
    
    return study

def get_MTRNET_preds(X_train, X_test, y_train, model_seed, task):
    """
    Utility function to use to preprocess, tune, and get predictions
    from tuned MTRNet
    """
    
    if task == 'classification': y_cont = False 
    else: y_cont = True
    
    # split training data into X_train, X_val
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, 
                                                      random_state=model_seed)

    # scale data appropriate for neural networks
    X_scaler = StandardScaler()
    X_train_t = X_scaler.fit_transform(X_train.drop(['R', 'A'], axis = 1))
    X_val_t = X_scaler.transform(X_val.drop(['R', 'A'], axis = 1))
    X_test_t = X_scaler.transform(X_test.drop(['R', 'A'], axis = 1))
        
    # reshape for MTRNet Format
    data_train = pd.DataFrame(y_train.to_numpy())
    data_train['T'] = X_train['A'].reset_index(drop = True)
    data_train = pd.concat([data_train, pd.DataFrame(X_train_t)], axis=1)
    data_train['R'] = X_train['R'].reset_index(drop = True)

    study = tune_MTRNet(data_train, X_val_t, X_val['A'], y_val, model_seed, y_cont)
    
    # Train final model with best parameters and return predictions
    best_hyperparams = {}
    for key, value in study.best_params.items():
        best_hyperparams[key] = [value]

    final_mod = MTRNet(data_train=data_train.to_numpy(), y_cont=y_cont,
                       seed=model_seed, hyperparams=best_hyperparams)

    preds = MTRNet_pred(X_test_t, final_mod.eval(), y_cont=y_cont)
    
    return preds.reshape(-1,1)
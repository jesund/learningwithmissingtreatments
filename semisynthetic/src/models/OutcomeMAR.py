"""
Model for treatment missing at random
"""

import numpy as np
import pandas as pd

from src.models.SuperLearner.classification import nuisance_superlearner_classification
from src.models.SuperLearner.regression import nuisance_superlearner_regression

from loguru import logger

def winsorize_data(data,lower_percentile=5, upper_percentile=95):
    """
    Winsorize data between specified percentiles, based on the # of observations observed
    """
    if len(data) < 5000:
        lower_percentile = 5
        upper_percentile = 95

        # Convert to numpy array if not already
        data_array = np.array(data, dtype=float)
            
        # Calculate percentile values
        lower_bound = np.percentile(data_array, lower_percentile)
        upper_bound = np.percentile(data_array, upper_percentile)
        
        # Create a copy of the data for winsorization
        winsorized_data = data_array.copy()
        
        # Replace values below lower bound with lower bound
        winsorized_data[winsorized_data < lower_bound] = lower_bound
        
        # Replace values above upper bound with upper bound
        winsorized_data[winsorized_data > upper_bound] = upper_bound
        
        return winsorized_data
    else:
        return data

class OutcomeMAR:

    def __init__(self):

        # save models for the DR-Learner
        self.lambda_mod = None
        self.beta_mod = None
        self.gamma_mod = None

    def get_pseudo_scores(self, X_train, A_train, R_train, y_train,
                                X_test, A_test, R_test, y_test, 
                                seed):


        XY_train = pd.concat([X_train, y_train], axis = 1)
        XY_test = pd.concat([X_test, y_test], axis = 1)

        # Estimate P(A | X, Y, R = 1)
        self.lambda_mod = nuisance_superlearner_classification(
                                X = XY_train[(R_train == 1)], 
                                y= A_train[(R_train == 1)],
                                seed = seed)
        # lambda1haty with true Y
        lambda1haty = self.lambda_mod.predict_proba(XY_test)[:,1]
        lambda0haty = 1 - lambda1haty

                
        return lambda1haty, lambda0haty


    def fit(self, X, A, Y, R, seed):
        
        # Split data into halves
        midpoint = len(X) // 2

        # Original halves
        X1, X2 = X.iloc[:midpoint], X.iloc[midpoint:]
        y1, y2 = Y.iloc[:midpoint], Y.iloc[midpoint:]
        a1, a2 = A.iloc[:midpoint], A.iloc[midpoint:]
        r1, r2 = R.iloc[:midpoint], R.iloc[midpoint:]


        # fit to first half
        lambda1haty, lambda0haty = self.get_pseudo_scores(X1, a1, r1, y1, 
                                                          X2, a2, r2, y2, seed)
        
        self.beta1_mod1 = nuisance_superlearner_regression(
                        X = X2, 
                        y=lambda1haty*y2,
                        seed = seed)
        self.beta0_mod1 = nuisance_superlearner_regression(
                        X = X2, 
                        y=lambda0haty*y2,
                        seed = seed)
        self.gamma1_mod1 = nuisance_superlearner_regression(
                        X = X2, 
                        y=lambda1haty,
                        seed = seed)
        self.gamma0_mod1 = nuisance_superlearner_regression(
                        X = X2, 
                        y=lambda0haty,
                        seed = seed)
        
        # fit to second half 
        lambda1haty, lambda0haty = self.get_pseudo_scores(X2, a2, r2, y2,
                                                          X1, a1, r1, y1, seed)
        
        self.beta1_mod2 = nuisance_superlearner_regression(
                        X = X1, 
                        y=lambda1haty*y1,
                        seed = seed)
        self.beta0_mod2 = nuisance_superlearner_regression(
                        X = X1, 
                        y=lambda0haty*y1,
                        seed = seed)
        self.gamma1_mod2 = nuisance_superlearner_regression(
                        X = X1, 
                        y=lambda1haty,
                        seed = seed)
        self.gamma0_mod2 = nuisance_superlearner_regression(
                        X = X1, 
                        y=lambda0haty,
                        seed = seed)
        
        return self

    def predict(self, X):

        beta1 = self.beta1_mod1.predict(X)
        beta0 = self.beta1_mod1.predict(X)
        gamma1 = self.gamma1_mod1.predict(X)
        gamma0 = self.gamma0_mod1.predict(X)
                
        mod1_preds = (beta1/gamma1) - (beta0/gamma0)
        
        beta1 = self.beta1_mod2.predict(X)
        beta0 = self.beta1_mod2.predict(X)
        gamma1 = self.gamma1_mod2.predict(X)
        gamma0 = self.gamma0_mod2.predict(X)
        
        mod2_preds = (beta1/gamma1) - (beta0/gamma0)

        return (mod1_preds + mod2_preds)/2


        
        
def get_Outcome_MAR(X_train, X_test, y_train, model_seed, task):
    """
    Get the predictions from the two split estimator
    """
    
    if task == 'regression':
        model = OutcomeMAR()
    elif task == 'classification':
        model = OutcomeMAR()
        
    model.fit(X_train.drop(['A', 'R'], axis = 1), 
              X_train['A'], 
              y_train, 
              X_train['R'], 
              model_seed)
    
    return model.predict(X_test.drop(['A', 'R'], axis = 1))

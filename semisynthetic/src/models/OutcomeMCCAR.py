"""
MCCAR Outcome-Only Model
"""

import numpy as np 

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


class OutcomeMCCARClassifier:

    def __init__(self): 

        self.mu1mod = None
        self.mu0mod = None

    def fit(self, X, A, Y, R, seed):
                
        self.mu1mod = nuisance_superlearner_classification(
            X = X[(A == 1) & (R == 1)], 
            y= Y[(A == 1) & (R == 1)],
            seed = seed)

        self.mu0mod = nuisance_superlearner_classification(
            X = X[(A == 0) & (R == 1)], 
            y= Y[(A == 0) & (R == 1)],
            seed = seed)

        return self
    
    def predict(self, X):

        return self.mu1mod.predict_proba(X)[:,1] - self.mu0mod.predict_proba(X)[:,1]


class OutcomeMCCARRegressor:

    def __init__(self): 

        self.mu1mod = None
        self.mu0mod = None
        
    def fit(self, X, A, Y, R, seed):
                
        self.mu1mod = nuisance_superlearner_regression(
            X = X[(A == 1) & (R == 1)], 
            y= Y[(A == 1) & (R == 1)],
            seed = seed)

        self.mu0mod = nuisance_superlearner_regression(
            X = X[(A == 0) & (R == 1)], 
            y= Y[(A == 0) & (R == 1)],
            seed = seed)

        return self
    
    def predict(self, X):

        return self.mu1mod.predict(X) - self.mu0mod.predict(X)


def get_MCCAROR_preds(X_train, X_test, y_train, model_seed, task):
    """
    Get the predictions from the two split estimator
    """
    
    if task == 'regression':
        model = OutcomeMCCARRegressor()
    elif task == 'classification':
        model = OutcomeMCCARClassifier()
        
    model.fit(X_train.drop(['A', 'R'], axis = 1), 
              X_train['A'], 
              y_train, 
              X_train['R'], 
              model_seed)
    
    return model.predict(X_test.drop(['A', 'R'], axis = 1))

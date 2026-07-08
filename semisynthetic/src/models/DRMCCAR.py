"""
Model specification for the MCCAR model specification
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


class DRMCCARClassifier:

    def __init__(self): 

        self.mu1mods = []
        self.mu0mods = []
        self.pi_mods = []  
        self.drl_mod = None

    def get_pseudo_scores(self, X_train, A_train, R_train, y_train,
                                X_test, A_test, R_test, y_test, 
                                seed):
        
        logger.info("estimating mus")
        mu1mod = nuisance_superlearner_classification(
                    X = X_train[(A_train == 1) & (R_train == 1)], 
                    y= y_train[(A_train == 1) & (R_train == 1)],
                    seed = seed)
        self.mu1mods.append(mu1mod)
        mu0mod = nuisance_superlearner_classification(
                    X = X_train[(A_train == 0) & (R_train == 1)], 
                    y= y_train[(A_train == 0) & (R_train == 1)],
                    seed = seed)
        self.mu0mods.append(mu0mod)

        mu1hat = mu1mod.predict_proba(X_test)[:,1]
        mu0hat = mu0mod.predict_proba(X_test)[:,1]
                
        logger.info("estimating etas")
        eta1 = nuisance_superlearner_classification(
                X = X_train, 
                y= A_train*R_train,
                seed = seed)
        eta1 = eta1.predict_proba(X_test)[:,1]
        eta1hat = np.clip(eta1, 0.1, 0.9)
        
        eta0 = nuisance_superlearner_classification(
                X = X_train, 
                y= (1-A_train)*R_train,
                seed = seed)
        eta0 = eta0.predict_proba(X_test)[:,1]
        eta0hat = np.clip(eta0, 0.1, 0.9)
         
        pseudoA1= R_test*((A_test/eta1hat) * (y_test -mu1hat)) + mu1hat
        pseudoA0 = R_test*(((1-A_test)/eta0hat) * (y_test -mu0hat)) + mu0hat

        return pseudoA1 - pseudoA0

    def fit(self, X, A, Y, R, seed):
        
        # create sample splits and use cross fitting
        # sample 1 = estimate nuisances
        # sample 2 = get predicted nuisances to get pseudo scores
        # then switch

        midpoint = len(X) // 2

        # Split data in half
        X1, X2 = X.iloc[:midpoint], X.iloc[midpoint:]
        y1, y2 = Y.iloc[:midpoint], Y.iloc[midpoint:]
        a1, a2 = A.iloc[:midpoint], A.iloc[midpoint:]
        r1, r2 = R.iloc[:midpoint], R.iloc[midpoint:]
        
        logger.info("fitting nuisance functions on split 1")
        pseudo2 = self.get_pseudo_scores(X1, a1, r1, y1, X2, a2, r2, y2, seed)
        pseudo2 = winsorize_data(pseudo2)
        logger.info("fitting nuisance functions on split 2")
        pseudo1 = self.get_pseudo_scores(X2, a2, r2, y2, X1, a1, r1, y1, seed)
        pseudo1 = winsorize_data(pseudo1)
            
        # # # Learn the DR Learner using Sample 2 
        logger.info("fitting drl model 1")
        self.drl_mod1 = nuisance_superlearner_regression(
                    X = X1, 
                    y=pseudo1,
                    seed = seed)
        
        logger.info("fitting drl model 2")
        self.drl_mod2 = nuisance_superlearner_regression(
                    X = X2, 
                    y=pseudo2,
                    seed = seed)
        
        return self
    
    def predict(self, X):

        return (self.drl_mod1.predict(X) + self.drl_mod2.predict(X) ) / 2



class DRMCCARRegressor:

    def __init__(self): 

        self.mu1mods = []
        self.mu0mods = []
        self.pi_mods = []  
        self.drl_mod = None

    def get_pseudo_scores(self, X_train, A_train, R_train, y_train,
                          X_test, A_test, R_test, y_test, seed):
        
        """ Function that fits nuisances and gets pseudo scores for the first
         sample """
        mu1mod = nuisance_superlearner_regression(
                    X = X_train[(A_train == 1) & (R_train == 1)], 
                    y= y_train[(A_train == 1) & (R_train == 1)],
                    seed = seed)
        self.mu1mods.append(mu1mod)
        mu0mod = nuisance_superlearner_regression(
                    X = X_train[(A_train == 0) & (R_train == 1)], 
                    y= y_train[(A_train == 0) & (R_train == 1)],
                    seed = seed)
        self.mu0mods.append(mu0mod)

        mu1hat = mu1mod.predict(X_test)
        mu0hat = mu0mod.predict(X_test)

        # and now 
        eta1 = nuisance_superlearner_classification(
                X = X_train, 
                y= A_train*R_train,
                seed = seed)
        eta1 = eta1.predict_proba(X_test)[:,1]
        eta1hat = np.clip(eta1, 0.1, 0.9)
        
        eta0 = nuisance_superlearner_classification(
                X = X_train, 
                y= (1-A_train)*R_train,
                seed = seed)
        eta0 = eta0.predict_proba(X_test)[:,1]
        eta0hat = np.clip(eta0, 0.1, 0.9)
        
        
        pseudoA1= R_test*((A_test/eta1hat) * (y_test -mu1hat)) + mu1hat
        pseudoA0 = R_test*(((1-A_test)/eta0hat) * (y_test -mu0hat)) + mu0hat

        return pseudoA1 - pseudoA0


    def fit(self, X, A, Y, R, seed):
        
        # create sample splits and use cross fitting
        # sample 1 = estimate nuisances
        # sample 2 = get predicted nuisances to get pseudo scores
        # then switch

        midpoint = len(X) // 2

        # Split data in half
        X1, X2 = X.iloc[:midpoint], X.iloc[midpoint:]
        y1, y2 = Y.iloc[:midpoint], Y.iloc[midpoint:]
        a1, a2 = A.iloc[:midpoint], A.iloc[midpoint:]
        r1, r2 = R.iloc[:midpoint], R.iloc[midpoint:]
        
        logger.info("fitting nuisance functions on split 1")
        pseudo2 = self.get_pseudo_scores(X1, a1, r1, y1, X2, a2, r2, y2, seed)
        pseudo2 = winsorize_data(pseudo2)
        logger.info("fitting nuisance functions on split 2")
        pseudo1 = self.get_pseudo_scores(X2, a2, r2, y2, X1, a1, r1, y1, seed)
        pseudo1 = winsorize_data(pseudo1)
            
        # # # Learn the DR Learner using Sample 2 
        logger.info("fitting drl model 1")
        self.drl_mod1 = nuisance_superlearner_regression(
                    X = X1, 
                    y=pseudo1,
                    seed = seed)
        
        logger.info("fitting drl model 2")
        self.drl_mod2 = nuisance_superlearner_regression(
                    X = X2, 
                    y=pseudo2,
                    seed = seed)
        
        return self
    
    def predict(self, X):

        return (self.drl_mod1.predict(X) + self.drl_mod2.predict(X))/2


def get_DRMCCAR_preds(X_train, X_test, y_train, model_seed, task):
    """
    Get the predictions from the two split estimator
    """
    
    if task == 'regression':
        model = DRMCCARRegressor()
    elif task == 'classification':
        model = DRMCCARClassifier()
        
    model.fit(X_train.drop(['A', 'R'], axis = 1), 
              X_train['A'], 
              y_train, 
              X_train['R'], 
              model_seed)
    
    return model.predict(X_test.drop(['A', 'R'], axis = 1))

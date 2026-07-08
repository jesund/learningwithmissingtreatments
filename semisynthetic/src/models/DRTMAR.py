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

class DRTMARClassifier2Splits:
    """
    DRTMar Classifier which only uses 2 splits
    """
    def __init__(self):

        # save models for the DR-Learner
        self.dr_learner = None

    def get_pseudo_scores(self, X_train, A_train, R_train, y_train,
                                X_test, A_test, R_test, y_test, 
                                seed):


        XY_train = pd.concat([X_train, y_train], axis = 1)
        XY_test = pd.concat([X_test, y_test], axis = 1)
        XY1_test = XY_test.copy()
        XY1_test['Y'] = 1
        XY0_test = XY_test.copy()
        XY0_test['Y'] = 0

        # Estimate P(A | X, Y, R = 1)
        self.lambda_mod = nuisance_superlearner_classification(
                                X = XY_train[(R_train == 1)], 
                                y= A_train[(R_train == 1)],
                                seed = seed)
        # lambda1haty with true Y
        lambda1haty = self.lambda_mod.predict_proba(XY_test)[:,1]
        lambda0haty = 1 - lambda1haty
        # lambda1haty with Y = 1
        lambda1haty1 = self.lambda_mod.predict_proba(XY1_test)[:,1]
        lambda0haty1 = 1 - lambda1haty1
        # lambda1haty with Y = 0
        lambda1haty0 = self.lambda_mod.predict_proba(XY0_test)[:,1]
        lambda0haty0 = 1 - lambda1haty0
        
        # estimate pi
        self.pimod = nuisance_superlearner_classification(
                            X = XY_train,
                            y= R_train,
                            seed = seed)

        pihat = self.pimod.predict_proba(XY_test)[:,1]
        pihat = np.where(pihat < .1, .1, pihat)
        
        # estimate mu
        self.mumod = nuisance_superlearner_classification(
            X = X_train,
            y = y_train,
            seed = seed
        )
        muhat = self.mumod.predict_proba(X_test)[:,1]
        
        # Calculate Gamma
        # Gamma 1 = P(A = 1 | X, Y = 1)P(Y = 1 | X) + P(A = 1 | X, Y = 0)P(Y = 0 | X)
        gamma1hat = lambda1haty1*muhat + lambda1haty0*(1-muhat)
        gamma1hat = np.clip(gamma1hat, .1, .9)
        # Gamma 0 = P(A = 0 | X, Y = 1)P(Y = 1 | X) + P(A = 0 | X, Y = 0)P(Y = 0 | X)
        gamma0hat = lambda0haty1*muhat + lambda0haty0*(1-muhat)
        gamma0hat = np.clip(gamma0hat, .1, .9)
                
        # Calculate beta
        # Beta1 = P(A = 1 | X, Y = 1)*P(Y = 1 | X)
        beta1hat = lambda1haty1*muhat
        # Beta0 = P(A = 0 | X, Y = 1)*P(Y = 1 | X)
        beta0hat = lambda0haty1*muhat
        

        pseudo1 = ((y_test - (beta1hat / gamma1hat)) / gamma1hat)*(((R_test * (A_test - lambda1haty))/pihat) 
                                                               + lambda1haty) + beta1hat/gamma1hat
        pseudo0 = ((y_test - (beta0hat / gamma0hat)) / gamma0hat)*(((R_test * ((1-A_test) - lambda0haty))/pihat) 
                                                               + lambda0haty) + beta0hat/gamma0hat
        
        return (pseudo1 - pseudo0)


    def fit(self, X, A, Y, R, seed):

        # Split data into halves
        midpoint = len(X) // 2

        # Original halves
        X1, X2 = X.iloc[:midpoint], X.iloc[midpoint:]
        y1, y2 = Y.iloc[:midpoint], Y.iloc[midpoint:]
        a1, a2 = A.iloc[:midpoint], A.iloc[midpoint:]
        r1, r2 = R.iloc[:midpoint], R.iloc[midpoint:]

        # winsorize all pseudo scores
        logger.info("fitting nuisance functions on split 1")
        pseudo2 = self.get_pseudo_scores(X1, a1, r1, y1, X2, a2, r2, y2, seed)
        pseudo2 = winsorize_data(pseudo2)
        logger.info("fitting nuisance functions on split 2")
        pseudo1 = self.get_pseudo_scores(X2, a2, r2, y2, X1, a1, r1, y1, seed)
        pseudo1 = winsorize_data(pseudo1)
        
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

        model1_preds = self.drl_mod1.predict(X) 
        model2_preds = self.drl_mod2.predict(X) 

        return (model1_preds + model2_preds)/2


class DRTMARRegressor2Splits:
    """
    DRTMar Regressor which only uses 2 splits
    """
    def __init__(self):

        # save models for plugin estimation
        self.beta1mods = []
        self.gammamods = []
        self.beta0mods = []

        # save models for the DR-Learner
        self.dr_learner = None

    def get_pseudo_scores(self, split1, split2, split3, seed):

        # unpack splits
        X1, A1, R1, Y1 = split1
        X2, A2, R2, Y2 = split2
        X3, A3, R3, Y3 = split3

        XY1 = pd.concat([X1, Y1], axis = 1)
        XY2 = pd.concat([X2, Y2], axis = 1)
        XY3 = pd.concat([X3, Y3], axis = 1)

        # estimate a simple function of lambda
        # IN: split1, out: split2, split3 
        self.lambda_mod1 = nuisance_superlearner_classification(
                                X = XY1[(R1 == 1)], 
                                y= A1[(R1 == 1)],
                                seed = seed)
        
        lambda1_s2 = self.lambda_mod1.predict_proba(XY2)[:,1]
        lambda0_s2 = 1 - lambda1_s2

        self.lambda_mod2 = nuisance_superlearner_classification(
                                X = XY2[(R2 == 1)], 
                                y= A2[(R2 == 1)],
                                seed = seed)
        
        lambda1_s1 = self.lambda_mod2.predict_proba(XY1)[:,1]
        lambda0_s1 = 1 - lambda1_s1

        lambda1_s31 = self.lambda_mod1.predict_proba(XY3)[:,1]
        lambda1_s32 = self.lambda_mod2.predict_proba(XY3)[:,1]
        lambda1_s3 = (lambda1_s31 + lambda1_s32)/2
        lambda0_s3 = 1 - lambda1_s3

        # estimate pi, pi has no intermediate functions dependent on it
        # so estimate using sample 1 and 2 
        self.pimod = nuisance_superlearner_classification(
                            X = pd.concat([XY1, XY2], axis = 0),
                            y= pd.concat([R1, R2], axis = 0),
                            seed = seed)

        pi_s3 = self.pimod.predict_proba(XY3)[:,1]
        pi_s3 = np.where(pi_s3 < .1, .1, pi_s3)

        # (3) Gamma = P(A | X), known in the RCT, but we estimate it here
        # In: split 1,2, out: split 3 averaged over these models
        gamma_mod2 = nuisance_superlearner_regression(
                    X = X2, 
                    y=lambda1_s2,
                    seed = seed)
        
        gamma_mod1 = nuisance_superlearner_regression(
                    X = X1, 
                    y=lambda1_s1,
                    seed = seed)
       
        gamma1_s3 = gamma_mod1.predict(X3)/2 + gamma_mod2.predict(X3)/2

        gamma1_s3 = np.clip(gamma1_s3, .1, .9)
        gamma0_s3 = 1 - gamma1_s3
        self.gammamods.append(gamma_mod1)
        self.gammamods.append(gamma_mod2)
        
        # (4) beta regressions,
        # IN: split 2/1, out: split3
        beta1_mod1 = nuisance_superlearner_regression(
                        X = X2, 
                        y=Y2*lambda1_s2,
                        seed = seed)
        beta1_mod2 = nuisance_superlearner_regression(
                        X = X1, 
                        y=Y1*lambda1_s1,
                        seed = seed)

        beta0_mod1 = nuisance_superlearner_regression(
                        X = X2, 
                        y=Y2*lambda0_s2,
                        seed = seed)
        beta0_mod2 = nuisance_superlearner_regression(
                        X = X1, 
                        y=Y1*lambda0_s1,
                        seed = seed)
        
        beta1_s3 = (beta1_mod1.predict(X3) + beta1_mod2.predict(X3))/2
        beta0_s3 = (beta0_mod1.predict(X3) + beta0_mod2.predict(X3))/2

        self.beta1mods.append(beta1_mod1)
        self.beta1mods.append(beta1_mod2)
        self.beta0mods.append(beta0_mod1)
        self.beta0mods.append(beta0_mod2)

        pseudo1 = ((Y3 - (beta1_s3 / gamma1_s3)) / gamma1_s3)*(((R3 * (A3 - lambda1_s3))/pi_s3) 
                                                               + lambda1_s3) + beta1_s3/gamma1_s3
        pseudo0 = ((Y3 - (beta0_s3 / gamma0_s3)) / gamma0_s3)*(((R3 * ((1-A3) - lambda0_s3))/pi_s3) 
                                                               + lambda0_s3) + beta0_s3/gamma0_s3
        
        return (pseudo1 - pseudo0)


    def fit(self, X, A, Y, R, seed):

        # Split data into halves
        first_half = len(X) // 2

        # Original halves
        split1 = (X.iloc[:first_half], A.iloc[:first_half], R.iloc[:first_half], Y.iloc[:first_half])
        split2 = (X.iloc[first_half:], A.iloc[first_half:], R.iloc[first_half:], Y.iloc[first_half:])

        # Split each half into quarters
        first_quarter = len(X) // 4
        third_quarter = 3 * len(X) // 4

        # Quarters from split1 (first half)
        split1_1 = (X.iloc[:first_quarter], A.iloc[:first_quarter], R.iloc[:first_quarter], Y.iloc[:first_quarter])
        split1_2 = (X.iloc[first_quarter:first_half], A.iloc[first_quarter:first_half], 
                    R.iloc[first_quarter:first_half], Y.iloc[first_quarter:first_half])

        # Quarters from split2 (second half)
        split2_1 = (X.iloc[first_half:third_quarter], A.iloc[first_half:third_quarter], 
                    R.iloc[first_half:third_quarter], Y.iloc[first_half:third_quarter])
        split2_2 = (X.iloc[third_quarter:], A.iloc[third_quarter:], R.iloc[third_quarter:], Y.iloc[third_quarter:])


        # winsorize all pseudo scores
        logger.info("fitting nuisance functions for split 1")    
        pseudo1 = self.get_pseudo_scores(split2_1, split2_2, split1, seed)
        pseudo1 = winsorize_data(pseudo1)
        logger.info("fitting nuisance functions for split 2")    
        pseudo2 = self.get_pseudo_scores(split1_1, split1_2, split2, seed)
        pseudo2 = winsorize_data(pseudo2)
        
        logger.info("fitting drl model 1")
        self.drl_mod1 = nuisance_superlearner_regression(
                    X = X.iloc[:first_half], 
                    y=pseudo1,
                    seed = seed)
        logger.info("fitting drl model 2")
        self.drl_mod2 = nuisance_superlearner_regression(
                    X = X.iloc[first_half:], 
                    y= pseudo2,
                    seed = seed)
        
        return self

    def predict(self, X):

        model1_preds = self.drl_mod1.predict(X) 
        model2_preds = self.drl_mod2.predict(X) 

        return (model1_preds + model2_preds)/2
        
        
        
def get_DRTMART_two_split_preds(X_train, X_test, y_train, model_seed, task):
    """
    Get the predictions from the two split estimator
    """
    
    if task == 'regression':
        model = DRTMARRegressor2Splits()
    elif task == 'classification':
        model = DRTMARClassifier2Splits()
        
    model.fit(X_train.drop(['A', 'R'], axis = 1), 
              X_train['A'], 
              y_train, 
              X_train['R'], 
              model_seed)
    
    return model.predict(X_test.drop(['A', 'R'], axis = 1))

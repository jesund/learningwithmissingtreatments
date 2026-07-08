"""

SuperLearner for Regression Functions

Through cross-validation on training data, trains several SKLearn models and creates
an ensemble where each member gets equal weight.

"""

import numpy as np 
import pandas as pd 

# SKLearn Algorithms - Regression versions
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor

# Pipeline to implement the superlearner
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from scipy.optimize import nnls

from loguru import logger

class RegressionSuperLearner:
    def __init__(self, base_learners, weights):
        self.base_learners = base_learners
        self.weights = weights
        
    def predict(self, X):
        predictions = np.column_stack([
            learner.predict(X) for _, learner in self.base_learners
        ])
        weighted_pred = np.dot(predictions, self.weights)
        return weighted_pred
    

def base_learner_cv(X, y, seed):
    """ Executes cross-validation for the base learners """
    
    base_learners = []
    
    cv = KFold(n_splits=3, shuffle=True, random_state=seed)
    
    # 1. Ridge Regression
    ridge_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge())
    ])
    ridge_param_grid = {
        'ridge__alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        'ridge__random_state': [seed]
    }
    ridge_grid = GridSearchCV(ridge_pipeline, ridge_param_grid, cv=cv, 
                             scoring='neg_mean_squared_error', verbose=0, n_jobs=-1)
    ridge_grid.fit(X, y)
    base_learners.append(('ridge', ridge_grid.best_estimator_))
    
    # 2. Random Forest (prevent memory leaks)
    if len(X) < 10000:
        max_depth = [3, 5, 10, None]
        min_samples_split = [2, 5]
        n_jobs = [1]
        cv_jobs = -1
    else:
        max_depth = [3, 5, 10, 20]
        min_samples_split = [10, 20]
        n_jobs = [1]
        cv_jobs = -1
    rf_param_grid = {
        'n_estimators': [500],
        'max_depth': max_depth,
        'max_features': ['sqrt', None],
        'random_state': [seed],
        'min_samples_split': min_samples_split,
        'n_jobs': n_jobs
    }
    rf_grid = GridSearchCV(RandomForestRegressor(), rf_param_grid, cv=cv,
                          scoring='neg_mean_squared_error', n_jobs=cv_jobs, verbose=0)
    rf_grid.fit(X, y)
    base_learners.append(('rf', rf_grid.best_estimator_))
    
    # 3. Elastic Net
    elastic_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('elastic', ElasticNet())
    ])
    elastic_param_grid = {
        'elastic__alpha': [0.01, 0.1, 1.0, 10.0],
        'elastic__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
        'elastic__random_state': [seed],
        'elastic__max_iter': [2000]
    }
    elastic_grid = GridSearchCV(elastic_pipeline, elastic_param_grid, cv=cv,
                               scoring='neg_mean_squared_error', verbose=0, n_jobs=-1)
    elastic_grid.fit(X, y)
    base_learners.append(('elastic', elastic_grid.best_estimator_))
    
    # 4. XGBoost
    xgb_param_grid = {
        'n_estimators': [100, 300],
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.1],
        'random_state': [seed],
        'n_jobs': [1] 
    }
    xgb_grid = GridSearchCV(XGBRegressor(objective='reg:squarederror'), 
                           xgb_param_grid, cv=cv, scoring='neg_mean_squared_error', 
                           verbose=0, n_jobs=-1)
    xgb_grid.fit(X, y)
    base_learners.append(('xgb', xgb_grid.best_estimator_))
    
    # 5. KNN
    knn_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor())
    ])
    knn_param_grid = {
        'knn__n_neighbors': [3, 5, 7, 11, 15],
        'knn__weights': ['uniform', 'distance'],
        'knn__n_jobs': [1]
    }
    knn_grid = GridSearchCV(knn_pipeline, knn_param_grid, cv=cv,
                           scoring='neg_mean_squared_error', verbose=0, n_jobs=-1)
    knn_grid.fit(X, y)
    base_learners.append(('knn', knn_grid.best_estimator_))
    
    return base_learners
    

def nuisance_superlearner_regression(X, y, seed):
    
    # 1. Train Base Learners    
    base_learners = base_learner_cv(X, y, seed)
    
    # 2. Get ensemble weights (uniform) 
    if len(X) < 10000:
        weights = [1 / len(base_learners)] * len(base_learners)
    else:
        cv = KFold(n_splits=2, shuffle=True, random_state=seed)
        cv_preds = np.column_stack([
            cross_val_predict(learner, X, y, cv=2, method='predict')
            for _, learner in base_learners
        ])
        weights, _ = nnls(cv_preds, y)
        weights = weights / weights.sum()
        logger.info(dict(zip([name for name, _ in base_learners], weights)))
        
    return RegressionSuperLearner(base_learners, weights)
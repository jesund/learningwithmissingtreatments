"""

SuperLearner for Classification Functions

Through cross-validation on training data, trains several SKLearn models and creates
an ensemble where each member gets equal weight.

"""

import numpy as np 

# SKLearn Algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

# Pipeline to implement the superlearner
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from scipy.optimize import nnls

from loguru import logger


class ClassificationSuperLearner:
    def __init__(self, base_learners, weights):
        self.base_learners = base_learners
        self.weights = weights
        
    def predict_proba(self, X):
        predictions = np.column_stack([
            learner.predict_proba(X)[:, 1] for _, learner in self.base_learners
        ])
        weighted_pred = np.dot(predictions, self.weights)

        return np.column_stack([1 - weighted_pred, weighted_pred])
    
def base_learner_cv(X, y, seed):
    """ Executes cross-validation for the base learners """
    
    base_learners = []
        
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    
    # 1. Logistic Regression
    ridge_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('logistic', LogisticRegression())
    ])
    ridge_param_grid = {
        'logistic__C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        'logistic__random_state': [seed],
        'logistic__max_iter': [1000],
        'logistic__solver': ['newton-cholesky']
    }
    ridge_grid = GridSearchCV(ridge_pipeline, ridge_param_grid, cv=cv, 
                             scoring='neg_log_loss', verbose=0, n_jobs=-1)
    ridge_grid.fit(X, y)
    base_learners.append(('logistic', ridge_grid.best_estimator_))
    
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
    rf_grid = GridSearchCV(RandomForestClassifier(), rf_param_grid, cv=cv,
                          scoring='neg_log_loss', n_jobs=cv_jobs, verbose=0)
    rf_grid.fit(X, y)
    base_learners.append(('rf', rf_grid.best_estimator_))
    
    # 3. Lasso
    lasso_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('elastic', LogisticRegression(penalty='l1', solver='liblinear'))
    ])
    lasso_param_grid = {
        'elastic__C': [0.01, 0.1, 1.0, 10.0],
        # 'elastic__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
        'elastic__random_state': [seed],
        'elastic__max_iter': [2000]
    }
    elastic_grid = GridSearchCV(lasso_pipeline, lasso_param_grid, cv=cv,
                               scoring='neg_log_loss', verbose=0, n_jobs=-1)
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
    xgb_grid = GridSearchCV(XGBClassifier(objective='binary:logistic'), 
                           xgb_param_grid, cv=cv, scoring='neg_log_loss', 
                           verbose=0, n_jobs=-1)
    xgb_grid.fit(X, y)
    base_learners.append(('xgb', xgb_grid.best_estimator_))
    
    # 5. KNN
    knn_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier())
    ])
    knn_param_grid = {
        'knn__n_neighbors': [3, 5, 7, 11, 15],
        'knn__weights': ['uniform', 'distance'],
        'knn__n_jobs': [1] 
    }
    knn_grid = GridSearchCV(knn_pipeline, knn_param_grid, cv=cv,
                           scoring='neg_log_loss', verbose=0, n_jobs=-1)
    knn_grid.fit(X, y)
    base_learners.append(('knn', knn_grid.best_estimator_))
    
    return base_learners
    
def nuisance_superlearner_classification(X, y, seed):
    
    # 1. Train Base Learners    
    base_learners = base_learner_cv(X, y, seed)
    
    # 2. Use an ensemble for prediction
    if len(X) < 10000:
        weights = [1 / len(base_learners)] * len(base_learners)
    else:
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
        cv_preds = np.column_stack([
            cross_val_predict(learner, X, y, cv=cv, method='predict_proba')[:, 1] 
            for _, learner in base_learners
        ])
        weights, _ = nnls(cv_preds, y)
        weights = weights / weights.sum()
        logger.info(dict(zip([name for name, _ in base_learners], weights)))

    
    return ClassificationSuperLearner(base_learners, weights)
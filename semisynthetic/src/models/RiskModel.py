"""
Model to only predict risk scores
"""

from src.models.SuperLearner.classification import nuisance_superlearner_classification
from src.models.SuperLearner.regression import nuisance_superlearner_regression


class RiskClassiferNoTreatment:
    """Fit a Naive Classifier that doesn't consider treatment at all"""

    def __init__(self):

        self.mod = None

    def fit(self, X, Y, seed):

        self.mod = nuisance_superlearner_classification(
            X = X, y=Y, seed = seed)

        return self
    
    def predict(self, X):

        return self.mod.predict_proba(X)[:,1]


class RiskRegressionNoTreatment:
    """Fit a Naive Classifier that doesn't consider treatment at all"""

    def __init__(self):

        self.mod = None

    def fit(self, X, Y, seed):

        self.mod = nuisance_superlearner_regression(
            X = X, y=Y, seed = seed)

        return self
    
    def predict(self, X):
        return self.mod.predict(X)


def get_risk_preds(X_train, X_test, y_train, model_seed, task):
    """ utility function to get risk model predictions """
    
    if task == 'regression':
        model = RiskRegressionNoTreatment()
    elif task == 'classification':
        model = RiskClassiferNoTreatment()
        
    model.fit(X_train.drop(['A', 'R'], axis = 1), 
              y_train, 
              model_seed)
    
    return model.predict(X_test.drop(['A', 'R'], axis = 1))
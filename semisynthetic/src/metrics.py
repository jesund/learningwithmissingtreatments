"""
Calculate policy values and AUPEC
"""
import numpy as np 

def calculate_policy_values(y, a, k, preds):
    """
    Calculate the observed policy value for a given k budget
    
    y: observed outcomes
    a: treatment status
    k: budget in percent (0-1)
    preds: estimated tau
    
    returns: policy value under budget constraint
    """
    
    if k > 0:
        k_thres = np.quantile(preds, 1 - k)
    else:
        # treat no one
        k_thres = np.inf
            
    # get indices of those treated (only treat those with positive pred. outcomes)
    treated = (preds > k_thres) & (preds > 0)

    ## and now get ys for those whose status matches the treatment decision
    y_treated = y[treated & (a == 1)]
    y_untreated = y[~treated & (a == 0)]
    
    # and get weights
    trt_rate = (treated).mean()

    #return weighted policy value
    if len(y_treated) > 0 and len(y_untreated) > 0:
        return np.mean(y_treated)*trt_rate + np.mean(y_untreated)*(1-trt_rate)
    elif len(y_treated) == 0:
        return np.mean(y_untreated)
    else: 
        return np.mean(y_treated)

def calculate_random_policy_values(y, a, k):
    """
    Calculate a RANDOM policy value at a given threshold k
    """
    return y[(a == 1)].mean()*k + y[(a==0)].mean()*(1-k)


def calculate_aupec(y, a, preds):
    """ Calculate the AUPEC """
    x_vals = np.linspace(0,1,num=1000)
    
    policy_vals = [calculate_policy_values(y, a, i, preds) for i in x_vals]
    random_vals = [calculate_random_policy_values(y, a, i) for i in x_vals]   
    
    # approximate integration
    area_policy = np.trapezoid(policy_vals, x_vals)
    area_random = np.trapezoid(random_vals, x_vals)
    
    return area_policy - area_random
    
    
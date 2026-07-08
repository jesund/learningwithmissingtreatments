"""
This file runs the 1-d experiments to show the doubly-robust convergence rates

"""

import numpy as np
import pandas as pd

import time
import os
from datetime import datetime
import multiprocessing as mp
from tqdm import tqdm

from scipy.special import expit, logit
import rpy2.robjects as robjects

def fit_smoothing_spline(train_x, train_y, test_x):

    r_smooth_spline = robjects.r['smooth.spline'] 

    r_trainx = robjects.FloatVector(train_x)
    r_trainy = robjects.FloatVector(train_y)
    spline = r_smooth_spline(x=r_trainx, y=r_trainy, penalty=2)

    r_testx = robjects.FloatVector(test_x)
    return np.array(robjects.r['predict'](spline,robjects.FloatVector(r_testx)).rx2('y'))

def generate_data(n, level):
    """
    Generates all observed synthetic data to run the experiment

    n: # of samples to use for estimating the DR-Learner

    Returns: all realized variables and propensities used 
    for generation
    """
    def lambda_XY(X, Y):
        return .85*Y*(1-X**2/5) + .1*(1-Y)*X + .12
        
    def mu_X(X):
        return .45*X**3 + .5
    
    def pi_XY(X, Y):
        if level == 0.05:
            return .055*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.1:
            return .12*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.15:
            return .19*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.2:
            return .26*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.25:
            return .33*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.3:
            return .4*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.35:
            return .48*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.4:
            return .54*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.45:
            return .61*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.5:
            return .68*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.55:
            return .75*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.6:
            return .81*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.65:
            return .88*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.7:
            return .96*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.01
        elif level == 0.75:
            return .99*expit(2*Y*X + 2*(1-Y)*(1-X)) + 0.02

    X = np.random.uniform(size = n*2, low=-1, high=1)

    s = np.array([1]*n + [2]*n)

    # Generate Y|X
    mu = mu_X(X)
    Y = np.random.binomial(1, mu)

    # generate R | X, Y
    pi = pi_XY(X, Y)
    piy1 = pi_XY(X, 1)
    piy0 = pi_XY(X, 0)
    R = np.random.binomial(1, pi)

    # generate A | X, Y using the observed y
    lambday = lambda_XY(X, Y)
    lambday1 = lambda_XY(X, 1)
    lambday0 = lambda_XY(X, 0)
    A = np.random.binomial(1, lambday)

    # calculate the true CATE: P(Y = 1 | A = 1, X) - P(Y = 1 | A = 0, X)
    # by the law of total probability to get the propensity score by marginalizing over Y
    # P(A = 1 | X) = P(A = 1 | X, Y = 1)P(Y = 1 | X) + P(A = 1 | X, Y = 0)P(Y = 0 | X)
    gamma1 = lambday1 * mu + (lambday0) * (1 - mu)

    # By Bayes:
    ## P(Y = 1 | A = 1, X) = P(A = 1 | X, Y = 1)P(Y = 1 | X) / P(A = 1 | X) 
    p1 = (lambday1*mu)/gamma1
    ## P(Y = 1 | A = 0, X) = P(A = 0 | X, Y = 1)P(Y = 1 | X) / P(A = 0 | X) 
    p0 = ((1 - lambday1)*mu)/(1-gamma1)
    tau = p1 - p0

    # return everything needed for later calculations
    data = (X, Y, A, R, mu, pi, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s)

    return data


def biased_cate(data):
    """
    Calculate the biased CATE functionb based on observed data only
    """

    X, Y, A, R, mu, pi, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s = data
    
    # Calculate biased outcome functions
    # P(Y = 1 | X, A = 1, R = 1) = P(A = 1, Y = 1, R = 1, X)/P(A = 1, X, R = 1)
    # P(A = 1, X, R = 1) = P(A = 1, X, R = 1, Y = 1) + P(A = 1, R = 1, Y = 0, X)
    ## Term 1: 
    ### P(A = 1 , X, R = 1, Y = 1) = P(A = 1 | X, Y = 1)P(R = 1 | Y = 1, X)P(Y = 1 | X)P(X)
    t1 = lambday1 * piy1 * mu
    ## Term 2: 
    ### P(A = 1 , X, R = 1, Y = 0) = P(A = 1 | X, Y = 0)P(R = 1 | Y = 0, X)P(Y = 0 | X)P(X)
    t2 = lambday0 * piy0 * (1 - mu)
    out1 = t1/(t1 + t2)
    
    # P(Y = 1 | X, A = 0, R = 1) = P(A = 0, Y = 1, R = 1, X)/P(A = 0, X, R = 1)
    # P(A = 0, X, R = 1) = P(A = 0, X, R = 1, Y = 1) + P(A = 0, R = 1, Y = 0, X)
    ## Term 1: 
    ### P(A = 0, X, R = 1, Y = 1) = P(A = 0 | X, Y = 1)P(R = 1 | Y = 1, X)P(Y = 1 | X)P(X)
    t1 = (1-lambday1) * piy1 * mu
    ## Term 2: 
    ### P(A = 0 , X, R = 1, Y = 0) = P(A = 1 | X, Y = 0)P(R = 1 | Y = 0, X)P(Y = 0 | X)P(X)
    t2 = (1 - lambday0) * piy0 * (1 - mu)
    out0 = t1/(t1 + t2)
    btau = (out1 - out0)

    return btau



def oracle_mar_estimator(data):
    """
    Generates oracle estimates for the adjusted estimator

    data: Tuple of 

    """
    
    X, Y, A, R, mu, pi, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s = data

    # beta1 = P(A = 1 | X) * P(Y=1| A = 1, X) 
    # By Bayes:
    ## = P(A = 1 | X) * P(A = 1 | X, Y=1)*P(Y=1|X)/P(A=1|X) 
    ## = P(A = 1 | X, Y=1)*P(Y=1|X)
    beta1 = (lambday1 * mu)

    # beta0 = P(Y = 1 | A = 0, X) * P(A = 0 | X)
    # =  P(A = 0 | X) * P(A = 0 | X, Y=1)*P(Y=1|X)/P(A=0|X) 
    # =  P(A = 0 | X, Y=1)*P(Y=1|X)
    beta0 = ((1 - lambday1) * mu) 

    # Generating Pseudo-Scores
    pseudo1 = ((Y - (beta1/gamma1))/gamma1) * ((R*(A - lambday))/pi + lambday) + beta1/gamma1
    pseudo0 = ((Y - (beta0/(1-gamma1)))/(1-gamma1)) * ((R*((1-A) - (1-lambday)))/pi + (1-lambday)) + beta0/(1-gamma1)
    pseudo = pseudo1 - pseudo0

    # Fitting CATE Function
    tauhat = fit_smoothing_spline(X[s==1], pseudo[s==1], X[s==2])

    return np.mean((tauhat-tau[s==2])**2), tauhat


def oracle_mccar_estimator(data):
    """
    Generates MCCAR estimator

    data: Tuple of 
    """

    X, Y, A, R, mu, pi, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s = data

    # first need to marginalize out y to get pi(X)
    piX = piy1*mu + piy0*(1-mu)

    # Calculate biased propensity score
    eta1 = piX * gamma1
    eta0 = piX * (1 - gamma1)

    # Calculate biased outcome functions
    # P(Y = 1 | X, A = 1, R = 1) = P(A = 1, Y = 1, R = 1, X)/P(A = 1, X, R = 1)
    # P(A = 1, X, R = 1) = P(A = 1, X, R = 1, Y = 1) + P(A = 1, R = 1, Y = 0, X)
    ## Term 1: 
    ### P(A = 1 , X, R = 1, Y = 1) = P(A = 1 | X, Y = 1)P(R = 1 | Y = 1, X)P(Y = 1 | X)P(X)
    t1 = lambday1 * piy1 * mu 
    ## Term 2: 
    ### P(A = 1 , X, R = 1, Y = 0) = P(A = 1 | X, Y = 0)P(R = 1 | Y = 0, X)P(Y = 0 | X)P(X)
    t2 = lambday0 * piy0 * (1 - mu) 
    out1 = t1/(t1 + t2)

    # P(Y = 1 | X, A = 0, R = 1) = P(A = 0, Y = 1, R = 1, X)/P(A = 0, X, R = 1)
    # P(A = 0, X, R = 1) = P(A = 0, X, R = 1, Y = 1) + P(A = 0, R = 1, Y = 0, X)
    ## Term 1: 
    ### P(A = 0, X, R = 1, Y = 1) = P(A = 0 | X, Y = 1)P(R = 1 | Y = 1, X)P(Y = 1 | X)P(X)
    t1 = (1-lambday1) * piy1 * mu 
    ## Term 2: 
    ### P(A = 0 , X, R = 1, Y = 0) = P(A = 1 | X, Y = 0)P(R = 1 | Y = 0, X)P(Y = 0 | X)P(X)
    t2 = (1 - lambday0) * piy0 * (1 - mu)
    out0 = t1/(t1 + t2)

    pseudo = R*(A*(Y - out1)/eta1  - (1 - A)*(Y - out0)/(eta0))  + out1 - out0
    
    # Fitting CATE Function, filtering on R = 1
    tauhat = fit_smoothing_spline(X[(s == 1)], pseudo[(s == 1)], X[s==2])

    return np.mean((tauhat-tau[s==2])**2), tauhat


def noisy_mar_estimator(data, rate):
    """
    Noisy adjusted estimator and plugin values 
    """

    X, Y, A, R, mu, pi, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s = data
    n = len(X)//2
    
    # beta1 = P(A = 1 | X) * P(Y=1| A = 1, X) 
    # By Bayes:
    ## = P(A = 1 | X) * P(A = 1 | X, Y=1)*P(Y=1|X)/P(A=1|X) 
    ## = P(A = 1 | X, Y=1)*P(Y=1|X)
    beta1 = (lambday1 * mu)/gamma1
    # beta0 = P(Y = 1 | A = 0, X) * P(A = 0 | X)
    # =  P(A = 0 | X) * P(A = 0 | X, Y=1)*P(Y=1|X)/P(A=0|X) 
    # =  P(A = 0 | X, Y=1)*P(Y=1|X)
    beta0 = ((1 - lambday1) * mu)/(1-gamma1) 
    # add noise to all nuisances
    a = -1
    beta1 = expit(logit(beta1) + 
                   np.random.normal(loc = a*(1/n)**rate, scale = (1/n)**rate, size = len(s)))
    gamma1 = expit(logit(gamma1) + 
                   np.random.normal(loc = a*(1/n)**rate, scale = (1/n)**rate, size = len(s)))
    lambday = expit(logit(lambday) + 
                   np.random.normal(loc = a*(1/n)**rate, scale = (1/n)**rate, size = len(s)))
    beta0 = expit(logit(beta0) + 
                   np.random.normal(loc = a*(1/n)**rate, scale = (1/n)**rate, size = len(s)))
    pi = expit(logit(pi) + 
                   np.random.normal(loc = a*(1/n)**rate, scale = (1/n)**rate, size = len(s)))
    
    # Generating Pseudo-Scores
    pseudo1 = ((Y - beta1)/gamma1) * ((R*(A - lambday))/pi + lambday) + beta1
    pseudo0 = ((Y - (beta0))/(1-gamma1)) * ((R*((1-A) - (1-lambday)))/pi + (1-lambday)) + beta0
    pseudo = pseudo1 - pseudo0

    # Fitting CATE Function
    tauhat = fit_smoothing_spline(X[s==1], pseudo[s==1], X[s==2])

    return np.mean((tauhat-tau[s==2])**2), tauhat



def noisy_mmcar_estimator(data, rate):
    """
    Noisy naive estimator and plugin values 
    """

    X, Y, A, R, mu, pi, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s = data
    n = len(X)//2
    
    # first need to marginalize out y to get pi(X)
    piX = piy1*mu + piy0*(1-mu)
    
    eta1 = piX * gamma1
    eta0 = piX * (1 - gamma1)


    # Calculate biased outcome functions
    # P(Y = 1 | X, A = 1, R = 1) = P(A = 1, Y = 1, R = 1, X)/P(A = 1, X, R = 1)
    # P(A = 1, X, R = 1) = P(A = 1, X, R = 1, Y = 1) + P(A = 1, R = 1, Y = 0, X)
    ## Term 1: 
    ### P(A = 1 , X, R = 1, Y = 1) = P(A = 1 | X, Y = 1)P(R = 1 | Y = 1, X)P(Y = 1 | X)P(X)
    t1 = lambday1 * piy1 * mu
    ## Term 2: 
    ### P(A = 1 , X, R = 1, Y = 0) = P(A = 1 | X, Y = 0)P(R = 1 | Y = 0, X)P(Y = 0 | X)P(X)
    t2 = lambday0 * piy0 * (1 - mu)
    out1 = t1/(t1 + t2)

    # P(Y = 1 | X, A = 0, R = 1) = P(A = 0, Y = 1, R = 1, X)/P(A = 0, X, R = 1)
    # P(A = 0, X, R = 1) = P(A = 0, X, R = 1, Y = 1) + P(A = 0, R = 1, Y = 0, X)
    ## Term 1: 
    ### P(A = 0, X, R = 1, Y = 1) = P(A = 0 | X, Y = 1)P(R = 1 | Y = 1, X)P(Y = 1 | X)P(X)
    t1 = (1-lambday1) * piy1 * mu
    ## Term 2: 
    ### P(A = 0 , X, R = 1, Y = 0) = P(A = 1 | X, Y = 0)P(R = 1 | Y = 0, X)P(Y = 0 | X)P(X)
    t2 = (1 - lambday0) * piy0 * (1 - mu)
    out0 = t1/(t1 + t2)

    a = -1
    out1 = expit(logit(out1) + 
                   np.random.normal(loc = a*(1/n)**rate, scale = (1/n)**rate, size = len(s)))
    eta1 = expit(logit(eta1) + 
                   np.random.normal(loc = a*(1/n)**rate, scale = (1/n)**rate, size = len(s)))
    eta0 = expit(logit(eta0) + 
                   np.random.normal(loc = a*(1/n)**rate, scale = (1/n)**rate, size = len(s)))
    out0 = expit(logit(out0) + 
                   np.random.normal(loc = a*(1/n)**rate, scale = (1/n)**rate, size = len(s)))

    pseudo = R*(A*(Y - out1)/eta1  - (1 - A)*(Y - out0)/(1-eta0))  + out1 - out0

     # Fitting CATE Function
    tauhat = fit_smoothing_spline(X[(s == 1)], pseudo[(s == 1)], X[(s == 2)])

    return np.mean((tauhat-tau[s==2])**2), tauhat



def run_single_iteration(args):
    """
    Runs a single iteration of the experiment
    """
    seed, n, level, rate = args

    np.random.seed(seed)

    data = generate_data(n, level = level)
    X, Y, A, R, mu, pi, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s = data

    # calculate oracle estimates
    oracle_mccar, _ = oracle_mccar_estimator(data)
    oracle_mar, _ = oracle_mar_estimator(data)

    # calculate noisy CATE estimates
    noisy_mccar, _ = noisy_mmcar_estimator(data, rate = rate)
    noisy_mar, _ = noisy_mar_estimator(data, rate = rate)

    # Return results as a dictionary
    return {
        'n': n,
        'rate': rate,
        'missingness': level,
        'mar': noisy_mar,
        'mccar': noisy_mccar,
        'oracle.mar': oracle_mar,
        'oracle.mccar': oracle_mccar,
        'actual': np.mean(R),
        'treatment_rate': np.mean(A),
        'outcome_rate': np.mean(Y),
        'seed': seed
    }
    

def run_experiment(n_iterations=500, 
                   n_values=[1000, 2500, 5000],
                   rates=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
                   base_seed=123,
                   output_dir='results'):
    """
    Run the full experiment with multiple configurations in parallel
    
    Parameters:
    -----------
    n_iterations : int
        Number of iterations for each configuration
    n_values : list
        List of sample sizes to test
    data_gen_funcs : list
        List of data generation functions to test
    rates : list
        List of rates to test
    seed : int
        seed for random number generation
    output_dir : str
        Directory to save results
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate all experimental conditions
    experiment_configs = []
    for n in n_values:
        for level in [.1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75]:
            for rate in rates:
                for i in range(n_iterations):
                    seed = base_seed + i
                    experiment_configs.append((seed, n, level, rate))
    
    # Set up multiprocessing
    num_cores = max(1, mp.cpu_count() - 1)
    print(f"Running experiments using {num_cores} CPU cores")
    
    # Initialize results list
    all_results = []
    
    # Run experiments in parallel with progress bar
    start_time = time.time()
    with mp.Pool(num_cores) as pool:
        # Use tqdm to show progress
        for result in tqdm(pool.imap_unordered(run_single_iteration, experiment_configs), 
                          total=len(experiment_configs),
                          desc="Running experiments"):
            all_results.append(result)
    
    # Calculate total time
    total_time = time.time() - start_time
    print(f"Experiments completed in {total_time:.2f} seconds")
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Save results to CSV
    csv_path = os.path.join(output_dir, f"experiment1d_MAR_results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")
    
    return results_df

if __name__ == "__main__":
    # Run the experiment
    results = run_experiment(
        n_iterations=500,  
        n_values=[1000], 
        rates=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
        base_seed=1234,
        output_dir='results'
    )
    
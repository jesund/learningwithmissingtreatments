import numpy as np
import pandas as pd

import time
import os
from datetime import datetime
import multiprocessing as mp
from tqdm import tqdm

from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
C=np.inf

def fit_rf(cls, X, y, seed):
    """ Fit a rf classifier or regressor  """
        
    if cls == True: 
        mod = RandomForestClassifier(random_state=seed)
    else: 
        mod = RandomForestRegressor(random_state=seed)
        
    mod.fit(X, y)
    
    return mod
    
def clip_probs(p, eps=1e-2):
    return np.clip(p, eps, 1 - eps)

def generate_data(N, d = 50):
    """
    Generate data for the high-dim experiment
    """
    def lambda_XY(X, Y):
        return .7*Y*(X[:,2] < .5) + .2*(-1.2 <X[:,3]) + .1 
    
    def pi_XY(X):
        return .1*(X[:, 0] > 0) + .7*(X[:,2] < 0) + .1

    s = np.array([1]*N + [2]*N + [3]*N + [4]*N)
    X = np.random.randn(N*4, d)

    # generate potential outcomes
    mu = .8*expit(3 * X[:, 0] + 1.5 * (X[:, 2] > 0.5) - 1*(X[:, 3] < 0)) + .1
    Y = np.random.binomial(1, mu)

    # generate missingness probability
    rps = pi_XY(X)
    piy1 = pi_XY(X)
    piy0 = pi_XY(X)
    R = np.random.binomial(1, rps)

    # generate A | X, Y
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

    return (X, Y, A, R, mu, rps, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s)
    
    

def get_mccar_pseudo(data, seed, misspec):
    
    X, Y, A, R, mu, rps, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s = data
    
    
    eta_misspec = True if 'eta' in misspec else False
    nu_misspec = True if 'nu' in misspec else False
    
    if eta_misspec:
        eta1_mod = RandomForestClassifier(max_depth=1).fit( X[(s == 1)], (A*R)[s==1])
        eta0_mod = RandomForestClassifier(max_depth=1).fit( X[(s == 1)], ((1-A)*R)[s==1])
        eta1_hat = clip_probs(eta1_mod.predict_proba(X)[:,1])
        eta0_hat = clip_probs(eta0_mod.predict_proba(X)[:,1])
    else:
        eta1_mod = fit_rf(True, X[(s == 1)], (A*R)[s==1], seed)
        eta0_mod = fit_rf(True, X[(s == 1)], ((1-A)*R)[s==1], seed)
        eta1_hat = clip_probs(eta1_mod.predict_proba(X)[:,1]) 
        eta0_hat = clip_probs(eta0_mod.predict_proba(X)[:,1])

    # biased outcome model
    if nu_misspec:
        nu1_mod = RandomForestClassifier(max_depth=1).fit(X[(s==1) & (R==1) & (A == 1)], Y[(s==1) & (R==1) & (A == 1)])
        nu0_mod = RandomForestClassifier(max_depth=1).fit(X[(s==1) & (R==1) & (A == 0)], Y[(s==1) & (R==1) & (A == 0)])
    else:
        nu1_mod = fit_rf(True, X[(s==1) & (R==1) & (A == 1)], Y[(s==1) & (R==1) & (A == 1)], seed)
        nu0_mod = fit_rf(True, X[(s==1) & (R==1) & (A == 0)], Y[(s==1) & (R==1) & (A == 0)], seed) 
        
    nu1_hat = nu1_mod.predict_proba(X)[:,1]
    nu0_hat = nu0_mod.predict_proba(X)[:,1]

    # pseudo score
    pseudob = R*(A/eta1_hat * (Y - nu1_hat)) - R*((1 - A)/(eta0_hat) * (Y - nu0_hat)) + (nu1_hat - nu0_hat)
    
    return pseudob

def estimate_cate(data, pseudo, seed):
    
    X, Y, A, R, mu, rps, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s = data

    pseudo = np.clip(pseudo, np.quantile(pseudo, 0.01), np.quantile(pseudo,0.99))
    cate_mod = RandomForestRegressor(random_state=seed, max_depth=3).fit(X[(s==3)], pseudo[(s==3)])
    
    return cate_mod.predict(X)

def run_one_loop(args):
    
    """Run one loop of the experiment"""
    
    seed, N = args
    
    np.random.seed(seed)
    
    # generate data
    data = generate_data(N, d = 50)
    (X, Y, A, R, mu, rps, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s) = data
    
    res = {}
    
    # statistics about data
    res['N'] = N
    res['seed'] = seed
    res['tau'] = np.mean(tau)
    res['A'] = np.mean(A)
    res['R'] = np.mean(R)
    res['Y'] = np.mean(Y)
    
    # get pseudo scores
    pseudo_mccar = get_mccar_pseudo(data, seed, 'none')
    pseudo_mccar_eta = get_mccar_pseudo(data, seed, 'eta')
    pseudo_mccar_nu = get_mccar_pseudo(data, seed, 'nu')
    pseudo_mccar_etanu = get_mccar_pseudo(data, seed, 'etanu')
    
    cate_mccar = estimate_cate(data, pseudo_mccar, seed)
    cate_mccar_eta = estimate_cate(data, pseudo_mccar_eta, seed)
    cate_mccar_nu = estimate_cate(data, pseudo_mccar_nu, seed)
    cate_mccar_etanu = estimate_cate(data, pseudo_mccar_etanu, seed)
        
    # MSE of CATE
    res['MCCAR_CATE_MSE'] = np.mean(((cate_mccar - tau)[s==4])**2)
    res['MCCAR_ETA_CATE_MSE'] = np.mean(((cate_mccar_eta - tau)[s==4])**2)
    res['MCCAR_NU_CATE_MSE'] = np.mean(((cate_mccar_nu - tau)[s==4])**2)
    res['MCCAR_ETANU_CATE_MSE'] = np.mean(((cate_mccar_etanu - tau)[s==4])**2)
    
    return res


def run_experiment(n_iterations=500, 
                   n_values=[1000],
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
        for i in range(n_iterations):
            seed = base_seed + i
            experiment_configs.append((seed, n))

    # Set up multiprocessing
    num_cores = max(1, mp.cpu_count() - 1)
    print(f"Running experiments using {num_cores} CPU cores")
    
    # Initialize results list
    all_results = []
    
    # Run experiments in parallel with progress bar
    start_time = time.time()
    with mp.Pool(num_cores) as pool:
        # Use tqdm to show progress
        for result in tqdm(pool.imap_unordered(run_one_loop, experiment_configs), 
                          total=len(experiment_configs),
                          desc="Running experiments"):
            all_results.append(result)
    
    # Calculate total time
    total_time = time.time() - start_time
    print(f"Experiments completed in {total_time:.2f} seconds")
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Save results to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"experimenthighdim_mccar_misspec_results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")
    
    return results_df


if __name__ == "__main__":
    # Run the experiment
    results = run_experiment(
        n_iterations=50,  
        n_values=[500, 1000, 2500, 5000],
        base_seed=1234,
        output_dir='results'
    )

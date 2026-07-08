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
    
    def pi_XY(X, Y):
        return .1*(X[:, 0] > 0) + .7*Y + .1

    s = np.array([1]*N + [2]*N + [3]*N + [4]*N)
    X = np.random.randn(N*4, d)

    # generate potential outcomes
    mu = .8*expit(3 * X[:, 0] + 1.5 * (X[:, 2] > 0.5) - 1*(X[:, 3] < 0)) + .1
    Y = np.random.binomial(1, mu)

    # generate missingness probability
    rps = pi_XY(X, Y)
    piy1 = pi_XY(X, 1)
    piy0 = pi_XY(X, 0)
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
    
    
def get_pseudo_mar(data, seed, misspec):
    
    lam_misspec = True if misspec == 'lam' or misspec == 'lampi' else False
    pi_misspec = True if misspec == 'pi' or misspec == 'lampi' else False
    gamma_mispec = True if misspec == 'gam' else False
        
    X, Y, A, R, mu, rps, piy1, piy0, lambday, lambday1, lambday0, gamma1, tau, s = data
    
    XY = np.concat([X, Y[:,None]], axis = 1)
    XY1 = np.concat([X, np.ones_like(Y)[:,None]], axis = 1)
    XY0 = np.concat([X, np.zeros_like(Y)[:,None]], axis = 1)
    
    # lambda_misspec_model
    lambda_modm = RandomForestClassifier(max_depth=1).fit(XY[(s == 1) & (R == 1)], A[(s == 1) & (R == 1)])
    lambda_mod = fit_rf(True, XY[(s == 1) & (R == 1)], A[(s == 1) & (R == 1)], seed)
    lambda1hat = lambda_mod.predict_proba(XY1)[:,1]
    lambda0hat = lambda_mod.predict_proba(XY0)[:,1]

    if lam_misspec:
        lambda_obs = lambda_modm.predict_proba(XY)[:,1]
    else:
        lambda_obs = lambda_mod.predict_proba(XY)[:,1]

    # calculate the missingness score
    if pi_misspec:
        r_mod = RandomForestClassifier(max_depth=1).fit(XY[s == 1], R[s==1])
        pi_hat = clip_probs(r_mod.predict_proba(XY)[:,1])
    else:
        r_mod = fit_rf(True, XY[s == 1], R[s==1], seed)
        pi_hat = r_mod.predict_proba(XY)[:,1]
        
    pi_hat = clip_probs(pi_hat)

    # # fit gamma, beta 
    pyxmod = fit_rf(True, X[s==1], Y[s==1], seed)
    pyx = pyxmod.predict_proba(X)[:,1]
        
    if gamma_mispec:
        # misspecify gamma by misspecifying lambda1hayt
        lambda1hat = lambda_modm.predict_proba(XY1)[:,1]
        gamma1_hat = lambda1hat*pyx + lambda0hat*(pyx)
        gamma0_hat = (1-lambda1hat)*pyx + (1 - lambda0hat)*(1 - pyx)
    else:
        # gamma1 = P(A =1 | X, Y  = 1)P(Y = 1 | X)  + P(A = 1 | X, Y = 0)P(Y = 0 | X)
        gamma1_hat = lambda1hat*pyx + lambda0hat*(1-pyx)
        # # gamma0 = P(A = 0 | X, Y  = 1)P(Y = 1 | X)  + P(A = 0 | X, Y = 0)P(Y = 0 | X)
        gamma0_hat = (1-lambda1hat)*pyx + (1 - lambda0hat)*(1 - pyx)
        
    gamma1_hat = clip_probs(gamma1_hat)
    gamma0_hat = clip_probs(gamma0_hat)

    # beta1 = P(A = 1 | X, Y = 1)P(Y = 1 | X)
    # use not misspecified lambda
    lambda1hat = lambda_mod.predict_proba(XY1)[:,1]
    beta1_hat = lambda1hat * pyx
    # beta0 = P(A = 0 | X, Y = 1)P(Y = 1 | X)
    beta0_hat = (1 - lambda1hat) * pyx

    pseudo1 = ((Y - (beta1_hat/gamma1_hat))/gamma1_hat) * ((R*(A - lambda_obs))/pi_hat + lambda_obs) + beta1_hat/gamma1_hat
    pseudo0 = ((Y - (beta0_hat/gamma0_hat)))/(gamma0_hat) * ((R*((1-A) - (1-lambda_obs)))/pi_hat + (1-lambda_obs)) + beta0_hat/(gamma0_hat)
    
    return (pseudo1 - pseudo0)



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
    pseudo_mar = get_pseudo_mar(data, seed, 'none')
    pseudo_mar_lam = get_pseudo_mar(data, seed, 'lam')
    pseudo_mar_pi = get_pseudo_mar(data, seed, 'pi')
    pseudo_mar_gam = get_pseudo_mar(data, seed, 'gam')
    pseudo_mar_lampi = get_pseudo_mar(data, seed, 'lampi')
    
    # estimate cate
    cate_mar = estimate_cate(data, pseudo_mar, seed)
    cate_mar_lam = estimate_cate(data, pseudo_mar_lam, seed)
    cate_mar_pi = estimate_cate(data, pseudo_mar_pi, seed)
    cate_mar_gam = estimate_cate(data, pseudo_mar_gam, seed)
    cate_mar_lampi = estimate_cate(data, pseudo_mar_lampi, seed)
        
    # MSE of CATE
    res['MAR_CATE_MSE'] = np.mean(((cate_mar - tau)[s==4])**2)
    res['MAR_LAM_CATE_MSE'] = np.mean(((cate_mar_lam - tau)[s==4])**2)
    res['MAR_PI_CATE_MSE'] = np.mean(((cate_mar_pi - tau)[s==4])**2)
    res['MAR_GAM_CATE_MSE'] = np.mean(((cate_mar_gam - tau)[s==4])**2)
    res['MAR_LAMPI_CATE_MSE'] = np.mean(((cate_mar_lampi - tau)[s==4])**2)
    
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
    csv_path = os.path.join(output_dir, f"experimenthighdim_mar_misspec_results.csv")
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


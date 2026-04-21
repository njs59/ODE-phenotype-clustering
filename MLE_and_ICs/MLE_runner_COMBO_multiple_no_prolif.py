import numpy as np
import pints
import pints.plot

import math

import time

import sys
import os

# Add the parent directory (folder_a) to the system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import Model_structures.Model_class_no_Prolif_cst_Shed as toy_no_cst
import Model_structures.Model_class_no_Prolif_Cell_num_Shed as toy_no_Cell_num
import Model_structures.Model_class_no_Prolif_SA_Shed as toy_no_SA


import matplotlib.pyplot as plt
from scipy.stats import moment
import pandas as pd
from pathlib import Path

import scipy.stats
import scipy.optimize



proliferation_model = 'no'

shed_models = ['cst', 'SA', 'Cell_num']
# shed_models = ['cst']



thresh_method = 'otsu'


# Define the column names
columns = ['Prolif model', 'Shed model', 'AIC', 'BIC', 'b', 'p', 'q', 'N']

# Create an empty DataFrame with 7 rows and the specified columns
df_out = pd.DataFrame(columns=columns, index=range(len(shed_models)))





for h in range(len(shed_models)):
    shed_model = shed_models[h]

    time_before = time.time()

    index = h
    print('Index for output:', index)
    print('Simulation number running:', index + 1)

    if shed_model == 'cst':
        model = toy_no_cst.SmolModel(None,None)
    elif shed_model == 'Cell_num':
        model = toy_no_Cell_num.SmolModel(None,None)
    elif shed_model == 'SA':
        model = toy_no_SA.SmolModel(None,None)

    else:
        print('Unrecognised model')



    param_start_low = [1e-05, 1e-05, 100]
    param_start_good = [2e-04, 1e-03, 1200]
    param_start_high = [8e-04, 1e-02, 3000]


    times = np.linspace(30, 106, 77)
    # Path to this script (inside MCMC_analysis)
    BASE_DIR = Path(__file__).resolve().parent

    # Path to data folder
    csv_path = (BASE_DIR.parent / 'data' / '3D_COMBO_multi_t_1.csv').resolve()

    df = pd.read_csv(csv_path, header=None)
    data_values = np.transpose(df.to_numpy())
    data_values = data_values[30:107,:]

    out_array = np.zeros((data_values.shape[0],3))
    
    for i in range(np.shape(data_values)[0]):
        model_slice = data_values[i,:]

        s0 = sum(model_slice)
        s1 = (1/s0)*(sum((j + 1) * phi_j for j, phi_j in enumerate(model_slice)))
        s2 = (1/s0)*(sum((j + 1)**2 * phi_j for j, phi_j in enumerate(model_slice)))
        s2_power_half = s2**(1/2)

        out_array[i,0] = s0
        out_array[i,1] = s1
        out_array[i,2] = s2        


    size_noise = 3
    noise_value = 1
    # # Create a list with the specified size filled with a placeholder value
    noise_arr = [noise_value for _ in range(size_noise)]

    problem = pints.MultiOutputProblem(model, times, out_array)

    log_likelihood = pints.LogNormalLogLikelihood(problem)

    print('Original problem dimension: ' + str(problem.n_parameters()))
    print('New dimension: ' + str(log_likelihood.n_parameters()))

    param_start_low += noise_arr
    param_start_good += noise_arr
    param_start_high += noise_arr

    # Define the size of the list
    size = 6
    placeholder_lower_value = 0
    placeholder_upper_value = 100
    
    # Create a list with the specified size filled with a placeholder value
    prior_arr_lower = [placeholder_lower_value for _ in range(size)]
    prior_arr_upper = [placeholder_upper_value for _ in range(size)]
    prior_arr_lower[0] = 0
    prior_arr_upper[0] = 0.001
    prior_arr_lower[1] = 0
    prior_arr_upper[1] = 0.1
    prior_arr_lower[2] = 1
    prior_arr_upper[2] = 4000


    boundaries_3d = pints.RectangularBoundaries(prior_arr_lower, prior_arr_upper)

    opt = pints.OptimisationController(log_likelihood, param_start_good, boundaries=boundaries_3d, method=pints.CMAES)
    opt.set_log_to_screen(False)
    y1, g1 = opt.run()
    print('Estimated parameters from good:')
    print(y1)


    AIC = 2*len(y1) - 2*log_likelihood(y1)

    print('AIC = ', AIC)


    BIC = len(y1)*math.log(4) - 2*log_likelihood(y1)

    print('BIC = ', BIC)



    print('Estimated parameters:')
    print(y1)

    df_out.iloc[index,0] = proliferation_model
    df_out.iloc[index,1] = shed_model
    df_out.iloc[index,2] = AIC
    df_out.iloc[index,3] = BIC
    df_out.iloc[index,4] = y1[0]
    df_out.iloc[index,5] = 'N/A'
    df_out.iloc[index,6] = y1[1]
    df_out.iloc[index,7] = y1[2]

    time_after = time.time()

    t_tot_step = time_after - time_before

    print('Time for simulation', index + 1, 'secs:', t_tot_step)


# Save the DataFrame to a CSV file
save_loc = (BASE_DIR.parent / 'MLE_outputs')
save_loc.mkdir(parents=True, exist_ok=True)
csv_path = (save_loc / f"COMBO_Model_summary_no_prolif_outputs.csv")

df_out.to_csv(csv_path, index=False, header=True)
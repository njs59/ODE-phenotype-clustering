import numpy as np
import pints
import pints.plot

import sys
import os

# Add the parent directory (folder_a) to the system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import Model_structures.Model_class_cst_Prolif_cst_Shed as toy_cst_cst
import Model_structures.Model_class_SA_Prolif_cst_Shed as toy_SA_cst
import Model_structures.Model_class_Cell_num_Prolif_cst_Shed as toy_Cell_num_cst
import Model_structures.Model_class_cst_Prolif_SA_Shed as toy_cst_SA
import Model_structures.Model_class_SA_Prolif_SA_Shed as toy_SA_SA
import Model_structures.Model_class_Cell_num_Prolif_SA_Shed as toy_Cell_num_SA
import Model_structures.Model_class_cst_Prolif_Cell_num_Shed as toy_cst_Cell_num
import Model_structures.Model_class_SA_Prolif_Cell_num_Shed as toy_SA_Cell_num
import Model_structures.Model_class_Cell_num_Prolif_Cell_num_Shed as toy_Cell_num_Cell_num

import matplotlib.pyplot as plt
from scipy.stats import moment
import pandas as pd






# pro_models = ['Cell_num', 'SA', 'cst']
pro_models = ['Cell_num']
# shed_models = ['cst', 'SA', 'Cell_num']
shed_models = ['cst']


# split_ratio_models = ['Shed']



thresh_method = 'otsu'

split_ratio_models = 'Shed'

for h in range(len(pro_models)):
    proliferation_model = pro_models[h]
    for i in range(len(shed_models)):
        shed_model = shed_models[i]

        if proliferation_model == 'cst' and shed_model == 'cst':
            model = toy_cst_cst.SmolModel(None,None)
        elif proliferation_model == 'SA' and shed_model == 'cst':
            model = toy_SA_cst.SmolModel(None,None)
        elif proliferation_model == 'Cell_num' and shed_model == 'cst':
            model = toy_Cell_num_cst.SmolModel(None,None)
        
        elif proliferation_model == 'cst' and shed_model == 'SA':
            model = toy_cst_SA.SmolModel(None,None)
        elif proliferation_model == 'SA' and shed_model == 'SA':
            model = toy_SA_SA.SmolModel(None,None)
        elif proliferation_model == 'Cell_num' and shed_model == 'SA':
            model = toy_Cell_num_SA.SmolModel(None,None)
        
        elif proliferation_model == 'cst' and shed_model == 'Cell_num':
            model = toy_cst_Cell_num.SmolModel(None,None)
        elif proliferation_model == 'SA' and shed_model == 'Cell_num':
            model = toy_SA_Cell_num.SmolModel(None,None)
        elif proliferation_model == 'Cell_num' and shed_model == 'Cell_num':
            model = toy_Cell_num_Cell_num.SmolModel(None,None)

        else:
            print('Unrecognised model')


        true_parameters = [0.0003, 0.001, 0.0001, 900]


        times = np.linspace(30, 106, 77)
        df = pd.read_csv('/Users/Nathan/Documents/Oxford/DPhil/clusters/worked_example/data_analysis_outputs/csv_files/2018-06-21/otsu_method/3D_COMBO_multi_t_1.csv', header=None)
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

        # log_likelihood = pints.GaussianLogLikelihood(problem)
        log_likelihood = pints.LogNormalLogLikelihood(problem)

        print('Original problem dimension: ' + str(problem.n_parameters()))
        print('New dimension: ' + str(log_likelihood.n_parameters()))

        true_parameters += noise_arr


        # Define the size of the list
        size = 7
        placeholder_lower_value = 0
        placeholder_upper_value = 100
        
        # Create a list with the specified size filled with a placeholder value
        prior_arr_lower = [placeholder_lower_value for _ in range(size)]
        prior_arr_upper = [placeholder_upper_value for _ in range(size)]
        # prior_arr_lower[0] = 0.000001
        prior_arr_lower[0] = 0
        prior_arr_upper[0] = 0.001
        # prior_arr_lower[1] = 0.0001
        prior_arr_lower[1] = 0
        prior_arr_upper[1] = 0.1
        prior_arr_lower[2] = 0
        # prior_arr_lower[2] = 0.00001
        prior_arr_upper[2] = 0.1
        prior_arr_lower[3] = 1
        prior_arr_upper[3] = 4000


        log_prior = pints.UniformLogPrior(
            prior_arr_lower,
            prior_arr_upper
            )

        # Create a posterior log-likelihood (log(likelihood * prior))
        log_posterior = pints.LogPosterior(log_likelihood, log_prior)

        xs = [
            np.array(true_parameters) * 0.9,
            np.array(true_parameters) * 1.05,
            np.array(true_parameters) * 1.15,
        ]
        ITERS = 10000
        mcmc = pints.MCMCController(log_posterior, 3, xs, method=pints.SliceDoublingMCMC)
        mcmc.set_max_iterations(ITERS)
        chains = mcmc.run()
        print(chains)


        # pints.plot.trace(chains, n_percentiles=99)
        # plt.show()

        # Save 2D cluster areas array to csv

        chains_reshaped = chains.reshape(chains.shape[0], -1)
        df_chains = pd.DataFrame(chains_reshaped)
        save_loc = '/Users/Nathan/Documents/Oxford/DPhil/clusters/new_worked_example_homogeneous_3_stats_raw/Stored_MCMC_chains/'
        chains_csv_name_list = save_loc + 'Stored_chains_Shedding_COMBO_30_3D_log_normal_',str(ITERS), '_iters_' 'thresh_', thresh_method, '_pro_model_', proliferation_model, '_Shed_model_', shed_model, '_updated_run.csv'        
        chains_csv_name_list_2  =''.join(chains_csv_name_list)
        df_chains.to_csv(chains_csv_name_list_2, index=False, header=False)









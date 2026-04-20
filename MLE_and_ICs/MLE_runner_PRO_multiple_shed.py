import numpy as np
import pints
import pints.plot

import math

import time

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

# import cluster_inference_operators as clus_infer_oper

import scipy.stats
import scipy.optimize






# pro_models = ['Cell_num']
pro_models = ['cst']

shed_models = ['cst', 'SA', 'Cell_num']
# shed_models = ['cst']


# split_ratio_models = ['Shed']



thresh_method = 'otsu'


# Define the column names
# columns = ['Prolif model', 'Shed model', 'AIC', 'BIC', 'b', 'p', 's', 'N', 'b CI', 'p CI', 's CI', 'N CI']
mini_cols = ['Prolif model', 'Shed model', 'AIC', 'BIC', 'b', 'p', 's', 'N']
# mini_multi_cols = ['Prolif model', 'Shed model', 'AIC', 'BIC', 'b_low', 'b_good', 'b_high', 'p_low', 'p_good', 'p_high', 's_low', 's_good', 's_high', 'N_low', 'N_good', 'N_high']

# Create an empty DataFrame with 7 rows and the specified columns
# df_out = pd.DataFrame(columns=mini_multi_cols, index=range(len(pro_models)*len(shed_models)))
df_out = pd.DataFrame(columns=mini_cols, index=range(len(pro_models)*len(shed_models)))




for g in range(len(pro_models)):
    proliferation_model = pro_models[g]
    for h in range(len(shed_models)):
        shed_model = shed_models[h]

        time_before = time.time()

        index = 3*g + h
        print('Index for output:', index)
        print('Simulation number running:', index + 1)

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


        # true_parameters = [0.0003, 0.001, 0.0001, 900]

        param_start_low = [1e-05, 1e-04, 1e-05, 100]
        param_start_good = [7e-05, 5e-03, 1e-03, 1200]
        param_start_high = [8e-04, 5e-02, 1e-02, 3000]


        times = np.linspace(105, 144, 40)
        df = pd.read_csv('/Users/Nathan/Documents/Oxford/DPhil/clusters/worked_example/data_analysis_outputs/csv_files/2017-03-16/otsu_method/3D_PRO_multi_t_1.csv', header=None)
        data_values = np.transpose(df.to_numpy())
        data_values = data_values[105:,:]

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

        # true_parameters += noise_arr

        param_start_low += noise_arr
        param_start_good += noise_arr
        param_start_high += noise_arr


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

        # y0 = true_parameters



        boundaries_3d = pints.RectangularBoundaries(prior_arr_lower, prior_arr_upper)
        # boundaries_3d = pints.RectangularBoundaries(lower_95, upper_95)

        # pints.XNES
        # pints.CMAES


        # opt = pints.OptimisationController(log_likelihood, param_start_low, boundaries=boundaries_3d, method=pints.CMAES)
        # opt.set_log_to_screen(False)
        # y1_low, g1_low = opt.run()
        # print('Estimated parameters from low:')
        # print(y1_low)

        opt = pints.OptimisationController(log_likelihood, param_start_good, boundaries=boundaries_3d, method=pints.CMAES)
        opt.set_log_to_screen(False)
        y1, g1 = opt.run()
        print('Estimated parameters from good:')
        print(y1)

        # opt = pints.OptimisationController(log_likelihood, param_start_high, boundaries=boundaries_3d, method=pints.CMAES)
        # opt.set_log_to_screen(False)
        # y1_high, g1_high = opt.run()
        # print('Estimated parameters from high:')
        # print(y1_high)

        
        chi2 = scipy.stats.chi2.ppf(0.95, df=1)
        log_likelihood_min = log_likelihood(y1) - chi2 / 2
        print(log_likelihood_min)


        def log_likelihood_bounds(i):
            def func(value):
                y = y1.copy()
                y[i] = value[0] # value is passed as an array
                return (log_likelihood(y) - log_likelihood_min)**2
            return func

        # # Example for i = 0
        # if y1[0] < 1e-09:
        #     b_min = 0
        # else:
        #     res = scipy.optimize.minimize(log_likelihood_bounds(0), x0=[0.9 * y1[0]])
        #     b_min = res.x[0]
        # res = scipy.optimize.minimize(log_likelihood_bounds(0), x0=[1.1 * y1[0]])
        # b_max = res.x[0]
        # print('Confidence interval b = ' + str([b_min, b_max]))

        # if y1[1] < 1e-09:
        #     p_min = 0
        # else:
        #     res = scipy.optimize.minimize(log_likelihood_bounds(1), x0=[0.9 * y1[1]])
        #     p_min = res.x[0]
        # res = scipy.optimize.minimize(log_likelihood_bounds(1), x0=[1.1 * y1[1]])
        # p_max = res.x[0]
        # print('Confidence interval p = ' + str([p_min, p_max]))

        # if y1[2] < 1e-09:
        #     s_min = 0
        # else:
        #     res = scipy.optimize.minimize(log_likelihood_bounds(2), x0=[0.9 * y1[2]])
        #     s_min = res.x[0]
        # res = scipy.optimize.minimize(log_likelihood_bounds(2), x0=[1.1 * y1[2]])
        # s_max = res.x[0]
        # print('Confidence interval s = ' + str([s_min, s_max]))

        # if y1[3] < 1e-09:
        #     N_min = 0
        # else:
        #     res = scipy.optimize.minimize(log_likelihood_bounds(3), x0=[0.9 * y1[3]])
        #     N_min = res.x[0]
        # res = scipy.optimize.minimize(log_likelihood_bounds(3), x0=[1.1 * y1[3]])
        # N_max = res.x[0]
        # print('Confidence interval N = ' + str([N_min, N_max]))


        AIC = 2*len(y1) - 2*log_likelihood(y1)

        print('AIC = ', AIC)


        BIC = len(y1)*math.log(4) - 2*log_likelihood(y1)

        print('BIC = ', BIC)



        print('Estimated parameters:')
        print(y1)
        # print('Confidence interval b = ' + str([b_min, b_max]))
        # print('Confidence interval p = ' + str([p_min, p_max]))
        # print('Confidence interval s = ' + str([s_min, s_max]))
        # print('Confidence interval N = ' + str([N_min, N_max]))

        # AIC_low = 2*len(y1_low) - 2*log_likelihood(y1_low)
        # print('AIC low = ', AIC_low)
        # BIC_low = len(y1_low)*math.log(4) - 2*log_likelihood(y1_low)
        # print('BIC low = ', BIC_low)

        # AIC_high = 2*len(y1_high) - 2*log_likelihood(y1_high)
        # print('AIC high = ', AIC_high)
        # BIC_high = len(y1_high)*math.log(4) - 2*log_likelihood(y1_high)
        # print('BIC high = ', BIC_high)

        print('AIC = ', AIC)
        print('BIC = ', BIC)




        # print('Shape', df_out.shape)
        # print('INdex is', index)
        # print('Value to override', df_out.iloc[index,0])

        df_out.iloc[index,0] = proliferation_model
        df_out.iloc[index,1] = shed_model
        df_out.iloc[index,2] = AIC
        df_out.iloc[index,3] = BIC
        df_out.iloc[index,4] = y1[0]
        df_out.iloc[index,5] = y1[1]
        df_out.iloc[index,6] = y1[2]
        df_out.iloc[index,7] = y1[3]
        # df_out.iloc[index,4] = y1_low[0]
        # df_out.iloc[index,5] = y1[0]
        # df_out.iloc[index,6] = y1_high[0]
        # df_out.iloc[index,7] = y1_low[1]
        # df_out.iloc[index,8] = y1[1]
        # df_out.iloc[index,9] = y1_high[1]
        # df_out.iloc[index,10] = y1_low[2]
        # df_out.iloc[index,11] = y1[2]
        # df_out.iloc[index,12] = y1_high[2]
        # df_out.iloc[index,13] = y1_low[3]
        # df_out.iloc[index,14] = y1[3]
        # df_out.iloc[index,15] = y1_high[3]
        # df_out.iloc[index,8] = f"[{b_min}, {b_max}]"
        # df_out.iloc[index,9] = f"[{p_min}, {p_max}]"
        # df_out.iloc[index,10] = f"[{s_min}, {s_max}]"
        # df_out.iloc[index,11] = f"[{N_min}, {N_max}]"

        time_after = time.time()

        t_tot_step = time_after - time_before

        print('Time for simulation', index + 1, 'secs:', t_tot_step)



# Save the DataFrame to a CSV file
save_loc = '/Users/Nathan/Documents/Oxford/DPhil/clusters/new_worked_example_homogeneous_3_stats_raw/MLE_and_ICs/'
# df_out.to_csv(save_loc + 'PRO_Model_summary_outputs.csv', index=False)
df_out.to_csv(save_loc + 'PRO_Model_summary_outputs_mini_cols_3_starts_2nd_run.csv', index=False)
# df_out.to_csv(save_loc + 'PRO_Model_summary_outputs_mini_cols_3_starts_SA_prolif_only.csv', index=False)
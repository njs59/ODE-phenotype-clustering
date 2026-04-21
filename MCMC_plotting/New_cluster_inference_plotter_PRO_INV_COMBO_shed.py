import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns


model_params = 7
iters = 10000
iters_PRO = 30000
num_chains = 3

chains_save_loc = '/Users/Nathan/Documents/Oxford/DPhil/clusters/'

thresh_method = 'otsu'
# pro_models = ['cst', 'SA', 'Cell_num']
pro_models = ['Cell_num']

shed_model = 'cst'

for i in range(len(pro_models)):
    proliferation_model = pro_models[i]

    csv_name = (
                    f"Stored_chains_Shedding_INV_22_3D_log_normal_{iters}_iters_"
                    f"thresh_{thresh_method}_pro_model_{proliferation_model}_"
                    f"Shed_model_{shed_model}.csv"
                )
    # Path to this script (inside MCMC_analysis)
    BASE_DIR = Path(__file__).resolve().parent
    # Path to data folder
    csv_path = (BASE_DIR.parent / 'Stored_MCMC_chains' / csv_name).resolve()
    loaded_df_INV = pd.read_csv(csv_path, header=None)
    loaded_arr_INV = loaded_df_INV.to_numpy()
    # Reshape code for chains stored
    load_original_arr_INV = loaded_arr_INV.reshape(
        num_chains, iters, model_params)

    AllChains_INV = load_original_arr_INV[0,2000:,:]
    for I in range(3-1):
        AllChains_add_INV = load_original_arr_INV[I+1,2000:,:]
        AllChains_INV = np.concatenate((AllChains_INV,AllChains_add_INV), axis=0)

    ##########################
    csv_name = (
                f"Stored_chains_Shedding_PRO_105_3D_log_normal_{iters_PRO}_iters_"
                f"thresh_{thresh_method}_pro_model_{proliferation_model}_"
                f"Shed_model_{shed_model}.csv"
            )
    # Path to this script (inside MCMC_analysis)
    BASE_DIR = Path(__file__).resolve().parent
    # Path to data folder
    csv_path = (BASE_DIR.parent / 'Stored_MCMC_chains' / csv_name).resolve()
    loaded_df_PRO = pd.read_csv(csv_path, header=None)
    loaded_arr_PRO = loaded_df_PRO.to_numpy()
    # Reshape code for chains stored
    load_original_arr_PRO = loaded_arr_PRO.reshape(
        num_chains, iters_PRO, model_params)


    AllChains_PRO = load_original_arr_PRO[0,2000:,:]
    for I in range(3-1):
        AllChains_add_PRO = load_original_arr_PRO[I+1,2000:,:]
        AllChains_PRO = np.concatenate((AllChains_PRO,AllChains_add_PRO), axis=0)
    
    ##########################
    csv_name = (
                f"Stored_chains_Shedding_COMBO_30_3D_log_normal_{iters}_iters_"
                f"thresh_{thresh_method}_pro_model_{proliferation_model}_"
                f"Shed_model_{shed_model}.csv"
            )
    # Path to this script (inside MCMC_analysis)
    BASE_DIR = Path(__file__).resolve().parent
    # Path to data folder
    csv_path = (BASE_DIR.parent / 'Stored_MCMC_chains' / csv_name).resolve()
    loaded_df_COMBO = pd.read_csv(csv_path, header=None)
    loaded_arr_COMBO = loaded_df_COMBO.to_numpy()
    # Reshape code for chains stored
    load_original_arr_COMBO = loaded_arr_COMBO.reshape(
        num_chains, iters, model_params)


    AllChains_COMBO = load_original_arr_COMBO[0,2000:,:]
    for I in range(3-1):
        AllChains_add_COMBO = load_original_arr_COMBO[I+1,2000:,:]
        AllChains_COMBO = np.concatenate((AllChains_COMBO,AllChains_add_COMBO), axis=0)

    plt.subplot(2, 2, 1) 
    weights_PRO = np.ones_like(AllChains_PRO[:,0]) / len(AllChains_PRO[:,0])
    plt.hist(AllChains_PRO[:,0], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,0]) / len(AllChains_INV[:,0])
    plt.hist(AllChains_INV[:,0], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,0]) / len(AllChains_COMBO[:,0])
    plt.hist(AllChains_COMBO[:,0], weights=weights_COMBO, alpha=0.7)
    plt.title('Coagulation rate')
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'])

    plt.subplot(2, 2, 2) 
    weights_PRO = np.ones_like(AllChains_PRO[:,1]) / len(AllChains_PRO[:,1])
    plt.hist(AllChains_PRO[:,1], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,1]) / len(AllChains_INV[:,1])
    plt.hist(AllChains_INV[:,1], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,1]) / len(AllChains_COMBO[:,1])
    plt.hist(AllChains_COMBO[:,1], weights=weights_COMBO, alpha=0.7)
    plt.title('Proliferation rate')
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'])

    plt.subplot(2, 2, 3) 
    weights_PRO = np.ones_like(AllChains_PRO[:,2]) / len(AllChains_PRO[:,2])
    plt.hist(AllChains_PRO[:,2], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,2]) / len(AllChains_INV[:,2])
    plt.hist(AllChains_INV[:,2], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,2]) / len(AllChains_COMBO[:,2])
    plt.hist(AllChains_COMBO[:,2], weights=weights_COMBO, alpha=0.7)
    plt.title('Shedding rate')
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'])

    plt.subplot(2, 2, 4) 
    weights_PRO = np.ones_like(AllChains_PRO[:,3]) / len(AllChains_PRO[:,3])
    plt.hist(AllChains_PRO[:,3], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,3]) / len(AllChains_INV[:,3])
    plt.hist(AllChains_INV[:,3], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,3]) / len(AllChains_COMBO[:,3])
    plt.hist(AllChains_COMBO[:,3], weights=weights_COMBO, alpha=0.7)
    plt.title('Initial condition')
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'])
    plt.show()

    #######################################

    plt.subplot(3, 1, 1) 
    weights_PRO = np.ones_like(AllChains_PRO[:,0]) / len(AllChains_PRO[:,0])
    plt.hist(AllChains_PRO[:,0], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,0]) / len(AllChains_INV[:,0])
    plt.hist(AllChains_INV[:,0], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,0]) / len(AllChains_COMBO[:,0])
    plt.hist(AllChains_COMBO[:,0], weights=weights_COMBO, alpha=0.7)
    plt.xlabel('b (Coagulation rate)', fontsize = 14)
    plt.xticks(fontsize = 12)
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'], fontsize=12)

    plt.subplot(3, 1, 2) 
    weights_PRO = np.ones_like(AllChains_PRO[:,1]) / len(AllChains_PRO[:,1])
    plt.hist(AllChains_PRO[:,1], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,1]) / len(AllChains_INV[:,1])
    plt.hist(AllChains_INV[:,1], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,1]) / len(AllChains_COMBO[:,1])
    plt.hist(AllChains_COMBO[:,1], weights=weights_COMBO, alpha=0.7)
    plt.xlabel('p (proliferation rate)', fontsize = 14)
    plt.xticks(fontsize = 12)
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'], fontsize=12)

    plt.subplot(3, 1, 3) 
    weights_PRO = np.ones_like(AllChains_PRO[:,2]) / len(AllChains_PRO[:,2])
    plt.hist(AllChains_PRO[:,2], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,2]) / len(AllChains_INV[:,2])
    plt.hist(AllChains_INV[:,2], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,2]) / len(AllChains_COMBO[:,2])
    plt.hist(AllChains_COMBO[:,2], weights=weights_COMBO, alpha=0.7)
    plt.xlabel('N (Initial condition)', fontsize=14)
    plt.xticks(fontsize = 12)
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'], fontsize=12)
    plt.show()

    #######################################


    plt.subplot(2, 2, 1) 
    weights_PRO = np.ones_like(AllChains_PRO[:,0]) / len(AllChains_PRO[:,0])
    plt.hist(AllChains_PRO[:,0], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,0]) / len(AllChains_INV[:,0])
    plt.hist(AllChains_INV[:,0], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,0]) / len(AllChains_COMBO[:,0])
    plt.hist(AllChains_COMBO[:,0], weights=weights_COMBO, alpha=0.7)
    plt.xlabel('b (Coagulation rate)', fontsize = 16)
    plt.xticks(fontsize = 14)
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'], fontsize=14)

    plt.subplot(2, 2, 2) 
    weights_PRO = np.ones_like(AllChains_PRO[:,1]) / len(AllChains_PRO[:,1])
    plt.hist(AllChains_PRO[:,1], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,1]) / len(AllChains_INV[:,1])
    plt.hist(AllChains_INV[:,1], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,1]) / len(AllChains_COMBO[:,1])
    plt.hist(AllChains_COMBO[:,1], weights=weights_COMBO, alpha=0.7)
    plt.xlabel('p (proliferation rate)', fontsize = 16)
    plt.xticks(fontsize = 14)
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'], fontsize=14)

    plt.subplot(2, 2, 3) 
    weights_PRO = np.ones_like(AllChains_PRO[:,2]) / len(AllChains_PRO[:,2])
    plt.hist(AllChains_PRO[:,2], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,2]) / len(AllChains_INV[:,2])
    plt.hist(AllChains_INV[:,2], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,2]) / len(AllChains_COMBO[:,2])
    plt.hist(AllChains_COMBO[:,2], weights=weights_COMBO, alpha=0.7)
    plt.xlabel('s (shedding rate)', fontsize=14)

    plt.subplot(2, 2, 4) 
    weights_PRO = np.ones_like(AllChains_PRO[:,3]) / len(AllChains_PRO[:,3])
    plt.hist(AllChains_PRO[:,3], weights=weights_PRO, alpha=0.7)
    weights_INV = np.ones_like(AllChains_INV[:,3]) / len(AllChains_INV[:,3])
    plt.hist(AllChains_INV[:,3], weights=weights_INV, alpha=0.7)
    weights_COMBO = np.ones_like(AllChains_COMBO[:,3]) / len(AllChains_COMBO[:,3])
    plt.hist(AllChains_COMBO[:,3], weights=weights_COMBO, alpha=0.7)
    plt.xlabel('r"$N_{\mathrm{TOT}}$", (Initial condition)', fontsize=14)
    plt.xticks(fontsize = 14)
    plt.legend(['Proliferative', 'Invasive', 'Co-culture'], fontsize=14)
    plt.show()




    parameter_names = ["b","p","q", r"$N_{\mathrm{TOT}}$", r"$\sigma_{0}$", r"$\sigma_{1}$", r"$\sigma_{2}$"]
    df_INV = pd.DataFrame(AllChains_INV, columns=parameter_names)
    df_INV['Thresh method'] = thresh_method
    df_INV['Proliferation method'] = proliferation_model
    df_INV['Experiment type'] = 'INV'

    df_PRO = pd.DataFrame(AllChains_PRO, columns=parameter_names)
    df_PRO['Thresh method'] = thresh_method
    df_PRO['Proliferation method'] = proliferation_model
    df_PRO['Experiment type'] = 'PRO'

    df_COMBO = pd.DataFrame(AllChains_COMBO, columns=parameter_names)
    df_COMBO['Thresh method'] = thresh_method
    df_COMBO['Proliferation method'] = proliferation_model
    df_COMBO['Experiment type'] = 'COMBO'

    df = df_PRO
    df = pd.concat([df, df_INV], axis=0)
    df = pd.concat([df, df_COMBO], axis=0)

    df_out = df
    sns.pairplot(df[["b","p","q",r"$N_{\mathrm{TOT}}$","Experiment type"]], corner=True, kind='kde', hue="Experiment type")
    sns.pairplot(df[["b","p","q",r"$N_{\mathrm{TOT}}$", r"$\sigma_{0}$", r"$\sigma_{1}$", r"$\sigma_{2}$","Experiment type"]], corner=True, kind='kde', hue="Experiment type")
    
plt.show()
plt.show()
    
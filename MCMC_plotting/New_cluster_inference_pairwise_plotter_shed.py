import pandas as pd
import numpy as np
import pints
import pints.plot
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from pathlib import Path

import seaborn as sns

import scipy.stats as stats


from tabulate import tabulate
class MyMCMCSummary(pints.MCMCSummary):
    def __str__(self):
        """
        Prints posterior summaries for all parameters to the console, including
        the parameter name, posterior mean, posterior std deviation, the
        2.5%, 25%, 50%, 75% and 97.5% posterior quantiles, rhat, effective
        sample size (ess) and ess per second of run time.
        """
        if self._summary_str is None:
            headers = [
                'param', 'mean', 'std.',
                '2.5%', '25%', '50%', '75%', '97.5%',
                'rhat', 'ess']
            if self._time is not None:
                headers.append('ess per sec.')

            self._summary_str = tabulate(
                self._summary_list,
                headers=headers,
                numalign='left',
                floatfmt='.3g',
            )

        return self._summary_str


model_params = 7
base_iters = 10000
PRO_shed_iters = 30000
num_chains = 3

chains_save_loc = '/Users/Nathan/Documents/Oxford/DPhil/clusters/'

phenotypes = ['PRO', 'INV', 'COMBO']

# pro_models = ['cst', 'SA', 'Cell_num']
pro_models = ['Cell_num']

# shed_models = ['SA', 'Cell_num']
shed_models = ['cst']

thresh_method = 'otsu'


df = []
for j in range(len(phenotypes)):
    phenotype = phenotypes[j]
    for i in range(len(pro_models)):
        proliferation_model = pro_models[i]
        # df = []
        for h in range(len(shed_models)):
            shed_model = shed_models[h]
            if phenotype == 'PRO':
                iters = PRO_shed_iters
                csv_name = (
                    f"Stored_chains_Shedding_PRO_105_3D_log_normal_{iters}_iters_"
                    f"thresh_{thresh_method}_pro_model_{proliferation_model}_"
                    f"Shed_model_{shed_model}.csv"
                )
            elif phenotype == 'INV':
                iters = base_iters                        
                csv_name = (
                    f"Stored_chains_Shedding_INV_22_3D_log_normal_{iters}_iters_"
                    f"thresh_{thresh_method}_pro_model_{proliferation_model}_"
                    f"Shed_model_{shed_model}.csv"
                )
            elif phenotype == 'COMBO':
                iters = base_iters
                csv_name = (
                    f"Stored_chains_Shedding_COMBO_30_3D_log_normal_{iters}_iters_"
                    f"thresh_{thresh_method}_pro_model_{proliferation_model}_"
                    f"Shed_model_{shed_model}.csv"
                )
            # Path to this script (inside MCMC_analysis)
            BASE_DIR = Path(__file__).resolve().parent
            # Path to data folder
            csv_path = (BASE_DIR.parent / 'Stored_MCMC_chains' / csv_name).resolve()
            loaded_df = pd.read_csv(csv_path, header=None)
            loaded_arr = loaded_df.to_numpy()
            # Reshape code for chains stored
            load_original_arr = loaded_arr.reshape(
                num_chains, iters, model_params)

            print(np.shape(load_original_arr))


            AllChains = load_original_arr[0,2000:,:]
            for I in range(3-1):
                AllChains_add = load_original_arr[I+1,2000:,:]
                AllChains = np.concatenate((AllChains,AllChains_add), axis=0)

            parameter_names = ["b","p","q",r"$N_{\mathrm{TOT}}$", r"$\sigma_{0}$", r"$\sigma_{1}$", r"$\sigma_{2}$"]
            
            df = pd.DataFrame(AllChains, columns=parameter_names)
            df['Shed model'] = shed_model
            df['Proliferation method'] = proliferation_model

            # if i == 0 and h == 0:
            if h == 0:
                df_out = df
            else:
                df_out = pd.concat([df_out, df], axis=0)
            g = sns.pairplot(df_out[["b","p","q",r"$N_{\mathrm{TOT}}$"]], corner=True, kind='hist')
                    
            # Increase axis label fontsize (bottom row and left column only are visible)
            for ax in g.axes[-1, :]:     # bottom row x-labels
                if ax is not None:
                    ax.set_xlabel(ax.get_xlabel(), fontsize=16)

            for ax in g.axes[:, 0]:      # left column y-labels
                if ax is not None:
                    ax.set_ylabel(ax.get_ylabel(), fontsize=16)

                    
            # Apply to all existing axes in the PairGrid
            for ax in g.axes.flatten():
                if ax is None:
                    continue

                # Use scientific notation with LaTeX-like math text
                sf_x = ScalarFormatter(useMathText=True)
                sf_x.set_scientific(True)
                sf_x.set_powerlimits((-3, 3))   # switch to scientific for small/large numbers
                ax.xaxis.set_major_formatter(sf_x)

                sf_y = ScalarFormatter(useMathText=True)
                sf_y.set_scientific(True)
                sf_y.set_powerlimits((-3, 3))
                ax.yaxis.set_major_formatter(sf_y)

                # (Optional) tidy up: a few ticks, larger font
                ax.locator_params(axis='x', nbins=4)
                ax.locator_params(axis='y', nbins=4)
                ax.tick_params(labelsize=14)

                # Make the little exponent "×10^…" text readable
                ax.xaxis.get_offset_text().set_size(12)
                ax.yaxis.get_offset_text().set_size(12)


            plt.tight_layout(pad=1.2)
            plt.show()

            g = sns.pairplot(df_out[["b","p","q",r"$N_{\mathrm{TOT}}$", r"$\sigma_{0}$", r"$\sigma_{1}$", r"$\sigma_{2}$"]], corner=True, kind='hist')
                            
            # Increase axis label fontsize (bottom row and left column only are visible)
            for ax in g.axes[-1, :]:     # bottom row x-labels
                if ax is not None:
                    ax.set_xlabel(ax.get_xlabel(), fontsize=16)

            for ax in g.axes[:, 0]:      # left column y-labels
                if ax is not None:
                    ax.set_ylabel(ax.get_ylabel(), fontsize=16)

                    
            # Apply to all existing axes in the PairGrid
            for ax in g.axes.flatten():
                if ax is None:
                    continue

                # Use scientific notation with LaTeX-like math text
                sf_x = ScalarFormatter(useMathText=True)
                sf_x.set_scientific(True)
                sf_x.set_powerlimits((-3, 3))   # switch to scientific for small/large numbers
                ax.xaxis.set_major_formatter(sf_x)

                sf_y = ScalarFormatter(useMathText=True)
                sf_y.set_scientific(True)
                sf_y.set_powerlimits((-3, 3))
                ax.yaxis.set_major_formatter(sf_y)

                # Tidy up: a few ticks, larger font
                ax.locator_params(axis='x', nbins=4)
                ax.locator_params(axis='y', nbins=4)
                ax.tick_params(labelsize=14)

                # Make the little exponent "×10^…" text readable
                ax.xaxis.get_offset_text().set_size(12)
                ax.yaxis.get_offset_text().set_size(12)


            plt.tight_layout(pad=1.2)
    
            
            # plt.savefig("pints_pairwise.png", dpi=300)
            plt.show()

            summary = MyMCMCSummary(load_original_arr[:,:,:])
            print(summary)
            print(summary.rhat)

            summary_2000 = MyMCMCSummary(load_original_arr[:,1000:5000,:])
            print(summary_2000)


            pints.plot.trace(load_original_arr[:,4000:,[0,1,2,3]], parameter_names=["b","p","q","N"])
            plt.show()
            pints.plot.trace(load_original_arr[:,:,[0,1,2,3]], parameter_names=["b","p","q","N"])
            plt.show()


        



            
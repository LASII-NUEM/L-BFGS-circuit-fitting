import numpy as np
from framework import file_lcr, characterization_utils, fitting_utils
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import pandas as pd
import os

#fitting arguments
path = '../../data/ice/FlexPCB'  #path where the cice file is stored, plus where the parameters output will be saved at
filename = os.path.join(path, 'cice.csv')
data_medium = file_lcr.read(filename, n_samples=3, electrode='flange', acquisition_mode='spectrum', testmode='interleaved', aggregate=np.mean) #read the files
lower_freq_to_reject = 1.2e3 #lower boundary for the frequencies
upper_freq_to_reject = 1e6 #upper boundary for the frequencies
model = "Sun2022" #which model to fit the impedance
method = "BFGS" #which algorithm to solve the fitting task
save_params = False #flag to save the fitted parameters as a cvs file

#reject frequencies
lower_idx = np.argmin(np.abs(data_medium.freqs-lower_freq_to_reject)) #find the index of the frequency closest to the reject
upper_idx = np.argmin(np.abs(data_medium.freqs-upper_freq_to_reject)) #find the index of the frequency closest to the reject

#compute aggregated impedance
z_line_medium, z_2line_medium = characterization_utils.complex_impedance(data_medium, data_medium.freqs)
z = z_line_medium+1j*z_2line_medium
data_medium.freqs = data_medium.freqs[lower_idx:upper_idx]
z = z[lower_idx:upper_idx,:]
z = z.astype('complex')

#fitting configuration
circuits = {"Sun2022_logCPE": {"guess": np.array([1, 1, 0.5]),
                       "scale_BFGS": np.array([1e6, -12, 1])},
            "Sun2022": {"guess": np.array([1, 1, 0.5]),
                        "scale_BFGS": np.array([1e6, 1e-12, 1])}}

#fit nyquist plots for each electrode pair
init_guess_BFGS = circuits[model]["guess"]
scaling_array_BFGS = circuits[model][f"scale_{method}"]
fit_params= {}
runs = []
ecm_theta = []
params_name = np.copy(fitting_utils.function_handlers[model.lower()]["fit_params"])
for electrode in range(z.shape[1]):
    #validate current spectra
    linKK_curr = fitting_utils.LinearKramersKronig([z.real[:,electrode], z.imag[:,electrode]], data_medium.freqs,
                                                  c=0.5, max_iter=100, add_capacitor=True, verbose=True)
    print(f'f"E-{data_medium.modes[electrode]}" ice Linear Kramers-Kronig] M = {linKK_curr.fit_components}')
    print(f'f"E-{data_medium.modes[electrode]}" ice Linear Kramers-Kronig] Δ real = {np.mean(linKK_curr.fit_residues_real)}')
    print(f'f"E-{data_medium.modes[electrode]}" ice Linear Kramers-Kronig] Δ imag = {np.mean(linKK_curr.fit_residues_imag)}')

    #circuit fitting
    fit_obj = fitting_utils.EquivalentCircuit(model, [z.real[:,electrode], z.imag[:,electrode]], data_medium.freqs) #equivalent circuit object
    fit_params_BFGS = fit_obj.fit_circuit(init_guess_BFGS, scaling_array_BFGS, method=method, verbose=True)
    runs.append(f'E-{data_medium.modes[electrode]}')
    fit_params[electrode] = fit_params_BFGS
    ecm_theta.append(fit_params_BFGS.opt_params_scaled)

#circuit parameters deviation
ecm_theta = np.array(ecm_theta)
theta_mean = np.mean(ecm_theta, axis=0)
theta_std = np.std(ecm_theta, axis=0)
print(f'[Multielectrode fit] Parameter deviations:')
for i in range(len(params_name)):
    print(f'{params_name[i]} = {theta_mean[i]}±{theta_std[i]}')

#Nyquist plots with measured and fitted data
colors_ = [
    "#1f77b4", #blue
    "#ff7f0e", #orange
    "#2ca02c", #green
    "#d62728", #red
    "#9467bd", #purple
    "#8c564b", #brown
    "#e377c2", #pink
    "#7f7f7f", #gray
    "#bcbd22", #olive
    "#17becf", #cyan
]

plt.figure(figsize=(10, 6))
for electrode in range(10):
    plt.scatter(z_line_medium[lower_idx:upper_idx, electrode], z_2line_medium[lower_idx:upper_idx, electrode], label=f"E-{data_medium.modes[electrode]}", color=colors_[electrode], alpha = 0.5)
    plt.plot(fit_params[electrode].opt_fit.real, -fit_params[electrode].opt_fit.imag,
             label=f"Fit E-{data_medium.modes[electrode]}: χ² = {fit_params[electrode].chi_square.item():.3e}",color=colors_[electrode])
plt.xlabel('ℜ(Z) [Ω]')
plt.ylabel('-ℑ(Z) [Ω]')
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), fancybox=True, shadow=True, ncol=5)
plt.grid(True)
plt.tight_layout()
plt.show()

#Fitted magnitude plot
plt.figure(figsize=(10, 6))
for electrode in range(10):
    plt.scatter(data_medium.freqs, np.abs(z[:,electrode]), label=f"E-{data_medium.modes[electrode]}", color=colors_[electrode], alpha=0.5)
    plt.plot(data_medium.freqs, np.abs(fit_params[electrode].opt_fit),
             label=f"Fit E-{data_medium.modes[electrode]}: χ² = {fit_params[electrode].chi_square.item():.3e}",color=colors_[electrode])
    plt.xscale('log')
    plt.yscale('log')
plt.xlabel('Frequency [Hz]')
plt.ylabel('|Z| [Ω]')
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), fancybox=True, shadow=True, ncol=5)
plt.grid(True)
plt.tight_layout()
plt.show()

#Fitted phase plot
plt.figure(figsize=(10, 6))
for electrode in range(10):
    plt.scatter(data_medium.freqs, np.angle(z[:,electrode]), label=f"E-{data_medium.modes[electrode]}", color=colors_[electrode], alpha=0.5)
    plt.plot(data_medium.freqs, -np.angle(fit_params[electrode].opt_fit),
             label=f"Fit E-{data_medium.modes[electrode]}: χ² = {fit_params[electrode].chi_square.item():.3e}",color=colors_[electrode])
    plt.xscale('log')
    plt.yscale('log')
plt.xlabel('Frequency [Hz]')
plt.ylabel('∠Z [°]')
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), fancybox=True, shadow=True, ncol=5)
plt.grid(True)
plt.tight_layout()
plt.show()

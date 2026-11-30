import numpy as np
from framework import file_lcr, characterization_utils, fitting_utils, sensitivity_utils
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import pandas as pd
import os

#fitting arguments
path = '../../data/ice/FlexPCB'  #path where the cice file is stored, plus where the parameters output will be saved at
filename = os.path.join(path, 'cice.csv')
lower_freq_to_reject = 1.2e3 #lower boundary for the frequencies
upper_freq_to_reject = 1e6 #upper boundary for the frequencies
model = "Sun2022" #which model to fit the impedance
method = "BFGS" #which algorithm to solve the fitting task

#fitting configuration
fit_verbose = True
circuits = {"Sun2022_logCPE": {"guess": np.array([1, 1, 0.5]),
                       "scale_BFGS": np.array([1e6, -12, 1])},
            "Sun2022": {"guess": np.array([1, 1, 0.5]),
                        "scale_BFGS": np.array([1e6, 1e-12, 1])}}

#local sensitivity class arguments
sens_freqs = np.logspace(0, 7, 100) #log-spaced frequencies
l_verbose = True
eps = np.sqrt(np.finfo(float).eps) #machine epsilon

#reject frequencies
data_medium = file_lcr.read(filename, n_samples=3, electrode='flange', acquisition_mode='spectrum', testmode='interleaved', aggregate=np.mean) #read the files
lower_idx = np.argmin(np.abs(data_medium.freqs-lower_freq_to_reject)) #find the index of the frequency closest to the reject
upper_idx = np.argmin(np.abs(data_medium.freqs-upper_freq_to_reject)) #find the index of the frequency closest to the reject

#compute aggregated impedance
z_line_medium, z_2line_medium = characterization_utils.complex_impedance(data_medium, data_medium.freqs)
z = z_line_medium+1j*z_2line_medium
data_medium.freqs = data_medium.freqs[lower_idx:upper_idx]
z = z[lower_idx:upper_idx,:]
z = z.astype('complex')

#algorithm-specific arguments
init_guess_BFGS = circuits[model]["guess"]
scaling_array_BFGS = circuits[model]["scale_BFGS"]

#compute the local sensitivity for each pair of electrodes
lsa_results = [] #list to append the computed sensitivity
linKK_results_real = [] #list to append the computed residues of the K-K
linKK_results_imag = [] #list to append the computed residues of the K-K
for i in range(z.shape[1]):
    Z_curr = z[:,i].astype("complex") #impedance data of the current electrode pair

    #Linear Kramers-Kronig with overfitting criterion
    linKK = fitting_utils.LinearKramersKronig([Z_curr.real, Z_curr.imag], data_medium.freqs, c=0.5, max_iter=100,
                                              add_capacitor=True, verbose=False)
    linKK_results_real.append(np.mean(linKK.fit_residues_real))
    linKK_results_imag.append(np.mean(linKK.fit_residues_imag))

    #run electric circuit fitting with all the screened algorithms
    fit_obj = fitting_utils.EquivalentCircuit(model, [Z_curr.real, Z_curr.imag], data_medium.freqs) #equivalent circuit object
    fit_params_BFGS = fit_obj.fit_circuit(init_guess_BFGS, scaling_array_BFGS, method="BFGS", verbose=fit_verbose) #L-BFGS fit

    #local sensitivity analysis
    theta = fit_params_BFGS.opt_params
    res_real = (Z_curr.real-linKK.z_hat_real)/np.abs(Z_curr) #estimate the residuals of the real part with the K-K fit
    res_imag = (-Z_curr.imag - linKK.z_hat_imag)/np.abs(Z_curr) #estimate the residuals of the imag part with the K-K fit
    p = linKK.fit_components+2 #number of K-K parameters (plus the series R and C)
    K = len(data_medium.freqs) #number of samples
    sigma_rel = np.sqrt((np.sum(res_real**2) + np.sum(res_imag**2))/(2*K-p)) #relative deviation
    sigma_sqr = sigma_rel*np.abs(Z_curr) #deviation proportional to the measurements
    l_sens_obj = sensitivity_utils.LocalIdentifiabilityAnalysis(sigma_sqr, sens_freqs, theta, model.lower(), eps=eps,
                                                                fit_freqs=data_medium.freqs, scaling_array=scaling_array_BFGS, verbose=l_verbose)
    lsa_results.append(l_sens_obj.S_theta)

#compute deviation statistics for each parameter sensitivity
lsa_results = np.array(lsa_results) #convert to numpy array
lsa_mean = np.mean(lsa_results, axis=0)#mean sensitivity for each parameter
lsa_std = np.std(lsa_results, axis=0) #standard deviation for each parameter

#compute deviation statistics for each K-K residue
linKK_results_real = np.array(linKK_results_real)
linKK_mean_real = np.mean(linKK_results_real)
linKK_results_imag = np.array(linKK_results_imag)
linKK_mean_imag = np.mean(linKK_results_imag)

#plot the absolute value of the computed sensitivity with standard deviation
plt.figure()
plot_params = fitting_utils.function_handlers[model.lower()]["fit_params"]
for i in range(len(plot_params)):
    line, = plt.loglog(sens_freqs, np.abs(lsa_mean[:,i]), label=plot_params[i])
    plt.fill_between(sens_freqs,
                     np.abs(lsa_mean[:,i])-lsa_std[:,i],
                     np.abs(lsa_mean[:, i])+lsa_std[:,i],
                     color=line.get_color(), alpha=0.3)
plt.axvline(x=data_medium.freqs[0], color='black')
plt.axvline(x=data_medium.freqs[-1], color='black', label='measured interval')
plt.xlabel('Frequency [Hz]')
plt.ylabel('Local Sensitivity')
plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=4)
plt.grid()
plt.show()

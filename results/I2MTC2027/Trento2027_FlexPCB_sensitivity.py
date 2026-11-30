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
circuits = {"Sun2022": {"guess": np.array([1, 1, 0.5]),
                        "scale_BFGS": np.array([1e6, 1e-12, 1])}}

#global sensitivity class arguments
gsa_parallel = False
N = 2**11 #number of quasi-Monte-Carlo samples to generate
bounds = np.array([[0,20], [0,20], [0,1]])
sens_freqs = np.logspace(0, 7, 100) #log-spaced frequencies

#local sensitivity class arguments
l_verbose = True
eps = np.sqrt(np.finfo(float).eps) #machine epsilon

#MonteCarlo bias analysis
n_spectra = 1e4 #number of simulations
mc_verbose = False
mc_plot = False
mc_parallel = True #compute the simulations in parallel
mc_cores = -1 #number of cors (-1 utilizes all)

if __name__ == '__main__':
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
    Z_mean = np.mean(z, axis=1) #extract the mean between electrodes

    #Linear Kramers-Kronig with overfitting criterion
    linKK = fitting_utils.LinearKramersKronig([Z_mean.real, Z_mean.imag], data_medium.freqs, c=0.5, max_iter=100, add_capacitor=True, verbose=False)
    print(f'[Linear Kramers-Kronig] M = {linKK.fit_components}')
    print(f'[Linear Kramers-Kronig] Δ real = {np.mean(linKK.fit_residues_real)}%')
    print(f'[Linear Kramers-Kronig] Δ imag = {np.mean(linKK.fit_residues_imag)}%')

    #algorithm-specific arguments
    init_guess_BFGS = circuits[model]["guess"]
    scaling_array_BFGS = circuits[model]["scale_BFGS"]

    #global variance-based sensitivity analysis through Sobol indices and Saltelli sampling
    g_sens_obj = sensitivity_utils.GlobalIdentifiabilityAnalysis(sens_freqs, bounds, N, model.lower(),
                                                                 scaling_array=scaling_array_BFGS, parallel=gsa_parallel, n_cores=-1)

    #run electric circuit fitting with all the screened algorithms
    fit_obj = fitting_utils.EquivalentCircuit(model, [Z_mean.real, Z_mean.imag], data_medium.freqs) #equivalent circuit object
    fit_params_BFGS = fit_obj.fit_circuit(init_guess_BFGS, scaling_array_BFGS, method="BFGS", verbose=fit_verbose) #L-BFGS fit

    #local sensitivity analysis
    theta = fit_params_BFGS.opt_params
    res_real = (Z_mean.real-linKK.z_hat_real)/np.abs(Z_mean) #estimate the residuals of the real part with the K-K fit
    res_imag = (-Z_mean.imag-linKK.z_hat_imag)/np.abs(Z_mean) #estimate the residuals of the imag part with the K-K fit
    p = linKK.fit_components+2 #number of K-K parameters (plus the series R and C)
    K = len(data_medium.freqs) #number of samples
    sigma_rel = np.sqrt((np.sum(res_real**2) + np.sum(res_imag**2))/(2*K-p)) #relative deviation
    sigma_sqr = sigma_rel * np.abs(Z_mean) #deviation proportional to the measurements
    l_sens_obj = sensitivity_utils.LocalIdentifiabilityAnalysis(sigma_sqr, sens_freqs, theta, model.lower(), eps=eps,
                                                                fit_freqs=data_medium.freqs, scaling_array=scaling_array_BFGS, verbose=l_verbose)

    #MonteCarlo bias analysis
    Z_simu = fitting_utils.function_handlers[model.lower()]["function_ptr"](theta, args=[2*np.pi*data_medium.freqs, scaling_array_BFGS])
    Z_simu = Z_simu.astype("complex")
    mc_obj = sensitivity_utils.MonteCarloFit(model, n_spectra, sigma_sqr, theta, scaling_array_BFGS, data_medium.freqs) #Monte Carlo fit object
    Z_fit, theta_fit = mc_obj.fit_simulations(init_guess_BFGS, scaling_array_BFGS, parallel=mc_parallel, n_cores=mc_cores,
                                              method='BFGS', verbose=mc_verbose, plot=mc_plot) #fit the simulations
    fit_mean, fit_var, fit_std = mc_obj.compute_statistics(theta_fit) #compute the fit statistics
    relat_bias = 100*np.abs(fit_mean-(theta*scaling_array_BFGS))/(theta*scaling_array_BFGS)
    params = fitting_utils.function_handlers[model.lower()]["fit_params"]

    print(f'[IdentifiabilityAnalysis] Uncertainty:')
    print("-" * 72)
    print(f"{'Parameter':<12} | {'Theta REAL':<15} | {'Theta mean':<15} | {'Theta std.':<15} | {'Cov.':<12} | {'CRLB':<12}")
    print("-" * 72)
    for name, val_real, val_phys, err_abs, rel_bias, err_pct in zip(params, theta*scaling_array_BFGS, fit_mean,
                                                                    fit_std, l_sens_obj.covariance, l_sens_obj.rel_std):
        print(f"{name:<12} | {val_real} | {val_phys} | ± {err_abs} | ± {rel_bias} | {err_pct}")
    print("-" * 72)

    #global sensitivity analysis
    plt.figure()
    colors = ['tab:orange', 'tab:blue', 'tab:red']
    for i in range(g_sens_obj.topology_metadata["n_params"]):
        plt.semilogx(sens_freqs, g_sens_obj.St[:, i], label=f'total:{g_sens_obj.topology_metadata["fit_params"][i]}',
                     color=colors[i])
        plt.semilogx(sens_freqs, g_sens_obj.S[:, i],
                     label=f'first-order:{g_sens_obj.topology_metadata["fit_params"][i]}', linestyle='--',
                     color=colors[i])
    plt.axvline(x=data_medium.freqs[0], color='black')
    plt.axvline(x=data_medium.freqs[-1], color='black', label='measured interval')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Global Sensitivity')
    plt.legend()
    plt.grid()
    plt.show()

    #Nyquist plots with measured and fitted data
    fig, ax = plt.subplots()
    leg = []
    ax.scatter(fit_obj.z_meas_real, fit_obj.z_meas_imag, marker='o', color="tab:blue", s=20)
    leg.append('measured')
    ax.plot(fit_params_BFGS.opt_fit.real, -fit_params_BFGS.opt_fit.imag, color="tab:orange", linewidth=2.)
    leg.append(f'L-BFGS: χ² = {fit_params_BFGS.chi_square}')
    plt.xlabel("ℜ(Z) [Ω]")
    plt.ylabel("-ℑ(Z) [Ω]")
    plt.legend(leg)
    plt.grid()
    plt.show()

    #plot the phase fit
    fig, ax = plt.subplots()
    leg = []
    ax.scatter(data_medium.freqs, np.angle(fit_obj.z_meas), marker='o', color="tab:blue", s=20)
    leg.append('measured')
    ax.plot(data_medium.freqs, np.angle(fit_params_BFGS.opt_fit), color="tab:orange", linewidth=2.)
    leg.append(f'L-BFGS: χ² = {fit_params_BFGS.chi_square}')
    ax.set_xscale('log')
    ax.set_ylabel("∠ Z [°]")
    ax.set_xlabel("f (Hz)")
    ax.legend(leg)
    ax.grid(True, which="both")
    plt.show()

    #plot the computed local sensitivity
    plt.figure()
    plot_params = fitting_utils.function_handlers[model.lower()]["fit_params"]
    for i in range(len(plot_params)):
        plt.loglog(sens_freqs, np.abs(l_sens_obj.S_theta[:, i]), label=plot_params[i])
    plt.axvline(x=data_medium.freqs[0], color='black')
    plt.axvline(x=data_medium.freqs[-1], color='black', label='measured interval')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Local Sensitivity')
    plt.legend()
    plt.grid()
    plt.show()

    #plot the computed global sensitivty
    plt.figure()
    colors = ['tab:blue', 'tab:orange', 'tab:red']
    plot_params = fitting_utils.function_handlers[model.lower()]["fit_params"]
    for i in range(len(plot_params)):
        plt.semilogx(sens_freqs, np.abs(g_sens_obj.St[:, i]), label=f'Total: {plot_params[i]}', color=colors[i])
        plt.semilogx(sens_freqs, np.abs(g_sens_obj.S[:, i]), label=f'First-order: {plot_params[i]}', linestyle='--', color=colors[i])
    plt.axvline(x=data_medium.freqs[0], color='black')
    plt.axvline(x=data_medium.freqs[-1], color='black', label='measured interval')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Local Sensitivity')
    plt.legend()
    plt.grid()
    plt.show()

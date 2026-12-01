Joint variational mean correction for spatial GEV posteriors

Run these commands from the paper directory. For the national fits use

    python results/scripts/run_experiments.py

The runner verifies pooled offsets, fits each national MCMC reference and
L-MQ approximation, computes TMC, creates 20,000 paired Gaussian draws and
fits VBC. A single country can be run with --countries France.

VBC shifts both location and log-scale means on every mesh vertex. At
the L-MQ hyperparameter mode it keeps the conditional covariance fixed.
The Gaussian hyperparameter law and mode sensitivity remain those of L-MQ.
The objective uses a finite smooth continuation of the GEV log likelihood.
Both zero and TMC starts use order-17 Gauss-Hermite quadrature. The lower
converged objective initializes orders 25 and 33. All country fits use a
continuation width of 0.02, unit quartic penalty and exponential cutoff 20.
The sensitivity runs vary the width to 0.01 or 0.04 or the cutoff to 15 or
25, changing one setting at a time. Only the subsequent accuracy comparison
uses MCMC draws.

After generating the detailed French regional outputs, run

    python vbc_comparison/scripts/paca_sensitivity.py

This integrates every paired field draw with each of the three fitted
mean shifts over the mapped land in Provence-Alpes-Côte d'Azur. All three
CDFs use the same French MCMC reference. The script checks the default
integration against the original regional calculation and writes
France/paca_sensitivity.json under vbc_comparison. The reported K values
were 0.09046, 0.03562 and 0.01962 for widths 0.01, 0.02 and 0.04. The
separate plot_france_sensitivity.py script compares station-network
summaries. The published PACA numbers use the physical land-area integral.

For a completed fit the following commands regenerate the station-network
comparisons, support diagnostics and all-country timing summary.

    python vbc_comparison/scripts/verify_sources.py
    python vbc_comparison/scripts/compare_cdfs.py
    python vbc_comparison/scripts/summarize_runtime.py

In runtime_summary.csv, shared_l_mq_fit_s is the Laplace fit timer.
tmc_incremental_s covers derivative evaluation, contraction and the solve
after obtaining the sparse factor and conditional station covariance.
vbc_two_starts_and_gh17_25_33_s sums setup and optimization for both
order-17 starts and each subsequent order. It excludes continuation
sensitivity, posterior sampling and assessment. The corresponding
published VBC times were 7.18, 13.65 and 6.38 seconds for the UK, France
and Canada. mcmc_sampler_total_s sums the complete sampler calls, including
warmup and retained continuations. Wall times depend on the host.

COUNTRY/report.json records optimization, quadrature and sensitivity checks.
COUNTRY/fit.npz contains nodal and station shifts. The posterior functionals
and regional_metrics.csv in this directory describe station networks. The
experiments/regional_area_experiments and regional_full_partitions analyses
compute the physical-area targets.

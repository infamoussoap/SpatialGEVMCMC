functions {
  vector spde_amplitudes(vector eigenvalues, real log_rho, real log_tau) {
    int M = num_elements(eigenvalues);
    real log_kappa = 0.5 * log(8.0) - log_rho;
    vector[M] amplitude;

    for (j in 1:M) {
      real log_denom = log_sum_exp(2 * log_kappa, log(eigenvalues[j]));
      amplitude[j] = exp(0.5 * log(4 * pi()) + log_tau + log_kappa
                         - log_denom);
    }

    return amplitude;
  }

  real spatial_gev_lpdf(vector y, vector mu, vector eta, real xi) {
    int L = num_elements(y);
    vector[L] z = (y - mu) .* exp(-eta);
    vector[L] u = xi * z;
    vector[L] log_support;
    vector[L] a;

    if (min(u) <= -1 || is_inf(max(u)) || is_nan(sum(u))) {
      return negative_infinity();
    }

    log_support = log1p(u);
    for (i in 1:L) {
      if (abs(u[i]) < 1e-5) {
        real ratio = 1 + u[i] * (-0.5 + u[i] * (1.0 / 3
                         + u[i] * (-0.25 + u[i] / 5)));
        a[i] = z[i] * ratio;
      } else {
        a[i] = z[i] * log_support[i] / u[i];
      }
    }

    return -sum(eta) - sum(log_support) - sum(a) - sum(exp(-a));
  }
}

data {
  int<lower=1> M;
  int<lower=1> S;
  int<lower=1> L;
  matrix[S, M] station_modes;
  vector<lower=0>[M] eigenvalues;
  vector[L] y;
  array[L] int<lower=1, upper=S> station;
  vector[2] offsets;
  vector<lower=0>[2] range_rate;
  vector<lower=0>[2] sd_rate;
  real<lower=0> xi_max;
  real zeta_mean;
  real<lower=0> zeta_sd;
}

parameters {
  vector[M] z_mu;
  vector[M] z_logsigma;
  real zeta;
  vector[4] log_hyper;
}

model {
  vector[M] amplitude_mu = spde_amplitudes(
    eigenvalues, log_hyper[1], log_hyper[2]);
  vector[M] amplitude_eta = spde_amplitudes(
    eigenvalues, log_hyper[3], log_hyper[4]);
  vector[S] mu = offsets[1] + station_modes * (amplitude_mu .* z_mu);
  vector[S] eta = offsets[2]
                  + station_modes * (amplitude_eta .* z_logsigma);
  real xi = xi_max * tanh(zeta);

  z_mu ~ std_normal();
  z_logsigma ~ std_normal();
  zeta ~ normal(zeta_mean, zeta_sd);

  for (field in 1:2) {
    real r = log_hyper[2 * field - 1];
    real t = log_hyper[2 * field];
    target += log(range_rate[field]) + log(sd_rate[field]) - r + t
              - exp(log(range_rate[field]) - r)
              - exp(log(sd_rate[field]) + t);
  }

  target += spatial_gev_lpdf(y | mu[station], eta[station], xi);
}

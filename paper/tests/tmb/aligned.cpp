// Test-only adapter: upstream utilities with the JAX model's conventions.
#include <TMB.hpp>
#include "SpatialGEV/utils.hpp"

template<class Type>
Type objective_function<Type>::operator() () {
  using namespace SpatialGEV;
  DATA_VECTOR(y);
  DATA_IVECTOR(loc_ind);
  DATA_STRUCT(spde, R_inla::spde_t);
  DATA_SPARSE_MATRIX(B);
  DATA_VECTOR(offsets);
  DATA_MATRIX(pc);
  DATA_VECTOR(shape);
  PARAMETER_VECTOR(w);
  PARAMETER_VECTOR(theta);

  int n = spde.M0.rows();
  Type nll = Type(0);
  vector<Type> field_mu = w.head(n);
  vector<Type> field_eta = w.tail(n);
  vector<Type> mu = B * field_mu;
  vector<Type> eta = B * field_eta;
  for (int k = 0; k < 2; k++) {
    Type log_kappa = Type(0.5 * log(8.0)) - theta(2 * k);
    Type marginal_variance = Type(1) / (
        Type(4 * M_PI) * exp(Type(2) * log_kappa));
    vector<Type> field = w.segment(k * n, n);
    // Upstream divides sigma by variance; compensate at the call boundary.
    Type sigma = exp(theta(2 * k + 1)) * sqrt(marginal_variance);
    nll += nlpdf_gp_spde<Type>(field, spde, sigma, exp(log_kappa),
                               Type(1));
    vector<Type> range_prior(2), sd_prior(2);
    range_prior << pc(k, 0), pc(k, 1);
    sd_prior << pc(k, 2), pc(k, 3);
    nll += nlpdf_matern_hyperpar_prior<Type>(
        log_kappa, theta(2 * k + 1), 1, Type(1), range_prior, sd_prior);
  }
  nll += nlpdf_s_prior<Type>(theta(4), shape(1), shape(2));
  Type xi = shape(0) * tanh(theta(4));
  for (int i = 0; i < y.size(); i++) {
    int j = loc_ind(i);
    nll -= gev_reparam_lpdf<Type>(y(i), mu(j) + offsets(0),
                                  eta(j) + offsets(1), xi, 3);
  }
  return nll;
}

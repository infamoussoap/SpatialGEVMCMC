#!/usr/bin/env Rscript
# Prepare MAP coordinates and the configured initial dense metric.
started <- proc.time()[["elapsed"]]
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
here <- dirname(normalizePath(sub("^--file=", "", script_arg)))
args <- commandArgs(trailingOnly = TRUE)
output <- if (length(args)) args[1L] else file.path(here, "rstan_full")
folder <- file.path(output, "preconditioning")
dir.create(folder, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(file.path(here, "rlib"), .libPaths()))
suppressPackageStartupMessages(library(rstan))
suppressPackageStartupMessages(library(jsonlite))
config <- fromJSON(file.path(output, "configuration.json"))
identity <- config$preconditioning$method == "map_identity"
source(file.path(here, "build_stan_bridge.R"))
bridge <- load_stan_bridge(here)
data <- fromJSON(file.path(here, "stan_data.json"), simplifyVector = TRUE)
cache_path <- file.path(here, "stan_model_cache", "compiled_model.rds")
cached <- if (file.exists(cache_path)) readRDS(cache_path) else NULL
source_md5 <- unname(tools::md5sum(file.path(here, "spatial_gev.stan")))
if (is.null(cached) || !identical(cached$key$source_md5, source_md5)) {
    compiled <- stan_model(file = file.path(here, "spatial_gev.stan"),
                           auto_write = FALSE)
    cached <- list(key = list(source_md5 = source_md5), model = compiled)
    dir.create(dirname(cache_path), recursive = TRUE, showWarnings = FALSE)
    saveRDS(cached, cache_path)
}
model <- cached$model
blank <- sampling(model, data = data, chains = 0L, iter = 1L,
                   warmup = 0L, refresh = 0L)
loaded_s <- proc.time()[["elapsed"]] - started

cat("Finding the MAP of the full 205-dimensional NUTS target.\n")
optimization_started <- proc.time()[["elapsed"]]
map <- optimizing(model, data = data, seed = 0L, algorithm = "LBFGS",
                   as_vector = FALSE, hessian = FALSE,
                   iter = 10000L, refresh = 100L, tol_grad = 1e-8,
                   tol_rel_grad = 10, tol_rel_obj = 10)
if (is.null(map$par)) stop("Stan MAP fit returned no parameters")
q <- unconstrain_pars(blank, map$par)
stopifnot(length(q) == 205L, all(is.finite(q)))
score <- function(q) grad_log_prob(blank, q, adjust_transform = TRUE)
log_density <- function(q) log_prob(blank, q, adjust_transform = TRUE)
refinements <- list()
for (attempt in seq_len(6L)) {
    gradient <- score(q)
    if (max(abs(gradient)) < 1e-3) break
    derivatives <- bridge$stan_bridge_hessian(data, q)
    curvature <- -(derivatives$hessian + t(derivatives$hessian)) / 2
    eig <- eigen(curvature, symmetric = TRUE)
    step <- eig$vectors %*% ((t(eig$vectors) %*% gradient) /
                              pmax(eig$values, 1e-8))
    improved <- FALSE
    for (fraction in 2^-(0:20)) {
        proposal <- as.numeric(q + fraction * step)
        if (is.finite(log_density(proposal)) &&
            log_density(proposal) >= log_density(q) - 1e-8 &&
            max(abs(score(proposal))) < max(abs(gradient))) {
            q <- proposal
            improved <- TRUE
            break
        }
    }
    refinements[[attempt]] <- list(method = "Stan autodiff Newton refinement",
        improved = improved, maximum_gradient = max(abs(score(q))))
    if (!improved) break
}
gradient <- score(q)
if (max(abs(gradient)) >= 1e-3) {
    write_json(list(refinements = refinements, gradient = gradient, q = q),
        file.path(folder, "optimization_diagnostic.json"), auto_unbox = TRUE,
        pretty = TRUE, digits = 17)
    stop("MAP score tolerance not reached: ", max(abs(gradient)))
}
map_s <- proc.time()[["elapsed"]] - optimization_started

# Every Stan parameter is an unconstrained real: explicit model terms
# already contain the PC-prior Jacobians. Stan's transform Jacobian is 0.
transform_difference <- log_density(q) - log_prob(blank, q,
                                                   adjust_transform = FALSE)
stopifnot(transform_difference == 0)
hessian_started <- proc.time()[["elapsed"]]
H <- precision <- raw_eigenvalues <- NULL
inv_metric <- diag(205L)
if (!identity) {
    derivatives <- bridge$stan_bridge_hessian(data, q)
    H <- 0.5 * (derivatives$hessian + t(derivatives$hessian))
    stopifnot(all(is.finite(H)),
              max(abs(derivatives$gradient - gradient)) < 1e-8)
    precision <- -H
    eig <- eigen(precision, symmetric = TRUE)
    raw_eigenvalues <- eig$values
    eig$values <- pmax(eig$values, 1e-8)
    precision <- eig$vectors %*% diag(eig$values, nrow = length(eig$values)) %*%
        t(eig$vectors)
    inv_metric <- solve(precision)
    inv_metric <- 0.5 * (inv_metric + t(inv_metric))
}
stopifnot(all(is.finite(inv_metric)), all(dim(inv_metric) == 205L))
invisible(chol(inv_metric))
hessian_s <- proc.time()[["elapsed"]] - hessian_started
initial <- list(z_mu = q[seq_len(data$M)],
    z_logsigma = q[data$M + seq_len(data$M)], zeta = q[2L * data$M + 1L],
    log_hyper = q[2L * data$M + 1L + seq_len(4L)])
np <- unconstrain_pars(blank, initial)
stopifnot(identical(as.numeric(np), as.numeric(q)))

saveRDS(list(unconstrained_map = q, initial = initial, hessian = H,
    precision = precision, inv_metric = inv_metric, map = map,
    gradient = gradient), file.path(folder, "map.rds"))
write_json(list(unconstrained_map = q, initial = initial, hessian = H,
    precision = precision, inv_metric = inv_metric, gradient = gradient),
    file.path(folder, "map.json"), auto_unbox = TRUE, pretty = TRUE,
    digits = 17, matrix = "rowmajor")
report <- list(method = if (identity) "map_identity" else "nuts_from_map",
    initial_inverse_metric = if (identity) "identity" else "MAP-Hessian",
    initial_inverse_metric_is_identity = identity,
    reference = if (identity) NULL else
        "https://arxiv.org/pdf/2608.05425, Appendix C", dimension = 205L,
    optimization_seed = 0L, jacobian = TRUE,
    transform_jacobian_is_identically_zero = TRUE,
    stan_optimizing_return_code = map$return_code,
    refinements = refinements, maximum_gradient = max(abs(gradient)),
    log_density = log_density(q), hessian_method = if (identity)
        "Not used to construct an initial metric" else
        "Stan forward-over-reverse autodifferentiation, Jacobian enabled",
    hessian_min_precision_eigenvalue = if (identity) NULL else
        min(raw_eigenvalues),
    hessian_max_precision_eigenvalue = if (identity) NULL else
        max(raw_eigenvalues),
    eigenvalue_floor = if (identity) NULL else 1e-8,
    floored_eigenvalues = if (identity) 0L else sum(raw_eigenvalues < 1e-8),
    inverse_metric_shape = dim(inv_metric), positive_definite = TRUE,
    inverse_residual_max = if (identity) 0 else
        max(abs(precision %*% inv_metric - diag(205L))),
    initial_state = "All chains at the unconstrained MAP",
    warmup_metric_adaptation = TRUE, source_md5 = source_md5,
    timing = list(load_and_compile_s = loaded_s, optimization_s = map_s,
        hessian_and_inverse_s = hessian_s,
        total_s = proc.time()[["elapsed"]] - started))
write_json(report, file.path(folder, "summary.json"), auto_unbox = TRUE,
            pretty = TRUE, digits = 17)
cat(toJSON(report, auto_unbox = TRUE, pretty = TRUE, digits = 8), "\n")

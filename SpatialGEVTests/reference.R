args <- commandArgs(trailingOnly = TRUE)
reference_started <- proc.time()[3]
test_dir <- normalizePath(args[1])
case_dir <- normalizePath(args[2])
local_lib <- file.path(test_dir, "rlib")
if (dir.exists(local_lib)) .libPaths(c(local_lib, .libPaths()))
stopifnot(requireNamespace("TMB", quietly = TRUE),
          requireNamespace("jsonlite", quietly = TRUE))
library(Matrix)
x <- jsonlite::read_json(file.path(case_dir, "inputs.json"),
                         simplifyVector = TRUE)
source_dir <- file.path(test_dir, "vendor", "SpatialGEV")
build_dir <- file.path(test_dir, "build")
dir.create(build_dir, showWarnings = FALSE)
setwd(build_dir)
flags <- paste0('-I"', source_dir, '/inst/include" -I"',
                source_dir, '/src/TMB"')
compilation_started <- proc.time()[3]
for (name in c("native", "aligned")) {
  src <- file.path(test_dir, paste0(name, ".cpp"))
  target <- paste0(name, ".cpp")
  dll <- TMB::dynlib(name)
  headers <- c(file.path(source_dir, "inst/include/SpatialGEV/utils.hpp"),
               file.path(source_dir, "src/TMB/model_ab_spde.hpp"))
  if (!file.exists(dll) || file.mtime(dll) < max(file.mtime(c(src, headers)))) {
    file.copy(src, target, overwrite = TRUE)
    TMB::compile(target, flags = flags, safebounds = TRUE)
  }
  dyn.load(dll)
}
compilation_s <- unname(proc.time()[3] - compilation_started)

spde <- lapply(x$spde, function(a) {
  matrix <- if (is.character(a)) readMM(file.path(case_dir, a)) else
    Matrix(a, sparse = TRUE)
  as(matrix, "generalMatrix")
})
n <- nrow(spde$M0)
compact <- isTRUE(x$compact)
vertices <- if (is.null(x$station_vertices)) seq_len(n) - 1L else
  as.integer(x$station_vertices)
selected <- c(vertices + 1L, vertices + n + 1L, 2L * n + seq_len(5))
aligned_data <- list(y = x$y, loc_ind = as.integer(x$loc_ind),
                     spde = spde,
                     B = as(Matrix(x$B, sparse = TRUE), "generalMatrix"),
                     offsets = x$offsets,
                     pc = x$pc, shape = x$shape)
inner <- list(maxit = 1000, tol = 1e-11)
aligned_par <- list(w = x$initial_w, theta = x$initial_theta)
cat("Constructing aligned TMB objectives...\n")
joint <- TMB::MakeADFun(aligned_data, aligned_par, DLL = "aligned",
                        silent = TRUE)
aligned <- TMB::MakeADFun(aligned_data, aligned_par, random = "w",
                          DLL = "aligned", inner.control = inner,
                          silent = TRUE)

probes <- lapply(seq_len(nrow(x$probe_theta)), function(i) {
  theta <- x$probe_theta[i, ]
  p <- c(x$probe_w[i, ], theta)
  value <- aligned$fn(theta)
  gradient <- aligned$gr(theta)
  probe <- list(joint_value = joint$fn(p),
                 joint_gradient = as.numeric(joint$gr(p)),
                 marginal_value = value,
                 marginal_gradient = as.numeric(gradient),
                 conditional_mode = aligned$env$last.par[seq_len(2 * n)])
  if (compact) {
    H <- aligned$env$spHess(p, random = TRUE)
    filename <- paste0("field_hessian_", i, ".mtx")
    writeMM(H, file.path(case_dir, filename))
    probe$field_hessian_file <- filename
  } else {
    probe$joint_hessian <- joint$he(p)
  }
  cat("Completed reference probe", i, "\n")
  probe
})

fit_model <- function(obj) {
  started <- proc.time()[3]
  fit <- nlminb(obj$par, obj$fn, obj$gr,
                control = list(iter.max = 500, eval.max = 1000,
                               rel.tol = 1e-13, x.tol = 1e-11))
  p <- fit$par
  refinement_steps <- 0L
  for (i in seq_len(5)) {
    value <- obj$fn(p)
    gradient <- as.numeric(obj$gr(p))
    if (max(abs(gradient)) < 1e-7) break
    H <- optimHess(p, obj$fn, obj$gr,
                    control = list(ndeps = rep(1e-4, length(p))))
    chol(H)
    direction <- solve(H, -gradient)
    accepted <- FALSE
    for (alpha in 2^-(0:15)) {
      candidate <- p + alpha * direction
      trial <- obj$fn(candidate)
      trial_gradient <- as.numeric(obj$gr(candidate))
      if (is.finite(trial) && trial <= value + 1e-9 &&
          max(abs(trial_gradient)) < max(abs(gradient))) {
        p <- candidate
        accepted <- TRUE
        refinement_steps <- refinement_steps + 1L
        break
      }
    }
    if (!accepted) break
  }
  objective <- obj$fn(p)
  gradient <- as.numeric(obj$gr(p))
  report <- TMB::sdreport(obj, par.fixed = p,
                         getJointPrecision = TRUE)
  stopifnot(report$pdHess, max(abs(gradient)) < 1e-6)
  if (compact) {
    precision <- forceSymmetric(report$jointPrecision, uplo = "L")
    factor <- Cholesky(precision, LDL = FALSE)
    rhs <- sparseMatrix(i = selected, j = seq_along(selected), x = 1,
                         dims = c(nrow(precision), length(selected)))
    covariance <- as.matrix(solve(factor, rhs, system = "A"))[selected, ]
  } else {
    covariance <- solve(as.matrix(report$jointPrecision))
  }
  chol(covariance)
  list(fixed = unname(report$par.fixed),
       random = unname(report$par.random), covariance = covariance,
       parameter_names = rownames(report$jointPrecision),
       marginal_covariance = unname(report$cov.fixed),
       objective = objective, gradient = gradient,
       nlminb_convergence = fit$convergence, nlminb_message = fit$message,
       newton_refinement_steps = refinement_steps,
       converged = max(abs(gradient)) < 1e-6,
       positive_hessian = report$pdHess,
       elapsed_s = unname(proc.time()[3] - started))
}

cat("Fitting convention-aligned TMB reference...\n")
aligned_fit <- fit_model(aligned)

# Use the identical FEM mesh, avoiding the public wrapper's new INLA mesh.
# The objective below is the original model_ab_spde.hpp, unchanged.
native_data <- list(y = x$y, loc_ind = vertices[x$loc_ind + 1L],
                    reparam_s = 3L, beta_prior = 0L, return_periods = 0,
                    spde = spde, nu = 1,
                    design_mat_a = matrix(1, n, 1),
                    design_mat_b = matrix(1, n, 1),
                    beta_a_prior = c(0, 500), beta_b_prior = c(0, 500),
                    a_pc_prior = 1L, b_pc_prior = 1L,
                    range_a_prior = x$pc[1, 1:2],
                    sigma_a_prior = x$pc[1, 3:4],
                    range_b_prior = x$pc[2, 1:2],
                    sigma_b_prior = x$pc[2, 3:4],
                    s_mean = 0, s_sd = x$shape[1] * x$shape[3])
t <- x$initial_theta
native_par <- list(a = x$initial_w[seq_len(n)] + x$offsets[1],
                   log_b = x$initial_w[n + seq_len(n)] + x$offsets[2],
                   s = x$shape[1] * tanh(t[5]),
                   beta_a = x$offsets[1], beta_b = x$offsets[2],
                   log_sigma_a = t[2], log_kappa_a = log(8) / 2 - t[1],
                   log_sigma_b = t[4], log_kappa_b = log(8) / 2 - t[3])
native <- TMB::MakeADFun(native_data, native_par,
                         random = c("a", "log_b"),
                         map = list(beta_a = factor(NA),
                                    beta_b = factor(NA)),
                         DLL = "native", inner.control = inner,
                         silent = TRUE)
cat("Fitting unmodified SpatialGEV TMB reference...\n")
native_fit <- fit_model(native)
environment <- list(R = R.version.string, platform = R.version$platform,
                    packages = as.list(vapply(
                      c("TMB", "Matrix", "RcppEigen", "jsonlite"),
                      function(p) as.character(packageVersion(p)), "")),
                    session_info = capture.output(sessionInfo()))
result <- list(environment = environment, aligned = aligned_fit, native = native_fit, probes = probes,
               timings = list(compilation_s = compilation_s,
                               reference_total_s = unname(
                                 proc.time()[3] - reference_started)),
               versions = list(R = R.version.string,
                                TMB = as.character(packageVersion("TMB"))),
               native_shape_prior = list(mean = 0,
                                          sd = native_data$s_sd))
jsonlite::write_json(result, file.path(case_dir, "reference.json"),
                     auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat("R/TMB reference complete.\n")

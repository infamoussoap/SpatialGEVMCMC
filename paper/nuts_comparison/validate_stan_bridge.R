#!/usr/bin/env Rscript
# Check dense native transitions and exact continuation against stock rstan.
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
here <- dirname(normalizePath(sub("^--file=", "", script_arg)))
.libPaths(c(file.path(here, "rlib"), .libPaths()))
suppressPackageStartupMessages(library(rstan))
suppressPackageStartupMessages(library(jsonlite))
source(file.path(here, "build_stan_bridge.R"))
bridge <- load_stan_bridge(here)
data <- fromJSON(file.path(here, "stan_data.json"), simplifyVector = TRUE)
source_path <- file.path(here, "spatial_gev.stan")
cache_path <- file.path(here, "stan_model_cache", "compiled_model.rds")
cached <- if (file.exists(cache_path)) readRDS(cache_path) else NULL
if (!is.null(cached) && identical(cached$key$source_md5,
                                 unname(tools::md5sum(source_path)))) {
    compiled <- cached$model
} else {
    compiled <- stan_model(file = source_path, auto_write = FALSE)
}
warmup <- 150L
samples <- 20L
depth <- 6L
seed <- 91231L

stock <- sampling(compiled, data = data, chains = 1L, cores = 1L,
    iter = warmup + samples, warmup = warmup, seed = seed, refresh = 0L,
    algorithm = "NUTS", control = list(metric = "dense_e",
                                       adapt_delta = 0.995,
                                       max_treedepth = depth))
parameters <- extract(stock, permuted = FALSE, inc_warmup = TRUE)[, 1L, ]
diagnostics <- get_sampler_params(stock, inc_warmup = TRUE)[[1L]]
expected <- cbind(parameters, diagnostics)

pointer <- bridge$stan_bridge_init(data, seed, 1L, warmup, depth)
discarded <- bridge$stan_bridge_advance(pointer, warmup)
frozen <- bridge$stan_bridge_freeze(pointer)
first <- bridge$stan_bridge_advance(pointer, 10L)
checkpoint <- bridge$stan_bridge_checkpoint(pointer)
second <- bridge$stan_bridge_advance(pointer, 10L)
actual <- rbind(discarded, first, second)
expected <- expected[, colnames(actual), drop = FALSE]
maximum_difference <- max(abs(actual - expected))
if (!is.finite(maximum_difference) || maximum_difference != 0) {
    stop("Native dense NUTS differs from stock rstan: ", maximum_difference)
}

restored <- bridge$stan_bridge_restore(data, checkpoint)
resumed <- bridge$stan_bridge_advance(restored, 10L)
resume_difference <- max(abs(resumed - second))
stopifnot(resume_difference == 0, frozen$resume_supported,
          frozen$adapt_delta == 0.995,
          all(dim(frozen$inverse_metric) == 2L * data$M + 5L),
          frozen$metric == "dense_e", !frozen$adapting)

map_path <- file.path(here, "rstan_full", "preconditioning", "map.rds")
map <- readRDS(map_path)
map_pointer <- bridge$stan_bridge_init(data, seed, 1L, warmup, depth,
    initial = map$initial, inverse_metric = map$inv_metric)
initialized <- bridge$stan_bridge_checkpoint(map_pointer)
stopifnot(identical(as.numeric(initialized$q),
                    as.numeric(map$unconstrained_map)),
    max(abs(initialized$inverse_metric - map$inv_metric)) == 0,
    initialized$adapt_delta == 0.995,
    isTRUE(initialized$adapting))
map_warmup <- bridge$stan_bridge_advance(map_pointer, warmup)
invisible(bridge$stan_bridge_freeze(map_pointer))
map_first <- bridge$stan_bridge_advance(map_pointer, 10L)
map_checkpoint <- bridge$stan_bridge_checkpoint(map_pointer)
map_second <- bridge$stan_bridge_advance(map_pointer, 10L)
service <- bridge$stan_bridge_service(data, map$initial, map$inv_metric,
    seed, 1L, warmup, samples, depth)
colnames(service) <- gsub("^(z_mu|z_logsigma|log_hyper)\\.([0-9]+)$",
                          "\\1[\\2]", colnames(service))
map_actual <- rbind(map_warmup, map_first, map_second)
service <- service[, colnames(map_actual), drop = FALSE]
map_difference <- max(abs(map_actual - service))
stopifnot(is.finite(map_difference), map_difference == 0)
map_restored <- bridge$stan_bridge_restore(data, map_checkpoint)
map_resumed <- bridge$stan_bridge_advance(map_restored, 10L)
map_resume_difference <- max(abs(map_resumed - map_second))
stopifnot(map_resume_difference == 0)

sha256 <- function(path) {
    digest::digest(file = path, algo = "sha256")
}
names <- c("spatial_gev.stan", "stan_continuation_bridge.cpp.in")
hashes <- setNames(lapply(names, function(name) sha256(file.path(here, name))),
                   names)
result <- list(passed = TRUE, metric = "dense_e", adapt_delta = 0.995,
    warmup = warmup,
    sampling = samples, validation_max_treedepth = depth,
    full_run_max_treedepth = 10L,
    validation_depth_note = "Short depth-6 fixture limits validation cost",
    seed = seed, chain = 1L,
    maximum_stock_rstan_difference = maximum_difference,
    maximum_exact_resume_difference = resume_difference,
    map_inverse_metric_applied_exactly = TRUE,
    map_initial_state_applied_exactly = TRUE,
    initial_inverse_metric_is_identity =
        max(abs(initialized$inverse_metric - diag(205L))) == 0,
    maximum_map_native_stan_service_difference = map_difference,
    maximum_map_exact_resume_difference = map_resume_difference,
    checkpoint_resume_supported = TRUE,
    inverse_metric_shape = dim(frozen$inverse_metric),
    frozen_step_size = frozen$step_size,
    source_sha256 = hashes,
    versions = list(R = as.character(getRversion()),
        rstan = as.character(packageVersion("rstan")),
        StanHeaders = as.character(packageVersion("StanHeaders")),
        Stan = rstan::stan_version()))
write_json(result, file.path(here, "stan_bridge_build/parity_validation.json"),
            auto_unbox = TRUE, pretty = TRUE, digits = 17)
cat(toJSON(result, auto_unbox = TRUE, pretty = TRUE, digits = 8), "\n")

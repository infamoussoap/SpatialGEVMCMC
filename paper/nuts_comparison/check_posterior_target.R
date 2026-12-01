#!/usr/bin/env Rscript
# Evaluate saved-state probes without generating any new MCMC draws.
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
here <- dirname(normalizePath(sub("^--file=", "", script_arg)))
.libPaths(c(file.path(here, "rlib"), .libPaths()))
suppressPackageStartupMessages(library(rstan))
suppressPackageStartupMessages(library(jsonlite))
arguments <- commandArgs(trailingOnly = TRUE)
output <- if (length(arguments)) normalizePath(arguments[1L]) else
    file.path(here, "comparison")
probes <- fromJSON(file.path(output, "target_probes.json"),
                   simplifyVector = FALSE)$probes
data <- fromJSON(file.path(here, "stan_data.json"), simplifyVector = TRUE)
cached <- readRDS(file.path(here, "stan_model_cache", "compiled_model.rds"))
stopifnot(identical(cached$key$source_md5,
                    unname(tools::md5sum(file.path(here, "spatial_gev.stan")))))
blank <- sampling(cached$model, data = data, chains = 0L, iter = 1L,
                   warmup = 0L, refresh = 0L)
offset <- NULL
results <- lapply(probes, function(probe) {
    q <- as.numeric(unlist(probe$q))
    value <- log_prob(blank, q, adjust_transform = TRUE)
    if (!isTRUE(probe$supported)) {
        stopifnot(is.infinite(value), value < 0)
        return(list(name = probe$name, outside_support_rejected = TRUE))
    }

    difference <- value - as.numeric(probe$log_density)
    if (is.null(offset)) offset <<- difference
    error <- abs(difference - offset)
    expected <- as.numeric(unlist(probe$gradient))
    actual <- grad_log_prob(blank, q, adjust_transform = TRUE)
    gradient_error <- max(abs(actual - expected) / (1 + abs(expected)))
    stopifnot(is.finite(error), error < 1e-6,
              is.finite(gradient_error), gradient_error < 1e-7)
    list(name = probe$name, density_difference_error = error,
         maximum_scaled_gradient_error = gradient_error)
})
report <- list(passed = TRUE, probes = length(probes),
    additive_log_density_constant = offset, new_mcmc_sampling = FALSE,
    maximum_density_difference_error = max(vapply(results, function(x) {
        if (is.null(x$density_difference_error)) 0 else x$density_difference_error
    }, numeric(1))),
    maximum_scaled_gradient_error = max(vapply(results, function(x) {
        if (is.null(x$maximum_scaled_gradient_error)) 0 else
            x$maximum_scaled_gradient_error
    }, numeric(1))), results = results,
    rstan = as.character(packageVersion("rstan")))
write_json(report, file.path(output, "target_validation.json"),
            auto_unbox = TRUE, pretty = TRUE, digits = 17)
cat(toJSON(report[1:7], auto_unbox = TRUE, pretty = TRUE), "\n")

#!/usr/bin/env Rscript
# Read native checkpoints only; never advance the sampler.
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
here <- dirname(normalizePath(sub("^--file=", "", script_arg)))
.libPaths(c(file.path(here, "rlib"), .libPaths()))
suppressPackageStartupMessages(library(jsonlite))
output <- file.path(here, "rstan_full")
summary <- fromJSON(file.path(output, "summary.json"))
config <- fromJSON(file.path(output, "configuration.json"))
expected <- summary$retained_per_chain
records <- lapply(seq_len(4L), function(chain) {
    state <- readRDS(file.path(output, "chains", paste0("chain_", chain),
                               "checkpoint.rds"))
    native <- state$native
    stopifnot(state$retained == expected, native$warmup_done == config$warmup,
        native$sampling_done == expected, native$metric == "dense_e",
        native$adapt_delta == config$adapt_delta,
        !native$adapting, native$resume_supported,
        all(dim(native$inverse_metric) == 205L), length(native$q) == 205L,
        all(is.finite(native$q)), all(is.finite(native$inverse_metric)),
        is.finite(native$step_size), native$step_size > 0)
    invisible(chol(native$inverse_metric))
    list(chain = chain, retained = expected, warmup = config$warmup,
        metric = native$metric, inverse_metric_shape = c(205L, 205L),
        adapt_delta = native$adapt_delta,
        metric_positive_definite = TRUE, frozen = TRUE,
        checkpoint_resumable = TRUE)
})
write_json(list(passed = TRUE, chains = records),
    file.path(output, "native_checkpoint_verification.json"),
    auto_unbox = TRUE, pretty = TRUE, digits = 17)
cat("Four frozen production checkpoints verified.\n")

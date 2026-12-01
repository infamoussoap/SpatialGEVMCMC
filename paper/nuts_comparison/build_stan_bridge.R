# Build/load the validated model plus a persistent native Stan sampler.
.stan_bridge_file <- if (sys.nframe() > 0L) sys.frame(1)$ofile else NULL
if (is.null(.stan_bridge_file)) {
    .stan_bridge_arg <- grep("^--file=", commandArgs(), value = TRUE)
    if (length(.stan_bridge_arg) != 1L) stop("Cannot locate bridge helper")
    .stan_bridge_file <- sub("^--file=", "", .stan_bridge_arg)
}
.stan_bridge_here <- dirname(normalizePath(.stan_bridge_file))

load_stan_bridge <- function(here = .stan_bridge_here, rebuild = FALSE) {
    here <- normalizePath(here)
    .libPaths(c(file.path(here, "rlib"), .libPaths()))
    suppressPackageStartupMessages(require(rstan, quietly = TRUE))
    Rcpp::registerPlugin("local_rstan", rstan:::rstanplugin)
    folder <- file.path(here, "stan_bridge_build")
    dir.create(folder, recursive = TRUE, showWarnings = FALSE)
    source <- file.path(here, "spatial_gev.stan")
    template <- file.path(here, "stan_continuation_bridge.cpp.in")
    cached <- file.path(here, "stan_model_cache", "compiled_model.rds")
    key <- list(stan = unname(tools::md5sum(source)),
                bridge = unname(tools::md5sum(template)),
                builder = unname(tools::md5sum(file.path(
                    here, "build_stan_bridge.R"))),
                R = R.version.string,
                rstan = as.character(packageVersion("rstan")),
                StanHeaders = as.character(packageVersion("StanHeaders")))
    key_path <- file.path(folder, "source_key.rds")
    cpp_path <- file.path(folder, "stan_continuation_bridge.cpp")
    same_source <- file.exists(key_path) && file.exists(cpp_path) &&
        identical(readRDS(key_path), key)
    if (!same_source) {
        saved <- if (file.exists(cached)) readRDS(cached) else NULL
        if (!is.null(saved) && identical(saved$key$source_md5, key$stan)) {
            model_cpp <- saved$model@model_cpp$model_cppcode
        } else {
            translated <- rstan::stanc(file = source,
                                       model_name = "edinburgh_full")
            stopifnot(translated$status)
            model_cpp <- translated$cppcode
        }

        code <- c("// [[Rcpp::plugins(cpp17, local_rstan)]]",
                   "#include <stan/math/mix.hpp>",
                   model_cpp, readLines(template))
        writeLines(code, cpp_path)
        saveRDS(key, key_path)
    }

    bridge <- new.env(parent = globalenv())
    Rcpp::sourceCpp(cpp_path, env = bridge,
                    cacheDir = file.path(folder, "cache"), rebuild = rebuild,
                    showOutput = TRUE, verbose = FALSE)
    bridge
}

if (sys.nframe() == 0L) {
    invisible(load_stan_bridge())
    cat("Validated Stan continuation bridge loaded.\n")
}

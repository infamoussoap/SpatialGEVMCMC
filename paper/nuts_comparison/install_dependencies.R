#!/usr/bin/env Rscript
# Reproduce the rstan/StanHeaders interface used by the native bridge.
args <- commandArgs(trailingOnly = TRUE)
if (length(setdiff(args, "--check-only"))) {
    stop("Usage: Rscript install_dependencies.R [--check-only]")
}
script <- grep("^--file=", commandArgs(), value = TRUE)
here <- dirname(normalizePath(sub("^--file=", "", script)))
local <- file.path(here, "rlib")
if (!("--check-only" %in% args)) {
    dir.create(local, recursive = TRUE, showWarnings = FALSE)
}
.libPaths(c(local, .libPaths()))

required <- c("Rcpp", "RcppParallel", "inline", "loo", "jsonlite", "QuickJSR",
              "digest")
pinned <- c(StanHeaders = "2.32.10", rstan = "2.32.7")
installed <- function(pkg) nzchar(system.file(package = pkg))
correct <- function(pkg) {
    installed(pkg) && as.character(packageVersion(pkg)) == pinned[[pkg]]
}
missing <- required[!vapply(required, installed, logical(1))]
wrong <- names(pinned)[!vapply(names(pinned), correct, logical(1))]
if (length(missing) || length(wrong)) {
    if ("--check-only" %in% args) {
        stop("Run without --check-only to install: ",
             paste(c(missing, paste0(wrong, " ", pinned[wrong])), collapse=", "))
    }

    options(repos = c(CRAN = "https://cloud.r-project.org"))
    if (length(wrong) && !installed("remotes")) {
        missing <- c(missing, "remotes")
    }
    if (length(missing)) install.packages(missing, lib = local)
    for (pkg in wrong) {
        remotes::install_version(pkg, version = pinned[[pkg]], lib = local,
                                 upgrade = "never")
    }
}
for (pkg in c(required, names(pinned))) {
    if (!requireNamespace(pkg, quietly = TRUE)) stop("Cannot load ", pkg)
    cat(pkg, as.character(packageVersion(pkg)), "\n")
}
stopifnot(all(vapply(names(pinned), correct, logical(1))))

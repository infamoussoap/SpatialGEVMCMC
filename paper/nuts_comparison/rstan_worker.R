#!/usr/bin/env Rscript
# Log every 100 iterations; checkpoint retained chunks with full sampler state.
arguments <- commandArgs(trailingOnly = TRUE)
if (length(arguments) != 2L) {
    stop("Usage: Rscript rstan_worker.R OUTPUT_ABS CHAIN_INT")
}
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
here <- dirname(normalizePath(sub("^--file=", "", script_arg)))
output <- normalizePath(arguments[1L], mustWork = TRUE)
chain <- suppressWarnings(as.integer(arguments[2L]))
if (is.na(chain) || chain < 1L) stop("CHAIN_INT must be positive")
.libPaths(c(file.path(here, "rlib"), .libPaths()))
suppressPackageStartupMessages(library(jsonlite))

chain_folder <- file.path(output, "chains", paste0("chain_", chain))
dir.create(chain_folder, recursive = TRUE, showWarnings = FALSE)
progress_path <- file.path(chain_folder, "progress.json")
log_path <- file.path(chain_folder, "run.log")
checkpoint_path <- file.path(chain_folder, "checkpoint.rds")
warmup_path <- file.path(chain_folder, "warmup.csv")

atomic_json <- function(record, path) {
    temporary <- paste0(path, ".tmp-", Sys.getpid())
    write_json(record, temporary, auto_unbox = TRUE, pretty = TRUE,
               digits = 17, null = "null", na = "null")
    if (!file.rename(temporary, path)) stop("Cannot commit JSON: ", path)
}

atomic_checkpoint <- function(record) {
    temporary <- paste0(checkpoint_path, ".tmp-", Sys.getpid())
    saveRDS(record, temporary, compress = FALSE)
    if (!file.rename(temporary, checkpoint_path)) {
        stop("Cannot commit native chain checkpoint")
    }
}

log_line <- function(message) {
    line <- paste0("[", format(Sys.time(), tz = "UTC", usetz = TRUE),
                   "] [chain ", chain, "] ", message)
    cat(line, "\n", sep = "")
    flush(stdout())
    cat(line, "\n", sep = "", file = log_path, append = TRUE)
}

write_progress <- function(phase, state = NULL, ...) {
    record <- list(pid = Sys.getpid(), chain = chain, phase = phase,
        complete = identical(phase, "complete"),
        updated_utc = format(Sys.time(), tz = "UTC", usetz = TRUE))
    if (!is.null(state)) {
        record$retained <- state$retained
        record$target <- state$segment_target
        record$segment_rows <- state$segment_rows
        record$warmup_s <- state$cumulative_warmup_s
        record$sampling_s <- state$cumulative_sampling_s
        record$checkpoint <- checkpoint_path
        record$csv_path <- state$csv_path
    }
    atomic_json(c(record, list(...)), progress_path)
}

check_stop <- function(state = NULL) {
    if (file.exists(file.path(output, "STOP.json"))) {
        write_progress("stopped", state, reason = "STOP.json requested")
        log_line("Stopped by STOP.json; committed files preserved.")
        quit(save = "no", status = 0L)
    }
}

write_csv_chunk <- function(values, path) {
    if (!is.matrix(values) || is.null(colnames(values))) {
        stop("Native bridge must return a matrix with column names")
    }
    if (anyDuplicated(colnames(values)) ||
        any(grepl('[,\r\n"]', colnames(values)))) {
        stop("Invalid native Stan CSV column names")
    }

    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    existing <- file.exists(path) && file.info(path)$size > 0
    header <- paste(colnames(values), collapse = ",")
    if (existing && !identical(readLines(path, n = 1L, warn = FALSE), header)) {
        stop("Existing production CSV header differs from native columns")
    }
    connection <- file(path, open = if (existing) "at" else "wt")
    on.exit(close(connection))
    if (!existing) writeLines(header, connection)
    rows <- apply(values, 1L, function(row) {
        paste(sprintf("%.17g", row), collapse = ",")
    })
    writeLines(rows, connection)
    flush(connection)
}

trim_committed_csv <- function(path, rows) {
    if (!file.exists(path)) {
        if (rows != 0L) stop("Missing CSV for committed production draws")
        return(invisible(NULL))
    }
    if (rows == 0L) {
        if (unlink(path) != 0L) stop("Cannot discard uncommitted segment CSV")
        log_line("Discarded CSV with no committed production rows.")
        return(invisible(NULL))
    }

    lines <- readLines(path, warn = FALSE)
    if (length(lines) < rows + 1L) {
        stop("CSV contains fewer rows than its authoritative checkpoint")
    }
    if (length(lines) == rows + 1L) return(invisible(NULL))

    temporary <- paste0(path, ".trim-", Sys.getpid())
    writeLines(lines[seq_len(rows + 1L)], temporary)
    if (!file.rename(temporary, path)) stop("Cannot trim uncommitted CSV rows")
    log_line(paste("Trimmed uncommitted CSV suffix to", rows, "rows."))
}

main <- function() {
    config_path <- file.path(output, "configuration.json")
    config <- fromJSON(config_path, simplifyVector = TRUE)
    if (config$chains != 4L || config$metric != "dense_e" ||
        config$adapt_delta != 0.995 || chain > config$chains ||
        config$refresh != 100L || !config$warmup %in% c(3000L, 5000L) ||
        config$initial_samples != 5000L ||
        !config$maximum_samples %in% c(5000L, 20000L) ||
        config$extension != 1000L || config$max_treedepth != 10L) {
        stop("Unexpected full-run sampling configuration")
    }
    data_path <- normalizePath(config$data_file, mustWork = TRUE)
    config_md5 <- unname(tools::md5sum(config_path))
    data_md5 <- unname(tools::md5sum(data_path))
    data <- fromJSON(data_path, simplifyVector = TRUE)
    dimension <- 2L * data$M + 5L
    write_progress("loading_bridge")
    check_stop()
    source(file.path(here, "build_stan_bridge.R"), local = TRUE)
    bridge <- load_stan_bridge(here)

    csv_path <- function(target) {
        file.path(output, "segments", sprintf("retained_%05d", target),
                   paste0("chain_", chain, ".csv"))
    }
    advance <- function(pointer, count) {
        values <- bridge$stan_bridge_advance(pointer, as.integer(count))
        if (!is.matrix(values) || nrow(values) != count ||
            ncol(values) != dimension + 7L) {
            stop("Native bridge returned an incomplete transition chunk")
        }
        if (!all(is.finite(values[, seq_len(dimension + 1L), drop = FALSE]))) {
            stop("Native chain returned a nonfinite state or log density")
        }
        values
    }

    if (file.exists(checkpoint_path)) {
        state <- readRDS(checkpoint_path)
        if (!identical(state$configuration_md5, config_md5) ||
            !identical(state$data_md5, data_md5) || state$chain != chain) {
            stop("Existing checkpoint configuration, data, or chain differs")
        }
        if (!isTRUE(state$native$resume_supported)) {
            stop("Warmup is not resumable; preserve the existing warmup CSV ",
                 "and start a separately authorized new run")
        }

        pointer <- bridge$stan_bridge_restore(data, state$native)
        if (state$retained != state$segment_start + state$segment_rows ||
            state$retained > state$segment_target ||
            state$segment_target > config$maximum_samples) {
            stop("Inconsistent retained counts in the native checkpoint")
        }
        trim_committed_csv(state$csv_path, state$segment_rows)
        log_line(paste("Restored full production state at", state$retained,
                       "retained iterations."))
        write_progress("sampling", state, restored = TRUE)
    } else {
        if (file.exists(warmup_path)) {
            stop("Warmup CSV already exists without a resumable production ",
                 "checkpoint; refusing to restart warmup automatically")
        }

        write_progress("initializing")
        check_stop()
        map <- readRDS(config$preconditioning$file)
        identity <- config$preconditioning$method == "map_identity"
        if (!identity && config$preconditioning$method != "nuts_from_map") {
            stop("Unexpected MAP initialization strategy")
        }
        expected_metric <- if (identity) diag(dimension) else map$inv_metric
        stopifnot(max(abs(map$inv_metric - expected_metric)) == 0)
        pointer <- bridge$stan_bridge_init(data, config$seed, chain,
            config$warmup, config$max_treedepth,
            initial = map$initial, inverse_metric = expected_metric)
        initialized <- bridge$stan_bridge_checkpoint(pointer)
        stopifnot(max(abs(initialized$q - map$unconstrained_map)) == 0,
            max(abs(initialized$inverse_metric - expected_metric)) == 0,
            initialized$adapt_delta == config$adapt_delta,
            isTRUE(initialized$adapting))
        atomic_json(list(passed = TRUE, initial_state = "unconstrained MAP",
            adapt_delta = initialized$adapt_delta,
            inverse_metric_from_map_hessian = !identity,
            initial_inverse_metric_is_identity =
                max(abs(initialized$inverse_metric - diag(dimension))) == 0,
            maximum_initial_map_difference =
                max(abs(initialized$q - map$unconstrained_map)),
            maximum_initial_metric_difference =
                max(abs(initialized$inverse_metric - expected_metric)),
            inverse_metric_shape = dim(initialized$inverse_metric),
            initial_step_size = initialized$step_size,
            warmup_adaptation_engaged = initialized$adapting),
            file.path(chain_folder, "initialization.json"))
        warmup_s <- 0
        completed <- 0L
        while (completed < config$warmup) {
            if (completed < config$warmup) check_stop()
            count <- min(100L, config$warmup - completed)
            started <- proc.time()[["elapsed"]]
            values <- advance(pointer, count)
            write_csv_chunk(values, warmup_path)
            warmup_s <- warmup_s + proc.time()[["elapsed"]] - started
            completed <- completed + count
            write_progress("warmup", warmup_completed = completed,
                           warmup_target = config$warmup, warmup_s = warmup_s)
            log_line(sprintf("Warmup: %d / %d iterations passed.",
                              completed, config$warmup))
            check_stop()
        }

        bridge$stan_bridge_freeze(pointer)
        state <- list(native = bridge$stan_bridge_checkpoint(pointer),
            retained = 0L, segment_start = 0L,
            segment_target = config$initial_samples, segment_rows = 0L,
            cumulative_warmup_s = warmup_s, cumulative_sampling_s = 0,
            csv_path = csv_path(config$initial_samples), chain = chain,
            configuration_md5 = config_md5, data_md5 = data_md5)
        if (!isTRUE(state$native$resume_supported)) {
            stop("The frozen native checkpoint is not production-resumable")
        }
        atomic_checkpoint(state)
        write_progress("sampling", state)
        log_line("Warmup complete; metric and step size frozen.")
    }

    repeat {
        while (state$retained < state$segment_target) {
            check_stop(state)
            count <- min(100L, state$segment_target - state$retained)
            started <- proc.time()[["elapsed"]]
            values <- advance(pointer, count)
            write_csv_chunk(values, state$csv_path)
            state$retained <- state$retained + count
            state$segment_rows <- state$segment_rows + count
            state$native <- bridge$stan_bridge_checkpoint(pointer)
            state$cumulative_sampling_s <- state$cumulative_sampling_s +
                proc.time()[["elapsed"]] - started
            atomic_checkpoint(state)
            write_progress("sampling", state)
            log_line(sprintf("Retained sampling: %d / %d iterations passed.",
                              state$retained, state$segment_target))
            check_stop(state)
        }

        ready_path <- file.path(chain_folder,
                                sprintf("ready_%05d.json", state$retained))
        atomic_json(list(pid = Sys.getpid(), chain = chain,
            retained = state$retained, target = state$segment_target,
            warmup_s = state$cumulative_warmup_s,
            sampling_s = state$cumulative_sampling_s,
            csv_path = state$csv_path, checkpoint = checkpoint_path), ready_path)
        write_progress("waiting_for_diagnostics", state)
        log_line(paste("Waiting for diagnostics after", state$retained,
                       "retained iterations."))
        decision_path <- file.path(output, "decisions",
                                   sprintf("after_%05d.json", state$retained))
        while (!file.exists(decision_path)) {
            check_stop(state)
            Sys.sleep(1)
        }
        check_stop(state)
        decision <- fromJSON(decision_path, simplifyVector = TRUE)
        if (identical(decision$action, "stop")) {
            reason <- if (is.null(decision$reason)) "controller_stop" else
                decision$reason
            write_progress("complete", state, stopping_reason = reason)
            log_line(paste("Complete:", reason))
            return(invisible(NULL))
        }
        if (!identical(decision$action, "continue")) {
            stop("Unknown controller decision")
        }

        target <- as.integer(decision$next_target)
        expected <- min(state$retained + config$extension,
                         config$maximum_samples)
        if (length(target) != 1L || is.na(target) || target != expected ||
            target <= state$retained) {
            stop("Invalid sampling continuation target")
        }
        state$segment_start <- state$retained
        state$segment_target <- target
        state$segment_rows <- 0L
        state$csv_path <- csv_path(target)
        state$native <- bridge$stan_bridge_checkpoint(pointer)
        atomic_checkpoint(state)
        trim_committed_csv(state$csv_path, 0L)
        write_progress("sampling", state)
        log_line(paste("Continuing frozen sampling to", target,
                       "retained iterations; no additional warmup."))
    }
}

tryCatch(main(), error = function(error) {
    previous <- if (file.exists(progress_path)) {
        tryCatch(fromJSON(progress_path), error = function(e) list())
    } else list()
    previous$pid <- Sys.getpid()
    previous$chain <- chain
    previous$phase <- "failed"
    previous$complete <- FALSE
    previous$error <- conditionMessage(error)
    previous$updated_utc <- format(Sys.time(), tz = "UTC", usetz = TRUE)
    atomic_json(previous, progress_path)
    log_line(paste("FAILED:", conditionMessage(error)))
    quit(save = "no", status = 1L)
})

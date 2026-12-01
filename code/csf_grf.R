#!/usr/bin/env Rscript
# csf_grf.R - causal survival forest (R package grf) for the RMST difference (Supplementary Section S6)
# ------------------------------------------------------------------------------------------------
# Reads the data sets written by simulation.export_csf() (one gzipped CSV per scenario with a seed column),
# fits causal_survival_forest(target = "RMST", horizon = 25) with default settings to each data set and
# writes the average treatment effect and its standard error. simulation.import_csf() reads the output.
#
# Usage:  Rscript csf_grf.R <in_dir> <out_csv> [cores] [horizon]
#   e.g.  Rscript code/csf_grf.R results/csf_in results/csf_out.csv 36
# Normally called by:  python code/run_all.py csf --n-jobs 36
#
# Requires grf >= 2.3.0 and data.table:  install.packages(c("grf", "data.table", "R.utils"))
# Rerunning skips the (file, seed) pairs already in out_csv. Parallelism uses mclapply (not on Windows).

suppressPackageStartupMessages({
  library(grf)
  library(data.table)
  library(parallel)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: Rscript csf_grf.R <in_dir> <out_csv> [cores] [horizon]")
in_dir  <- args[1]
out_csv <- args[2]
n_cores <- if (length(args) >= 3) as.integer(args[3]) else 1L
horizon <- if (length(args) >= 4) as.numeric(args[4]) else 25
if (.Platform$OS.type == "windows" && n_cores > 1) {
  message("mclapply does not run in parallel on Windows; using 1 core.")
  n_cores <- 1L
}
if (!file.exists(file.path(in_dir, "cells.csv"))) stop("no exported data in ", in_dir, "; run simulation.export_csf() first")
if (packageVersion("grf") < "2.3.0") stop("grf >= 2.3.0 is required")
dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)
cat(sprintf("grf %s | horizon = %g | cores = %d\n", packageVersion("grf"), horizon, n_cores))

done <- if (file.exists(out_csv)) unique(fread(out_csv)[, paste(file, seed)]) else character(0)

fit_one <- function(f, s, d) {
  sub <- d[seed == s]
  X <- as.matrix(sub[, grep("^X[0-9]+$", names(sub)), with = FALSE])
  t0 <- proc.time()[["elapsed"]]
  out <- tryCatch({
    cf <- causal_survival_forest(X, sub$time, sub$A, sub$delta, target = "RMST", horizon = horizon,
                                 seed = s, num.threads = 1)
    ate <- average_treatment_effect(cf)
    list(est = unname(ate[["estimate"]]), se = unname(ate[["std.err"]]), err = "")
  }, error = function(e) list(est = NA_real_, se = NA_real_, err = conditionMessage(e)))
  data.table(file = f, seed = s, est = out$est, se = out$se,
             elapsed_s = proc.time()[["elapsed"]] - t0, error = out$err)
}

read_gz <- function(path) {
  if (requireNamespace("R.utils", quietly = TRUE)) return(fread(path))
  con <- gzfile(path, "rt"); on.exit(close(con))
  as.data.table(read.csv(con))
}

for (f in sort(list.files(in_dir, pattern = "^cell_.*\\.csv\\.gz$"))) {
  d <- read_gz(file.path(in_dir, f))
  seeds <- sort(unique(d$seed))
  seeds <- seeds[!(paste(f, seeds) %in% done)]
  if (length(seeds) == 0) { cat(f, ": nothing to do\n"); next }
  t0 <- proc.time()[["elapsed"]]
  res <- rbindlist(mclapply(seeds, function(s) fit_one(f, s, d), mc.cores = n_cores))
  fwrite(res, out_csv, append = file.exists(out_csv))
  cat(sprintf("%s: %d data sets, %.1f min, failures = %d\n", f, nrow(res),
              (proc.time()[["elapsed"]] - t0) / 60, sum(is.na(res$est))))
}

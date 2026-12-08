# Weighted STEMNET wrapper (forced_m1 copy): removes any(w != 1.0) shortcut so m=1 runs weighted branch.
t0 <- proc.time()[["elapsed"]]
ROOT <- "../external-envs"
LIB <- file.path(ROOT, "env", "bench-r", "library", "stemnet")
OUT <- Sys.getenv("BENCH_OUT_DIR")
stopifnot(nzchar(OUT))
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(LIB, .Library))
Sys.setenv(R_LIBS_USER = LIB)
source(file.path(ROOT, "benchmark", "stageb", "include", "read_inputs.R"))
suppressPackageStartupMessages(library(STEMNET))
FATES <- read_ends()
stopifnot(length(FATES) >= 2, !anyDuplicated(FATES))

X <- read_npz_genes_by_cells(file.path(INPUTS, "X_hvg_log1p.npz"))
genes <- read_genes()
obs <- read_obs()
stopifnot(ncol(X) == nrow(obs), nrow(X) == length(genes), all(obs$cell == seq_len(nrow(obs)) - 1L))
data <- as.matrix(Matrix::t(X)); rm(X)
dimnames(data) <- list(as.character(obs$cell), genes)
pop <- ifelse(obs$end %in% FATES, obs$end, NA_character_)

w_path <- Sys.getenv("BENCH_WEIGHTS_NPY", "")
w <- rep(1.0, nrow(obs))
weighted <- FALSE
if (nzchar(w_path) && file.exists(w_path)) {
  w <- as.numeric(read_npy(w_path))
  stopifnot(length(w) == nrow(obs))
  weighted <- TRUE
}

set.seed(as.integer(Sys.getenv("BENCH_SEED", "1234")))
if (!weighted) {
  res <- runSTEMNET(data, pop)
} else {
  endpoints <- !is.na(pop)
  if (length(unique(pop[endpoints])) == 1L) stop("More than one developmental endpoint required")
  out <- new("stemnet", data = data, populations = pop)
  w_end <- w[endpoints]
  out@classifier <- glmnet::glmnet(data[endpoints, , drop = FALSE], pop[endpoints],
                                   family = "multinomial", alpha = 0.1, weights = w_end)
  out@cvfit <- glmnet::cv.glmnet(data[endpoints, , drop = FALSE], pop[endpoints],
                                 family = "multinomial", alpha = 0.1, type.measure = "class", weights = w_end)
  uselambda <- out@cvfit$lambda.1se
  pred <- predict(out@classifier, data, s = uselambda, type = "response")
  out@posteriors <- as.matrix(pred[, , 1])
  res <- out
}
post <- res@posteriors
stopifnot(nrow(post) == nrow(obs), all(FATES %in% colnames(post)))
shares <- data.frame(cell = obs$cell, post[, FATES, drop = FALSE], check.names = FALSE, row.names = NULL)
write.csv(shares, file.path(OUT, "shares.csv"), row.names = FALSE)
cat(sprintf("[%7.1f s] stemnet_w (forced_m1) done (weighted=%s) -> %s\n", proc.time()[["elapsed"]] - t0, weighted, OUT))

#!/usr/bin/env Rscript
# Cross-language CRAN R parity validation for contested-concept biodiversity diagnostics
# and dark diversity in BiodiversityMetrics.jl v0.1.1 (Newman & Peres-Neto 2026):
#   - vegan::beals (include = FALSE and TRUE)
#   - Carmona & Partel (2021) exact hypergeometric dark diversity (and DarkDiv if installed)
#   - vegan::adipart & Lande (1996) additive alpha-beta-gamma partitioning
#   - hillR::hill_taxa species contributions & uniroot Hill-profile crossing q*
#
# Reads test/fixtures/validation/shared_inputs.json and writes
# test/fixtures/validation/r_contested_reference.json.
# Zero GPL R source code is copied into BiodiversityMetrics.jl.

suppressPackageStartupMessages({
  library(jsonlite)
  library(vegan)
  library(hillR)
})

has_darkdiv <- requireNamespace("DarkDiv", quietly = TRUE)

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root_dir <- normalizePath(file.path(dirname(script_path), ".."))
in_path <- file.path(root_dir, "test", "fixtures", "validation", "shared_inputs.json")
out_path <- file.path(root_dir, "test", "fixtures", "validation", "r_contested_reference.json")

inp <- fromJSON(in_path, simplifyMatrix = TRUE)
to_mat <- function(x) {
  if (is.matrix(x)) return(x)
  do.call(rbind, lapply(x, as.numeric))
}

comm8 <- to_mat(inp$community_8x10)
sp_abund <- to_mat(inp$spider_1975$abund)
x_abund <- as.numeric(inp$abundance_vector)

# Deterministic sparse community (6 sites x 8 species) with non-trivial absences
comm_sparse <- matrix(c(
  15, 10,  5,  0,  0,  0,  2,  0,
  12,  8,  0,  6,  0,  0,  3,  0,
   0,  9, 14,  8,  4,  0,  0,  0,
   0,  0, 11, 12,  9,  5,  0,  0,
   0,  0,  0,  7, 13, 11,  6,  4,
   8,  0,  0,  0,  6, 10,  9,  7
), nrow = 6, byrow = TRUE)

# Exact Carmona & Partel (2021) hypergeometric dark diversity in base R
r_hypergeometric_dark <- function(comm, include_self = FALSE) {
  P <- ifelse(comm > 0, 1, 0)
  N <- nrow(P)
  S <- ncol(P)
  n_occ <- colSums(P)
  cooc <- crossprod(P)
  ind <- matrix(NA_real_, nrow = S, ncol = S)
  for (j in seq_len(S)) {
    nj <- n_occ[j]
    if (nj == 0 || nj == N) next
    for (k in seq_len(S)) {
      if (!include_self && j == k) next
      nk <- n_occ[k]
      if (nk == 0 || nk == N) next
      v <- (nj * nk * (N - nj) * (N - nk)) / (N^2 * (N - 1))
      if (v > 0) {
        mu <- (nj * nk) / N
        ind[j, k] <- pnorm((cooc[j, k] - mu) / sqrt(v))
      }
    }
  }
  pool <- matrix(0, nrow = N, ncol = S)
  for (i in seq_len(N)) {
    pres <- which(P[i, ] > 0)
    for (j in seq_len(S)) {
      if (n_occ[j] == 0) {
        pool[i, j] <- 0
      } else if (n_occ[j] == N) {
        pool[i, j] <- 1
      } else {
        vals <- ind[j, pres]
        vals <- vals[is.finite(vals)]
        if (length(vals) > 0) {
          pool[i, j] <- mean(vals)
        } else {
          rem <- length(pres) - ifelse(!include_self && P[i, j] > 0, 1, 0)
          pool[i, j] <- ifelse(rem > 0, 0.5, 0)
        }
      }
    }
  }
  dark_prob <- ifelse(P > 0, 0, pool)
  dark_rich <- rowSums(dark_prob)
  obs_rich <- rowSums(P)
  comp <- ifelse(obs_rich > 0 & dark_rich > 0, log(obs_rich / dark_rich),
          ifelse(obs_rich > 0 & dark_rich == 0, Inf,
          ifelse(obs_rich == 0 & dark_rich > 0, -Inf, NaN)))
  list(pool = pool, dark_prob = dark_prob, dark_richness = dark_rich,
       observed_richness = obs_rich, completeness = comp)
}

# 1. Beals dark diversity via vegan::beals
beals_check <- function(M) {
  P <- ifelse(M > 0, 1, 0)
  b_excl <- as.matrix(beals(M, type = 0, include = FALSE))
  b_incl <- as.matrix(beals(M, type = 0, include = TRUE))
  dp_excl <- ifelse(P > 0, 0, b_excl)
  dr_prob <- rowSums(dp_excl)
  # Thresholded :mean and :quantile (0.05)
  tau_mean <- sapply(seq_len(ncol(M)), function(j) {
    idx <- which(P[, j] > 0)
    if (length(idx) == 0) Inf else mean(b_excl[idx, j])
  })
  tau_q05 <- sapply(seq_len(ncol(M)), function(j) {
    idx <- which(P[, j] > 0)
    if (length(idx) == 0) Inf else as.numeric(quantile(b_excl[idx, j], probs = 0.05))
  })
  dr_mean <- sapply(seq_len(nrow(M)), function(i) {
    sum(P[i, ] == 0 & b_excl[i, ] > 0 & b_excl[i, ] >= tau_mean)
  })
  dr_q05 <- sapply(seq_len(nrow(M)), function(i) {
    sum(P[i, ] == 0 & b_excl[i, ] > 0 & b_excl[i, ] >= tau_q05)
  })
  list(
    beals_excl = b_excl,
    beals_incl = b_incl,
    dark_prob_excl = dp_excl,
    dark_richness_prob = dr_prob,
    dark_richness_mean = dr_mean,
    dark_richness_q05 = dr_q05
  )
}

# 2. Lande (1996) additive partitioning via vegan::adipart + exact formula
adipart_check <- function(M) {
  N <- nrow(M)
  h <- data.frame(site = factor(seq_len(N)), region = factor(rep(1, N)))
  ad_r_unif <- adipart(M, h, index = "richness", weights = "unif", nsimul = 2)$statistic
  ad_r_prop <- adipart(M, h, index = "richness", weights = "prop", nsimul = 2)$statistic
  ad_h_prop <- adipart(M, h, index = "shannon", weights = "prop", nsimul = 2)$statistic
  ad_s_prop <- adipart(M, h, index = "simpson", weights = "prop", nsimul = 2)$statistic

  # Exact equal-weight Lande Shannon and Gini-Simpson on pooled mean relative abundances
  P_rel <- M / rowSums(M)
  p_bar_eq <- colMeans(P_rel)
  sh_sites <- as.numeric(diversity(M, index = "shannon"))
  gs_sites <- as.numeric(diversity(M, index = "simpson"))
  sh_gamma_eq <- -sum(p_bar_eq[p_bar_eq > 0] * log(p_bar_eq[p_bar_eq > 0]))
  gs_gamma_eq <- 1 - sum(p_bar_eq^2)

  list(
    richness_unif = list(alpha = as.numeric(ad_r_unif["alpha.1"]),
                         beta  = as.numeric(ad_r_unif["beta.1"]),
                         gamma = as.numeric(ad_r_unif["gamma"])),
    richness_prop = list(alpha = as.numeric(ad_r_prop["alpha.1"]),
                         beta  = as.numeric(ad_r_prop["beta.1"]),
                         gamma = as.numeric(ad_r_prop["gamma"])),
    shannon_prop  = list(alpha = as.numeric(ad_h_prop["alpha.1"]),
                         beta  = as.numeric(ad_h_prop["beta.1"]),
                         gamma = as.numeric(ad_h_prop["gamma"])),
    simpson_prop  = list(alpha = as.numeric(ad_s_prop["alpha.1"]),
                         beta  = as.numeric(ad_s_prop["beta.1"]),
                         gamma = as.numeric(ad_s_prop["gamma"])),
    shannon_equal = list(alpha = mean(sh_sites),
                         beta  = sh_gamma_eq - mean(sh_sites),
                         gamma = sh_gamma_eq),
    simpson_equal = list(alpha = mean(gs_sites),
                         beta  = gs_gamma_eq - mean(gs_sites),
                         gamma = gs_gamma_eq)
  )
}

# 3. Species contributions & Hill-profile crossing q* via hillR::hill_taxa + uniroot
p_ab <- sort(x_abund[x_abund > 0] / sum(x_abund))
c_shan <- -p_ab * log(p_ab)
c_simp <- p_ab^2
c_gs   <- p_ab * (1 - p_ab)
c_h05  <- p_ab^0.5

site_a <- c(65, 12, 9, 7, 4, 3)
site_b <- c(25, 25, 25, 25)
root_res <- uniroot(
  function(q) as.numeric(hill_taxa(site_a, q = q)) - as.numeric(hill_taxa(site_b, q = q)),
  interval = c(0, 4),
  tol = 1e-13
)
q_star_r <- root_res$root
d_at_star_r <- as.numeric(hill_taxa(site_a, q = q_star_r))

dd_hyp_sparse <- r_hypergeometric_dark(comm_sparse, include_self = FALSE)
dd_hyp_comm8  <- r_hypergeometric_dark(comm8, include_self = FALSE)
dd_hyp_spider <- r_hypergeometric_dark(sp_abund, include_self = FALSE)

darkdiv_pkg_check <- if (has_darkdiv) {
  dd_pkg <- DarkDiv::DarkDiv(comm_sparse, method = "Hypergeometric")
  list(
    installed = TRUE,
    version = as.character(packageVersion("DarkDiv")),
    dark_prob = as.matrix(dd_pkg$Dark),
    pool_prob = as.matrix(dd_pkg$Pool)
  )
} else {
  list(installed = FALSE)
}

out <- list(
  provenance = list(
    r_version = R.version.string,
    packages = list(
      vegan    = as.character(packageVersion("vegan")),
      hillR    = as.character(packageVersion("hillR")),
      jsonlite = as.character(packageVersion("jsonlite")),
      DarkDiv  = if (has_darkdiv) as.character(packageVersion("DarkDiv")) else NULL
    )
  ),
  comm_sparse = comm_sparse,
  beals = list(
    comm8  = beals_check(comm8),
    sparse = beals_check(comm_sparse),
    spider = beals_check(sp_abund)
  ),
  hypergeometric = list(
    comm8  = dd_hyp_comm8,
    sparse = dd_hyp_sparse,
    spider = dd_hyp_spider,
    darkdiv_pkg = darkdiv_pkg_check
  ),
  adipart = list(
    comm8  = adipart_check(comm8),
    sparse = adipart_check(comm_sparse),
    spider = adipart_check(sp_abund)
  ),
  species_contributions = list(
    relative_abundances = p_ab,
    shannon_contrib = c_shan,
    shannon_total = sum(c_shan),
    shannon_cum = cumsum(c_shan) / sum(c_shan),
    simpson_contrib = c_simp,
    simpson_total = sum(c_simp),
    simpson_cum = cumsum(c_simp) / sum(c_simp),
    gini_simpson_contrib = c_gs,
    gini_simpson_total = sum(c_gs),
    hill_q05_contrib = c_h05,
    hill_q05_total = sum(c_h05)
  ),
  trolley_crossing = list(
    site_a = site_a,
    site_b = site_b,
    q_star = q_star_r,
    diversity_at_q_star = d_at_star_r,
    hill_a_q012 = sapply(c(0, 1, 2), function(q) as.numeric(hill_taxa(site_a, q = q))),
    hill_b_q012 = sapply(c(0, 1, 2), function(q) as.numeric(hill_taxa(site_b, q = q)))
  )
)

write_json(out, out_path, auto_unbox = TRUE, pretty = TRUE, digits = 12, na = "null")
cat("Wrote", out_path, "\n")

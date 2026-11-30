#!/usr/bin/env Rscript
# Cross-language reference fixture generator for BiodiversityMetrics.jl using installed R
# packages: vegan, FD, hillR, iNEXT, ape, picante, betapart.
# Reads test/fixtures/validation/shared_inputs.json and writes
# test/fixtures/validation/r_biodiversity_reference.json.
# Zero GPL R source code is copied into BiodiversityMetrics.jl; only numerical outputs on
# our deterministic shared inputs are recorded.

suppressPackageStartupMessages({
  library(jsonlite)
  library(vegan)
  library(FD)
  library(hillR)
  library(iNEXT)
  library(ape)
  library(picante)
  library(betapart)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root_dir <- normalizePath(file.path(dirname(script_path), ".."))
in_path <- file.path(root_dir, "test", "fixtures", "validation", "shared_inputs.json")
out_path <- file.path(root_dir, "test", "fixtures", "validation", "r_biodiversity_reference.json")

inp <- fromJSON(in_path, simplifyMatrix = TRUE)

to_mat <- function(x) {
  if (is.matrix(x)) return(x)
  do.call(rbind, lapply(x, as.numeric))
}

# 1. Abundance vector: vegan::diversity, rarefy, hillR::hill_taxa, iNEXT
x_abund <- as.numeric(inp$abundance_vector)
x_pos <- x_abund[x_abund > 0]
sizes <- as.numeric(inp$rarefaction_sizes)
cov_targets <- as.numeric(inp$coverage_targets)

di <- DataInfo(x_pos)
chao_r <- ChaoRichness(x_pos)
est_size <- estimateD(x_pos, datatype = "abundance", base = "size", level = sizes, nboot = 0)
est_cov <- estimateD(x_pos, datatype = "abundance", base = "coverage", level = cov_targets, nboot = 0)

rare_vegan <- sapply(sizes[sizes <= sum(x_pos)], function(m) as.numeric(rarefy(x_pos, m)))

hill_qs <- c(0, 0.5, 1, 1.5, 2, 3)
hill_vals <- sapply(hill_qs, function(q) as.numeric(hill_taxa(x_abund, q = q)))

# 2. Community 8x10: vegan::diversity, vegan::vegdist, betapart, RDA, CCA, adonis2
comm8 <- to_mat(inp$community_8x10)
rownames(comm8) <- paste0("site_", seq_len(nrow(comm8)))
colnames(comm8) <- paste0("sp", seq_len(ncol(comm8)))
env8 <- to_mat(inp$env_8x3)
colnames(env8) <- c("e1", "e2", "e3")
grp8 <- factor(inp$groups_8)

veg_shannon <- as.numeric(diversity(comm8, index = "shannon"))
veg_simpson <- as.numeric(diversity(comm8, index = "simpson"))
veg_invsimpson <- as.numeric(diversity(comm8, index = "invsimpson"))

dist_methods <- list(
  bray_curtis = as.matrix(vegdist(comm8, method = "bray")),
  sorensen    = as.matrix(vegdist(comm8, method = "bray", binary = TRUE)),
  jaccard_bin = as.matrix(vegdist(comm8, method = "jaccard", binary = TRUE)),
  jaccard_qty = as.matrix(vegdist(comm8, method = "jaccard", binary = FALSE)),
  horn        = as.matrix(vegdist(comm8, method = "horn")),
  morisita    = as.matrix(vegdist(comm8, method = "morisita")),
  hellinger   = as.matrix(vegdist(comm8, method = "hellinger")),
  chord       = as.matrix(vegdist(comm8, method = "chord")),
  euclidean   = as.matrix(vegdist(comm8, method = "euclidean"))
)

pa8 <- ifelse(comm8 > 0, 1, 0)
bp_sor <- beta.pair(pa8, index.family = "sorensen")
bp_jac <- beta.pair(pa8, index.family = "jaccard")
bp_bray <- beta.pair.abund(comm8, index.family = "bray")
bm_sor <- beta.multi(pa8, index.family = "sorensen")
bm_jac <- beta.multi(pa8, index.family = "jaccard")
bm_bray <- beta.multi.abund(comm8, index.family = "bray")

# 3. Functional diversity: FD::dbFD (3D raw & std, 4D raw) and FD::gowdis
fd_comm <- to_mat(inp$fd_comm_3x10)
rownames(fd_comm) <- paste0("site_", seq_len(nrow(fd_comm)))
colnames(fd_comm) <- paste0("sp", seq_len(ncol(fd_comm)))
tr3 <- as.data.frame(to_mat(inp$traits_3d))
rownames(tr3) <- colnames(fd_comm)
colnames(tr3) <- c("t1", "t2", "t3")
tr4 <- as.data.frame(to_mat(inp$traits_4d))
rownames(tr4) <- colnames(fd_comm)
colnames(tr4) <- c("t1", "t2", "t3", "t4")

fd3_raw <- dbFD(tr3, fd_comm, stand.x = FALSE, messages = FALSE)
fd3_std <- dbFD(tr3, fd_comm, stand.x = TRUE, messages = FALSE)
fd4_raw <- dbFD(tr4, fd_comm, stand.x = FALSE, messages = FALSE)

# Mixed traits Gower distance
mt <- inp$mixed_traits
as_num_na <- function(lst) sapply(lst, function(v) if (is.null(v)) NA_real_ else as.numeric(v))
as_chr_na <- function(lst) sapply(lst, function(v) if (is.null(v)) NA_character_ else as.character(v))
mt_df <- data.frame(
  cont1 = as_num_na(mt$cont1),
  cont2 = as_num_na(mt$cont2),
  bin1  = as_num_na(mt$bin1),
  cat1  = factor(as_chr_na(mt$cat1)),
  ord1  = ordered(as_num_na(mt$ord1)),
  stringsAsFactors = FALSE
)
# Note: FD::gowdis treats numeric 0/1 as symmetric binary when passed as binary or numeric;
# check both numeric (range=1 identical to symmetric binary) and factor/ordered.
gow_mat <- as.matrix(gowdis(mt_df, ord = "podani"))

# 4. Phylogenetics: ape::cophenetic, picante::pd/mpd/mntd, hillR::hill_phylo
tree10 <- read.tree(text = inp$phylo_newick)
coph10 <- cophenetic(tree10)
# Align cophenetic to canonical tip order sp1..sp10
sp10 <- paste0("sp", 1:10)
coph10 <- coph10[sp10, sp10]
pd10_root <- pd(comm8, tree10, include.root = TRUE)
pd10_noroot <- pd(comm8, tree10, include.root = FALSE)
mpd10_unw <- as.numeric(mpd(comm8, coph10, abundance.weighted = FALSE))
mpd10_w <- as.numeric(mpd(comm8, coph10, abundance.weighted = TRUE))
mntd10_unw <- as.numeric(mntd(comm8, coph10, abundance.weighted = FALSE))
mntd10_w <- as.numeric(mntd(comm8, coph10, abundance.weighted = TRUE))
hp10_q0 <- as.numeric(hill_phylo(comm8, tree10, q = 0))
hp10_q1 <- as.numeric(hill_phylo(comm8, tree10, q = 1))
hp10_q2 <- as.numeric(hill_phylo(comm8, tree10, q = 2))

tree6 <- read.tree(text = inp$phylo_nonultra)
coph6 <- cophenetic(tree6)[paste0("sp", 1:6), paste0("sp", 1:6)]
pcomm6 <- to_mat(inp$phylo_comm_3x6)
rownames(pcomm6) <- paste0("site_", 1:3)
colnames(pcomm6) <- paste0("sp", 1:6)
pd6_root <- pd(pcomm6, tree6, include.root = TRUE)
pd6_noroot <- pd(pcomm6, tree6, include.root = FALSE)
hp6_q0 <- as.numeric(hill_phylo(pcomm6, tree6, q = 0))
hp6_q1 <- as.numeric(hill_phylo(pcomm6, tree6, q = 1))
hp6_q2 <- as.numeric(hill_phylo(pcomm6, tree6, q = 2))

# 5. Ordination & PERMANOVA on comm8 + published 1975 Dutch spider community
rda8 <- rda(comm8, env8)
r2_8 <- RsquareAdj(rda8)
cca8 <- cca(comm8, env8)
ad8 <- adonis2(vegdist(comm8, method = "bray") ~ grp8, permutations = 99)

sp_abund <- to_mat(inp$spider_1975$abund)
colnames(sp_abund) <- inp$spider_1975$species
sp_env <- to_mat(inp$spider_1975$env)
colnames(sp_env) <- inp$spider_1975$env_names
sp_hab <- factor(inp$spider_1975$habitats)

rda_sp <- rda(sp_abund, sp_env)
r2_sp <- RsquareAdj(rda_sp)
cca_sp <- cca(sp_abund, sp_env)
ad_sp <- adonis2(vegdist(sp_abund, method = "bray") ~ sp_hab, permutations = 99)
sp_pcoa_ling <- ape::pcoa(vegdist(sp_abund, method = "bray"), correction = "lingoes")
sp_pcoa_cail <- ape::pcoa(vegdist(sp_abund, method = "bray"), correction = "cailliez")

out <- list(
  provenance = list(
    r_version = R.version.string,
    packages = list(
      vegan    = as.character(packageVersion("vegan")),
      FD       = as.character(packageVersion("FD")),
      hillR    = as.character(packageVersion("hillR")),
      iNEXT    = as.character(packageVersion("iNEXT")),
      ape      = as.character(packageVersion("ape")),
      picante  = as.character(packageVersion("picante")),
      betapart = as.character(packageVersion("betapart")),
      jsonlite = as.character(packageVersion("jsonlite"))
    )
  ),
  hill_and_inext = list(
    qs = hill_qs,
    hill_taxa = hill_vals,
    observed_n = as.integer(di$n),
    observed_s = as.integer(di$S.obs),
    sample_coverage = as.numeric(di$SC),
    chao1 = list(
      observed = as.numeric(chao_r$Observed),
      estimate = as.numeric(chao_r$Estimator),
      se       = as.numeric(chao_r$Est_s.e.),
      lower    = as.numeric(chao_r$`95% Lower`),
      upper    = as.numeric(chao_r$`95% Upper`)
    ),
    vegan_rarefy = rare_vegan,
    inext_size = list(
      m = as.numeric(est_size$m),
      q = as.numeric(est_size$Order.q),
      SC = as.numeric(est_size$SC),
      qD = as.numeric(est_size$qD)
    ),
    inext_coverage = list(
      target_SC = as.numeric(est_cov$SC),
      m = as.numeric(est_cov$m),
      q = as.numeric(est_cov$Order.q),
      qD = as.numeric(est_cov$qD)
    )
  ),
  vegan_diversity_comm8 = list(
    shannon = veg_shannon,
    simpson = veg_simpson,
    invsimpson = veg_invsimpson
  ),
  dissimilarities_comm8 = dist_methods,
  betapart_comm8 = list(
    sorensen_pair = list(
      total = as.matrix(bp_sor$beta.sor),
      turnover = as.matrix(bp_sor$beta.sim),
      nestedness = as.matrix(bp_sor$beta.sne)
    ),
    jaccard_pair = list(
      total = as.matrix(bp_jac$beta.jac),
      turnover = as.matrix(bp_jac$beta.jtu),
      nestedness = as.matrix(bp_jac$beta.jne)
    ),
    bray_pair = list(
      total = as.matrix(bp_bray$beta.bray),
      turnover = as.matrix(bp_bray$beta.bray.bal),
      nestedness = as.matrix(bp_bray$beta.bray.gra)
    ),
    sorensen_multi = list(
      total = as.numeric(bm_sor$beta.SOR),
      turnover = as.numeric(bm_sor$beta.SIM),
      nestedness = as.numeric(bm_sor$beta.SNE)
    ),
    jaccard_multi = list(
      total = as.numeric(bm_jac$beta.JAC),
      turnover = as.numeric(bm_jac$beta.JTU),
      nestedness = as.numeric(bm_jac$beta.JNE)
    ),
    bray_multi = list(
      total = as.numeric(bm_bray$beta.BRAY),
      turnover = as.numeric(bm_bray$beta.BRAY.BAL),
      nestedness = as.numeric(bm_bray$beta.BRAY.GRA)
    )
  ),
  functional_diversity = list(
    fd3_raw = list(
      FRic = as.numeric(fd3_raw$FRic),
      FEve = as.numeric(fd3_raw$FEve),
      FDiv = as.numeric(fd3_raw$FDiv),
      FDis = as.numeric(fd3_raw$FDis),
      RaoQ = as.numeric(fd3_raw$RaoQ)
    ),
    fd3_std = list(
      FRic = as.numeric(fd3_std$FRic),
      FEve = as.numeric(fd3_std$FEve),
      FDiv = as.numeric(fd3_std$FDiv),
      FDis = as.numeric(fd3_std$FDis),
      RaoQ = as.numeric(fd3_std$RaoQ)
    ),
    fd4_raw = list(
      FRic = as.numeric(fd4_raw$FRic),
      FEve = as.numeric(fd4_raw$FEve),
      FDiv = as.numeric(fd4_raw$FDiv),
      FDis = as.numeric(fd4_raw$FDis),
      RaoQ = as.numeric(fd4_raw$RaoQ)
    ),
    gower_mixed = gow_mat
  ),
  phylogenetic = list(
    cophenetic_10 = coph10,
    pd10_root = as.numeric(pd10_root$PD),
    pd10_noroot = as.numeric(pd10_noroot$PD),
    mpd10_unweighted = mpd10_unw,
    mpd10_weighted = mpd10_w,
    mntd10_unweighted = mntd10_unw,
    mntd10_weighted = mntd10_w,
    hill_phylo_10 = list(q0 = hp10_q0, q1 = hp10_q1, q2 = hp10_q2),
    cophenetic_6 = coph6,
    pd6_root = as.numeric(pd6_root$PD),
    pd6_noroot = as.numeric(pd6_noroot$PD),
    hill_phylo_6 = list(q0 = hp6_q0, q1 = hp6_q1, q2 = hp6_q2)
  ),
  ordination = list(
    rda8 = list(
      total = as.numeric(rda8$tot.chi),
      constrained = as.numeric(rda8$CCA$tot.chi),
      unconstrained = as.numeric(rda8$CA$tot.chi),
      con_eig = as.numeric(rda8$CCA$eig),
      r2 = as.numeric(r2_8$r.squared),
      adj_r2 = as.numeric(r2_8$adj.r.squared)
    ),
    cca8 = list(
      total = as.numeric(cca8$tot.chi),
      constrained = as.numeric(cca8$CCA$tot.chi),
      unconstrained = as.numeric(cca8$CA$tot.chi),
      con_eig = as.numeric(cca8$CCA$eig)
    ),
    adonis8 = list(
      df_model = as.integer(ad8$Df[1]),
      df_residual = as.integer(ad8$Df[2]),
      ss_model = as.numeric(ad8$SumOfSqs[1]),
      ss_residual = as.numeric(ad8$SumOfSqs[2]),
      ss_total = as.numeric(ad8$SumOfSqs[3]),
      r2 = as.numeric(ad8$R2[1]),
      F = as.numeric(ad8$F[1])
    ),
    rda_spider = list(
      total = as.numeric(rda_sp$tot.chi),
      constrained = as.numeric(rda_sp$CCA$tot.chi),
      unconstrained = as.numeric(rda_sp$CA$tot.chi),
      con_eig = as.numeric(rda_sp$CCA$eig),
      r2 = as.numeric(r2_sp$r.squared),
      adj_r2 = as.numeric(r2_sp$adj.r.squared)
    ),
    cca_spider = list(
      total = as.numeric(cca_sp$tot.chi),
      constrained = as.numeric(cca_sp$CCA$tot.chi),
      unconstrained = as.numeric(cca_sp$CA$tot.chi),
      con_eig = as.numeric(cca_sp$CCA$eig)
    ),
    adonis_spider = list(
      df_model = as.integer(ad_sp$Df[1]),
      df_residual = as.integer(ad_sp$Df[2]),
      ss_model = as.numeric(ad_sp$SumOfSqs[1]),
      ss_residual = as.numeric(ad_sp$SumOfSqs[2]),
      ss_total = as.numeric(ad_sp$SumOfSqs[3]),
      r2 = as.numeric(ad_sp$R2[1]),
      F = as.numeric(ad_sp$F[1])
    ),
    pcoa_spider_lingoes_c = as.numeric(sp_pcoa_ling$note != "" || TRUE) * as.numeric(sp_pcoa_ling$correction[1]),
    pcoa_spider_lingoes_top5 = as.numeric(head(sp_pcoa_ling$values$Corr_eig, 5)),
    pcoa_spider_cailliez_c = as.numeric(sp_pcoa_cail$correction[1]),
    pcoa_spider_cailliez_top5 = as.numeric(head(sp_pcoa_cail$values$Corr_eig, 5))
  )
)

write_json(out, out_path, auto_unbox = TRUE, pretty = TRUE, digits = 12, na = "null")
cat("Wrote", out_path, "\n")

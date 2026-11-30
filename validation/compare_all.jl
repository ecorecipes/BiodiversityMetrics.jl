# Side-by-side comparison of BiodiversityMetrics.jl against R (vegan, FD, hillR, iNEXT,
# ape, picante, betapart) and Python (numpy, scipy) reference fixtures.

using BiodiversityMetrics
using JSON: JSON
using Printf: @printf

const ROOT = normpath(joinpath(@__DIR__, ".."))
const FIXDIR = joinpath(ROOT, "test", "fixtures", "validation")

inp = JSON.parsefile(joinpath(FIXDIR, "shared_inputs.json"))
rref = JSON.parsefile(joinpath(FIXDIR, "r_biodiversity_reference.json"))
pyref = JSON.parsefile(joinpath(FIXDIR, "py_biodiversity_reference.json"))

function rows_to_mat(rows)
    n = length(rows)
    m = length(rows[1])
    M = Matrix{Float64}(undef, n, m)
    for i in 1:n, j in 1:m
        v = rows[i][j]
        M[i, j] = v === nothing ? NaN : Float64(v)
    end
    return M
end

function report(label::String, ours::Real, ref::Real)
    diff = abs(Float64(ours) - Float64(ref))
    @printf("  %-46s  ours=%12.6f  ref=%12.6f  |diff|=%.2e\n", label, Float64(ours),
            Float64(ref), diff)
    return diff
end

function report_max(label::String, ours::AbstractArray, ref::AbstractArray)
    d = maximum(abs.(Float64.(ours) .- Float64.(ref)))
    @printf("  %-46s  max|diff|=%.2e\n", label, d)
    return d
end

println("=== R REFERENCE COMPARISON ===")

# 1. Hill numbers, Chao1, sample coverage, iNEXT, vegan::rarefy
x_ab = Float64.(inp["abundance_vector"])
hi = rref["hill_and_inext"]
qs = Float64.(hi["qs"])
ours_hill = [hill_number(x_ab, q) for q in qs]
report_max("hillR::hill_taxa (q=0,0.5,1,1.5,2,3)", ours_hill, Float64.(hi["hill_taxa"]))
report("iNEXT::DataInfo sample_coverage", sample_coverage(x_ab), hi["sample_coverage"])
ch1 = chao1(x_ab)
report("iNEXT::ChaoRichness estimate", ch1.estimate, hi["chao1"]["estimate"])
report("iNEXT::ChaoRichness SE", ch1.se, hi["chao1"]["se"])
report("iNEXT::ChaoRichness 95% lower", ch1.lower, hi["chao1"]["lower"])
report("iNEXT::ChaoRichness 95% upper", ch1.upper, hi["chao1"]["upper"])

sizes = Float64.(inp["rarefaction_sizes"])
re = rarefaction_extrapolation(x_ab; sizes, qs=[0.0, 1.0, 2.0])
# Compare vegan::rarefy on interpolated sizes
n_obs = Int(sum(x_ab))
interp_idx = findall(<=(n_obs), sizes)
report_max("vegan::rarefy (m <= n)", re.diversity[interp_idx, 1],
           Float64.(hi["vegan_rarefy"]))

# Compare iNEXT::estimateD by size (order q = 0, 1, 2)
inext_m = Float64.(hi["inext_size"]["m"])
inext_q = Float64.(hi["inext_size"]["q"])
inext_sc = Float64.(hi["inext_size"]["SC"])
inext_qd = Float64.(hi["inext_size"]["qD"])
for q_idx in 1:3
    qv = [0.0, 1.0, 2.0][q_idx]
    sub = findall(i -> inext_q[i] == qv, eachindex(inext_q))
    ref_vals = [inext_qd[sub[findfirst(==(m), inext_m[sub])]] for m in sizes]
    report_max("iNEXT::estimateD(size) q=$(Int(qv))", re.diversity[:, q_idx], ref_vals)
end
sub0 = findall(==(0.0), inext_q)
ref_sc = [inext_sc[sub0[findfirst(==(m), inext_m[sub0])]] for m in sizes]
report_max("iNEXT::estimateD(size) SC(m)", re.coverage, ref_sc)

# Compare iNEXT::estimateD by coverage
cov_targets = Float64.(inp["coverage_targets"])
ic_sc = Float64.(hi["inext_coverage"]["target_SC"])
ic_m = Float64.(hi["inext_coverage"]["m"])
ic_q = Float64.(hi["inext_coverage"]["q"])
ic_qd = Float64.(hi["inext_coverage"]["qD"])
cov_m_ours = Float64[]
cov_q0_ours = Float64[]
cov_q1_ours = Float64[]
cov_q2_ours = Float64[]
for tc in cov_targets
    cr = coverage_standardized_diversity(x_ab, tc; qs=[0.0, 1.0, 2.0])
    push!(cov_m_ours, cr.effective_size)
    push!(cov_q0_ours, cr.diversity[1])
    push!(cov_q1_ours, cr.diversity[2])
    push!(cov_q2_ours, cr.diversity[3])
end
for (q_idx, (qv, vec_o)) in
    enumerate([(0.0, cov_q0_ours), (1.0, cov_q1_ours), (2.0, cov_q2_ours)])
    sub = findall(==(qv), ic_q)
    ref_v = [ic_qd[sub[findfirst(s -> abs(s - tc) < 1e-6, ic_sc[sub])]]
             for tc in cov_targets]
    report_max("iNEXT::estimateD(coverage) q=$(Int(qv))", vec_o, ref_v)
end
sub_c0 = findall(==(0.0), ic_q)
ref_cm = [ic_m[sub_c0[findfirst(s -> abs(s - tc) < 1e-6, ic_sc[sub_c0])]]
          for tc in cov_targets]
report_max("iNEXT::estimateD(coverage) m*", cov_m_ours, ref_cm)

# 2. vegan::diversity & vegan::vegdist & betapart on comm8
comm8 = rows_to_mat(inp["community_8x10"])
vd = rref["vegan_diversity_comm8"]
report_max("vegan::diversity shannon", shannon_entropy(comm8), Float64.(vd["shannon"]))
report_max("vegan::diversity simpson", simpson_index(comm8; kind=:gini_simpson),
           Float64.(vd["simpson"]))
report_max("vegan::diversity invsimpson", simpson_index(comm8; kind=:inverse),
           Float64.(vd["invsimpson"]))

dm = rref["dissimilarities_comm8"]
for (key, met, bin) in
    [("bray_curtis", :bray_curtis, false), ("sorensen", :sorensen, false),
     ("jaccard_bin", :jaccard, true), ("jaccard_qty", :jaccard, false),
     ("horn", :horn, false), ("morisita", :morisita, false),
     ("hellinger", :hellinger, false), ("chord", :chord, false),
     ("euclidean", :euclidean, false)]
    D_o = dissimilarity_matrix(comm8; metric=met, binary=bin).values
    D_r = rows_to_mat(dm[key])
    report_max("vegan::vegdist $key", D_o, D_r)
end

bp = rref["betapart_comm8"]
for (fam, pkey, mkey) in [(:sorensen, "sorensen_pair", "sorensen_multi"),
                          (:jaccard, "jaccard_pair", "jaccard_multi"),
                          (:bray_curtis, "bray_pair", "bray_multi")]
    r_p = baselga_beta(comm8; family=fam)
    report_max("betapart pair $fam total", r_p.total, rows_to_mat(bp[pkey]["total"]))
    report_max("betapart pair $fam turnover", r_p.turnover,
               rows_to_mat(bp[pkey]["turnover"]))
    report_max("betapart pair $fam nestedness", r_p.nestedness,
               rows_to_mat(bp[pkey]["nestedness"]))
    r_m = baselga_multisite(comm8; family=fam)
    report("betapart multi $fam total", r_m.total, bp[mkey]["total"])
    report("betapart multi $fam turnover", r_m.turnover, bp[mkey]["turnover"])
    report("betapart multi $fam nestedness", r_m.nestedness, bp[mkey]["nestedness"])
end

# 3. Functional diversity: FD::dbFD & FD::gowdis
fd_comm = rows_to_mat(inp["fd_comm_3x10"])
tr3 = rows_to_mat(inp["traits_3d"])
tr4 = rows_to_mat(inp["traits_4d"])
fd_ref = rref["functional_diversity"]
for (lbl, tr, st, key) in [("FD::dbFD 3D raw", tr3, false, "fd3_raw"),
                           ("FD::dbFD 3D std", tr3, true, "fd3_std"),
                           ("FD::dbFD 4D raw", tr4, false, "fd4_raw")]
    res = functional_diversity(fd_comm, tr; stand=st, rao_convention=:half_squared)
    report_max("$lbl FRic", res.fric, Float64.(fd_ref[key]["FRic"]))
    report_max("$lbl FEve", res.feve, Float64.(fd_ref[key]["FEve"]))
    report_max("$lbl FDiv", res.fdiv, Float64.(fd_ref[key]["FDiv"]))
    report_max("$lbl FDis", res.fdis, Float64.(fd_ref[key]["FDis"]))
    report_max("$lbl RaoQ", res.rao_q, Float64.(fd_ref[key]["RaoQ"]))
end

mt = inp["mixed_traits"]
mt_nt = (; cont1=[v === nothing ? missing : Float64(v) for v in mt["cont1"]],
         cont2=[v === nothing ? missing : Float64(v) for v in mt["cont2"]],
         bin1=[v === nothing ? missing : Int(v) for v in mt["bin1"]],
         cat1=[v === nothing ? missing : String(v) for v in mt["cat1"]],
         ord1=[v === nothing ? missing : Int(v) for v in mt["ord1"]])
gow_o = gower_distance(mt_nt;
                       trait_types=[:continuous, :continuous, :binary, :categorical,
                                    :ordinal]).values
report_max("FD::gowdis mixed + missing + ordinal", gow_o,
           rows_to_mat(fd_ref["gower_mixed"]))

# 4. Phylogenetics: ape, picante, hillR
pr = rref["phylogenetic"]
t10 = parse_newick(inp["phylo_newick"])
sp10 = Symbol.(["sp$i" for i in 1:10])
coph10_o = cophenetic_matrix(t10)
perm10 = [findfirst(==(s), coph10_o.labels) for s in sp10]
report_max("ape::cophenetic (10-tip)", coph10_o.values[perm10, perm10],
           rows_to_mat(pr["cophenetic_10"]))
report_max("picante::pd (include_root=true)",
           faith_pd(comm8, t10; species=sp10, include_root=true), Float64.(pr["pd10_root"]))
report_max("picante::pd (include_root=false)",
           faith_pd(comm8, t10; species=sp10, include_root=false),
           Float64.(pr["pd10_noroot"]))
report_max("picante::mpd unweighted",
           mean_pairwise_distance(comm8, t10; species=sp10, abundance_weighted=false),
           Float64.(pr["mpd10_unweighted"]))
report_max("picante::mpd weighted",
           mean_pairwise_distance(comm8, t10; species=sp10, abundance_weighted=true),
           Float64.(pr["mpd10_weighted"]))
report_max("picante::mntd unweighted",
           mean_nearest_taxon_distance(comm8, t10; species=sp10, abundance_weighted=false),
           Float64.(pr["mntd10_unweighted"]))
report_max("picante::mntd weighted",
           mean_nearest_taxon_distance(comm8, t10; species=sp10, abundance_weighted=true),
           Float64.(pr["mntd10_weighted"]))
report_max("hillR::hill_phylo q=0 (10-tip)",
           phylogenetic_hill_number(comm8, t10, 0.0; species=sp10),
           Float64.(pr["hill_phylo_10"]["q0"]))
report_max("hillR::hill_phylo q=1 (10-tip)",
           phylogenetic_hill_number(comm8, t10, 1.0; species=sp10),
           Float64.(pr["hill_phylo_10"]["q1"]))
report_max("hillR::hill_phylo q=2 (10-tip)",
           phylogenetic_hill_number(comm8, t10, 2.0; species=sp10),
           Float64.(pr["hill_phylo_10"]["q2"]))

t6 = parse_newick(inp["phylo_nonultra"])
sp6 = Symbol.(["sp$i" for i in 1:6])
pcomm6 = rows_to_mat(inp["phylo_comm_3x6"])
report_max("hillR::hill_phylo q=1 (non-ultra 6-tip)",
           phylogenetic_hill_number(pcomm6, t6, 1.0; species=sp6),
           Float64.(pr["hill_phylo_6"]["q1"]))
report_max("hillR::hill_phylo q=2 (non-ultra 6-tip)",
           phylogenetic_hill_number(pcomm6, t6, 2.0; species=sp6),
           Float64.(pr["hill_phylo_6"]["q2"]))

# 5. Ordination & PERMANOVA
ord = rref["ordination"]
env8 = rows_to_mat(inp["env_8x3"])
rda8_o = fit_rda(comm8, env8)
report("vegan::rda(comm8) total inertia", rda8_o.total_inertia, ord["rda8"]["total"])
report("vegan::rda(comm8) constrained", rda8_o.constrained_inertia,
       ord["rda8"]["constrained"])
report("vegan::rda(comm8) adj R2", rda8_o.adj_r_squared, ord["rda8"]["adj_r2"])
cca8_o = fit_cca(comm8, env8)
report("vegan::cca(comm8) total inertia", cca8_o.total_inertia, ord["cca8"]["total"])
report("vegan::cca(comm8) constrained", cca8_o.constrained_inertia,
       ord["cca8"]["constrained"])
ad8_o = permanova(dissimilarity_matrix(comm8; metric=:bray_curtis),
                  String.(inp["groups_8"]); n_perm=99, seed=1)
report("vegan::adonis2(comm8) F", ad8_o.pseudo_f, ord["adonis8"]["F"])
report("vegan::adonis2(comm8) R2", ad8_o.r_squared, ord["adonis8"]["r2"])

sp_ab = rows_to_mat(inp["spider_1975"]["abund"])
sp_env = rows_to_mat(inp["spider_1975"]["env"])
sp_hab = String.(inp["spider_1975"]["habitats"])
rda_sp_o = fit_rda(sp_ab, sp_env)
report("vegan::rda(spider) total inertia", rda_sp_o.total_inertia,
       ord["rda_spider"]["total"])
report("vegan::rda(spider) constrained", rda_sp_o.constrained_inertia,
       ord["rda_spider"]["constrained"])
report("vegan::rda(spider) adj R2", rda_sp_o.adj_r_squared, ord["rda_spider"]["adj_r2"])
cca_sp_o = fit_cca(sp_ab, sp_env)
report("vegan::cca(spider) total inertia", cca_sp_o.total_inertia,
       ord["cca_spider"]["total"])
report("vegan::cca(spider) constrained", cca_sp_o.constrained_inertia,
       ord["cca_spider"]["constrained"])
report_max("vegan::cca(spider) con eigenvalues", cca_sp_o.constrained_eigenvalues,
           Float64.(ord["cca_spider"]["con_eig"]))
ad_sp_o = permanova(dissimilarity_matrix(sp_ab; metric=:bray_curtis), sp_hab; n_perm=99,
                    seed=1)
report("vegan::adonis2(spider) F", ad_sp_o.pseudo_f, ord["adonis_spider"]["F"])
report("vegan::adonis2(spider) R2", ad_sp_o.r_squared, ord["adonis_spider"]["r2"])
sp_d = dissimilarity_matrix(sp_ab; metric=:bray_curtis)
pc_ling = fit_pcoa(sp_d; correction=:lingoes)
pc_cail = fit_pcoa(sp_d; correction=:cailliez)
report_max("ape::pcoa(spider, lingoes) top-5 eig", pc_ling.eigenvalues[1:5],
           Float64.(ord["pcoa_spider_lingoes_top5"]))
report_max("ape::pcoa(spider, cailliez) top-5 eig", pc_cail.eigenvalues[1:5],
           Float64.(ord["pcoa_spider_cailliez_top5"]))

println("\n=== PYTHON SCIPY REFERENCE COMPARISON ===")
# Leinster-Cobbold
lc_ab = Float64.(inp["leinster_cobbold"]["abund"])
lc_D = rows_to_mat(inp["leinster_cobbold"]["dist"])
for sc in inp["leinster_cobbold"]["scales"]
    key = "exp_scale_$sc"
    Z = similarity_from_distance(lc_D; scale=sc, transform=:exponential)
    qs_p = Float64.(pyref["leinster_cobbold"][key]["qs"])
    ours_v = [leinster_cobbold_diversity(lc_ab, Z, q) for q in qs_p]
    report_max("Python Leinster-Cobbold ($key)", ours_v,
               Float64.(pyref["leinster_cobbold"][key]["values"]))
    report("Python Leinster-Cobbold ($key, q=Inf)",
           leinster_cobbold_diversity(lc_ab, Z, Inf),
           pyref["leinster_cobbold"][key]["q_inf"])
end
fh_o = [functional_hill_number(lc_ab, lc_D, q) for q in [0.0, 1.0, 2.0]]
report_max("Python Chao 2019 functional Hill", fh_o,
           Float64.(pyref["functional_hill"]["values"]))

# Jost alpha-beta-gamma
jw = Float64.(inp["jost_weights"])
for q in [0.0, 0.5, 1.0, 2.0, 3.0]
    for (tag, w) in [("equal", :equal), ("abund", :abundance), ("custom", jw)]
        r = alpha_beta_gamma(comm8, q; weights=w)
        ref = pyref["jost_abg"]["$(tag)_q$(q)"]
        report_max("Python Jost ($tag q=$q)", [r.alpha, r.beta, r.gamma],
                   [ref["alpha"], ref["beta"], ref["gamma"]])
    end
end

# SciPy ConvexHull 3D & 4D
v3_o = [convex_hull_volume(tr3[fd_comm[i, :] .> 0, :]).volume for i in 1:3]
v4_o = [convex_hull_volume(tr4[fd_comm[i, :] .> 0, :]).volume for i in 1:3]
report_max("SciPy ConvexHull 3D volumes", v3_o,
           Float64.(pyref["scipy_convex_hull"]["vol_3d"]))
report_max("SciPy ConvexHull 4D volumes", v4_o,
           Float64.(pyref["scipy_convex_hull"]["vol_4d"]))

# Loreau & Hector
lh_in = inp["loreau_hector"]
lh1 = loreau_hector_partition(Float64.(lh_in["monoculture"]),
                              Float64.(lh_in["mixture_comp"]))
lh2 = loreau_hector_partition(Float64.(lh_in["monoculture"]),
                              Float64.(lh_in["mixture_sel"]))
lh3 = loreau_hector_partition(Float64.(lh_in["monoculture"]),
                              Float64.(lh_in["mixture_comp"]);
                              planted_proportions=Float64.(lh_in["planted_proportions"]))
for (lbl, res, key) in [("Loreau-Hector comp (equal)", lh1, "comp_equal"),
                        ("Loreau-Hector sel (equal)", lh2, "sel_equal"),
                        ("Loreau-Hector comp (unequal)", lh3, "comp_unequal")]
    ref = pyref["loreau_hector"][key]
    report_max("Python $lbl",
               [res.net_effect, res.complementarity, res.selection,
                res.relative_yield_total, res.transgressive_overyielding],
               [ref["net_effect"], ref["complementarity"], ref["selection"], ref["ryt"],
                ref["d_max"]])
end

# Chesson MCT
for (c_in, c_ref) in zip(inp["chesson_mct"], pyref["chesson_mct"])
    A = rows_to_mat(c_in["alpha"])
    g = Float64.(c_in["growth"])
    mod = Symbol(c_in["model"])
    res = if mod === :beverton_holt
        chesson_coexistence(g, A; model=mod,
                            germination=Tuple(Float64.(c_in["germination"])),
                            seed_survival=Tuple(Float64.(c_in["seed_survival"])))
    else
        chesson_coexistence(g, A; model=mod)
    end
    @assert String(res.outcome) == c_ref["outcome"] "Outcome mismatch on $(c_in["name"])"
    report_max("Python Chesson MCT ($(c_in["name"]))",
               [res.niche_overlap, res.niche_difference, res.fitness_ratio,
                res.invasion_rate_1, res.invasion_rate_2],
               [c_ref["niche_overlap"], c_ref["niche_difference"], c_ref["fitness_ratio"],
                c_ref["invasion_rate_1"], c_ref["invasion_rate_2"]])
end

# LPI
lpi_in = inp["lpi"]
n_p = length(lpi_in["series"])
n_y = length(lpi_in["years"])
S_lpi = Matrix{Union{Missing,Float64}}(missing, n_p, n_y)
for i in 1:n_p, t in 1:n_y
    v = lpi_in["series"][i][t]
    v === nothing || (S_lpi[i, t] = Float64(v))
end
lpi_unw = living_planet_index(S_lpi; years=Int.(lpi_in["years"]))
lpi_w = living_planet_index(S_lpi; years=Int.(lpi_in["years"]),
                            groups=String.(lpi_in["groups"]),
                            group_weights=lpi_in["group_weights"])
report_max("Python LPI unweighted", lpi_unw.index,
           Float64.(pyref["living_planet_index"]["unweighted"]["index"]))
report_max("Python LPI diversity-weighted", lpi_w.index,
           Float64.(pyref["living_planet_index"]["weighted"]["index"]))

# EOO, AOO, BII
ind_ref = pyref["indicators"]
report("SciPy ConvexHull EOO", extent_of_occurrence(rows_to_mat(inp["eoo_coords"])),
       ind_ref["eoo_km2"])
report("Python AOO (2 km grid)",
       area_of_occupancy(rows_to_mat(inp["eoo_coords"]); cell_size=2.0), ind_ref["aoo_km2"])
bii_o = biodiversity_intactness_index(rows_to_mat(inp["bii"]["impacts"]),
                                      Float64.(inp["bii"]["areas"]),
                                      Float64.(inp["bii"]["richness"]))
report("Python Scholes & Biggs BII", bii_o.bii, ind_ref["bii"])

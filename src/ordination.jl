# Multivariate ecological ordination (PCA, PCoA with Lingoes/Cailliez corrections,
# NMDS with Kruskal stress-1 & PAV isotonic regression, RDA, CCA) and PERMANOVA.

# ==============================================================================
# 1. Principal Components Analysis (PCA)
# ==============================================================================

"""
    PCAResult

Immutable result of Principal Components Analysis ([`fit_pca`](@ref)). Implements
`StatsAPI.nobs`.
"""
struct PCAResult
    eigenvalues::Vector{Float64}
    proportion_explained::Vector{Float64}
    cumulative_explained::Vector{Float64}
    total_inertia::Float64
    site_scores::Matrix{Float64}
    species_loadings::Matrix{Float64}
    center::Vector{Float64}
    scale_factors::Vector{Float64}
    scaled::Bool
    n_obs::Int
end

StatsAPI.nobs(r::PCAResult) = r.n_obs

"""
    fit_pca(X::AbstractMatrix{<:Real}; scale=false, n_axes=nothing) -> PCAResult

Perform Principal Components Analysis via SVD on a site × variable matrix `X`.

- Columns are mean-centred; when `scale = true`, columns are additionally divided by their
  sample standard deviation (correlation PCA).
- Eigenvalues equal variance along each principal axis (total inertia = sum of column
  variances, matching unconstrained `vegan::rda`).
- `site_scores` holds principal coordinates (`X_centered * V`, scaling 1).
"""
function fit_pca(
        X::AbstractMatrix{<:Real}; scale::Bool = false,
        n_axes::Union{Nothing, Integer} = nothing
    )
    M = _check_finite_matrix(X, :X)
    n, p = size(M)
    n >= 2 || throw(OrdinationError(:pca, "PCA requires at least 2 observations, got $n"))
    mu = vec(mean(M; dims = 1))
    Xc = M .- mu'
    sc = ones(Float64, p)
    if scale
        for j in 1:p
            s = std(view(M, :, j); corrected = true)
            s > 0.0 ||
                throw(
                OrdinationError(
                    :pca,
                    "column $j has zero variance and cannot be scaled"
                )
            )
            sc[j] = s
            @. Xc[:, j] /= s
        end
    end
    F = svd(Xc)
    eig = (F.S .^ 2) ./ (n - 1)
    tot = sum(eig)
    max_k = length(eig)
    k = n_axes === nothing ? max_k : Int(n_axes)
    (1 <= k <= max_k) ||
        throw(OrdinationError(:pca, "n_axes must lie in 1:$max_k, got $k"))
    prop = tot > 0.0 ? eig ./ tot : zeros(Float64, max_k)
    cum = cumsum(prop)
    scores = F.U[:, 1:k] * Diagonal(F.S[1:k])
    loadings = Matrix{Float64}(F.V[:, 1:k])
    return PCAResult(eig[1:k], prop[1:k], cum[1:k], tot, scores, loadings, mu, sc, scale, n)
end

# ==============================================================================
# 2. Principal Coordinates Analysis (PCoA) with Lingoes & Cailliez corrections
# ==============================================================================

"""
    PCoAResult

Immutable result of Principal Coordinates Analysis ([`fit_pcoa`](@ref)). Implements
`StatsAPI.nobs`.
"""
struct PCoAResult
    eigenvalues::Vector{Float64}
    all_eigenvalues::Vector{Float64}
    relative_eigenvalues::Vector{Float64}
    coordinates::Matrix{Float64}
    correction::Symbol
    correction_constant::Float64
    n_negative::Int
    n_obs::Int
end

StatsAPI.nobs(r::PCoAResult) = r.n_obs

function _gower_center(A::Matrix{Float64})
    n = size(A, 1)
    row_m = mean(A; dims = 2)
    col_m = mean(A; dims = 1)
    grand = mean(A)
    G = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        G[i, j] = A[i, j] - row_m[i] - col_m[j] + grand
    end
    return 0.5 .* (G .+ G')
end

"""
    fit_pcoa(D; correction=:none, n_axes=nothing) -> PCoAResult

Perform Principal Coordinates Analysis (metric multidimensional scaling, Gower 1966) on a
pairwise dissimilarity matrix `D` (plain matrix or [`DissimilarityMatrix`](@ref)).

Negative eigenvalues arising from non-Euclidean dissimilarities are handled by `correction`:
- `:none` (default): retain strictly positive eigenvalues (`λ > 1e-12`).
- `:lingoes`: Lingoes (1971) constant ``c_1 = -\\lambda_{\\min}`` added to squared
  off-diagonal distances ``d_{ij}^* = \\sqrt{d_{ij}^2 + 2 c_1}``, guaranteeing a Euclidean
  representation with zero negative eigenvalues.
- `:cailliez`: Cailliez (1983) constant ``c_2`` added to unsquared off-diagonal distances
  ``d_{ij}^* = d_{ij} + c_2``, computed as the largest real eigenvalue of the ``2n \\times 2n``
  block matrix ``[0\\; 2 G; -I\\; -4 G_1]``.
"""
function fit_pcoa(
        D::Union{AbstractMatrix{<:Real}, DissimilarityMatrix};
        correction::Symbol = :none, n_axes::Union{Nothing, Integer} = nothing
    )
    correction in (:none, :lingoes, :cailliez) ||
        throw(ArgumentError("correction must be :none, :lingoes, or :cailliez; got :$correction"))
    Dm = _as_matrix(D)
    n = size(Dm, 1)
    n >= 2 || throw(OrdinationError(:pcoa, "PCoA requires at least 2 objects, got $n"))
    A = -0.5 .* (Dm .^ 2)
    G = _gower_center(A)
    ef = eigen(Symmetric(G))
    perm = sortperm(ef.values; rev = true)
    vals_raw = ef.values[perm]
    vecs_raw = ef.vectors[:, perm]
    n_neg = count(<(-1.0e-10), vals_raw)
    c_corr = 0.0
    vals = vals_raw
    vecs = vecs_raw
    if correction === :lingoes && n_neg > 0
        c_corr = -minimum(vals_raw)
        D_adj = Matrix{Float64}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            D_adj[i, j] = i == j ? 0.0 : sqrt(Dm[i, j]^2 + 2.0 * c_corr)
        end
        G_adj = _gower_center(-0.5 .* (D_adj .^ 2))
        ef_adj = eigen(Symmetric(G_adj))
        p_adj = sortperm(ef_adj.values; rev = true)
        vals = ef_adj.values[p_adj]
        vecs = ef_adj.vectors[:, p_adj]
    elseif correction === :cailliez && n_neg > 0
        G1 = _gower_center(-0.5 .* Dm)
        B = zeros(Float64, 2n, 2n)
        B[1:n, (n + 1):(2n)] .= 2.0 .* G
        for i in 1:n
            B[n + i, i] = -1.0
        end
        B[(n + 1):(2n), (n + 1):(2n)] .= -4.0 .* G1
        ev_c = eigvals(B)
        c_corr = maximum(real(z) for z in ev_c if abs(imag(z)) < 1.0e-8)
        c_corr = max(0.0, c_corr)
        D_adj = Matrix{Float64}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            D_adj[i, j] = i == j ? 0.0 : Dm[i, j] + c_corr
        end
        G_adj = _gower_center(-0.5 .* (D_adj .^ 2))
        ef_adj = eigen(Symmetric(G_adj))
        p_adj = sortperm(ef_adj.values; rev = true)
        vals = ef_adj.values[p_adj]
        vecs = ef_adj.vectors[:, p_adj]
    end
    pos_idx = findall(>(1.0e-12), vals)
    isempty(pos_idx) &&
        throw(OrdinationError(:pcoa, "dissimilarity matrix has no positive eigenvalues"))
    k = n_axes === nothing ? length(pos_idx) : min(Int(n_axes), length(pos_idx))
    k >= 1 || throw(OrdinationError(:pcoa, "n_axes must be >= 1, got $n_axes"))
    sel = pos_idx[1:k]
    pos_eigs = vals[sel]
    coords = vecs[:, sel] * Diagonal(sqrt.(pos_eigs))
    pos_sum = sum(vals[pos_idx])
    rel = pos_sum > 0.0 ? pos_eigs ./ pos_sum : zeros(Float64, k)
    return PCoAResult(pos_eigs, vals, rel, coords, correction, c_corr, n_neg, n)
end

# ==============================================================================
# 3. Non-metric Multidimensional Scaling (NMDS) — Kruskal Stress-1 + PAV + SMACOF
# ==============================================================================

"""
    NMDSResult

Immutable result of Non-metric Multidimensional Scaling ([`fit_nmds`](@ref)) with
Kruskal's stress-1, isotonic disparities, and principal-axis rotated coordinates.
"""
struct NMDSResult
    coordinates::Matrix{Float64}
    stress::Float64
    converged::Bool
    iterations::Int
    n_starts::Int
    best_start::Int
    n_obs::Int
    dimensions::Int
end

StatsAPI.nobs(r::NMDSResult) = r.n_obs

# Pool Adjacent Violators (PAV) algorithm for non-decreasing isotonic regression (exact L2).
function _pav_isotonic(y::Vector{Float64})
    m = length(y)
    vals = Vector{Float64}(undef, m)
    wts = Vector{Int}(undef, m)
    top = 0
    @inbounds for i in 1:m
        top += 1
        vals[top] = y[i]
        wts[top] = 1
        while top > 1 && vals[top - 1] > vals[top]
            w_new = wts[top - 1] + wts[top]
            vals[top - 1] = (vals[top - 1] * wts[top - 1] + vals[top] * wts[top]) / w_new
            wts[top - 1] = w_new
            top -= 1
        end
    end
    out = Vector{Float64}(undef, m)
    pos = 1
    @inbounds for b in 1:top
        v = vals[b]
        for _ in 1:wts[b]
            out[pos] = v
            pos += 1
        end
    end
    return out
end

function _pairwise_euclidean(X::Matrix{Float64})
    n, k = size(X)
    D = zeros(Float64, n, n)
    @inbounds for j in 1:n, i in (j + 1):n
        s = 0.0
        for d in 1:k
            diff = X[i, d] - X[j, d]
            s += diff * diff
        end
        dist = sqrt(s)
        D[i, j] = dist
        D[j, i] = dist
    end
    return D
end

function _nmds_single_run(
        D_target::Matrix{Float64}, X0::Matrix{Float64},
        pairs_i::Vector{Int}, pairs_j::Vector{Int},
        delta::Vector{Float64}, max_iter::Int, tol::Float64
    )
    n, k = size(X0)
    m = length(delta)
    X = copy(X0)
    # Center and normalize scale
    X .-= mean(X; dims = 1)
    nrm = norm(X)
    nrm > 0.0 && (X ./= nrm)
    prev_stress = Inf
    stress = Inf
    converged = false
    iters = 0
    d_vec = Vector{Float64}(undef, m)
    ord = collect(1:m)
    dhat_mat = zeros(Float64, n, n)
    B = zeros(Float64, n, n)
    for iter in 1:max_iter
        iters = iter
        D_cur = _pairwise_euclidean(X)
        @inbounds for p in 1:m
            d_vec[p] = D_cur[pairs_i[p], pairs_j[p]]
        end
        # Primary approach to ties: order by (delta, d_cur)
        sort!(ord; by = p -> (delta[p], d_vec[p]))
        y_sorted = Float64[d_vec[p] for p in ord]
        dhat_sorted = _pav_isotonic(y_sorted)
        # Compute Kruskal stress-1 and fill symmetric disparity matrix
        num = 0.0
        den = 0.0
        fill!(dhat_mat, 0.0)
        @inbounds for (idx, p) in enumerate(ord)
            dh = max(dhat_sorted[idx], 0.0)
            dv = d_vec[p]
            diff = dv - dh
            num += diff * diff
            den += dv * dv
            ii = pairs_i[p]
            jj = pairs_j[p]
            dhat_mat[ii, jj] = dh
            dhat_mat[jj, ii] = dh
        end
        stress = den > 0.0 ? sqrt(num / den) : 0.0
        if abs(prev_stress - stress) < tol || stress < 1.0e-10
            converged = true
            break
        end
        prev_stress = stress
        # SMACOF Guttman majorisation step: X_new = (1/n) * B(X, dhat) * X
        fill!(B, 0.0)
        @inbounds for j in 1:n, i in (j + 1):n
            dij = D_cur[i, j]
            if dij > 1.0e-12
                val = -dhat_mat[i, j] / dij
                B[i, j] = val
                B[j, i] = val
                B[i, i] -= val
                B[j, j] -= val
            end
        end
        X = (B * X) ./ n
        X .-= mean(X; dims = 1)
        nrm = norm(X)
        nrm > 0.0 && (X ./= nrm)
    end
    # Rotate configuration to principal axes (canonical orientation as in vegan::metaMDS)
    F = svd(X)
    X_rot = F.U[:, 1:k] * Diagonal(F.S[1:k])
    return X_rot, stress, converged, iters
end

"""
    fit_nmds(D; k=2, max_iter=300, n_starts=20, tol=1e-6, seed=1) -> NMDSResult

Perform Non-metric Multidimensional Scaling (Kruskal 1964) minimising Kruskal's stress-1
using Pool Adjacent Violators (PAV) monotonic regression and SMACOF Guttman majorisation.

Start 1 is initialised from classical PCoA; starts `2:n_starts` use seeded
`Random.Xoshiro(seed)` random configurations. The lowest-stress configuration is returned
centred and rotated to its principal axes.
"""
function fit_nmds(
        D::Union{AbstractMatrix{<:Real}, DissimilarityMatrix}; k::Integer = 2,
        max_iter::Integer = 300, n_starts::Integer = 20, tol::Real = 1.0e-6,
        seed::Integer = 1
    )
    Dm = _as_matrix(D)
    n = size(Dm, 1)
    kk = Int(k)
    (1 <= kk < n) ||
        throw(OrdinationError(:nmds, "dimensions k must lie in 1:$(n - 1), got $k"))
    Int(max_iter) >= 1 || throw(ArgumentError("max_iter must be >= 1"))
    Int(n_starts) >= 1 || throw(ArgumentError("n_starts must be >= 1"))
    m = (n * (n - 1)) ÷ 2
    pairs_i = Vector{Int}(undef, m)
    pairs_j = Vector{Int}(undef, m)
    delta = Vector{Float64}(undef, m)
    idx = 0
    @inbounds for j in 1:n, i in (j + 1):n
        idx += 1
        pairs_i[idx] = i
        pairs_j[idx] = j
        delta[idx] = Dm[i, j]
    end
    rng = Xoshiro(Int(seed))
    best_X = zeros(Float64, n, kk)
    best_stress = Inf
    best_conv = false
    best_iter = 0
    best_start = 1
    for s in 1:Int(n_starts)
        X0 = if s == 1
            try
                pc = fit_pcoa(Dm; correction = :none, n_axes = kk)
                if size(pc.coordinates, 2) == kk
                    pc.coordinates
                else
                    hcat(
                        pc.coordinates,
                        randn(rng, n, kk - size(pc.coordinates, 2)) .* 1.0e-2
                    )
                end
            catch
                randn(rng, n, kk)
            end
        else
            randn(rng, n, kk)
        end
        X_run, st, conv, iters = _nmds_single_run(
            Dm, X0, pairs_i, pairs_j, delta,
            Int(max_iter), Float64(tol)
        )
        if st < best_stress
            best_stress = st
            best_X = X_run
            best_conv = conv
            best_iter = iters
            best_start = s
        end
    end
    best_conv ||
        @warn "NMDS best start ($best_start) did not reach tol=$tol within $max_iter iterations (stress=$(round(best_stress; digits = 5)))"
    return NMDSResult(
        best_X, best_stress, best_conv, best_iter, Int(n_starts), best_start,
        n, kk
    )
end

# ==============================================================================
# 4. Redundancy Analysis (RDA)
# ==============================================================================

"""
    RDAResult

Immutable result of Redundancy Analysis ([`fit_rda`](@ref)), matching `vegan::rda` inertia,
Ezekiel adjusted ``R^2``, and pseudo-``F`` permutation test. Implements `StatsAPI.nobs`,
`StatsAPI.r2`, and `StatsAPI.adjr2`.
"""
struct RDAResult
    total_inertia::Float64
    constrained_inertia::Float64
    unconstrained_inertia::Float64
    constrained_eigenvalues::Vector{Float64}
    unconstrained_eigenvalues::Vector{Float64}
    r_squared::Float64
    adj_r_squared::Float64
    pseudo_f::Float64
    p_value::Union{Nothing, Float64}
    n_perm::Int
    df_constrained::Int
    df_residual::Int
    site_scores_lc::Matrix{Float64}
    site_scores_wa::Matrix{Float64}
    species_scores::Matrix{Float64}
    biplot_scores::Matrix{Float64}
    n_obs::Int
end

StatsAPI.nobs(r::RDAResult) = r.n_obs
StatsAPI.r2(r::RDAResult) = r.r_squared
StatsAPI.adjr2(r::RDAResult) = r.adj_r_squared

function _orthonormal_basis(X::Matrix{Float64}; rtol::Float64 = 1.0e-10)
    F = svd(X)
    isempty(F.S) && return Matrix{Float64}(undef, size(X, 1), 0)
    thresh = rtol * max(size(X, 1), size(X, 2)) * F.S[1]
    r = count(>(thresh), F.S)
    return Matrix{Float64}(F.U[:, 1:r])
end

"""
    fit_rda(Y::AbstractMatrix{<:Real}, X::AbstractMatrix{<:Real};
            scale=false, n_perm=0, seed=1) -> RDAResult

Perform Redundancy Analysis (Legendre & Legendre 2012 §11.1) constraining community
response matrix `Y` (`n_sites × n_species`) by environmental predictor matrix `X`
(`n_sites × n_predictors`).

Matches `vegan::rda` total, constrained, and unconstrained inertia, Ezekiel adjusted
``R^2_{\\text{adj}}``, and pseudo-``F`` statistic. When `n_perm > 0`, runs a seeded
(`Random.Xoshiro(seed)`) global permutation test of the constrained axes.
"""
function fit_rda(
        Y::AbstractMatrix{<:Real}, X::AbstractMatrix{<:Real}; scale::Bool = false,
        n_perm::Integer = 0, seed::Integer = 1
    )
    Ym = _check_finite_matrix(Y, :Y)
    Xm = _check_finite_matrix(X, :X)
    n, s = size(Ym)
    size(Xm, 1) == n ||
        throw(
        OrdinationError(
            :rda,
            "Y ($n rows) and X ($(size(Xm, 1)) rows) must have equal site counts"
        )
    )
    n >= 3 || throw(OrdinationError(:rda, "RDA requires at least 3 sites, got $n"))
    Int(n_perm) >= 0 || throw(ArgumentError("n_perm must be >= 0"))
    Yc = Ym .- mean(Ym; dims = 1)
    if scale
        for j in 1:s
            sd = std(view(Ym, :, j); corrected = true)
            sd > 0.0 ||
                throw(OrdinationError(:rda, "response column $j has zero variance"))
            @. Yc[:, j] /= sd
        end
    end
    Xc = Xm .- mean(Xm; dims = 1)
    Q = _orthonormal_basis(Xc)
    df1 = size(Q, 2)
    df1 >= 1 || throw(OrdinationError(:rda, "environmental matrix X has rank 0"))
    df2 = n - 1 - df1
    df2 >= 1 ||
        throw(
        OrdinationError(
            :rda,
            "insufficient residual degrees of freedom (n=$n, rank(X)=$df1)"
        )
    )
    Yhat = Q * (Q' * Yc)
    Yres = Yc .- Yhat
    tot = sum(abs2, Yc) / (n - 1)
    con = sum(abs2, Yhat) / (n - 1)
    unc = sum(abs2, Yres) / (n - 1)
    F_con = svd(Yhat)
    con_eig_all = (F_con.S .^ 2) ./ (n - 1)
    k_con = min(df1, count(>(1.0e-12 * max(tot, 1.0)), con_eig_all))
    k_con = max(k_con, 1)
    con_eig = con_eig_all[1:k_con]
    F_unc = svd(Yres)
    unc_eig_all = (F_unc.S .^ 2) ./ (n - 1)
    unc_eig = filter(>(1.0e-12 * max(tot, 1.0)), unc_eig_all)
    r2_val = tot > 0.0 ? con / tot : 0.0
    adj_r2 = 1.0 - ((n - 1.0) / df2) * (1.0 - r2_val)
    f_obs = unc > 0.0 ? (con / df1) / (unc / df2) : Inf
    # Canonical scores (scaling 1)
    V_con = Matrix{Float64}(F_con.V[:, 1:k_con])
    lc_scores = Yhat * V_con
    wa_scores = Yc * V_con
    sp_scores = V_con * Diagonal(sqrt.(con_eig))
    # Biplot correlations between predictors and LC axes
    p = size(Xc, 2)
    biplot = zeros(Float64, p, k_con)
    for j in 1:p
        xj = view(Xc, :, j)
        nx = norm(xj)
        for a in 1:k_con
            la = view(lc_scores, :, a)
            nl = norm(la)
            biplot[j, a] = (nx > 0.0 && nl > 0.0) ? dot(xj, la) / (nx * nl) : 0.0
        end
    end
    pval = if Int(n_perm) > 0
        rng = Xoshiro(Int(seed))
        np = Int(n_perm)
        ss_tot = sum(abs2, Yc)
        exceed = 0
        perm_idx = collect(1:n)
        for _ in 1:np
            shuffle!(rng, perm_idx)
            Yp = Yc[perm_idx, :]
            ss_con = sum(abs2, Q' * Yp)
            ss_unc = max(ss_tot - ss_con, 0.0)
            f_p = ss_unc > 0.0 ? (ss_con / df1) / (ss_unc / df2) : Inf
            f_p >= f_obs - 1.0e-12 && (exceed += 1)
        end
        (exceed + 1.0) / (np + 1.0)
    else
        nothing
    end
    return RDAResult(
        tot, con, unc, con_eig, unc_eig, r2_val, adj_r2, f_obs, pval,
        Int(n_perm), df1, df2, lc_scores, wa_scores, sp_scores, biplot, n
    )
end

# ==============================================================================
# 5. Canonical Correspondence Analysis (CCA)
# ==============================================================================

"""
    CCAResult

Immutable result of Canonical Correspondence Analysis ([`fit_cca`](@ref)), matching
ter Braak (1986) and `vegan::cca` weighted-averaging chi-square inertia and eigenvalues.
Implements `StatsAPI.nobs` and `StatsAPI.r2`.
"""
struct CCAResult
    total_inertia::Float64
    constrained_inertia::Float64
    unconstrained_inertia::Float64
    constrained_eigenvalues::Vector{Float64}
    unconstrained_eigenvalues::Vector{Float64}
    proportion_constrained::Float64
    pseudo_f::Float64
    p_value::Union{Nothing, Float64}
    n_perm::Int
    df_constrained::Int
    df_residual::Int
    site_scores_lc::Matrix{Float64}
    site_scores_wa::Matrix{Float64}
    species_scores::Matrix{Float64}
    biplot_scores::Matrix{Float64}
    n_obs::Int
end

StatsAPI.nobs(r::CCAResult) = r.n_obs
StatsAPI.r2(r::CCAResult) = r.proportion_constrained

"""
    fit_cca(Y::AbstractMatrix{<:Real}, X::AbstractMatrix{<:Real};
            n_perm=0, seed=1) -> CCAResult

Perform Canonical Correspondence Analysis (ter Braak 1986; Legendre & Legendre 2012 §11.2)
on a nonnegative site × species abundance matrix `Y` constrained by environmental matrix `X`.

Matches `vegan::cca` total chi-square inertia, constrained and unconstrained eigenvalues,
and global pseudo-``F`` statistic.
"""
function fit_cca(
        Y::AbstractMatrix{<:Real}, X::AbstractMatrix{<:Real}; n_perm::Integer = 0,
        seed::Integer = 1
    )
    Ym = _check_abundance_matrix(Y, :Y)
    Xm = _check_finite_matrix(X, :X)
    n, s = size(Ym)
    size(Xm, 1) == n ||
        throw(
        OrdinationError(
            :cca,
            "Y ($n rows) and X ($(size(Xm, 1)) rows) must have equal site counts"
        )
    )
    n >= 3 || throw(OrdinationError(:cca, "CCA requires at least 3 sites, got $n"))
    Int(n_perm) >= 0 || throw(ArgumentError("n_perm must be >= 0"))
    tot_y = sum(Ym)
    tot_y > 0.0 ||
        throw(OrdinationError(:cca, "community matrix Y has zero total abundance"))
    row_s = vec(sum(Ym; dims = 2))
    col_s = vec(sum(Ym; dims = 1))
    all(>(0.0), row_s) ||
        throw(OrdinationError(:cca, "all sites in Y must have positive total abundance"))
    all(>(0.0), col_s) ||
        throw(OrdinationError(:cca, "all species in Y must have positive total abundance"))
    P = Ym ./ tot_y
    r = row_s ./ tot_y
    c = col_s ./ tot_y
    sqrt_r = sqrt.(r)
    sqrt_c = sqrt.(c)
    Qbar = Matrix{Float64}(undef, n, s)
    @inbounds for j in 1:s, i in 1:n
        Qbar[i, j] = (P[i, j] - r[i] * c[j]) / (sqrt_r[i] * sqrt_c[j])
    end
    # Weighted-centred environmental matrix
    p = size(Xm, 2)
    x_wmean = vec(r' * Xm)
    Xc = Xm .- x_wmean'
    Xw = Diagonal(sqrt_r) * Xc
    Ux = _orthonormal_basis(Xw)
    df1 = size(Ux, 2)
    df1 >= 1 || throw(OrdinationError(:cca, "weighted environmental matrix X has rank 0"))
    df2 = n - 1 - df1
    df2 >= 1 ||
        throw(
        OrdinationError(
            :cca,
            "insufficient residual degrees of freedom (n=$n, rank(X)=$df1)"
        )
    )
    Qhat = Ux * (Ux' * Qbar)
    Qres = Qbar .- Qhat
    tot = sum(abs2, Qbar)
    con = sum(abs2, Qhat)
    unc = sum(abs2, Qres)
    F_con = svd(Qhat)
    con_eig_all = F_con.S .^ 2
    k_con = min(df1, count(>(1.0e-12 * max(tot, 1.0)), con_eig_all))
    k_con = max(k_con, 1)
    con_eig = con_eig_all[1:k_con]
    F_unc = svd(Qres)
    unc_eig = filter(>(1.0e-12 * max(tot, 1.0)), F_unc.S .^ 2)
    prop = tot > 0.0 ? con / tot : 0.0
    f_obs = unc > 0.0 ? (con / df1) / (unc / df2) : Inf
    # Site LC, site WA, and species scores (ter Braak 1986 scaling 1)
    U_con = Matrix{Float64}(F_con.U[:, 1:k_con])
    V_con = Matrix{Float64}(F_con.V[:, 1:k_con])
    lc_scores = Diagonal(1.0 ./ sqrt_r) * U_con
    sp_scores = Diagonal(1.0 ./ sqrt_c) * V_con * Diagonal(sqrt.(con_eig))
    wa_scores = Diagonal(1.0 ./ sqrt_r) * (Qbar * V_con) * Diagonal(1.0 ./ sqrt.(con_eig))
    biplot = zeros(Float64, p, k_con)
    for j in 1:p
        xwj = view(Xw, :, j)
        nx = norm(xwj)
        for a in 1:k_con
            ua = view(U_con, :, a)
            nu = norm(ua)
            biplot[j, a] = (nx > 0.0 && nu > 0.0) ? dot(xwj, ua) / (nx * nu) : 0.0
        end
    end
    pval = if Int(n_perm) > 0
        rng = Xoshiro(Int(seed))
        np = Int(n_perm)
        exceed = 0
        perm_idx = collect(1:n)
        for _ in 1:np
            shuffle!(rng, perm_idx)
            Xp = Xm[perm_idx, :]
            xpw = Diagonal(sqrt_r) * (Xp .- vec(r' * Xp)')
            Uxp = _orthonormal_basis(xpw)
            ss_con = sum(abs2, Uxp' * Qbar)
            ss_unc = max(tot - ss_con, 0.0)
            f_p = ss_unc > 0.0 ? (ss_con / df1) / (ss_unc / df2) : Inf
            f_p >= f_obs - 1.0e-12 && (exceed += 1)
        end
        (exceed + 1.0) / (np + 1.0)
    else
        nothing
    end
    return CCAResult(
        tot, con, unc, con_eig, unc_eig, prop, f_obs, pval, Int(n_perm), df1,
        df2, lc_scores, wa_scores, sp_scores, biplot, n
    )
end

# ==============================================================================
# 6. PERMANOVA (Anderson 2001 / McArdle & Anderson 2001 / vegan::adonis2)
# ==============================================================================

"""
    PermanovaResult

Immutable result of Permutational Multivariate Analysis of Variance ([`permanova`](@ref);
Anderson 2001, *Austral Ecology* 26:32–46), matching `vegan::adonis2` sums of squares,
``R^2``, pseudo-``F``, and permutation ``p``-value. Implements `Tables.jl` row access and
`StatsAPI.r2`.
"""
struct PermanovaResult
    df_model::Int
    df_residual::Int
    df_total::Int
    ss_model::Float64
    ss_residual::Float64
    ss_total::Float64
    r_squared::Float64
    pseudo_f::Float64
    p_value::Float64
    n_perm::Int
    n_obs::Int
end

StatsAPI.nobs(r::PermanovaResult) = r.n_obs
StatsAPI.r2(r::PermanovaResult) = r.r_squared

function _design_from_groups(groups::AbstractVector)
    n = length(groups)
    lvls = unique(groups)
    g = length(lvls)
    g >= 2 ||
        throw(OrdinationError(:permanova, "PERMANOVA requires at least 2 distinct groups"))
    X = zeros(Float64, n, g - 1)
    for (i, grp) in enumerate(groups)
        idx = findfirst(==(grp), lvls)
        if idx < g
            X[i, idx] = 1.0
        end
    end
    return X
end

"""
    permanova(D, groups_or_X; n_perm=999, seed=1) -> PermanovaResult

Perform Permutational Multivariate Analysis of Variance (Anderson 2001; McArdle & Anderson
2001) on a pairwise dissimilarity matrix `D` (`Matrix` or [`DissimilarityMatrix`](@ref))
against either a grouping vector `groups` (one-way factor) or a continuous/numeric design
matrix `X` (`n_obs × p`).

Uses exact Gower double-centring ``G = -\\frac{1}{2} H D^{\\circ 2} H`` and seeded
`Random.Xoshiro(seed)` permutations, matching `vegan::adonis2` ``SS``, ``R^2``, and
pseudo-``F`` identically.
"""
function permanova(
        D::Union{AbstractMatrix{<:Real}, DissimilarityMatrix},
        groups_or_X::Union{AbstractVector, AbstractMatrix{<:Real}};
        n_perm::Integer = 999, seed::Integer = 1
    )
    Dm = _as_matrix(D)
    n = size(Dm, 1)
    Int(n_perm) >= 0 || throw(ArgumentError("n_perm must be >= 0"))
    Xm = if groups_or_X isa AbstractVector
        length(groups_or_X) == n ||
            throw(
            OrdinationError(
                :permanova,
                "groups length ($(length(groups_or_X))) must match D size ($n)"
            )
        )
        _design_from_groups(groups_or_X)
    else
        M = _check_finite_matrix(groups_or_X, :X)
        size(M, 1) == n ||
            throw(
            OrdinationError(
                :permanova,
                "design matrix rows ($(size(M, 1))) must match D size ($n)"
            )
        )
        M
    end
    Xc = Xm .- mean(Xm; dims = 1)
    Q = _orthonormal_basis(Xc)
    df1 = size(Q, 2)
    df1 >= 1 || throw(OrdinationError(:permanova, "predictor matrix has rank 0"))
    df2 = n - 1 - df1
    df2 >= 1 ||
        throw(
        OrdinationError(
            :permanova,
            "insufficient residual degrees of freedom (n=$n, df_model=$df1)"
        )
    )
    G = _gower_center(-0.5 .* (Dm .^ 2))
    ss_tot = tr(G)
    ss_mod = tr(Q' * G * Q)
    ss_res = ss_tot - ss_mod
    r2_val = ss_tot > 0.0 ? ss_mod / ss_tot : 0.0
    f_obs = ss_res > 0.0 ? (ss_mod / df1) / (ss_res / df2) : Inf
    np = Int(n_perm)
    pval = if np == 0
        NaN
    else
        rng = Xoshiro(Int(seed))
        exceed = 0
        perm_idx = collect(1:n)
        GQ = similar(Q)
        for _ in 1:np
            shuffle!(rng, perm_idx)
            Qp = Q[perm_idx, :]
            mul!(GQ, G, Qp)
            ss_m = dot(Qp, GQ)
            ss_r = ss_tot - ss_m
            f_p = ss_r > 0.0 ? (ss_m / df1) / (ss_r / df2) : Inf
            f_p >= f_obs - 1.0e-12 && (exceed += 1)
        end
        (exceed + 1.0) / (np + 1.0)
    end
    return PermanovaResult(
        df1, df2, n - 1, ss_mod, ss_res, ss_tot, r2_val, f_obs, pval,
        np, n
    )
end

# Functional diversity: Gower dissimilarity (mixed traits + missing values),
# exact pure-Julia 1D/2D/3D/4D+ convex hull volume, Prim MST functional evenness,
# Villéger et al. (2008) & Laliberté & Legendre (2010) FRic/FEve/FDiv/FDis,
# Rao's quadratic entropy, and Chao et al. (2019) functional Hill numbers.

# ==============================================================================
# 1. Gower (1971) & Podani (1999) Dissimilarity for Mixed Traits + Missing Values
# ==============================================================================

function _extract_trait_columns(traits)
    if traits isa AbstractMatrix
        n, p = size(traits)
        (n >= 1 && p >= 1) ||
            throw(
            CommunityDomainError(
                :traits, size(traits),
                "trait matrix must be non-empty"
            )
        )
        cols = Vector{Vector{Any}}(undef, p)
        names = Symbol[Symbol("trait_", j) for j in 1:p]
        for j in 1:p
            cols[j] = Any[traits[i, j] for i in 1:n]
        end
        return cols, names, n
    elseif traits isa NamedTuple
        names = Symbol[Symbol(k) for k in keys(traits)]
        isempty(names) &&
            throw(CommunityDomainError(:traits, traits, "trait table has no columns"))
        n = length(first(traits))
        n >= 1 || throw(CommunityDomainError(:traits, n, "trait table has 0 rows"))
        cols = Vector{Vector{Any}}(undef, length(names))
        for (j, k) in enumerate(keys(traits))
            col = getfield(traits, k)
            length(col) == n ||
                throw(ArgumentError("all trait columns must have equal length ($n)"))
            cols[j] = Any[v for v in col]
        end
        return cols, names, n
    elseif Tables.istable(traits)
        ct = Tables.columntable(traits)
        return _extract_trait_columns(ct)
    else
        throw(ArgumentError("traits must be a Matrix, NamedTuple of columns, or Tables.jl table"))
    end
end

@inline function _is_missing_val(v)
    return v === missing || v === nothing || (v isa AbstractFloat && isnan(v))
end

function _infer_trait_type(col::Vector{Any})
    nonmiss = filter(!_is_missing_val, col)
    isempty(nonmiss) && return :continuous
    if all(v -> v isa Bool, nonmiss)
        return :binary
    elseif all(v -> v isa Real, nonmiss)
        return :continuous
    else
        return :categorical
    end
end

"""
    gower_distance(traits; weights=nothing, trait_types=nothing,
                   labels=nothing) -> DissimilarityMatrix

Compute Gower's (1971) general dissimilarity coefficient supporting continuous, symmetric
binary, asymmetric binary, categorical, and Podani (1999) ordinal traits with missing
values (`missing` or `NaN`), matching `FD::gowdis`.

`traits` may be a species × trait matrix, a `NamedTuple` of trait vectors, or any
`Tables.jl` table. `trait_types` optionally specifies a vector of symbols per column from
`(:continuous, :binary, :asymmetric_binary, :categorical, :ordinal)`.
"""
function gower_distance(
        traits; weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        trait_types::Union{Nothing, AbstractVector{Symbol}} = nothing,
        labels = nothing
    )
    cols, _, n = _extract_trait_columns(traits)
    p = length(cols)
    lbls = _clean_labels(labels, n, "sp_")
    w = if weights === nothing
        ones(Float64, p)
    else
        length(weights) == p ||
            throw(ArgumentError("weights length ($(length(weights))) must match $p traits"))
        wv = _check_nonneg_vector(weights, :weights)
        sum(wv) > 0.0 ||
            throw(CommunityDomainError(:weights, wv, "weights must have positive sum"))
        wv
    end
    types = if trait_types === nothing
        Symbol[_infer_trait_type(c) for c in cols]
    else
        length(trait_types) == p ||
            throw(ArgumentError("trait_types length must match $p traits"))
        valid_t = (:continuous, :binary, :asymmetric_binary, :categorical, :ordinal)
        for t in trait_types
            t in valid_t ||
                throw(ArgumentError("trait type must be one of $valid_t; got :$t"))
        end
        Symbol[t for t in trait_types]
    end
    # Precompute continuous ranges and Podani ordinal ranks
    ranges = ones(Float64, p)
    ord_ranks = Vector{Vector{Float64}}(undef, p)
    ord_t_counts = Vector{Vector{Float64}}(undef, p)
    ord_tmin = zeros(Float64, p)
    ord_tmax = zeros(Float64, p)
    ord_rmin = zeros(Float64, p)
    ord_rmax = zeros(Float64, p)
    for k in 1:p
        ord_ranks[k] = Float64[]
        ord_t_counts[k] = Float64[]
        if types[k] === :continuous
            vals = Float64[Float64(v) for v in cols[k] if !_is_missing_val(v)]
            ranges[k] = isempty(vals) ? 0.0 : (maximum(vals) - minimum(vals))
        elseif types[k] === :ordinal
            idx_nm = findall(!_is_missing_val, cols[k])
            vals = Float64[Float64(cols[k][i]) for i in idx_nm]
            rk = fill(NaN, n)
            tc = fill(0.0, n)
            if !isempty(vals)
                r_sub = tiedrank(vals)
                for (pos, i) in enumerate(idx_nm)
                    rk[i] = r_sub[pos]
                end
                for i in idx_nm
                    tc[i] = Float64(count(==(rk[i]), r_sub))
                end
                rmin = minimum(r_sub)
                rmax = maximum(r_sub)
                ord_rmin[k] = rmin
                ord_rmax[k] = rmax
                ord_tmin[k] = Float64(count(==(rmin), r_sub))
                ord_tmax[k] = Float64(count(==(rmax), r_sub))
            end
            ord_ranks[k] = rk
            ord_t_counts[k] = tc
        end
    end
    D = zeros(Float64, n, n)
    for j in 1:n, i in (j + 1):n
        num = 0.0
        den = 0.0
        for k in 1:p
            wk = w[k]
            wk == 0.0 && continue
            vi = cols[k][i]
            vj = cols[k][j]
            (_is_missing_val(vi) || _is_missing_val(vj)) && continue
            tk = types[k]
            if tk === :continuous
                rk = ranges[k]
                if rk > 0.0
                    sij = 1.0 - abs(Float64(vi) - Float64(vj)) / rk
                    num += wk * sij
                    den += wk
                else
                    # Constant trait: identical pair (matches FD::gowdis)
                    num += wk
                    den += wk
                end
            elseif tk === :binary
                bi = vi isa Bool ? vi : (Float64(vi) != 0.0)
                bj = vj isa Bool ? vj : (Float64(vj) != 0.0)
                num += wk * (bi == bj ? 1.0 : 0.0)
                den += wk
            elseif tk === :asymmetric_binary
                bi = vi isa Bool ? vi : (Float64(vi) != 0.0)
                bj = vj isa Bool ? vj : (Float64(vj) != 0.0)
                if bi || bj
                    num += wk * (bi == bj ? 1.0 : 0.0)
                    den += wk
                end
            elseif tk === :categorical
                num += wk * (vi == vj ? 1.0 : 0.0)
                den += wk
            else # :ordinal (Podani 1999)
                ri = ord_ranks[k][i]
                rj = ord_ranks[k][j]
                if ri == rj
                    num += wk
                    den += wk
                else
                    denom_o = (ord_rmax[k] - ord_rmin[k]) -
                        0.5 * (ord_tmax[k] - 1.0) - 0.5 * (ord_tmin[k] - 1.0)
                    if denom_o > 0.0
                        ti = ord_t_counts[k][i]
                        tj = ord_t_counts[k][j]
                        dij = (abs(ri - rj) - 0.5 * (ti - 1.0) - 0.5 * (tj - 1.0)) /
                            denom_o
                        num += wk * clamp(1.0 - dij, 0.0, 1.0)
                    else
                        num += wk
                    end
                    den += wk
                end
            end
        end
        d = den > 0.0 ? clamp(1.0 - num / den, 0.0, 1.0) : NaN
        D[i, j] = d
        D[j, i] = d
    end
    return DissimilarityMatrix(D, lbls, :gower)
end

# ==============================================================================
# 2. Exact Pure-Julia d-Dimensional Convex Hull (1D, 2D Andrew, 3D/4D+ Quickhull)
# ==============================================================================

struct _HullFacet
    verts::Vector{Int}
    normal::Vector{Float64}
    offset::Float64
end

function _make_facet(pts::Matrix{Float64}, verts::Vector{Int}, interior::Vector{Float64})
    d = size(pts, 2)
    E = Matrix{Float64}(undef, d - 1, d)
    v1 = verts[1]
    @inbounds for r in 1:(d - 1)
        vr = verts[r + 1]
        for c in 1:d
            E[r, c] = pts[vr, c] - pts[v1, c]
        end
    end
    F = svd(E; full = true)
    # Last column of V spans the exact 1D nullspace orthogonal to all d - 1 edge vectors
    nrm = Vector{Float64}(F.V[:, d])
    b = -sum(nrm[c] * pts[v1, c] for c in 1:d)
    # Orient outward: dot(nrm, interior) + b < 0
    if sum(nrm[c] * interior[c] for c in 1:d) + b > 0.0
        nrm .= -nrm
        b = -b
    end
    return _HullFacet(verts, nrm, b)
end

function _convex_hull_2d(pts::Matrix{Float64})
    n = size(pts, 1)
    idx = sort(1:n; by = i -> (pts[i, 1], pts[i, 2]))
    # Remove near-duplicates
    uniq = Int[idx[1]]
    for k in 2:n
        i = idx[k]
        p = uniq[end]
        if hypot(pts[i, 1] - pts[p, 1], pts[i, 2] - pts[p, 2]) > 1.0e-12
            push!(uniq, i)
        end
    end
    length(uniq) < 3 && return 0.0, uniq
    lower = Int[]
    for i in uniq
        while length(lower) >= 2
            a = lower[end - 1]
            b = lower[end]
            cross2 = (pts[b, 1] - pts[a, 1]) * (pts[i, 2] - pts[a, 2]) -
                (pts[b, 2] - pts[a, 2]) * (pts[i, 1] - pts[a, 1])
            cross2 <= 1.0e-12 ? pop!(lower) : break
        end
        push!(lower, i)
    end
    upper = Int[]
    for i in reverse(uniq)
        while length(upper) >= 2
            a = upper[end - 1]
            b = upper[end]
            cross2 = (pts[b, 1] - pts[a, 1]) * (pts[i, 2] - pts[a, 2]) -
                (pts[b, 2] - pts[a, 2]) * (pts[i, 1] - pts[a, 1])
            cross2 <= 1.0e-12 ? pop!(upper) : break
        end
        push!(upper, i)
    end
    pop!(lower)
    pop!(upper)
    hull = vcat(lower, upper)
    m = length(hull)
    m < 3 && return 0.0, hull
    area2 = 0.0
    @inbounds for k in 1:m
        i1 = hull[k]
        i2 = hull[k == m ? 1 : k + 1]
        area2 += pts[i1, 1] * pts[i2, 2] - pts[i2, 1] * pts[i1, 2]
    end
    return 0.5 * abs(area2), hull
end

function _convex_hull_nd(pts::Matrix{Float64})
    n, d = size(pts)
    n <= d && return 0.0, collect(1:n)
    # 1. Select well-conditioned initial d-simplex maximizing orthogonal height
    v0 = argmin([pts[i, 1] for i in 1:n])
    simplex = Int[v0]
    basis = Matrix{Float64}(undef, d, 0)
    origin = vec(pts[v0, :])
    for _ in 1:d
        best_i = 0
        best_dist = -1.0
        for i in 1:n
            i in simplex && continue
            vec_i = vec(pts[i, :]) .- origin
            # Project out existing orthonormal basis
            for b in axes(basis, 2)
                col = view(basis, :, b)
                vec_i .-= dot(vec_i, col) .* col
            end
            dist = norm(vec_i)
            if dist > best_dist
                best_dist = dist
                best_i = i
            end
        end
        (best_i == 0 || best_dist <= 1.0e-11) && return 0.0, Int[]
        push!(simplex, best_i)
        vec_new = vec(pts[best_i, :]) .- origin
        for b in axes(basis, 2)
            col = view(basis, :, b)
            vec_new .-= dot(vec_new, col) .* col
        end
        vec_new ./= norm(vec_new)
        basis = hcat(basis, vec_new)
    end
    # Interior centroid of initial simplex
    interior = zeros(Float64, d)
    for v in simplex, c in 1:d
        interior[c] += pts[v, c] / (d + 1)
    end
    # Initial d + 1 oriented facets
    facets = _HullFacet[]
    for skip in 1:(d + 1)
        fverts = Int[simplex[k] for k in 1:(d + 1) if k != skip]
        sort!(fverts)
        push!(facets, _make_facet(pts, fverts, interior))
    end
    # Order remaining points farthest from centroid first for numerical stability
    rem = Int[i for i in 1:n if !(i in simplex)]
    sort!(rem; by = i -> norm(vec(pts[i, :]) .- interior), rev = true)
    # Beneath-beyond incremental insertion
    for p in rem
        visible_idx = Int[]
        for (fi, f) in enumerate(facets)
            val = f.offset
            @inbounds for c in 1:d
                val += f.normal[c] * pts[p, c]
            end
            val > 1.0e-11 && push!(visible_idx, fi)
        end
        isempty(visible_idx) && continue
        # Count (d - 1)-ridges across visible facets; horizon ridges appear once
        ridge_counts = Dict{Vector{Int}, Int}()
        for fi in visible_idx
            fv = facets[fi].verts
            for skip in 1:d
                ridge = Int[fv[k] for k in 1:d if k != skip]
                ridge_counts[ridge] = get(ridge_counts, ridge, 0) + 1
            end
        end
        # Delete visible facets (in reverse index order)
        for fi in reverse(visible_idx)
            deleteat!(facets, fi)
        end
        # Build new cone facets from horizon ridges to p
        for (ridge, cnt) in ridge_counts
            cnt == 1 || continue
            nv = sort!(vcat(ridge, p))
            push!(facets, _make_facet(pts, nv, interior))
        end
    end
    # Exact volume = sum_{facets} |det(V_F - interior)| / d!
    vol = 0.0
    M = Matrix{Float64}(undef, d, d)
    inv_dfact = 1.0 / Float64(factorial(d))
    vert_set = Set{Int}()
    for f in facets
        for (j, v) in enumerate(f.verts)
            push!(vert_set, v)
            @inbounds for c in 1:d
                M[c, j] = pts[v, c] - interior[c]
            end
        end
        vol += abs(det(M)) * inv_dfact
    end
    return vol, sort!(collect(vert_set))
end

"""
    convex_hull_volume(points::AbstractMatrix{<:Real}) -> NamedTuple

Compute the exact convex-hull measure (1D length, 2D area via Andrew's monotone chain,
or ``d \\ge 3`` hypervolume via exact pure-Julia beneath–beyond Quickhull simplicial
triangulation) and extreme vertex indices of an `n × d` point matrix `points`.

Returns `(; volume::Float64, vertices::Vector{Int})`.
"""
function convex_hull_volume(points::AbstractMatrix{<:Real})
    P = _check_finite_matrix(points, :points)
    n, d = size(P)
    if d == 1
        lo_i = argmin(view(P, :, 1))
        hi_i = argmax(view(P, :, 1))
        vol = P[hi_i, 1] - P[lo_i, 1]
        verts = lo_i == hi_i ? Int[lo_i] : sort!(Int[lo_i, hi_i])
        return (; volume = vol, vertices = verts)
    elseif d == 2
        vol, verts = _convex_hull_2d(P)
        return (; volume = vol, vertices = verts)
    else
        vol, verts = _convex_hull_nd(P)
        return (; volume = vol, vertices = verts)
    end
end

# ==============================================================================
# 3. Prim's Minimum Spanning Tree (for FEve)
# ==============================================================================

function _prim_mst(D::Matrix{Float64})
    n = size(D, 1)
    in_tree = falses(n)
    min_edge = fill(Inf, n)
    parent = zeros(Int, n)
    in_tree[1] = true
    for j in 2:n
        min_edge[j] = D[1, j]
        parent[j] = 1
    end
    edges = Tuple{Int, Int, Float64}[]
    sizehint!(edges, n - 1)
    for _ in 1:(n - 1)
        u = 0
        best = Inf
        @inbounds for j in 1:n
            if !in_tree[j] && min_edge[j] < best
                best = min_edge[j]
                u = j
            end
        end
        u == 0 && break
        in_tree[u] = true
        push!(edges, (parent[u], u, best))
        @inbounds for j in 1:n
            if !in_tree[j] && D[u, j] < min_edge[j]
                min_edge[j] = D[u, j]
                parent[j] = u
            end
        end
    end
    return edges
end

# ==============================================================================
# 4. Rao's Quadratic Entropy & Chao et al. (2019) Functional Hill Numbers
# ==============================================================================

"""
    rao_q(abundances::AbstractVector{<:Real}, D; convention=:linear) -> Float64
    rao_q(comm::AbstractMatrix{<:Real}, D; convention=:linear) -> Vector{Float64}

Compute Rao's (1982) quadratic entropy for species abundances and pairwise species
dissimilarity matrix `D` (`Matrix` or [`DissimilarityMatrix`](@ref)):

- `convention = :linear` (default, Botta-Dukát 2005): ``Q = \\sum_{i,j} p_i p_j d_{ij}``.
- `convention = :half_squared` (`ade4::divc` / `FD::dbFD` Euclidean trait convention):
  ``Q = \\frac{1}{2} \\sum_{i,j} p_i p_j d_{ij}^2``.
"""
function rao_q(
        abundances::AbstractVector{<:Real},
        D::Union{AbstractMatrix{<:Real}, DissimilarityMatrix};
        convention::Symbol = :linear
    )
    convention in (:linear, :half_squared) ||
        throw(ArgumentError("convention must be :linear or :half_squared; got :$convention"))
    x = _check_nonneg_vector(abundances, :abundances)
    Dm = _as_matrix(D)
    n = length(x)
    size(Dm, 1) == n ||
        throw(CommunityDomainError(:D, size(Dm), "D must have size ($n, $n)"))
    tot = sum(x)
    tot == 0.0 && return 0.0
    p = x ./ tot
    acc = 0.0
    if convention === :linear
        @inbounds for j in 1:n
            pj = p[j]
            pj == 0.0 && continue
            for i in 1:n
                pi = p[i]
                pi == 0.0 && continue
                acc += pi * pj * Dm[i, j]
            end
        end
        return acc
    else
        @inbounds for j in 1:n
            pj = p[j]
            pj == 0.0 && continue
            for i in 1:n
                pi = p[i]
                pi == 0.0 && continue
                d = Dm[i, j]
                acc += pi * pj * d * d
            end
        end
        return 0.5 * acc
    end
end

function rao_q(
        comm::AbstractMatrix{<:Real},
        D::Union{AbstractMatrix{<:Real}, DissimilarityMatrix};
        convention::Symbol = :linear
    )
    M = _check_abundance_matrix(comm, :comm)
    Dm = _as_matrix(D)
    return Float64[rao_q(view(M, i, :), Dm; convention) for i in axes(M, 1)]
end

"""
    functional_hill_number(abundances::AbstractVector{<:Real}, D, q::Real=1.0;
                           tau=nothing) -> Float64
    functional_hill_number(comm::AbstractMatrix{<:Real}, D, q::Real=1.0;
                           tau=nothing) -> Vector{Float64}

Compute the Chao et al. (2019, *Ecological Monographs* 89:e01343) threshold-based
functional Hill number ``{}^q FD(\\tau)``, equal to the effective number of equally abundant
and functionally distinct species groups at distance threshold `tau` (default: abundance-
weighted mean pairwise distance ``Q = \\sum_{i,j} p_i p_j d_{ij}``).

Algebraically, ``{}^q FD(\\tau) = {}^q D^{Z(\\tau)}(p)`` under the Leinster–Cobbold linear
similarity kernel ``Z_{ij}(\\tau) = \\max(0, 1 - d_{ij} / \\tau)``.
"""
function functional_hill_number(
        abundances::AbstractVector{<:Real},
        D::Union{AbstractMatrix{<:Real}, DissimilarityMatrix},
        q::Real = 1.0; tau::Union{Nothing, Real} = nothing
    )
    x = _check_nonneg_vector(abundances, :abundances)
    Dm = _as_matrix(D)
    _check_order_q(q)
    length(x) == size(Dm, 1) ||
        throw(
        CommunityDomainError(
            :D, size(Dm),
            "D must match species count ($(length(x)))"
        )
    )
    tot = sum(x)
    tot == 0.0 && return 0.0
    t_val = if tau === nothing
        rao_q(x, Dm; convention = :linear)
    else
        tf = Float64(tau)
        (isfinite(tf) && tf >= 0.0) ||
            throw(CommunityDomainError(:tau, tau, "tau must be finite and >= 0"))
        tf
    end
    t_val <= 1.0e-15 && return 1.0
    Z = similarity_from_distance(Dm; scale = t_val, transform = :linear)
    return leinster_cobbold_diversity(x, Z, q)
end

function functional_hill_number(
        comm::AbstractMatrix{<:Real},
        D::Union{AbstractMatrix{<:Real}, DissimilarityMatrix},
        q::Real = 1.0; tau::Union{Nothing, Real} = nothing
    )
    M = _check_abundance_matrix(comm, :comm)
    Dm = _as_matrix(D)
    return Float64[functional_hill_number(view(M, i, :), Dm, q; tau) for i in axes(M, 1)]
end

# ==============================================================================
# 5. Villéger et al. (2008) & Laliberté & Legendre (2010) Functional Diversity
# ==============================================================================

"""
    FunctionalDiversityResult

Immutable per-site functional diversity summary (Villéger et al. 2008, *Ecology*
89:2290–2301; Laliberté & Legendre 2010, *Ecology* 91:299–305). Implements `Tables.jl`
row access.

Fields:
- `labels::Vector{Symbol}`: site names.
- `richness::Vector{Int}`: species richness per site.
- `fric::Vector{Float64}`: Functional Richness (convex-hull measure in trait space).
- `feve::Vector{Float64}`: Functional Evenness (Prim MST evenness).
- `fdiv::Vector{Float64}`: Functional Divergence around hull-vertex centroid.
- `fdis::Vector{Float64}`: Functional Dispersion around abundance-weighted centroid.
- `rao_q::Vector{Float64}`: Rao's quadratic entropy per site.
- `cwm::Union{Nothing,Matrix{Float64}}`: Community-Weighted Means (`n_sites × n_traits`)
  when a numeric trait matrix is provided.
- `n_axes::Int`: dimensionality of trait coordinates used for convex hull & MST.
- `rao_convention::Symbol`: `:linear` or `:half_squared`.
"""
struct FunctionalDiversityResult
    labels::Vector{Symbol}
    richness::Vector{Int}
    fric::Vector{Float64}
    feve::Vector{Float64}
    fdiv::Vector{Float64}
    fdis::Vector{Float64}
    rao_q::Vector{Float64}
    cwm::Union{Nothing, Matrix{Float64}}
    n_axes::Int
    rao_convention::Symbol
end

"""
    functional_diversity(comm::AbstractMatrix{<:Real}, traits_or_dist;
                         stand=true, stand_fric=false, pcoa_axes=nothing,
                         correction=:lingoes, rao_convention=:linear,
                         labels=nothing) -> FunctionalDiversityResult

Compute multidimensional functional diversity indices (`FRic`, `FEve`, `FDiv`, `FDis`,
`rao_q`, and Community-Weighted Means `cwm`) for a site × species community matrix `comm`.

`traits_or_dist` may be either:
- a numeric species × trait matrix (`AbstractMatrix{<:Real}`), optionally standardised to
  zero mean and unit sample SD when `stand = true` (matching `FD::dbFD`); or
- a species × species [`DissimilarityMatrix`](@ref) (for example from [`gower_distance`](@ref)),
  embedded into Euclidean trait space via [`fit_pcoa`](@ref) with negative-eigenvalue
  `correction` (`:lingoes`, `:cailliez`, or `:none`).

Set `rao_convention = :half_squared` to match `FD::dbFD`'s `ade4::divc` convention
(``\\frac{1}{2}\\sum p_i p_j d_{ij}^2``), or leave the default `:linear`
(``\\sum p_i p_j d_{ij}``).
"""
function functional_diversity(
        comm::AbstractMatrix{<:Real}, traits_or_dist;
        stand::Bool = true, stand_fric::Bool = false,
        pcoa_axes::Union{Nothing, Integer} = nothing,
        correction::Symbol = :lingoes,
        rao_convention::Symbol = :linear, labels = nothing
    )
    M = _check_abundance_matrix(comm, :comm)
    N, S = size(M)
    lbls = _clean_labels(labels, N, "site_")
    coords, D_sp, cwm_mat = if traits_or_dist isa DissimilarityMatrix
        Dm = traits_or_dist.values
        size(Dm, 1) == S ||
            throw(
            CommunityDomainError(
                :traits_or_dist, size(Dm),
                "dissimilarity matrix must have size ($S, $S)"
            )
        )
        pc = fit_pcoa(Dm; correction, n_axes = pcoa_axes)
        (pc.coordinates, Dm, nothing)
    elseif traits_or_dist isa AbstractMatrix{<:Real}
        T = _check_finite_matrix(traits_or_dist, :traits)
        size(T, 1) == S ||
            throw(
            CommunityDomainError(
                :traits, size(T),
                "trait matrix rows ($(size(T, 1))) must match species count ($S)"
            )
        )
        T_use = copy(T)
        if stand
            for j in axes(T_use, 2)
                mu = mean(view(T_use, :, j))
                sd = std(view(T_use, :, j); corrected = true)
                sd > 0.0 ||
                    throw(
                    CommunityDomainError(
                        :traits, j,
                        "trait column $j has zero variance and cannot be standardised"
                    )
                )
                @. T_use[:, j] = (T_use[:, j] - mu) / sd
            end
        end
        D_euc = _pairwise_euclidean(T_use)
        # Compute Community-Weighted Means on raw (unstandardised) traits
        cwm = Matrix{Float64}(undef, N, size(T, 2))
        for i in 1:N
            rs = sum(view(M, i, :))
            if rs > 0.0
                p = view(M, i, :) ./ rs
                for j in axes(T, 2)
                    cwm[i, j] = dot(p, view(T, :, j))
                end
            else
                cwm[i, :] .= NaN
            end
        end
        if pcoa_axes !== nothing && Int(pcoa_axes) < size(T_use, 2)
            pc = fit_pcoa(D_euc; correction = :none, n_axes = pcoa_axes)
            (pc.coordinates, D_euc, cwm)
        else
            (T_use, D_euc, cwm)
        end
    else
        # Support mixed-trait NamedTuple / Tables via gower_distance automatically
        Dg = gower_distance(traits_or_dist)
        size(Dg.values, 1) == S ||
            throw(
            CommunityDomainError(
                :traits_or_dist, size(Dg.values),
                "trait table rows must match species count ($S)"
            )
        )
        pc = fit_pcoa(Dg; correction, n_axes = pcoa_axes)
        (pc.coordinates, Dg.values, nothing)
    end
    d = size(coords, 2)
    global_fric = if stand_fric && S > d
        convex_hull_volume(coords).volume
    else
        1.0
    end
    rich = Vector{Int}(undef, N)
    fric = fill(NaN, N)
    feve = fill(NaN, N)
    fdiv = fill(NaN, N)
    fdis = fill(NaN, N)
    rq = Vector{Float64}(undef, N)
    for i in 1:N
        row = vec(M[i, :])
        present = findall(>(0.0), row)
        sk = length(present)
        rich[i] = sk
        if sk == 0
            rq[i] = 0.0
            continue
        end
        p_sub = row[present] ./ sum(row[present])
        X_sub = coords[present, :]
        # FDis (Laliberté & Legendre 2010): weighted mean distance to weighted centroid
        centroid = vec(p_sub' * X_sub)
        fdis_val = 0.0
        for a in 1:sk
            dist_c = 0.0
            @inbounds for c in 1:d
                diff = X_sub[a, c] - centroid[c]
                dist_c += diff * diff
            end
            fdis_val += p_sub[a] * sqrt(dist_c)
        end
        fdis[i] = fdis_val
        rq[i] = rao_q(row, D_sp; convention = rao_convention)
        # FEve (Villéger et al. 2008): Prim MST on present species Euclidean trait coords
        if sk >= 3
            D_sub = _pairwise_euclidean(X_sub)
            edges = _prim_mst(D_sub)
            ew = Float64[e[3] / (p_sub[e[1]] + p_sub[e[2]]) for e in edges]
            sum_ew = sum(ew)
            if sum_ew > 0.0
                pew = ew ./ sum_ew
                inv_sm1 = 1.0 / (sk - 1)
                s_min = sum(min(v, inv_sm1) for v in pew)
                feve[i] = (s_min - inv_sm1) / (1.0 - inv_sm1)
            else
                feve[i] = 0.0
            end
        end
        # FRic & FDiv (Villéger et al. 2008): require > d species for full-dim convex hull
        if sk > d
            hull = convex_hull_volume(X_sub)
            if hull.volume > 0.0 && !isempty(hull.vertices)
                fric[i] = stand_fric && global_fric > 0.0 ? hull.volume / global_fric :
                    hull.volume
                # FDiv around unweighted centroid of convex-hull vertices
                gv = vec(mean(X_sub[hull.vertices, :]; dims = 1))
                dG = Float64[norm(vec(X_sub[a, :]) .- gv) for a in 1:sk]
                dG_bar = mean(dG)
                delta_d = sum(p_sub[a] * (dG[a] - dG_bar) for a in 1:sk)
                delta_abs = sum(p_sub[a] * abs(dG[a] - dG_bar) for a in 1:sk)
                denom_fd = delta_abs + dG_bar
                fdiv[i] = denom_fd > 0.0 ? (delta_d + dG_bar) / denom_fd : 1.0
            end
        end
    end
    return FunctionalDiversityResult(
        lbls, rich, fric, feve, fdiv, fdis, rq, cwm_mat, d,
        rao_convention
    )
end

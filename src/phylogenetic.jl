# Lightweight PhyloTree, pure-Julia Newick parser, cophenetic distances, Faith's PD,
# MPD, MNTD, null-model standardised effect sizes (SES / NRI / NTI), and
# Chao et al. (2010) phylogenetic Hill numbers.

# ==============================================================================
# 1. PhyloTree & Pure-Julia Newick Parser
# ==============================================================================

"""
    PhyloTree

Immutable rooted phylogenetic tree representation with zero external phylogeny
dependencies. Construct via [`parse_newick`](@ref).

Fields:
- `parent::Vector{Int}`: parent index for each node (`parent[root] == 0`).
- `children::Vector{Vector{Int}}`: child node indices for each node.
- `edge_length::Vector{Float64}`: branch length entering each node from its parent.
- `node_names::Vector{String}`: raw node labels (tips and optional internal labels).
- `is_tip::BitVector`: `true` for terminal leaves.
- `tip_indices::Vector{Int}`: node indices of tips in canonical tree order.
- `tips::Vector{Symbol}`: tip taxon names.
- `root::Int`: index of the root node.
"""
struct PhyloTree
    parent::Vector{Int}
    children::Vector{Vector{Int}}
    edge_length::Vector{Float64}
    node_names::Vector{String}
    is_tip::BitVector
    tip_indices::Vector{Int}
    tips::Vector{Symbol}
    root::Int
end

struct _NewickBuilder
    parent::Vector{Int}
    children::Vector{Vector{Int}}
    edge_length::Vector{Float64}
    node_names::Vector{String}
    is_tip::BitVector
end

function _add_node!(b::_NewickBuilder, par::Int, is_tip::Bool)
    push!(b.parent, par)
    push!(b.children, Int[])
    push!(b.edge_length, 0.0)
    push!(b.node_names, "")
    push!(b.is_tip, is_tip)
    idx = length(b.parent)
    par > 0 && push!(b.children[par], idx)
    return idx
end

function _skip_ws!(s::String, pos::Base.RefValue{Int})
    n = ncodeunits(s)
    while pos[] <= n && isspace(s[pos[]])
        pos[] = nextind(s, pos[])
    end
    return nothing
end

function _read_label!(s::String, pos::Base.RefValue{Int})
    _skip_ws!(s, pos)
    n = ncodeunits(s)
    pos[] > n && return ""
    if s[pos[]] == '\''
        pos[] = nextind(s, pos[])
        buf = IOBuffer()
        while pos[] <= n
            ch = s[pos[]]
            pos[] = nextind(s, pos[])
            if ch == '\''
                if pos[] <= n && s[pos[]] == '\''
                    write(buf, '\'')
                    pos[] = nextind(s, pos[])
                else
                    return String(take!(buf))
                end
            else
                write(buf, ch)
            end
        end
        throw(PhylogenyError(:parse_newick, "unterminated quoted label in Newick string"))
    else
        buf = IOBuffer()
        while pos[] <= n
            ch = s[pos[]]
            if ch in (',', ')', '(', ':', ';') || isspace(ch)
                break
            end
            write(buf, ch)
            pos[] = nextind(s, pos[])
        end
        return String(take!(buf))
    end
end

function _read_branch_length!(s::String, pos::Base.RefValue{Int})
    _skip_ws!(s, pos)
    n = ncodeunits(s)
    (pos[] <= n && s[pos[]] == ':') || return 0.0
    pos[] = nextind(s, pos[])
    _skip_ws!(s, pos)
    buf = IOBuffer()
    while pos[] <= n
        ch = s[pos[]]
        if ch in (',', ')', ';') || isspace(ch)
            break
        end
        write(buf, ch)
        pos[] = nextind(s, pos[])
    end
    tok = String(take!(buf))
    val = tryparse(Float64, tok)
    (val === nothing || !isfinite(val)) &&
        throw(PhylogenyError(:parse_newick, "invalid branch length $(repr(tok))"))
    val >= 0.0 ||
        throw(PhylogenyError(:parse_newick, "branch length must be nonnegative, got $val"))
    return val
end

function _parse_subtree!(b::_NewickBuilder, s::String, pos::Base.RefValue{Int}, par::Int)
    _skip_ws!(s, pos)
    n = ncodeunits(s)
    pos[] <= n || throw(PhylogenyError(:parse_newick, "unexpected end of Newick string"))
    if s[pos[]] == '('
        node = _add_node!(b, par, false)
        pos[] = nextind(s, pos[])
        while true
            _parse_subtree!(b, s, pos, node)
            _skip_ws!(s, pos)
            pos[] <= n ||
                throw(PhylogenyError(:parse_newick, "unclosed '(' in Newick string"))
            if s[pos[]] == ','
                pos[] = nextind(s, pos[])
            elseif s[pos[]] == ')'
                pos[] = nextind(s, pos[])
                break
            else
                throw(
                    PhylogenyError(
                        :parse_newick,
                        "expected ',' or ')' at byte $(pos[]), got $(repr(s[pos[]]))"
                    )
                )
            end
        end
        b.node_names[node] = _read_label!(s, pos)
        b.edge_length[node] = _read_branch_length!(s, pos)
        return node
    else
        node = _add_node!(b, par, true)
        lbl = _read_label!(s, pos)
        isempty(lbl) &&
            throw(PhylogenyError(:parse_newick, "empty tip label at byte $(pos[])"))
        b.node_names[node] = lbl
        b.edge_length[node] = _read_branch_length!(s, pos)
        return node
    end
end

"""
    parse_newick(newick::AbstractString) -> PhyloTree

Parse a standard Newick phylogenetic tree string (supporting nested clades, arbitrary
polytomies, internal labels, quoted labels, and scientific-notation branch lengths) into
an immutable [`PhyloTree`](@ref). Throws [`PhylogenyError`](@ref) on syntax errors,
negative branch lengths, or duplicate tip names.
"""
function parse_newick(newick::AbstractString)
    s = String(strip(newick))
    isempty(s) && throw(PhylogenyError(:parse_newick, "Newick string is empty"))
    b = _NewickBuilder(Int[], Vector{Int}[], Float64[], String[], BitVector())
    pos = Ref(1)
    root = _parse_subtree!(b, s, pos, 0)
    _skip_ws!(s, pos)
    n = ncodeunits(s)
    (pos[] <= n && s[pos[]] == ';') ||
        throw(PhylogenyError(:parse_newick, "Newick string must terminate with ';'"))
    pos[] = nextind(s, pos[])
    _skip_ws!(s, pos)
    pos[] > n ||
        throw(PhylogenyError(:parse_newick, "unexpected trailing characters after ';'"))
    tip_idx = findall(b.is_tip)
    isempty(tip_idx) && throw(PhylogenyError(:parse_newick, "tree contains no tips"))
    tips = Symbol[Symbol(b.node_names[i]) for i in tip_idx]
    length(unique(tips)) == length(tips) ||
        throw(PhylogenyError(:parse_newick, "tree contains duplicate tip labels"))
    return PhyloTree(
        b.parent, b.children, b.edge_length, b.node_names, b.is_tip, tip_idx,
        tips, root
    )
end

"""
    tip_names(tree::PhyloTree) -> Vector{Symbol}

Return a copy of the tip taxon labels of `tree` in canonical order.
"""
tip_names(tree::PhyloTree) = copy(tree.tips)

"""
    total_branch_length(tree::PhyloTree) -> Float64

Return the sum of all non-root branch lengths in `tree` (equal to Faith's PD when every
tip is present and `include_root = true`).
"""
function total_branch_length(tree::PhyloTree)
    s = 0.0
    @inbounds for i in eachindex(tree.edge_length)
        i == tree.root && continue
        s += tree.edge_length[i]
    end
    return s
end

function _root_distances(tree::PhyloTree)
    n = length(tree.parent)
    dist = zeros(Float64, n)
    # Nodes are created top-down in pre-order during parsing, so parent[i] < i
    # Use explicit BFS/stack to be completely independent of node numbering.
    stack = Int[tree.root]
    while !isempty(stack)
        u = pop!(stack)
        for v in tree.children[u]
            dist[v] = dist[u] + tree.edge_length[v]
            push!(stack, v)
        end
    end
    return dist
end

function _ancestors_path(tree::PhyloTree, node::Int)
    path = Int[node]
    cur = node
    while tree.parent[cur] != 0
        cur = tree.parent[cur]
        push!(path, cur)
    end
    return path
end

"""
    cophenetic_matrix(tree::PhyloTree) -> DissimilarityMatrix

Compute the exact tip × tip pairwise patristic (cophenetic) distance matrix of `tree`,
matching `ape::cophenetic`.
"""
function cophenetic_matrix(tree::PhyloTree)
    rdist = _root_distances(tree)
    t_idx = tree.tip_indices
    m = length(t_idx)
    anc_sets = Vector{Set{Int}}(undef, m)
    anc_paths = Vector{Vector{Int}}(undef, m)
    for i in 1:m
        p = _ancestors_path(tree, t_idx[i])
        anc_paths[i] = p
        anc_sets[i] = Set{Int}(p)
    end
    D = zeros(Float64, m, m)
    for j in 1:m, i in (j + 1):m
        lca = tree.root
        for u in anc_paths[i]
            if u in anc_sets[j]
                lca = u
                break
            end
        end
        d = rdist[t_idx[i]] + rdist[t_idx[j]] - 2.0 * rdist[lca]
        D[i, j] = max(0.0, d)
        D[j, i] = D[i, j]
    end
    return DissimilarityMatrix(D, tree.tips, :cophenetic)
end

# Align community column indices to tree tip order (or distance matrix order).
function _align_species_to_labels(
        n_cols::Int, species, target_labels::Vector{Symbol},
        op::Symbol
    )
    if species === nothing
        n_cols == length(target_labels) ||
            throw(
            PhylogenyError(
                op,
                "community has $n_cols species but target has $(length(target_labels)) taxa; pass `species` to match by name"
            )
        )
        return collect(1:n_cols)
    end
    length(species) == n_cols ||
        throw(
        PhylogenyError(
            op,
            "species label count ($(length(species))) must match community columns ($n_cols)"
        )
    )
    lookup = Dict{Symbol, Int}(lbl => i for (i, lbl) in enumerate(target_labels))
    perm = Vector{Int}(undef, n_cols)
    for (j, sp) in enumerate(species)
        sym = Symbol(sp)
        haskey(lookup, sym) ||
            throw(
            PhylogenyError(
                op,
                "species :$sym not found in phylogeny/distance labels"
            )
        )
        perm[j] = lookup[sym]
    end
    return perm
end

# ==============================================================================
# 2. Faith's PD, MPD, MNTD
# ==============================================================================

function _faith_pd_single(
        abund::AbstractVector{Float64}, tree::PhyloTree,
        col_to_tip::Vector{Int}, include_root::Bool
    )
    present_tips = Int[]
    for j in eachindex(abund)
        abund[j] > 0.0 && push!(present_tips, tree.tip_indices[col_to_tip[j]])
    end
    isempty(present_tips) && return 0.0
    if !include_root && length(present_tips) == 1
        return 0.0
    end
    n_nodes = length(tree.parent)
    # Count how many present tips descend from each node
    desc_count = zeros(Int, n_nodes)
    for tip in present_tips
        cur = tip
        while cur != 0
            desc_count[cur] += 1
            cur = tree.parent[cur]
        end
    end
    k = length(present_tips)
    pd_val = 0.0
    if include_root
        @inbounds for u in 1:n_nodes
            u == tree.root && continue
            desc_count[u] > 0 && (pd_val += tree.edge_length[u])
        end
    else
        # Exclude edges at or above the MRCA (where desc_count == k)
        @inbounds for u in 1:n_nodes
            u == tree.root && continue
            (0 < desc_count[u] < k) && (pd_val += tree.edge_length[u])
        end
    end
    return pd_val
end

"""
    faith_pd(abundances::AbstractVector{<:Real}, tree::PhyloTree;
             species=nothing, include_root=true) -> Float64
    faith_pd(comm::AbstractMatrix{<:Real}, tree::PhyloTree;
             species=nothing, include_root=true) -> Vector{Float64}

Compute Faith's (1992) Phylogenetic Diversity (sum of branch lengths spanning the present
taxa), matching `picante::pd`.

- `include_root = true` (default): includes the path from the MRCA of present taxa to the
  tree root (matching `picante::pd(..., include.root = TRUE)`).
- `include_root = false`: sums only branches within the minimum spanning subtree rooted at
  the MRCA of present taxa (returns `0.0` when fewer than 2 species are present).
"""
function faith_pd(
        abundances::AbstractVector{<:Real}, tree::PhyloTree; species = nothing,
        include_root::Bool = true
    )
    x = _check_nonneg_vector(abundances, :abundances)
    c2t = _align_species_to_labels(length(x), species, tree.tips, :faith_pd)
    return _faith_pd_single(x, tree, c2t, include_root)
end

function faith_pd(
        comm::AbstractMatrix{<:Real}, tree::PhyloTree; species = nothing,
        include_root::Bool = true
    )
    M = _check_abundance_matrix(comm, :comm)
    c2t = _align_species_to_labels(size(M, 2), species, tree.tips, :faith_pd)
    return Float64[
        _faith_pd_single(vec(M[i, :]), tree, c2t, include_root)
            for i in axes(M, 1)
    ]
end

function _resolve_phylo_dist(D_or_tree, n_cols::Int, species, op::Symbol)
    if D_or_tree isa PhyloTree
        Dm = cophenetic_matrix(D_or_tree)
        c2t = _align_species_to_labels(n_cols, species, Dm.labels, op)
        return Dm.values[c2t, c2t]
    elseif D_or_tree isa DissimilarityMatrix
        c2t = _align_species_to_labels(n_cols, species, D_or_tree.labels, op)
        return D_or_tree.values[c2t, c2t]
    elseif D_or_tree isa AbstractMatrix{<:Real}
        Dm = _check_dissimilarity_matrix(D_or_tree, :D)
        size(Dm, 1) == n_cols ||
            throw(
            PhylogenyError(
                op,
                "distance matrix size $(size(Dm)) must match $n_cols species"
            )
        )
        return Dm
    else
        throw(ArgumentError("expected PhyloTree, DissimilarityMatrix, or square Matrix"))
    end
end

function _mpd_single(
        x::AbstractVector{Float64}, D::Matrix{Float64},
        abundance_weighted::Bool
    )
    present = findall(>(0.0), x)
    k = length(present)
    k <= 1 && return (abundance_weighted && k == 1 ? 0.0 : NaN)
    if !abundance_weighted
        s = 0.0
        @inbounds for b in 1:k, a in (b + 1):k
            s += D[present[a], present[b]]
        end
        return (2.0 * s) / (k * (k - 1))
    else
        tot = sum(x[present])
        p = x[present] ./ tot
        acc = 0.0
        @inbounds for b in 1:k, a in 1:k
            acc += p[a] * p[b] * D[present[a], present[b]]
        end
        return acc
    end
end

"""
    mean_pairwise_distance(abundances_or_comm, D_or_tree; species=nothing,
                           abundance_weighted=false) -> Float64 or Vector{Float64}

Compute Mean Pairwise Phylogenetic Distance (MPD, Webb et al. 2002), matching
`picante::mpd`:

- `abundance_weighted = false` (default): unweighted mean cophenetic distance across all
  distinct species pairs present (`NaN` when richness ``\\le 1``).
- `abundance_weighted = true`: abundance-weighted sum ``\\sum_{i,j} p_i p_j d_{ij}``
  (including diagonal ``d_{ii} = 0``, matching `picante::mpd(..., abundance.weighted = TRUE)`).
"""
function mean_pairwise_distance(
        abundances::AbstractVector{<:Real}, D_or_tree;
        species = nothing, abundance_weighted::Bool = false
    )
    x = _check_nonneg_vector(abundances, :abundances)
    D = _resolve_phylo_dist(D_or_tree, length(x), species, :mean_pairwise_distance)
    return _mpd_single(x, D, abundance_weighted)
end

function mean_pairwise_distance(
        comm::AbstractMatrix{<:Real}, D_or_tree; species = nothing,
        abundance_weighted::Bool = false
    )
    M = _check_abundance_matrix(comm, :comm)
    D = _resolve_phylo_dist(D_or_tree, size(M, 2), species, :mean_pairwise_distance)
    return Float64[_mpd_single(vec(M[i, :]), D, abundance_weighted) for i in axes(M, 1)]
end

function _mntd_single(
        x::AbstractVector{Float64}, D::Matrix{Float64},
        abundance_weighted::Bool
    )
    present = findall(>(0.0), x)
    k = length(present)
    k <= 1 && return NaN
    nn = Vector{Float64}(undef, k)
    @inbounds for a in 1:k
        ia = present[a]
        best = Inf
        for b in 1:k
            a == b && continue
            d = D[ia, present[b]]
            d < best && (best = d)
        end
        nn[a] = best
    end
    if !abundance_weighted
        return mean(nn)
    else
        tot = sum(x[present])
        acc = 0.0
        @inbounds for a in 1:k
            acc += (x[present[a]] / tot) * nn[a]
        end
        return acc
    end
end

"""
    mean_nearest_taxon_distance(abundances_or_comm, D_or_tree; species=nothing,
                                abundance_weighted=false) -> Float64 or Vector{Float64}

Compute Mean Nearest Taxon Distance (MNTD, Webb et al. 2002), matching `picante::mntd`.
Returns `NaN` when fewer than 2 species are present.
"""
function mean_nearest_taxon_distance(
        abundances::AbstractVector{<:Real}, D_or_tree;
        species = nothing, abundance_weighted::Bool = false
    )
    x = _check_nonneg_vector(abundances, :abundances)
    D = _resolve_phylo_dist(D_or_tree, length(x), species, :mean_nearest_taxon_distance)
    return _mntd_single(x, D, abundance_weighted)
end

function mean_nearest_taxon_distance(
        comm::AbstractMatrix{<:Real}, D_or_tree;
        species = nothing, abundance_weighted::Bool = false
    )
    M = _check_abundance_matrix(comm, :comm)
    D = _resolve_phylo_dist(D_or_tree, size(M, 2), species, :mean_nearest_taxon_distance)
    return Float64[_mntd_single(vec(M[i, :]), D, abundance_weighted) for i in axes(M, 1)]
end

# ==============================================================================
# 3. Null-Model Standardised Effect Sizes (SES-MPD / NRI & SES-MNTD / NTI)
# ==============================================================================

"""
    PhylogeneticSESResult

Immutable result of null-model phylogenetic community structure testing
([`ses_mpd`](@ref) or [`ses_mntd`](@ref); Webb et al. 2002; Kembel et al. 2010).
Implements `Tables.jl` row access.

Note the Webb et al. (2002) sign convention: negative `z_score` indicates phylogenetic
clustering, so Net Relatedness Index (`index_values = -z_score`) is positive under
phylogenetic clustering and negative under overdispersion.
"""
struct PhylogeneticSESResult
    metric::Symbol
    null_model::Symbol
    labels::Vector{Symbol}
    richness::Vector{Int}
    observed::Vector{Float64}
    null_mean::Vector{Float64}
    null_sd::Vector{Float64}
    z_score::Vector{Float64}
    index_values::Vector{Float64} # NRI = -z_mpd, NTI = -z_mntd
    p_value::Vector{Float64}
    n_runs::Int
end

function _ses_phylo(
        comm::AbstractMatrix{<:Real}, D_or_tree, metric::Symbol,
        null_model::Symbol, n_runs::Integer, abundance_weighted::Bool,
        seed::Integer, species, labels
    )
    null_model in (:taxa_labels, :richness, :frequency) ||
        throw(ArgumentError("null_model must be :taxa_labels, :richness, or :frequency; got :$null_model"))
    nr = Int(n_runs)
    nr >= 1 || throw(ArgumentError("n_runs must be >= 1, got $n_runs"))
    M = _check_abundance_matrix(comm, :comm)
    N, S = size(M)
    lbls = _clean_labels(labels, N, "site_")
    D = _resolve_phylo_dist(D_or_tree, S, species, metric)
    fn = metric === :mpd ? _mpd_single : _mntd_single
    obs = Float64[fn(vec(M[i, :]), D, abundance_weighted) for i in 1:N]
    rich = Int[count(>(0.0), view(M, i, :)) for i in 1:N]
    null_vals = Matrix{Float64}(undef, nr, N)
    rng = Xoshiro(Int(seed))
    perm_s = collect(1:S)
    perm_n = collect(1:N)
    M_null = similar(M)
    for r in 1:nr
        if null_model === :taxa_labels
            shuffle!(rng, perm_s)
            Dp = D[perm_s, perm_s]
            for i in 1:N
                null_vals[r, i] = fn(vec(M[i, :]), Dp, abundance_weighted)
            end
        elseif null_model === :richness
            for i in 1:N
                shuffle!(rng, perm_s)
                row_p = M[i, perm_s]
                null_vals[r, i] = fn(row_p, D, abundance_weighted)
            end
        else # :frequency
            for j in 1:S
                shuffle!(rng, perm_n)
                @inbounds for i in 1:N
                    M_null[i, j] = M[perm_n[i], j]
                end
            end
            for i in 1:N
                null_vals[r, i] = fn(vec(M_null[i, :]), D, abundance_weighted)
            end
        end
    end
    nmean = fill(NaN, N)
    nsd = fill(NaN, N)
    z = fill(NaN, N)
    idx_val = fill(NaN, N)
    pval = fill(NaN, N)
    for i in 1:N
        isnan(obs[i]) && continue
        valid = filter(!isnan, view(null_vals, :, i))
        isempty(valid) && continue
        mu = mean(valid)
        sd = length(valid) > 1 ? std(valid; corrected = true) : 0.0
        nmean[i] = mu
        nsd[i] = sd
        z[i] = sd > 0.0 ? (obs[i] - mu) / sd : NaN
        idx_val[i] = -z[i]
        # Rank-based lower-tail p-value matching picante::ses.mpd
        n_le = count(<=(obs[i] + 1.0e-12), valid)
        pval[i] = (n_le + 1.0) / (length(valid) + 1.0)
    end
    return PhylogeneticSESResult(
        metric, null_model, lbls, rich, obs, nmean, nsd, z,
        idx_val, pval, nr
    )
end

"""
    ses_mpd(comm::AbstractMatrix{<:Real}, D_or_tree; null_model=:taxa_labels,
            n_runs=999, abundance_weighted=false, seed=1, species=nothing,
            labels=nothing) -> PhylogeneticSESResult

Compute the Standardised Effect Size of Mean Pairwise Distance (SES-MPD, and Net
Relatedness Index ``\\mathrm{NRI} = -z_{\\mathrm{MPD}}``) under null model `:taxa_labels`,
`:richness`, or `:frequency` using seeded `Random.Xoshiro(seed)`.
"""
function ses_mpd(
        comm::AbstractMatrix{<:Real}, D_or_tree; null_model::Symbol = :taxa_labels,
        n_runs::Integer = 999, abundance_weighted::Bool = false, seed::Integer = 1,
        species = nothing, labels = nothing
    )
    return _ses_phylo(
        comm, D_or_tree, :mpd, null_model, n_runs, abundance_weighted, seed,
        species, labels
    )
end

"""
    ses_mntd(comm::AbstractMatrix{<:Real}, D_or_tree; null_model=:taxa_labels,
             n_runs=999, abundance_weighted=false, seed=1, species=nothing,
             labels=nothing) -> PhylogeneticSESResult

Compute the Standardised Effect Size of Mean Nearest Taxon Distance (SES-MNTD, and Nearest
Taxon Index ``\\mathrm{NTI} = -z_{\\mathrm{MNTD}}``) under null model `:taxa_labels`,
`:richness`, or `:frequency` using seeded `Random.Xoshiro(seed)`.
"""
function ses_mntd(
        comm::AbstractMatrix{<:Real}, D_or_tree; null_model::Symbol = :taxa_labels,
        n_runs::Integer = 999, abundance_weighted::Bool = false, seed::Integer = 1,
        species = nothing, labels = nothing
    )
    return _ses_phylo(
        comm, D_or_tree, :mntd, null_model, n_runs, abundance_weighted, seed,
        species, labels
    )
end

# ==============================================================================
# 4. Chao et al. (2010) Phylogenetic Hill Numbers (^q PD)
# ==============================================================================

function _phylo_hill_single(
        x::AbstractVector{Float64}, tree::PhyloTree,
        col_to_tip::Vector{Int}, q::Float64, scale::Symbol
    )
    tot = sum(x)
    tot == 0.0 && return 0.0
    n_nodes = length(tree.parent)
    branch_ab = zeros(Float64, n_nodes)
    for j in eachindex(x)
        x[j] > 0.0 || continue
        p = x[j] / tot
        cur = tree.tip_indices[col_to_tip[j]]
        while cur != 0
            branch_ab[cur] += p
            cur = tree.parent[cur]
        end
    end
    # Mean branch-length-weighted tree height T_bar = sum_{b != root} L_b * a_b
    t_bar = 0.0
    @inbounds for u in 1:n_nodes
        u == tree.root && continue
        a = branch_ab[u]
        if a > 0.0
            t_bar += tree.edge_length[u] * a
        end
    end
    t_bar <= 0.0 && return 0.0
    d_eff = if q == 0.0
        s = 0.0
        @inbounds for u in 1:n_nodes
            u == tree.root && continue
            branch_ab[u] > 0.0 && (s += tree.edge_length[u])
        end
        s / t_bar
    elseif abs(q - 1.0) < 1.0e-10
        h = 0.0
        @inbounds for u in 1:n_nodes
            u == tree.root && continue
            a = branch_ab[u]
            L = tree.edge_length[u]
            if a > 0.0 && L > 0.0
                h -= (L / t_bar) * a * log(a)
            end
        end
        exp(h)
    elseif isinf(q)
        amax = 0.0
        @inbounds for u in 1:n_nodes
            u == tree.root && continue
            if tree.edge_length[u] > 0.0 && branch_ab[u] > amax
                amax = branch_ab[u]
            end
        end
        1.0 / amax
    else
        acc = 0.0
        @inbounds for u in 1:n_nodes
            u == tree.root && continue
            a = branch_ab[u]
            L = tree.edge_length[u]
            if a > 0.0 && L > 0.0
                acc += (L / t_bar) * (a^q)
            end
        end
        acc^(1.0 / (1.0 - q))
    end
    return scale === :pd ? t_bar * d_eff : d_eff
end

"""
    phylogenetic_hill_number(abundances_or_comm, tree::PhyloTree, q::Real=1.0;
                             species=nothing, scale=:pd) -> Float64 or Vector{Float64}

Compute the Chao et al. (2010, *Phil. Trans. R. Soc. B* 365:3599–3609) phylogenetic Hill
number of order `q ≥ 0`:

- `scale = :pd` (default, matching `hillR::hill_phylo`): effective total branch length
  ``{}^q \\mathrm{PD}(\\bar{T}) = \\bar{T} \\cdot {}^q \\bar{D}(\\bar{T})``, reducing
  identically to Faith's PD at `q = 0`.
- `scale = :effective_lineages`: effective number of equally abundant, completely distinct
  lineages ``{}^q \\bar{D}(\\bar{T}) = {}^q \\mathrm{PD}(\\bar{T}) / \\bar{T}``.
"""
function phylogenetic_hill_number(
        abundances::AbstractVector{<:Real}, tree::PhyloTree,
        q::Real = 1.0; species = nothing, scale::Symbol = :pd
    )
    scale in (:pd, :effective_lineages) ||
        throw(ArgumentError("scale must be :pd or :effective_lineages; got :$scale"))
    x = _check_nonneg_vector(abundances, :abundances)
    qf = _check_order_q(q)
    c2t = _align_species_to_labels(length(x), species, tree.tips, :phylogenetic_hill_number)
    return _phylo_hill_single(x, tree, c2t, qf, scale)
end

function phylogenetic_hill_number(
        comm::AbstractMatrix{<:Real}, tree::PhyloTree,
        q::Real = 1.0; species = nothing, scale::Symbol = :pd
    )
    scale in (:pd, :effective_lineages) ||
        throw(ArgumentError("scale must be :pd or :effective_lineages; got :$scale"))
    M = _check_abundance_matrix(comm, :comm)
    qf = _check_order_q(q)
    c2t = _align_species_to_labels(
        size(M, 2), species, tree.tips,
        :phylogenetic_hill_number
    )
    return Float64[
        _phylo_hill_single(vec(M[i, :]), tree, c2t, qf, scale)
            for i in axes(M, 1)
    ]
end

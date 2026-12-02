# Pairwise ecological dissimilarity matrices and Baselga (2010, 2012, 2013, 2017)
# pairwise and multi-site beta-diversity partitioning.

"""
    DissimilarityMatrix

Immutable labelled symmetric pairwise dissimilarity matrix.

Fields:
- `values::Matrix{Float64}`: `n × n` symmetric matrix with zero diagonal.
- `labels::Vector{Symbol}`: site or species names.
- `metric::Symbol`: dissimilarity metric identifier.
"""
struct DissimilarityMatrix
    values::Matrix{Float64}
    labels::Vector{Symbol}
    metric::Symbol
    function DissimilarityMatrix(
            values::AbstractMatrix{<:Real},
            labels::AbstractVector{Symbol}, metric::Symbol
        )
        Dm = _check_dissimilarity_matrix(values, :values)
        length(labels) == size(Dm, 1) ||
            throw(ArgumentError("labels length must match matrix dimension $(size(Dm, 1))"))
        return new(Dm, Symbol[l for l in labels], metric)
    end
end

Base.size(d::DissimilarityMatrix) = size(d.values)
Base.size(d::DissimilarityMatrix, dim::Integer) = size(d.values, dim)
Base.getindex(d::DissimilarityMatrix, i, j) = d.values[i, j]
Base.Matrix(d::DissimilarityMatrix) = copy(d.values)
_as_matrix(d::DissimilarityMatrix) = d.values

"""
    dissimilarity_matrix(comm::AbstractMatrix{<:Real}; metric=:bray_curtis,
                         binary=false, labels=nothing) -> DissimilarityMatrix

Compute a pairwise site × site dissimilarity matrix from a site × species community matrix
`comm`. Supported `metric` values match standard ecological definitions (`vegan::vegdist`):

- `:bray_curtis`: Bray–Curtis dissimilarity ``\\sum |x_k - y_k| / \\sum (x_k + y_k)``.
- `:sorensen`: Sørensen presence–absence dissimilarity ``(b + c) / (2a + b + c)``
  (always evaluated on presence/absence).
- `:jaccard`: Jaccard dissimilarity — quantitative Ruzicka ``2 B / (1 + B)`` when
  `binary = false`, or presence–absence ``(b + c) / (a + b + c)`` when `binary = true`.
- `:horn`: Morisita–Horn dissimilarity ``1 - 2 \\sum p_k q_k / (\\sum p_k^2 + \\sum q_k^2)``.
- `:morisita`: classic Morisita count dissimilarity.
- `:hellinger`: Euclidean distance on Hellinger-transformed rows ``\\sqrt{x_k / \\sum x}``.
- `:chord`: Euclidean distance on ``L_2``-normalised rows ``x_k / \\|x\\|_2``.
- `:euclidean`: Euclidean distance ``\\|x - y\\|_2``.
"""
function dissimilarity_matrix(
        comm::AbstractMatrix{<:Real}; metric::Symbol = :bray_curtis,
        binary::Bool = false, labels = nothing
    )
    valid = (
        :jaccard, :sorensen, :bray_curtis, :horn, :morisita, :hellinger, :chord,
        :euclidean,
    )
    metric in valid ||
        throw(ArgumentError("metric must be one of $valid; got :$metric"))
    M = _check_abundance_matrix(comm, :comm)
    N, S = size(M)
    lbls = _clean_labels(labels, N, "site_")
    X = if binary || metric === :sorensen
        Float64.(M .> 0.0)
    else
        M
    end
    D = zeros(Float64, N, N)
    if metric === :bray_curtis || metric === :sorensen
        @inbounds for j in 1:N, i in (j + 1):N
            num = 0.0
            den = 0.0
            for k in 1:S
                xi = X[i, k]
                xj = X[j, k]
                num += abs(xi - xj)
                den += xi + xj
            end
            d = den > 0.0 ? num / den : 0.0
            D[i, j] = d
            D[j, i] = d
        end
    elseif metric === :jaccard
        @inbounds for j in 1:N, i in (j + 1):N
            num = 0.0
            den = 0.0
            for k in 1:S
                xi = X[i, k]
                xj = X[j, k]
                num += abs(xi - xj)
                den += max(xi, xj)
            end
            d = den > 0.0 ? num / den : 0.0
            D[i, j] = d
            D[j, i] = d
        end
    elseif metric === :horn
        P = zeros(Float64, N, S)
        ssq = zeros(Float64, N)
        @inbounds for i in 1:N
            rs = 0.0
            for k in 1:S
                rs += X[i, k]
            end
            if rs > 0.0
                s2 = 0.0
                for k in 1:S
                    p = X[i, k] / rs
                    P[i, k] = p
                    s2 += p * p
                end
                ssq[i] = s2
            end
        end
        @inbounds for j in 1:N, i in (j + 1):N
            den = ssq[i] + ssq[j]
            if den > 0.0
                dot_pq = 0.0
                for k in 1:S
                    dot_pq += P[i, k] * P[j, k]
                end
                d = max(0.0, 1.0 - (2.0 * dot_pq) / den)
            else
                d = 0.0
            end
            D[i, j] = d
            D[j, i] = d
        end
    elseif metric === :morisita
        row_s = vec(sum(X; dims = 2))
        lam = zeros(Float64, N)
        @inbounds for i in 1:N
            ni = row_s[i]
            if ni > 1.0
                acc = 0.0
                for k in 1:S
                    acc += X[i, k] * (X[i, k] - 1.0)
                end
                lam[i] = acc / (ni * (ni - 1.0))
            end
        end
        @inbounds for j in 1:N, i in (j + 1):N
            den = (lam[i] + lam[j]) * row_s[i] * row_s[j]
            if den > 0.0
                dot_xy = 0.0
                for k in 1:S
                    dot_xy += X[i, k] * X[j, k]
                end
                d = max(0.0, 1.0 - (2.0 * dot_xy) / den)
            else
                d = 0.0
            end
            D[i, j] = d
            D[j, i] = d
        end
    elseif metric === :hellinger
        H = zeros(Float64, N, S)
        @inbounds for i in 1:N
            rs = 0.0
            for k in 1:S
                rs += X[i, k]
            end
            if rs > 0.0
                for k in 1:S
                    H[i, k] = sqrt(X[i, k] / rs)
                end
            end
        end
        @inbounds for j in 1:N, i in (j + 1):N
            s2 = 0.0
            for k in 1:S
                diff = H[i, k] - H[j, k]
                s2 += diff * diff
            end
            d = sqrt(s2)
            D[i, j] = d
            D[j, i] = d
        end
    elseif metric === :chord
        C = zeros(Float64, N, S)
        @inbounds for i in 1:N
            rn = norm(view(X, i, :))
            if rn > 0.0
                for k in 1:S
                    C[i, k] = X[i, k] / rn
                end
            end
        end
        @inbounds for j in 1:N, i in (j + 1):N
            s2 = 0.0
            for k in 1:S
                diff = C[i, k] - C[j, k]
                s2 += diff * diff
            end
            d = sqrt(s2)
            D[i, j] = d
            D[j, i] = d
        end
    else # :euclidean
        @inbounds for j in 1:N, i in (j + 1):N
            s2 = 0.0
            for k in 1:S
                diff = X[i, k] - X[j, k]
                s2 += diff * diff
            end
            d = sqrt(s2)
            D[i, j] = d
            D[j, i] = d
        end
    end
    return DissimilarityMatrix(D, lbls, metric)
end

# ==============================================================================
# Baselga (2010, 2012, 2013, 2017) beta-diversity partitioning
# ==============================================================================

"""
    BaselgaBetaResult

Immutable pairwise Baselga beta-diversity decomposition satisfying the exact additive
identity `total == turnover + nestedness` entrywise.

Fields:
- `family::Symbol`: `:sorensen`, `:jaccard`, or `:bray_curtis`.
- `total::Matrix{Float64}`: total dissimilarity (``\\beta_{\\text{SOR}}``,
  ``\\beta_{\\text{JAC}}``, or ``\\beta_{\\text{BRAY}}``).
- `turnover::Matrix{Float64}`: turnover / balanced-variation component
  (``\\beta_{\\text{SIM}}``, ``\\beta_{\\text{JTU}}``, or ``\\beta_{\\text{BRAY.BAL}}``).
- `nestedness::Matrix{Float64}`: nestedness-resultant / abundance-gradient component
  (``\\beta_{\\text{SNE}}``, ``\\beta_{\\text{JNE}}``, or ``\\beta_{\\text{BRAY.GRA}}``).
- `labels::Vector{Symbol}`: site labels.
"""
struct BaselgaBetaResult
    family::Symbol
    total::Matrix{Float64}
    turnover::Matrix{Float64}
    nestedness::Matrix{Float64}
    labels::Vector{Symbol}
end

"""
    baselga_beta(comm::AbstractMatrix{<:Real}; family=:sorensen,
                 labels=nothing) -> BaselgaBetaResult

Compute pairwise Baselga beta-diversity partitioning:

- `family = :sorensen` (Baselga 2010, *Global Ecology and Biogeography* 19:134–143):
  incidence decomposition ``\\beta_{\\text{SOR}} = \\beta_{\\text{SIM}} + \\beta_{\\text{SNE}}``
  (turnover + nestedness-resultant).
- `family = :jaccard` (Baselga 2012, *Methods in Ecology and Evolution* 3:808–812):
  incidence decomposition ``\\beta_{\\text{JAC}} = \\beta_{\\text{JTU}} + \\beta_{\\text{JNE}}``.
- `family = :bray_curtis` (Baselga 2013, *Methods in Ecology and Evolution* 4:552–557):
  abundance decomposition ``\\beta_{\\text{BRAY}} = \\beta_{\\text{BRAY.BAL}} + \\beta_{\\text{BRAY.GRA}}``
  (balanced variation in abundance + abundance gradient).
"""
function baselga_beta(
        comm::AbstractMatrix{<:Real}; family::Symbol = :sorensen,
        labels = nothing
    )
    family in (:sorensen, :jaccard, :bray_curtis) ||
        throw(ArgumentError("family must be :sorensen, :jaccard, or :bray_curtis; got :$family"))
    M = _check_abundance_matrix(comm, :comm)
    N, S = size(M)
    lbls = _clean_labels(labels, N, "site_")
    tot = zeros(Float64, N, N)
    turn = zeros(Float64, N, N)
    nest = zeros(Float64, N, N)
    if family === :sorensen || family === :jaccard
        P = M .> 0.0
        @inbounds for j in 1:N, i in (j + 1):N
            a = 0
            b = 0
            c = 0
            for k in 1:S
                pi = P[i, k]
                pj = P[j, k]
                if pi && pj
                    a += 1
                elseif pi
                    b += 1
                elseif pj
                    c += 1
                end
            end
            m_bc = min(b, c)
            if family === :sorensen
                den_tot = 2a + b + c
                den_turn = a + m_bc
                t_ij = den_tot > 0 ? (b + c) / den_tot : 0.0
                r_ij = den_turn > 0 ? m_bc / den_turn : 0.0
            else
                den_tot = a + b + c
                den_turn = a + 2 * m_bc
                t_ij = den_tot > 0 ? (b + c) / den_tot : 0.0
                r_ij = den_turn > 0 ? (2 * m_bc) / den_turn : 0.0
            end
            n_ij = max(0.0, t_ij - r_ij)
            tot[i, j] = t_ij
            tot[j, i] = t_ij
            turn[i, j] = r_ij
            turn[j, i] = r_ij
            nest[i, j] = n_ij
            nest[j, i] = n_ij
        end
    else # :bray_curtis
        @inbounds for j in 1:N, i in (j + 1):N
            A = 0.0
            B = 0.0
            C = 0.0
            for k in 1:S
                xi = M[i, k]
                xj = M[j, k]
                mij = min(xi, xj)
                A += mij
                B += xi - mij
                C += xj - mij
            end
            m_bc = min(B, C)
            den_tot = 2.0 * A + B + C
            den_turn = A + m_bc
            t_ij = den_tot > 0.0 ? (B + C) / den_tot : 0.0
            r_ij = den_turn > 0.0 ? m_bc / den_turn : 0.0
            n_ij = max(0.0, t_ij - r_ij)
            tot[i, j] = t_ij
            tot[j, i] = t_ij
            turn[i, j] = r_ij
            turn[j, i] = r_ij
            nest[i, j] = n_ij
            nest[j, i] = n_ij
        end
    end
    return BaselgaBetaResult(family, tot, turn, nest, lbls)
end

"""
    BaselgaMultisiteResult

Immutable multi-site Baselga beta-diversity decomposition satisfying `total == turnover + nestedness`.
"""
struct BaselgaMultisiteResult
    family::Symbol
    total::Float64
    turnover::Float64
    nestedness::Float64
    n_sites::Int
    n_species::Int
end

"""
    baselga_multisite(comm::AbstractMatrix{<:Real};
                      family=:sorensen) -> BaselgaMultisiteResult

Compute exact multi-site Baselga beta-diversity partitioning (Baselga 2010, 2012, 2017;
matching `betapart::beta.multi` and `betapart::beta.multi.abund`) for `:sorensen`,
`:jaccard`, or `:bray_curtis`.
"""
function baselga_multisite(comm::AbstractMatrix{<:Real}; family::Symbol = :sorensen)
    family in (:sorensen, :jaccard, :bray_curtis) ||
        throw(ArgumentError("family must be :sorensen, :jaccard, or :bray_curtis; got :$family"))
    M = _check_abundance_matrix(comm, :comm)
    N, S = size(M)
    N >= 2 ||
        throw(
        CommunityDomainError(
            :comm, N,
            "multi-site beta diversity requires >= 2 sites"
        )
    )
    if family === :sorensen || family === :jaccard
        P = M .> 0.0
        sum_si = 0
        for i in 1:N
            sum_si += count(view(P, i, :))
        end
        s_t = count(j -> any(view(P, :, j)), 1:S)
        diff_s = Float64(sum_si - s_t)
        m_min = 0.0
        m_max = 0.0
        @inbounds for j in 1:N, i in (j + 1):N
            b = 0
            c = 0
            for k in 1:S
                pi = P[i, k]
                pj = P[j, k]
                if pi && !pj
                    b += 1
                elseif !pi && pj
                    c += 1
                end
            end
            m_min += min(b, c)
            m_max += max(b, c)
        end
        if family === :sorensen
            den_tot = 2.0 * diff_s + m_min + m_max
            den_turn = diff_s + m_min
            t_val = den_tot > 0.0 ? (m_min + m_max) / den_tot : 0.0
            r_val = den_turn > 0.0 ? m_min / den_turn : 0.0
        else
            den_tot = diff_s + m_min + m_max
            den_turn = diff_s + 2.0 * m_min
            t_val = den_tot > 0.0 ? (m_min + m_max) / den_tot : 0.0
            r_val = den_turn > 0.0 ? (2.0 * m_min) / den_turn : 0.0
        end
        return BaselgaMultisiteResult(family, t_val, r_val, max(0.0, t_val - r_val), N, s_t)
    else # :bray_curtis (Baselga 2017)
        tot_sum = sum(M)
        max_sum = 0.0
        s_t = 0
        for j in 1:S
            mj = maximum(view(M, :, j))
            max_sum += mj
            mj > 0.0 && (s_t += 1)
        end
        diff_a = tot_sum - max_sum
        m_min = 0.0
        m_max = 0.0
        @inbounds for j in 1:N, i in (j + 1):N
            B = 0.0
            C = 0.0
            for k in 1:S
                xi = M[i, k]
                xj = M[j, k]
                if xi > xj
                    B += xi - xj
                else
                    C += xj - xi
                end
            end
            m_min += min(B, C)
            m_max += max(B, C)
        end
        den_tot = 2.0 * diff_a + m_min + m_max
        den_turn = diff_a + m_min
        t_val = den_tot > 0.0 ? (m_min + m_max) / den_tot : 0.0
        r_val = den_turn > 0.0 ? m_min / den_turn : 0.0
        return BaselgaMultisiteResult(family, t_val, r_val, max(0.0, t_val - r_val), N, s_t)
    end
end

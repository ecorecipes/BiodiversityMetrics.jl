# Shared input-validation, numerical, and label helpers (zero Core.Box).

function _check_nonneg_vector(v::AbstractVector{<:Real}, name::Symbol)
    isempty(v) &&
        throw(CommunityDomainError(name, v, "$name must contain at least one element"))
    out = Vector{Float64}(undef, length(v))
    @inbounds for i in eachindex(v)
        val = Float64(v[i])
        (isfinite(val) && val >= 0.0) ||
            throw(
            CommunityDomainError(
                name, v[i],
                "$name must contain only finite nonnegative values"
            )
        )
        out[i] = val
    end
    return out
end

function _check_abundance_matrix(M::AbstractMatrix{<:Real}, name::Symbol)
    (size(M, 1) >= 1 && size(M, 2) >= 1) ||
        throw(CommunityDomainError(name, size(M), "$name must be non-empty"))
    out = Matrix{Float64}(undef, size(M, 1), size(M, 2))
    @inbounds for j in axes(M, 2), i in axes(M, 1)
        val = Float64(M[i, j])
        (isfinite(val) && val >= 0.0) ||
            throw(
            CommunityDomainError(
                name, M[i, j],
                "$name must contain only finite nonnegative abundances"
            )
        )
        out[i, j] = val
    end
    return out
end

function _check_finite_matrix(M::AbstractMatrix{<:Real}, name::Symbol)
    (size(M, 1) >= 1 && size(M, 2) >= 1) ||
        throw(CommunityDomainError(name, size(M), "$name must be non-empty"))
    out = Matrix{Float64}(undef, size(M, 1), size(M, 2))
    @inbounds for j in axes(M, 2), i in axes(M, 1)
        val = Float64(M[i, j])
        isfinite(val) ||
            throw(CommunityDomainError(name, M[i, j], "$name must contain finite entries"))
        out[i, j] = val
    end
    return out
end

function _check_dissimilarity_matrix(D::AbstractMatrix{<:Real}, name::Symbol = :D)
    n, m = size(D)
    (n >= 1 && n == m) ||
        throw(
        CommunityDomainError(
            name, size(D),
            "$name must be a non-empty square matrix"
        )
    )
    out = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        val = Float64(D[i, j])
        (isfinite(val) && val >= -1.0e-12) ||
            throw(
            CommunityDomainError(
                name, D[i, j],
                "$name must contain finite nonnegative distances"
            )
        )
        out[i, j] = max(val, 0.0)
    end
    @inbounds for i in 1:n
        abs(out[i, i]) <= 1.0e-10 ||
            throw(
            CommunityDomainError(
                name, out[i, i],
                "diagonal of $name must be zero"
            )
        )
        out[i, i] = 0.0
        for j in (i + 1):n
            abs(out[i, j] - out[j, i]) <= 1.0e-8 ||
                throw(
                CommunityDomainError(
                    name, (out[i, j], out[j, i]),
                    "$name must be symmetric"
                )
            )
            avg = 0.5 * (out[i, j] + out[j, i])
            out[i, j] = avg
            out[j, i] = avg
        end
    end
    return out
end

function _check_order_q(q::Real)
    qf = Float64(q)
    (isnan(qf) || qf < 0.0) &&
        throw(CommunityDomainError(:q, q, "diversity order q must be >= 0 (or Inf)"))
    return qf
end

function _clean_labels(labels, n::Int, prefix::AbstractString)
    if labels === nothing
        return Symbol[Symbol(prefix, i) for i in 1:n]
    end
    length(labels) == n ||
        throw(ArgumentError("expected $n labels, got $(length(labels))"))
    return Symbol[Symbol(l) for l in labels]
end

@inline function _xlogx(x::Float64)
    return x <= 0.0 ? 0.0 : x * log(x)
end

@inline function _logchoose(n::Real, k::Real)
    (k < 0 || k > n) && return -Inf
    return loggamma(Float64(n) + 1.0) - loggamma(Float64(k) + 1.0) -
        loggamma(Float64(n) - Float64(k) + 1.0)
end

function _check_integer_counts(v::AbstractVector{<:Real}, name::Symbol)
    fv = _check_nonneg_vector(v, name)
    counts = Vector{Int}(undef, length(fv))
    @inbounds for i in eachindex(fv)
        r = round(Int, fv[i])
        abs(fv[i] - r) <= 1.0e-9 ||
            throw(
            CommunityDomainError(
                name, v[i],
                "$name must contain nonnegative integer counts"
            )
        )
        counts[i] = r
    end
    return counts
end

function _as_matrix(D::AbstractMatrix{<:Real})
    return _check_dissimilarity_matrix(D)
end

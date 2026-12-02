"""
    BiodiversityMetricsDecisionAnalysisExt

Weak-dependency extension bridging `BiodiversityMetrics.jl` and `DecisionAnalysis.jl`:
provides `BiodiversityUtility <: EcologicalInterfaces.AbstractUtility` and
`biodiversity_decision_problem` for evaluating biodiversity conservation decisions under
uncertainty.
"""
module BiodiversityMetricsDecisionAnalysisExt

using BiodiversityMetrics: CommunityDomainError, CommunityScenarioProblem
using DecisionAnalysis: DecisionAnalysis, DecisionProblem, OutcomeTable, SampleBelief,
    outcomes, payoff_table
using EcologicalInterfaces: AbstractUtility

"""
    BiodiversityUtility <: EcologicalInterfaces.AbstractUtility

Typed biodiversity utility mapping an outcome `NamedTuple` (for example produced by
[`CommunityScenarioProblem`](@ref)) to a scalar objective in `DecisionAnalysis.jl`.

Construct via [`biodiversity_utility`](@ref). Supports single-metric objectives
(`:hill_q0`, `:hill_q1`, `:hill_q2`, `:shannon`, `:alpha_q1`, `:beta_q1`, `:gamma_q1`,
`:faith_pd`, `:fdis`, `:rao_q`, `:total_abundance`, `:lpi`, `:bii`), weighted linear
combinations (`metric = :weighted` with `weights::Dict{Symbol,Float64}` or `NamedTuple`),
or a custom callable via `metric = :custom` with `fn`.
"""
struct BiodiversityUtility{F} <: AbstractUtility
    metric::Symbol
    weights::Union{Nothing, Vector{Pair{Symbol, Float64}}}
    fn::F
    scale::Float64
end

function (u::BiodiversityUtility)(o::NamedTuple)
    if u.metric === :custom
        return u.scale * Float64(u.fn(o))
    elseif u.metric === :weighted
        weights = u.weights
        weights === nothing &&
            throw(
            CommunityDomainError(
                :weights, nothing,
                "weighted BiodiversityUtility requires weights"
            )
        )
        acc = 0.0
        for (k, w) in weights
            haskey(o, k) ||
                throw(
                CommunityDomainError(
                    :outcome, k,
                    "outcome tuple missing required metric :$k (available: $(keys(o)))"
                )
            )
            acc += w * Float64(o[k])
        end
        return u.scale * acc
    else
        haskey(o, u.metric) ||
            throw(
            CommunityDomainError(
                :outcome, u.metric,
                "outcome tuple missing metric :$(u.metric) (available: $(keys(o)))"
            )
        )
        return u.scale * Float64(o[u.metric])
    end
end

function Base.show(io::IO, u::BiodiversityUtility)
    print(io, "BiodiversityUtility(:", u.metric)
    u.scale == 1.0 || print(io, ", scale=", u.scale)
    print(io, ")")
    return nothing
end

function _biodiversity_utility(
        metric::Symbol = :hill_q1; weights = nothing, fn = nothing,
        scale::Real = 1.0
    )
    sc = Float64(scale)
    (isfinite(sc) && sc > 0.0) ||
        throw(CommunityDomainError(:scale, scale, "utility scale must be finite and > 0"))
    if metric === :custom
        fn === nothing &&
            throw(ArgumentError("metric = :custom requires keyword argument `fn`"))
        return BiodiversityUtility(:custom, nothing, fn, sc)
    elseif metric === :weighted
        weights === nothing &&
            throw(ArgumentError("metric = :weighted requires keyword argument `weights`"))
        pairs_vec = Pair{Symbol, Float64}[]
        for (k, v) in pairs(weights)
            fv = Float64(v)
            isfinite(fv) ||
                throw(CommunityDomainError(:weights, v, "weights must be finite"))
            push!(pairs_vec, Symbol(k) => fv)
        end
        isempty(pairs_vec) &&
            throw(ArgumentError("weights must contain at least one metric => weight pair"))
        return BiodiversityUtility(:weighted, pairs_vec, nothing, sc)
    else
        return BiodiversityUtility(metric, nothing, nothing, sc)
    end
end

function _normalize_actions(actions)
    if actions isa AbstractVector{<:Pair}
        return [Symbol(first(p)) => last(p) for p in actions]
    elseif actions isa NamedTuple
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    elseif actions isa AbstractDict
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    else
        return [Symbol(a) => a for a in actions]
    end
end

function _biodiversity_decision_problem(
        prob::CommunityScenarioProblem, actions;
        draws = nothing,
        utility::AbstractUtility = _biodiversity_utility(:hill_q1),
        replicates::Integer = 1, seed::Integer = 1,
        baseline = nothing, feasible = nothing
    )
    act_pairs = _normalize_actions(actions)
    belief = if draws === nothing
        SampleBelief([prob.parameters])
    elseif draws isa SampleBelief
        draws
    else
        SampleBelief(draws)
    end
    tbl = outcomes(
        prob, act_pairs, belief; replicates = Int(replicates), seed = Int(seed),
        on_error = :throw
    )
    payoff = payoff_table(tbl, utility)
    base_sym = baseline === nothing ? first(payoff.actions) : Symbol(baseline)
    return DecisionProblem(payoff, SampleBelief(tbl); feasible, baseline = base_sym)
end

end # module BiodiversityMetricsDecisionAnalysisExt

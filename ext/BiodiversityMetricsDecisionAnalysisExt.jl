"""
    BiodiversityMetricsDecisionAnalysisExt

Weak-dependency extension bridging `BiodiversityMetrics.jl` and `DecisionAnalysis.jl`:
provides `BiodiversityUtility <: EcologicalInterfaces.AbstractUtility`,
`biodiversity_decision_problem`, and `biodiversity_conception_suite` for single-metric and
dual epistemic–normative biodiversity decision analysis under uncertainty.
"""
module BiodiversityMetricsDecisionAnalysisExt

using BiodiversityMetrics: BiodiversityMetrics, CommunityDomainError,
    CommunityScenarioProblem, hill_number
using DecisionAnalysis: DecisionAnalysis, ConceptionSet, DecisionProblem, OutcomeTable,
    PayoffTable, SampleBelief, outcomes, payoff_table
using EcologicalInterfaces: EcologicalInterfaces, AbstractUtility, NoIntervention,
    apply_action, outcome, simulate, with_parameters
using Random: AbstractRNG, Xoshiro

"""
    BiodiversityUtility <: EcologicalInterfaces.AbstractUtility

Typed biodiversity utility mapping an outcome `NamedTuple` (for example produced by
[`CommunityScenarioProblem`](@ref)) to a scalar objective in `DecisionAnalysis.jl`.

Construct via [`biodiversity_utility`](@ref). Supports single-metric objectives
(`:hill_q0`, `:hill_q1`, `:hill_q2`, `:shannon`, `:gini_simpson`, `:alpha_q1`, `:beta_q1`,
`:gamma_q1`, `:faith_pd`, `:fdis`, `:rao_q`, `:total_abundance`, `:lpi`, `:bii`), weighted
linear combinations (`metric = :weighted` with `weights::Dict{Symbol,Float64}` or
`NamedTuple`), or a custom callable via `metric = :custom` with `fn`.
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

function _resolve_belief(prob::CommunityScenarioProblem, draws)
    if draws === nothing
        return SampleBelief([prob.parameters])
    elseif draws isa SampleBelief
        return draws
    else
        return SampleBelief(draws)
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
    belief = _resolve_belief(prob, draws)
    tbl = outcomes(
        prob, act_pairs, belief; replicates = Int(replicates), seed = Int(seed),
        on_error = :throw
    )
    payoff = payoff_table(tbl, utility)
    base_sym = baseline === nothing ? first(payoff.actions) : Symbol(baseline)
    return DecisionProblem(payoff, SampleBelief(tbl); feasible, baseline = base_sym)
end

# Lightweight adapter augmenting CommunityScenarioProblem outcomes with arbitrary Hill orders
struct _SuiteScenarioProblem{P <: CommunityScenarioProblem}
    prob::P
    extra_qs::Vector{Pair{Symbol, Float64}}
end

function EcologicalInterfaces.with_parameters(w::_SuiteScenarioProblem, θ::NamedTuple)
    return _SuiteScenarioProblem(with_parameters(w.prob, θ), w.extra_qs)
end

function EcologicalInterfaces.apply_action(w::_SuiteScenarioProblem, action::NoIntervention)
    return _SuiteScenarioProblem(apply_action(w.prob, action), w.extra_qs)
end

function EcologicalInterfaces.apply_action(w::_SuiteScenarioProblem, action)
    return _SuiteScenarioProblem(apply_action(w.prob, action), w.extra_qs)
end

function EcologicalInterfaces.simulate(
        w::_SuiteScenarioProblem;
        rng::AbstractRNG = Xoshiro(1)
    )
    return simulate(w.prob; rng)
end

function EcologicalInterfaces.outcome(w::_SuiteScenarioProblem, sol::NamedTuple)
    base = outcome(w.prob, sol)
    pooled = vec(sum(sol.community; dims = 1))
    extra_names = Tuple(first(p) for p in w.extra_qs)
    extra_vals = Tuple(hill_number(pooled, last(p)) for p in w.extra_qs)
    return merge(base, NamedTuple{extra_names}(extra_vals))
end

function _hill_conception_name(q::Float64)
    if q == 0.0
        return :hill_q0
    elseif abs(q - 1.0) < 1.0e-10
        return :hill_q1
    elseif q == 2.0
        return :hill_q2
    elseif isinf(q)
        return :hill_qInf
    elseif isinteger(q)
        return Symbol("hill_q", Int(round(q)))
    else
        return Symbol("hill_q", replace(string(q), "." => "_"))
    end
end

function _parse_extra_utilities(extra_utilities)
    extra_utilities === nothing && return Pair{Symbol, AbstractUtility}[]
    out = Pair{Symbol, AbstractUtility}[]
    if extra_utilities isa AbstractVector{<:Pair}
        for (k, v) in extra_utilities
            u = v isa AbstractUtility ? v : _biodiversity_utility(:custom; fn = v)
            push!(out, Symbol(k) => u)
        end
    elseif extra_utilities isa NamedTuple || extra_utilities isa AbstractDict
        for (k, v) in pairs(extra_utilities)
            u = v isa AbstractUtility ? v : _biodiversity_utility(:custom; fn = v)
            push!(out, Symbol(k) => u)
        end
    else
        throw(
            ArgumentError(
                "extra_utilities must be nothing, a NamedTuple, AbstractDict, or Vector{Pair}; got $(typeof(extra_utilities))"
            )
        )
    end
    return out
end

function _biodiversity_conception_suite(
        prob::CommunityScenarioProblem,
        actions;
        draws = nothing,
        q_orders::AbstractVector{<:Real} = [0.0, 1.0, 2.0],
        include_representations::Bool = true,
        include_facets::Bool = true,
        replicates::Integer = 1,
        seed::Integer = 1,
        extra_utilities = nothing
    )
    isempty(q_orders) &&
        throw(CommunityDomainError(:q_orders, q_orders, "q_orders must be non-empty"))
    qs = Float64[BiodiversityMetrics._check_order_q(q) for q in q_orders]

    act_pairs = _normalize_actions(actions)
    belief = _resolve_belief(prob, draws)

    extra_qs = Pair{Symbol, Float64}[]
    seen_q_syms = Set{Symbol}()
    q_specs = Tuple{Symbol, Float64}[]
    for q in qs
        sym = _hill_conception_name(q)
        sym in seen_q_syms && continue
        push!(seen_q_syms, sym)
        push!(q_specs, (sym, q))
        if !(sym in (:hill_q0, :hill_q1, :hill_q2))
            push!(extra_qs, sym => q)
        end
    end

    model_use = isempty(extra_qs) ? prob : _SuiteScenarioProblem(prob, extra_qs)
    tbl = outcomes(
        model_use, act_pairs, belief;
        replicates = Int(replicates), seed = Int(seed), on_error = :throw
    )

    names = Symbol[]
    payoffs = PayoffTable[]
    layers = Symbol[]
    metadata = NamedTuple[]

    # 1. Substantive species-weighting conceptions across Hill orders q
    for (sym, q) in q_specs
        u = _biodiversity_utility(sym)
        push!(names, sym)
        push!(payoffs, payoff_table(tbl, u))
        push!(layers, :substantive)
        push!(
            metadata,
            (;
                dimension = :element_weighting,
                q,
                metric = sym,
                scale = :effective_species,
            )
        )
    end

    # 2. Representational scale conceptions (monotone nonlinear transforms)
    if include_representations
        push!(names, :shannon_entropy)
        push!(payoffs, payoff_table(tbl, _biodiversity_utility(:shannon)))
        push!(layers, :representational)
        push!(
            metadata,
            (;
                dimension = :utility_curvature,
                q = 1.0,
                metric = :shannon,
                base_conception = :hill_q1,
                scale = :nats,
            )
        )

        push!(names, :gini_simpson)
        push!(payoffs, payoff_table(tbl, _biodiversity_utility(:gini_simpson)))
        push!(layers, :representational)
        push!(
            metadata,
            (;
                dimension = :utility_curvature,
                q = 2.0,
                metric = :gini_simpson,
                base_conception = :hill_q2,
                scale = :probability,
            )
        )
    end

    # 3. Optional biological-dimension and spatial-beta facets
    if include_facets
        if prob.tree !== nothing
            push!(names, :faith_pd)
            push!(payoffs, payoff_table(tbl, _biodiversity_utility(:faith_pd)))
            push!(layers, :substantive)
            push!(
                metadata,
                (;
                    dimension = :biological_dimension,
                    facet = :phylogenetic,
                    metric = :faith_pd,
                )
            )
        end
        if prob.traits !== nothing
            push!(names, :fdis)
            push!(payoffs, payoff_table(tbl, _biodiversity_utility(:fdis)))
            push!(layers, :substantive)
            push!(
                metadata,
                (;
                    dimension = :biological_dimension,
                    facet = :functional,
                    metric = :fdis,
                )
            )
        end
        if size(prob.baseline_community, 1) >= 2
            push!(names, :beta_q1)
            push!(payoffs, payoff_table(tbl, _biodiversity_utility(:beta_q1)))
            push!(layers, :substantive)
            push!(
                metadata,
                (;
                    dimension = :scale_representation,
                    facet = :spatial_beta,
                    metric = :beta_q1,
                )
            )
        end
    end

    # 4. User-supplied extra utilities
    for (nm, u) in _parse_extra_utilities(extra_utilities)
        nm in names &&
            throw(ArgumentError("extra utility name :$nm duplicates a built-in conception"))
        push!(names, nm)
        push!(payoffs, payoff_table(tbl, u))
        push!(layers, :substantive)
        push!(metadata, (; dimension = :assessment_purpose, custom = true))
    end

    return ConceptionSet(names, payoffs; layers, metadata)
end

end # module BiodiversityMetricsDecisionAnalysisExt

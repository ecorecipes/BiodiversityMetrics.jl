# Category-Theoretic Blueprint (`CategoricalBiodiversityMetrics.jl`)

Following `ecorecipes` Architecture Decision Record 0009 (ADR 0009),
`BiodiversityMetrics.jl` keeps its numerical core strictly free of `Catlab`, `GATlab`, and
`ACSets`, and reserves all generic categorical names (`compose`, `otimes`, `id`, `mcopy`,
`delete`, `braid`, `dom`, `codom`). At the same time, its core types and algebraic
invariants are structured around the categorical foundations of biodiversity measurement so
that a lightweight companion package `CategoricalBiodiversityMetrics.jl` can lift them
functorially without duplicating any numerical code. Every algebraic law stated below is
verified directly in `test/test_algebraic_laws.jl`.

## 1. Leinster (2021) Magnitude of Enriched Categories and Similarity-Sensitive Hill Numbers

In Tom Leinster's *Entropy and Diversity: The Axiomatic Approach* (2021, Cambridge
University Press), a finite ecological community with species set ``X = \{1, \dots, S\}``
and pairwise dissimilarity ``d : X \times X \to [0, \infty]`` satisfying the triangle
inequality is a finite **Lawvere metric space** — equivalently, a small category enriched
over the symmetric monoidal poset ``([0, \infty], \ge, +, 0)``.

Applying the exponential change-of-base functor ``t \mapsto e^{-t / s}``
([`similarity_from_distance`](@ref)) transports the Lawvere metric space into a
``([0, 1], \le, \times, 1)``-enriched category whose hom-objects are the entries of the
similarity matrix ``Z_{ij} = \exp(-d_{ij} / s)`` with identity morphisms ``Z_{ii} = 1``.
The **magnitude** of the enriched category ``(X, Z)`` (the maximum achievable effective
number of species across all distributions ``p \in \Delta(X)``) is bounded above and
approximated by the Leinster–Cobbold family [`leinster_cobbold_diversity`](@ref):

```math
{}^q D^Z(p) = \left(\sum_{p_i > 0} p_i (Z p)_i^{q - 1}\right)^{\frac{1}{1 - q}}.
```

| Categorical / algebraic law | Mathematical statement | `BiodiversityMetrics.jl` verification |
|:--|:--|:--|
| Discrete category recovery | ``Z = I \implies {}^q D^I(p) = {}^q D(p)`` | [`leinster_cobbold_diversity`](@ref) = [`hill_number`](@ref) for all ``q \in [0, \infty]`` |
| Monotonicity in order ``q`` | ``q_1 \le q_2 \implies {}^{q_1} D^Z(p) \ge {}^{q_2} D^Z(p)`` | [`diversity_profile`](@ref) non-increasing |
| Contravariance in similarity ``Z`` | ``Z_1 \le Z_2 \implies {}^q D^{Z_1}(p) \ge {}^q D^{Z_2}(p)`` | Functoriality on similarity poset; ``1 \le {}^q D^Z(p) \le {}^q D(p)`` |
| Monoidal replication principle | ``{}^q D^{I_k \otimes Z}(p \otimes u_k) = k \cdot {}^q D^Z(p)`` | Disjoint ``k``-fold coproduct scales diversity linearly |
| Chao (2019) threshold kernel | ``Z_{ij}(\tau) = \max(0, 1 - d_{ij}/\tau)`` | [`functional_hill_number`](@ref) factors exactly through [`leinster_cobbold_diversity`](@ref) |

In a companion `CategoricalBiodiversityMetrics.jl`, finite metric species spaces form a
symmetric monoidal category with disjoint-union coproduct (block-diagonal ``Z_1 \oplus Z_2``)
and ``\ell_1``-product (Kronecker similarity ``Z_1 \otimes Z_2``); [`hill_number`](@ref)
and [`leinster_cobbold_diversity`](@ref) are strict monoidal invariants sending Kronecker
products to numerical products ``{}^q D^{Z_1 \otimes Z_2}(p_1 \otimes p_2) = {}^q D^{Z_1}(p_1) \cdot {}^q D^{Z_2}(p_2)``.

## 2. Jost's Multiplicative Chain Rule as a Markov-Category Disintegration

Consider a metacommunity of ``N`` sites with site-weight distribution ``w \in \Delta(N)``
and site-conditional species kernel ``P[k, i] = P(\text{species } i \mid \text{site } k)``,
a morphism ``P : \{1, \dots, N\} \to \{1, \dots, S\}`` in **FinStoch** (`FiniteKernels.jl`
/ `MarkovCategories.jl`). Its pushforward marginal is the regional species distribution
``\bar{p} = w^\top P``.

Jost (2007) multiplicative partitioning ([`alpha_beta_gamma`](@ref)) satisfies the exact
chain rule:

```math
{}^q D_\gamma(\bar{p}) = {}^q D_\alpha(w, P) \times {}^q D_\beta(w, P),
```

with exact bounds ``1 \le {}^q D_\beta(w, P) \le {}^q D(w)``:

- **Lower bound (``\beta = 1``)**: attained iff the kernel ``P`` is constant (discard-and-prepare
  morphism: all sites share identical species composition).
- **Upper bound (``\beta = {}^q D(w)``)**: attained iff sites have mutually disjoint species
  supports (injective-support morphism).

For ``q = 1``, taking logarithms recovers the exact Shannon chain rule
``H(\bar{p}) = H_\alpha(P \mid w) + D_{\mathrm{JS}}(w, P)``, where ``\ln {}^1 D_\beta``
is the exact mutual information ``I(\text{Site}; \text{Species})`` of the joint distribution
in **FinStoch**.

## 3. Faith's PD as a Submodular Rank Functor on the Powerset Poset

Let ``T = (V, E, L)`` be a rooted [`PhyloTree`](@ref) with nonnegative branch lengths
``L : E \to \mathbb{R}_{\ge 0}`` and tip set ``X``. Sending every assemblage subset
``A \subseteq X`` to its rooted spanning subtree ``\mathrm{span}_T(A) \subseteq E`` is a
join-semilattice homomorphism from ``(\mathcal{P}(X), \subseteq, \cup)`` to
``(\mathcal{P}(E), \subseteq, \cup)``:

```math
\mathrm{span}_T(A \cup B) = \mathrm{span}_T(A) \cup \mathrm{span}_T(B).
```

Evaluating total branch length ([`faith_pd`](@ref) with `include_root = true`) composes
this homomorphism with the additive branch-length measure ``\mu(F) = \sum_{e \in F} L_e``,
yielding an exact **polymatroid (monotone submodular rank function)**:

1. **Functorial monotonicity**: ``A \subseteq B \implies \mathrm{PD}(A) \le \mathrm{PD}(B)``.
2. **Exact submodularity**: ``\mathrm{PD}(A \cup B) + \mathrm{PD}(A \cap B) \le \mathrm{PD}(A) + \mathrm{PD}(B)``.

This guarantees that greedy phylogenetic conservation prioritisation achieves the classical
``(1 - 1/e)`` approximation bound, and extends naturally to Chao et al. (2010)
phylogenetic Hill numbers [`phylogenetic_hill_number`](@ref), where ``q = 0`` recovers
Faith's PD identically.

## 4. Exact Additive Decompositions & Compositional Provenance

Three additional algebraic structures are preserved identically in `BiodiversityMetrics.jl`:

- **Baselga additive beta-diversity cocycle** ([`baselga_beta`](@ref),
  [`baselga_multisite`](@ref)): ``\beta_{\text{total}} = \beta_{\text{turnover}} +
  \beta_{\text{nestedness}}`` across Sørensen, Jaccard, and Bray–Curtis families.
- **Loreau & Hector (2001) orthogonal BEF decomposition** ([`loreau_hector_partition`](@ref)):
  inner-product projection in ``\mathbb{R}^N`` decomposing ``\Delta Y = \langle \Delta RY, M \rangle``
  into the mean subspace (``CE = N \overline{\Delta RY}\bar{M}``) plus the centred
  orthogonal complement (``SE = \langle \Delta RY - \overline{\Delta RY}, M - \bar{M} \rangle``),
  giving exact orthogonality ``\Delta Y = CE + SE``.
- **Living Planet Index multiplicative 1-cocycle** ([`living_planet_index`](@ref)): on a
  complete population panel, the chain index satisfies ``I(t_2)/I(t_0) = (I(t_1)/I(t_0))
  \cdot (I(t_2)/I(t_1))`` identically.

Through `BiodiversityMetricsResilienceCoreExt`, every result emits structured
`ResilienceCore.DerivationEvent`s and `ModelLedger`s, while
`coarsening_bound(::RarefactionExtrapolationResult)` packages the Chao–Jost sample-coverage
deficit ``1 - \hat{C}(n)`` as a total-variation `ResilienceCore.CoarseningBound` ready for
downstream fidelity propagation in `CategoricalDecisionAnalysis.jl`.

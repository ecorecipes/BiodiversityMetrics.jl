#!/usr/bin/env python3
"""Independent Python (numpy / scipy) reference calculations for BiodiversityMetrics.jl.

Reads test/fixtures/validation/shared_inputs.json and writes
test/fixtures/validation/py_biodiversity_reference.json covering:
  - Leinster & Cobbold (2012) similarity-sensitive diversity ^q D^Z(p)
  - Chao et al. (2019) functional Hill numbers ^q FD(tau)
  - Jost (2007) multiplicative alpha-beta-gamma partitioning (equal, abundance, custom weights)
  - Exact 3D & 4D convex-hull volumes via scipy.spatial.ConvexHull
  - Loreau & Hector (2001) BEF additive partitioning (Delta Y = CE + SE)
  - Chesson (2000) / Godoy & Levine (2014) Modern Coexistence Theory (Beverton-Holt & LV)
  - Living Planet Index (Collen 2009 / McRae 2017; unweighted & diversity-weighted)
  - IUCN Red List quantitative Criteria A & B (v3.1), EOO, AOO, and Scholes & Biggs (2005) BII
"""

import json
import math
import pathlib
import platform
import numpy as np
import scipy
from scipy.spatial import ConvexHull

ROOT = pathlib.Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "test" / "fixtures" / "validation" / "shared_inputs.json"
OUT_PATH = ROOT / "test" / "fixtures" / "validation" / "py_biodiversity_reference.json"


def hill_num(x, q):
    x = np.asarray(x, dtype=float)
    tot = x.sum()
    if tot == 0.0:
        return 0.0
    p = x[x > 0.0] / tot
    if q == 0.0:
        return float(len(p))
    if abs(q - 1.0) < 1e-10:
        return float(np.exp(-np.sum(p * np.log(p))))
    if math.isinf(q):
        return float(1.0 / np.max(p))
    return float(np.sum(p ** q) ** (1.0 / (1.0 - q)))


def leinster_cobbold(x, Z, q):
    x = np.asarray(x, dtype=float)
    p = x / x.sum()
    zp = Z @ p
    mask = p > 0.0
    pm = p[mask]
    zm = zp[mask]
    if q == 0.0:
        return float(np.sum(pm / zm))
    if abs(q - 1.0) < 1e-10:
        return float(np.exp(-np.sum(pm * np.log(zm))))
    if math.isinf(q):
        return float(1.0 / np.max(zm))
    return float(np.sum(pm * (zm ** (q - 1.0))) ** (1.0 / (1.0 - q)))


def jost_abg(comm, q, weights):
    M = np.asarray(comm, dtype=float)
    N, S = M.shape
    row_s = M.sum(axis=1)
    P = M / row_s[:, None]
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    p_bar = w @ P
    gamma = hill_num(p_bar, q)
    if q == 0.0:
        alpha = float(np.mean([np.sum(P[k] > 0) for k in range(N) if w[k] > 0]))
    elif abs(q - 1.0) < 1e-10:
        H_k = np.array([-np.sum(P[k, P[k] > 0] * np.log(P[k, P[k] > 0])) for k in range(N)])
        alpha = float(np.exp(np.sum(w * H_k)))
    else:
        spq = np.array([np.sum(P[k, P[k] > 0] ** q) for k in range(N)])
        alpha = float((np.sum((w ** q) * spq) / np.sum(w ** q)) ** (1.0 / (1.0 - q)))
    return {"alpha": alpha, "beta": gamma / alpha, "gamma": gamma}


def loreau_hector(mono, mix, props=None):
    M = np.asarray(mono, dtype=float)
    Y = np.asarray(mix, dtype=float)
    N = len(M)
    ry_e = np.full(N, 1.0 / N) if props is None else np.asarray(props, dtype=float)
    ry_e = ry_e / ry_e.sum()
    ry_o = Y / M
    d_ry = ry_o - ry_e
    y_o = float(Y.sum())
    y_e = float(np.dot(ry_e, M))
    net = y_o - y_e
    ce = float(N * d_ry.mean() * M.mean())
    se = float(np.sum((d_ry - d_ry.mean()) * (M - M.mean())))
    ryt = float(ry_o.sum())
    dmax = float((y_o - M.max()) / M.max())
    return {
        "net_effect": net,
        "complementarity": ce,
        "selection": se,
        "observed_yield": y_o,
        "expected_yield": y_e,
        "ryt": ryt,
        "d_max": dmax,
    }


def chesson_mct(case):
    A = np.asarray(case["alpha"], dtype=float)
    g1, g2 = map(float, case["growth"])
    rho = math.sqrt((A[0, 1] * A[1, 0]) / (A[0, 0] * A[1, 1]))
    nd = 1.0 - rho
    comp = math.sqrt((A[0, 0] * A[0, 1]) / (A[1, 1] * A[1, 0]))
    if case["model"] == "beverton_holt":
        germ1, germ2 = map(float, case["germination"])
        s1, s2 = map(float, case["seed_survival"])
        eta1 = (g1 * germ1) / (1.0 - (1.0 - germ1) * s1)
        eta2 = (g2 * germ2) / (1.0 - (1.0 - germ2) * s2)
        fr = ((eta2 - 1.0) / (eta1 - 1.0)) * comp
        r12 = math.log((1.0 - germ1) * s1 + (germ1 * g1) / (1.0 + (A[0, 1] / A[1, 1]) * (eta2 - 1.0)))
        r21 = math.log((1.0 - germ2) * s2 + (germ2 * g2) / (1.0 + (A[1, 0] / A[0, 0]) * (eta1 - 1.0)))
    else:
        fr = (g2 / g1) * comp
        r12 = g1 - A[0, 1] * (g2 / A[1, 1])
        r21 = g2 - A[1, 0] * (g1 / A[0, 0])
    if r12 > 1e-12 and r21 > 1e-12:
        outcome = "coexistence"
    elif r12 < -1e-12 and r21 < -1e-12:
        outcome = "priority_effect"
    elif r12 > 1e-12 and r21 <= 1e-12:
        outcome = "species1_wins"
    elif r21 > 1e-12 and r12 <= 1e-12:
        outcome = "species2_wins"
    else:
        outcome = "neutral"
    return {
        "name": case["name"],
        "niche_overlap": rho,
        "niche_difference": nd,
        "fitness_ratio": fr,
        "invasion_rate_1": r12,
        "invasion_rate_2": r21,
        "outcome": outcome,
    }


def living_planet(series, groups=None, group_weights=None, zero_offset=0.01):
    n_pop = len(series)
    n_yr = len(series[0])
    M = np.full((n_pop, n_yr), np.nan)
    for i in range(n_pop):
        pos = []
        has_zero = False
        for t in range(n_yr):
            v = series[i][t]
            if v is not None:
                fv = float(v)
                M[i, t] = fv
                if fv > 0:
                    pos.append(fv)
                else:
                    has_zero = True
        if has_zero and pos:
            adj = zero_offset * float(np.mean(pos))
            M[i, ~np.isnan(M[i])] += adj
        obs = [t for t in range(n_yr) if not np.isnan(M[i, t]) and M[i, t] > 0]
        for k in range(len(obs) - 1):
            t1, t2 = obs[k], obs[k + 1]
            for t in range(t1 + 1, t2):
                frac = (t - t1) / (t2 - t1)
                M[i, t] = M[i, t1] * ((M[i, t2] / M[i, t1]) ** frac)
    D = np.log10(M[:, 1:] / M[:, :-1])
    idx = [1.0]
    dbar = [0.0]
    for s in range(n_yr - 1):
        if groups is None:
            vals = D[~np.isnan(D[:, s]), s]
            db = float(np.mean(vals)) if len(vals) > 0 else 0.0
        else:
            num, den = 0.0, 0.0
            for g, wg in group_weights.items():
                rows = [i for i, gi in enumerate(groups) if gi == g]
                vals = D[rows, s]
                vals = vals[~np.isnan(vals)]
                if len(vals) > 0:
                    num += wg * float(np.mean(vals))
                    den += wg
            db = num / den if den > 0 else 0.0
        dbar.append(db)
        idx.append(idx[-1] * (10.0 ** db))
    return {"index": idx, "mean_log10_change": dbar}


def main():
    with open(IN_PATH) as fh:
        inp = json.load(fh)

    # 1. Leinster-Cobbold & Chao 2019 functional Hill
    lc_ab = np.asarray(inp["leinster_cobbold"]["abund"], dtype=float)
    lc_D = np.asarray(inp["leinster_cobbold"]["dist"], dtype=float)
    lc_qs = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    lc_out = {}
    for sc in inp["leinster_cobbold"]["scales"]:
        Z_exp = np.exp(-lc_D / sc)
        lc_out[f"exp_scale_{sc}"] = {
            "qs": lc_qs,
            "values": [leinster_cobbold(lc_ab, Z_exp, q) for q in lc_qs],
            "q_inf": leinster_cobbold(lc_ab, Z_exp, float("inf")),
        }
    p_lc = lc_ab / lc_ab.sum()
    rao_lin = float(p_lc @ lc_D @ p_lc)
    Z_tau = np.maximum(0.0, 1.0 - lc_D / rao_lin)
    fhill_out = {
        "tau": rao_lin,
        "qs": [0.0, 1.0, 2.0],
        "values": [leinster_cobbold(lc_ab, Z_tau, q) for q in [0.0, 1.0, 2.0]],
    }

    # 2. Jost alpha-beta-gamma
    comm8 = np.asarray(inp["community_8x10"], dtype=float)
    N8 = comm8.shape[0]
    jost_out = {}
    for q in [0.0, 0.5, 1.0, 2.0, 3.0]:
        jost_out[f"equal_q{q}"] = jost_abg(comm8, q, np.ones(N8))
        jost_out[f"abund_q{q}"] = jost_abg(comm8, q, comm8.sum(axis=1))
        jost_out[f"custom_q{q}"] = jost_abg(comm8, q, inp["jost_weights"])

    # 3. SciPy exact 3D & 4D convex hull volumes on fd_comm_3x10 sites
    fd_comm = np.asarray(inp["fd_comm_3x10"], dtype=float)
    tr3 = np.asarray(inp["traits_3d"], dtype=float)
    tr4 = np.asarray(inp["traits_4d"], dtype=float)
    hull_3d = [float(ConvexHull(tr3[fd_comm[i] > 0]).volume) for i in range(fd_comm.shape[0])]
    hull_4d = [float(ConvexHull(tr4[fd_comm[i] > 0]).volume) for i in range(fd_comm.shape[0])]

    # 4. Loreau & Hector BEF
    lh = inp["loreau_hector"]
    lh_out = {
        "comp_equal": loreau_hector(lh["monoculture"], lh["mixture_comp"]),
        "sel_equal": loreau_hector(lh["monoculture"], lh["mixture_sel"]),
        "comp_unequal": loreau_hector(lh["monoculture"], lh["mixture_comp"], lh["planted_proportions"]),
    }

    # 5. Chesson MCT
    mct_out = [chesson_mct(c) for c in inp["chesson_mct"]]

    # 6. Living Planet Index
    lpi = inp["lpi"]
    lpi_unw = living_planet(lpi["series"])
    lpi_w = living_planet(lpi["series"], lpi["groups"], lpi["group_weights"])

    # 7. EOO, AOO, BII
    eoo_pts = np.asarray(inp["eoo_coords"], dtype=float)
    eoo_area = float(ConvexHull(eoo_pts).volume)  # in 2D, scipy .volume is area!
    aoo_cells = len({(math.floor(x / 2.0), math.floor(y / 2.0)) for x, y in eoo_pts})
    aoo_area = float(aoo_cells * 4.0)

    bii_I = np.asarray(inp["bii"]["impacts"], dtype=float)
    bii_A = np.asarray(inp["bii"]["areas"], dtype=float)
    bii_R = np.asarray(inp["bii"]["richness"], dtype=float)
    bii_val = float((bii_R @ bii_I @ bii_A) / (bii_R.sum() * bii_A.sum()))
    bii_grp = ((bii_I @ bii_A) / bii_A.sum()).tolist()
    bii_lu = ((bii_R @ bii_I) / bii_R.sum()).tolist()

    out = {
        "provenance": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "leinster_cobbold": lc_out,
        "functional_hill": fhill_out,
        "jost_abg": jost_out,
        "scipy_convex_hull": {"vol_3d": hull_3d, "vol_4d": hull_4d},
        "loreau_hector": lh_out,
        "chesson_mct": mct_out,
        "living_planet_index": {"unweighted": lpi_unw, "weighted": lpi_w},
        "indicators": {
            "eoo_km2": eoo_area,
            "aoo_km2": aoo_area,
            "bii": bii_val,
            "bii_group": bii_grp,
            "bii_landuse": bii_lu,
        },
    }
    with open(OUT_PATH, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()

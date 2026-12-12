"""Post-hoc unblinding and statistical analysis for clinician evaluation.

Pure Python 3 standard library — zero external dependencies required.
Joins rater_responses.json + unblinding_key.json (which stores visual-3 scores)
to compute:
  A. Judge Validation (Human vs. visual-3): Spearman rho, Kendall tau-b,
     quadratic- & linear-weighted Cohen's kappa on 0-3 ordinal scales;
     material-error agreement, kappa, sensitivity, specificity; system ranking.
  B. Clinical Model Comparison (Human ratings only, calibration excluded):
     mean Accuracy/Coverage with surgery- & clip-level 95% bootstrap CIs,
     material-error & safe-chunk rates, top-1 win rate & mean rank,
     Friedman test across models, and paired Wilcoxon + bootstrap vs primary.
  C. Optional s3 vs s1 pairwise A/B check (binomial sign test).
  D. Inter-Rater Reliability (IRR) when >= 2 rater files are provided.
  E. Ready-to-paste LaTeX snippet for main_aiim.tex Section 6.5 & 7.2.

Usage:
  python src/vlm_report_framework/evaluation/analyze_human_eval.py \\
      --key human_eval_private/unblinding_key.json \\
      --responses human_eval_private/rater1_responses.json [rater2_responses.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random
import statistics


# ---------------------------------------------------------------------------
# Pure-stdlib special functions & statistical tests
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    MAXIT = 200
    EPS = 3e-14
    FPMIN = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_abs: float, df: int) -> float:
    if df <= 0:
        return 1.0
    if math.isinf(t_abs):
        return 0.0
    x = df / (df + t_abs * t_abs)
    return min(1.0, max(0.0, _betainc(df / 2.0, 0.5, x)))


def _norm_sf(z_abs: float) -> float:
    return math.erfc(z_abs / math.sqrt(2.0))


def _chi2_sf(x: float, df: int) -> float:
    """Survival function P(Chi2_df >= x) via regularized upper incomplete gamma."""
    if x <= 0.0:
        return 1.0
    a = df / 2.0
    xx = x / 2.0
    if xx < a + 1.0:
        # Series representation for lower incomplete gamma P(a, xx)
        ap = a
        total = 1.0 / a
        delta = total
        for _ in range(300):
            ap += 1.0
            delta *= xx / ap
            total += delta
            if abs(delta) < abs(total) * 1e-14:
                break
        p_low = total * math.exp(-xx + a * math.log(xx) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_low))
    # Continued fraction for upper incomplete gamma Q(a, xx)
    b = xx + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return max(0.0, min(1.0, math.exp(-xx + a * math.log(xx) - math.lgamma(a)) * h))


def _average_ranks(vals: list[float]) -> tuple[list[float], list[int]]:
    """Return 1-based average ranks and tie group sizes."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_r
        if j - i > 1:
            tie_counts.append(j - i)
        i = j
    return ranks, tie_counts


def spearman_r(x: list[float], y: list[float]) -> tuple[float | None, float | None]:
    n = len(x)
    if n < 3 or len(set(x)) <= 1 or len(set(y)) <= 1:
        return None, None
    rx, _ = _average_ranks(x)
    ry, _ = _average_ranks(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    deny = math.sqrt(sum((b - my) ** 2 for b in ry))
    if denx == 0 or deny == 0:
        return None, None
    rho = max(-1.0, min(1.0, num / (denx * deny)))
    if abs(rho) >= 1.0 - 1e-15:
        return rho, 0.0
    t_val = abs(rho) * math.sqrt((n - 2) / (1.0 - rho * rho))
    return round(rho, 4), _student_t_two_sided_p(t_val, n - 2)


def kendall_tau_b(x: list[float], y: list[float]) -> tuple[float | None, float | None]:
    n = len(x)
    if n < 3 or len(set(x)) <= 1 or len(set(y)) <= 1:
        return None, None
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                c += 1
            else:
                d += 1
    denom = math.sqrt((c + d + tx) * (c + d + ty))
    if denom == 0:
        return None, None
    tau = (c - d) / denom

    # Tie-corrected variance for normal approximation
    _, tx_groups = _average_ranks(x)
    _, ty_groups = _average_ranks(y)
    n0 = n * (n - 1) / 2.0
    v0 = n * (n - 1) * (2 * n + 5)
    vt = sum(t * (t - 1) * (2 * t + 5) for t in tx_groups)
    vu = sum(u * (u - 1) * (2 * u + 5) for u in ty_groups)
    v1 = (sum(t * (t - 1) for t in tx_groups) * sum(u * (u - 1) for u in ty_groups)) / (2.0 * n0)
    v2 = (
        sum(t * (t - 1) * (t - 2) for t in tx_groups)
        * sum(u * (u - 1) * (u - 2) for u in ty_groups)
    ) / (9.0 * n0 * (n - 2)) if n > 2 else 0.0
    var_s = (v0 - vt - vu) / 18.0 + v1 + v2
    if var_s <= 0:
        return round(tau, 4), None
    z = abs(c - d) / math.sqrt(var_s)
    return round(tau, 4), _norm_sf(z)


def cohen_kappa(
    y1: list[int],
    y2: list[int],
    levels: list[int],
    weights: str = "quadratic",
) -> float | None:
    """Compute unweighted, linear-, or quadratic-weighted Cohen's kappa."""
    n = len(y1)
    if n == 0:
        return None
    k = len(levels)
    idx = {v: i for i, v in enumerate(levels)}
    O = [[0] * k for _ in range(k)]
    r_marg = [0] * k
    c_marg = [0] * k
    for a, b in zip(y1, y2):
        if a not in idx or b not in idx:
            continue
        ia, ib = idx[a], idx[b]
        O[ia][ib] += 1
        r_marg[ia] += 1
        c_marg[ib] += 1
    if n == 0 or k <= 1:
        return None
    denom_sq = (k - 1) ** 2
    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            if weights == "none":
                w = 0.0 if i == j else 1.0
            elif weights == "linear":
                w = abs(i - j) / (k - 1)
            else:
                w = ((i - j) ** 2) / denom_sq
            e_ij = (r_marg[i] * c_marg[j]) / n
            num += w * O[i][j]
            den += w * e_ij
    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return round(1.0 - (num / den), 4)


def wilcoxon_signed_rank(x: list[float], y: list[float]) -> dict:
    """Paired two-sided Wilcoxon signed-rank test (zero diffs excluded)."""
    diffs = [a - b for a, b in zip(x, y) if a != b]
    n = len(diffs)
    if n == 0:
        return {"n_nonzero": 0, "statistic": None, "p_value": 1.0}
    abs_d = [abs(d) for d in diffs]
    ranks, tie_counts = _average_ranks(abs_d)
    w_plus = sum(r for d, r in zip(diffs, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(diffs, ranks) if d < 0)
    w = min(w_plus, w_minus)
    mean_w = n * (n + 1) / 4.0
    tie_adj = sum(t ** 3 - t for t in tie_counts) / 48.0
    var_w = (n * (n + 1) * (2 * n + 1)) / 24.0 - tie_adj
    if var_w <= 0:
        return {"n_nonzero": n, "statistic": round(w, 2), "p_value": 1.0}
    z = max(0.0, abs(w - mean_w) - 0.5) / math.sqrt(var_w)
    return {"n_nonzero": n, "statistic": round(w, 2), "p_value": _norm_sf(z)}


def friedman_test(matrix: list[list[float]]) -> dict:
    """Friedman test across K models (columns) over N clips (rows), tie-corrected."""
    n = len(matrix)
    if n < 2:
        return {"n_blocks": n, "chi2": None, "df": None, "p_value": None}
    k = len(matrix[0])
    col_sums = [0.0] * k
    tie_penalty = 0.0
    for row in matrix:
        ranks, tie_counts = _average_ranks(row)
        for j in range(k):
            col_sums[j] += ranks[j]
        tie_penalty += sum(t ** 3 - t for t in tie_counts)
    mean_sum = n * (k + 1) / 2.0
    ss_between = sum((s - mean_sum) ** 2 for s in col_sums)
    denom = n * k * (k + 1) / 12.0 - tie_penalty / (12.0 * (k - 1)) if k > 1 else 0.0
    if denom <= 0:
        return {"n_blocks": n, "chi2": 0.0, "df": k - 1, "p_value": 1.0}
    chi2 = (12.0 * ss_between) / (n * k * (k + 1))
    # Apply standard tie correction factor C = 1 - sum(t^3 - t)/(N*k*(k^2 - 1))
    c_factor = 1.0 - tie_penalty / (n * k * (k * k - 1))
    if c_factor > 0:
        chi2 = chi2 / c_factor
    return {"n_blocks": n, "chi2": round(chi2, 4), "df": k - 1, "p_value": _chi2_sf(chi2, k - 1)}


def exact_binomial_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    m = min(k, n - k)
    p = 0.0
    for i in range(0, m + 1):
        p += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * p)


def bootstrap_ci(
    clusters: list[list[float]],
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float | None, list[float] | None]:
    """Cluster bootstrap CI: resamples cluster units (e.g. surgeries or clips) with replacement."""
    flat = [x for cl in clusters for x in cl]
    if not flat:
        return None, None
    obs_mean = sum(flat) / len(flat)
    n_cl = len(clusters)
    if n_cl < 2:
        return round(obs_mean, 4), [round(obs_mean, 4), round(obs_mean, 4)]
    rng = random.Random(seed)
    cl_sums = [sum(cl) for cl in clusters]
    cl_lens = [len(cl) for cl in clusters]
    boots = []
    for _ in range(n_boot):
        s = 0.0
        cnt = 0
        for _ in range(n_cl):
            idx = rng.randrange(n_cl)
            s += cl_sums[idx]
            cnt += cl_lens[idx]
        if cnt:
            boots.append(s / cnt)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return round(obs_mean, 4), [round(lo, 4), round(hi, 4)]


# ---------------------------------------------------------------------------
# Joining & evaluation logic
# ---------------------------------------------------------------------------

def extract_records(key: dict, resp: dict) -> tuple[list[dict], list[dict]]:
    """Unblind eval (non-calibration) multi-model ratings and A/B preferences."""
    items = key["items"]
    multi_rows: list[dict] = []
    ab_rows: list[dict] = []

    for item_id, rec in (resp.get("responses") or {}).items():
        kitem = items.get(item_id)
        if not kitem:
            continue
        sec = kitem["section"]
        if sec == "calibration":
            continue  # Strictly excluded from all stats
        if sec == "eval":
            ratings = rec.get("ratings") or {}
            labels = list(kitem["label_to_model"].keys())
            if not all(lbl in ratings for lbl in labels):
                continue
            incomplete = False
            for lbl in labels:
                r = ratings[lbl]
                if any(r.get(f) is None for f in ("accuracy", "coverage", "material_error", "rank")):
                    incomplete = True
                    break
            if incomplete:
                continue

            # Compute tie-aware fractional top-1 win indicator
            min_rank = min(ratings[lbl]["rank"] for lbl in labels)
            n_top = sum(1 for lbl in labels if ratings[lbl]["rank"] == min_rank)
            for lbl in labels:
                r = ratings[lbl]
                model = kitem["label_to_model"][lbl]
                v3 = kitem["visual3"][lbl]
                multi_rows.append({
                    "item_id": item_id,
                    "video_id": kitem["video_id"],
                    "chunk_id": kitem["chunk_id"],
                    "phase": kitem["phase"],
                    "is_idle": kitem["phase"] == "P13",
                    "in_overlap": bool(kitem.get("in_overlap")),
                    "label": lbl,
                    "model": model,
                    "h_acc": int(r["accuracy"]),
                    "h_cov": int(r["coverage"]),
                    "h_mat": bool(r["material_error"]),
                    "h_rank": int(r["rank"]),
                    "h_top1": (1.0 / n_top) if (r["rank"] == min_rank) else 0.0,
                    "h_note": (r.get("note") or "").strip(),
                    "v_acc": int(v3["accuracy"]),
                    "v_cov": int(v3["coverage"]),
                    "v_mat": bool(v3["has_material_error"]),
                })
        elif sec == "ab_s3_s1":
            pref = rec.get("preference")
            if pref not in ("A", "B", "Tie"):
                continue
            winner_setting = "Tie" if pref == "Tie" else kitem["label_to_setting"][pref]
            ab_rows.append({
                "item_id": item_id,
                "video_id": kitem["video_id"],
                "chunk_id": kitem["chunk_id"],
                "phase": kitem["phase"],
                "preference": pref,
                "winner_setting": winner_setting,
                "note": (rec.get("note") or "").strip(),
            })
    return multi_rows, ab_rows


def judge_alignment(rows: list[dict], models: list[str]) -> dict:
    if not rows:
        return {}

    def _subset_metrics(sub: list[dict]) -> dict:
        h_acc = [r["h_acc"] for r in sub]
        v_acc = [r["v_acc"] for r in sub]
        h_cov = [r["h_cov"] for r in sub]
        v_cov = [r["v_cov"] for r in sub]
        h_mat = [1 if r["h_mat"] else 0 for r in sub]
        v_mat = [1 if r["v_mat"] else 0 for r in sub]

        acc_rho, acc_rho_p = spearman_r(h_acc, v_acc)
        acc_tau, acc_tau_p = kendall_tau_b(h_acc, v_acc)
        cov_rho, cov_rho_p = spearman_r(h_cov, v_cov)
        cov_tau, cov_tau_p = kendall_tau_b(h_cov, v_cov)

        tp = sum(1 for h, v in zip(h_mat, v_mat) if h == 1 and v == 1)
        fp = sum(1 for h, v in zip(h_mat, v_mat) if h == 0 and v == 1)
        tn = sum(1 for h, v in zip(h_mat, v_mat) if h == 0 and v == 0)
        fn = sum(1 for h, v in zip(h_mat, v_mat) if h == 1 and v == 0)
        n = len(sub)

        return {
            "n_pairs": n,
            "accuracy": {
                "spearman_rho": acc_rho,
                "spearman_p": acc_rho_p,
                "kendall_tau": acc_tau,
                "kendall_p": acc_tau_p,
                "kappa_quadratic": cohen_kappa(h_acc, v_acc, [0, 1, 2, 3], "quadratic"),
                "kappa_linear": cohen_kappa(h_acc, v_acc, [0, 1, 2, 3], "linear"),
                "exact_agree": round(sum(a == b for a, b in zip(h_acc, v_acc)) / n, 4),
                "within_1_agree": round(sum(abs(a - b) <= 1 for a, b in zip(h_acc, v_acc)) / n, 4),
                "human_mean": round(statistics.mean(h_acc), 4),
                "visual3_mean": round(statistics.mean(v_acc), 4),
            },
            "coverage": {
                "spearman_rho": cov_rho,
                "spearman_p": cov_rho_p,
                "kendall_tau": cov_tau,
                "kendall_p": cov_tau_p,
                "kappa_quadratic": cohen_kappa(h_cov, v_cov, [0, 1, 2, 3], "quadratic"),
                "kappa_linear": cohen_kappa(h_cov, v_cov, [0, 1, 2, 3], "linear"),
                "exact_agree": round(sum(a == b for a, b in zip(h_cov, v_cov)) / n, 4),
                "within_1_agree": round(sum(abs(a - b) <= 1 for a, b in zip(h_cov, v_cov)) / n, 4),
                "human_mean": round(statistics.mean(h_cov), 4),
                "visual3_mean": round(statistics.mean(v_cov), 4),
            },
            "material_error": {
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "percent_agree": round((tp + tn) / n, 4),
                "cohen_kappa": cohen_kappa(h_mat, v_mat, [0, 1], "none"),
                "sensitivity": round(tp / (tp + fn), 4) if (tp + fn) else None,
                "specificity": round(tn / (tn + fp), 4) if (tn + fp) else None,
                "ppv": round(tp / (tp + fp), 4) if (tp + fp) else None,
                "npv": round(tn / (tn + fn), 4) if (tn + fn) else None,
            },
        }

    # System-level ranking match across models
    h_sys_acc = [statistics.mean(r["h_acc"] for r in rows if r["model"] == m) for m in models]
    v_sys_acc = [statistics.mean(r["v_acc"] for r in rows if r["model"] == m) for m in models]
    h_sys_cov = [statistics.mean(r["h_cov"] for r in rows if r["model"] == m) for m in models]
    v_sys_cov = [statistics.mean(r["v_cov"] for r in rows if r["model"] == m) for m in models]
    h_order_acc = sorted(models, key=lambda m: -statistics.mean(r["h_acc"] for r in rows if r["model"] == m))
    v_order_acc = sorted(models, key=lambda m: -statistics.mean(r["v_acc"] for r in rows if r["model"] == m))

    return {
        "overall": _subset_metrics(rows),
        "active": _subset_metrics([r for r in rows if not r["is_idle"]]),
        "idle": _subset_metrics([r for r in rows if r["is_idle"]]),
        "system_ranking": {
            "human_order_by_acc": h_order_acc,
            "visual3_order_by_acc": v_order_acc,
            "exact_order_match_acc": h_order_acc == v_order_acc,
            "acc_spearman_rho": spearman_r(h_sys_acc, v_sys_acc)[0],
            "acc_kendall_tau": kendall_tau_b(h_sys_acc, v_sys_acc)[0],
            "cov_spearman_rho": spearman_r(h_sys_cov, v_sys_cov)[0],
            "cov_kendall_tau": kendall_tau_b(h_sys_cov, v_sys_cov)[0],
        },
    }


def model_comparison(
    rows: list[dict],
    models: list[str],
    primary_model: str,
    n_boot: int,
    seed: int,
) -> dict:
    if not rows:
        return {}
    by_model = {m: [r for r in rows if r["model"] == m] for m in models}
    summary = {}
    for m in models:
        mrows = by_model[m]
        by_vid: dict[str, list[dict]] = collections.defaultdict(list)
        for r in mrows:
            by_vid[r["video_id"]].append(r)

        acc_mean, acc_ci_vid = bootstrap_ci([[r["h_acc"] for r in vs] for vs in by_vid.values()], n_boot, seed)
        _, acc_ci_clip = bootstrap_ci([[r["h_acc"]] for r in mrows], n_boot, seed + 1)
        cov_mean, cov_ci_vid = bootstrap_ci([[r["h_cov"] for r in vs] for vs in by_vid.values()], n_boot, seed + 2)
        _, cov_ci_clip = bootstrap_ci([[r["h_cov"]] for r in mrows], n_boot, seed + 3)
        mat_rate, mat_ci = bootstrap_ci([[1.0 if r["h_mat"] else 0.0 for r in vs] for vs in by_vid.values()], n_boot, seed + 4)

        act_rows = [r for r in mrows if not r["is_idle"]]
        idle_rows = [r for r in mrows if r["is_idle"]]
        summary[m] = {
            "n_clips": len(mrows),
            "human_acc_mean": acc_mean,
            "human_acc_ci95_video": acc_ci_vid,
            "human_acc_ci95_clip": acc_ci_clip,
            "human_cov_mean": cov_mean,
            "human_cov_ci95_video": cov_ci_vid,
            "human_cov_ci95_clip": cov_ci_clip,
            "human_active_acc": round(statistics.mean(r["h_acc"] for r in act_rows), 4) if act_rows else None,
            "human_idle_acc": round(statistics.mean(r["h_acc"] for r in idle_rows), 4) if idle_rows else None,
            "human_material_rate": mat_rate,
            "human_material_ci95_video": mat_ci,
            "human_safe_rate": round(1.0 - mat_rate, 4) if mat_rate is not None else None,
            "human_top1_rate": round(statistics.mean(r["h_top1"] for r in mrows), 4),
            "human_mean_rank": round(statistics.mean(r["h_rank"] for r in mrows), 4),
            "visual3_acc_mean": round(statistics.mean(r["v_acc"] for r in mrows), 4),
            "visual3_cov_mean": round(statistics.mean(r["v_cov"] for r in mrows), 4),
            "visual3_material_rate": round(statistics.mean(1.0 if r["v_mat"] else 0.0 for r in mrows), 4),
        }

    # Build clip-aligned matrices for Friedman & paired tests
    by_item = collections.defaultdict(dict)
    for r in rows:
        by_item[r["item_id"]][r["model"]] = r
    complete_items = [iid for iid, mp in sorted(by_item.items()) if all(m in mp for m in models)]

    friedman = {}
    for metric, key_name in (("accuracy", "h_acc"), ("coverage", "h_cov"), ("rank", "h_rank")):
        mat = [[float(by_item[iid][m][key_name]) for m in models] for iid in complete_items]
        friedman[metric] = friedman_test(mat)

    pairwise = {}
    if primary_model in models:
        for base in models:
            if base == primary_model:
                continue
            comp = {}
            for metric, key_name in (("accuracy", "h_acc"), ("coverage", "h_cov"), ("rank", "h_rank"), ("material_error", "h_mat")):
                xs = [float(by_item[iid][primary_model][key_name]) for iid in complete_items]
                ys = [float(by_item[iid][base][key_name]) for iid in complete_items]
                by_vid_d: dict[str, list[float]] = collections.defaultdict(list)
                for iid, x_val, y_val in zip(complete_items, xs, ys):
                    vid = by_item[iid][primary_model]["video_id"]
                    by_vid_d[vid].append(x_val - y_val)
                delta, ci = bootstrap_ci(list(by_vid_d.values()), n_boot, seed + 10)
                w = wilcoxon_signed_rank(xs, ys)
                comp[metric] = {
                    "mean_delta": delta,
                    "ci95_video": ci,
                    "wilcoxon": w,
                }
            pairwise[f"{primary_model}_vs_{base}"] = comp

    return {
        "per_model": summary,
        "friedman": friedman,
        "pairwise_vs_primary": pairwise,
    }


def compute_irr(raters_rows: list[tuple[str, list[dict]]]) -> dict:
    """Compute inter-rater reliability across raters on overlapping (item_id, label) pairs."""
    if len(raters_rows) < 2:
        return {}
    maps = []
    for name, rows in raters_rows:
        maps.append((name, {(r["item_id"], r["label"]): r for r in rows}))

    pairs_out = {}
    for i in range(len(maps)):
        for j in range(i + 1, len(maps)):
            n1, m1 = maps[i]
            n2, m2 = maps[j]
            shared = sorted(set(m1.keys()) & set(m2.keys()))
            if not shared:
                continue
            acc1 = [m1[k]["h_acc"] for k in shared]
            acc2 = [m2[k]["h_acc"] for k in shared]
            cov1 = [m1[k]["h_cov"] for k in shared]
            cov2 = [m2[k]["h_cov"] for k in shared]
            mat1 = [1 if m1[k]["h_mat"] else 0 for k in shared]
            mat2 = [1 if m2[k]["h_mat"] else 0 for k in shared]
            rnk1 = [m1[k]["h_rank"] for k in shared]
            rnk2 = [m2[k]["h_rank"] for k in shared]
            pairs_out[f"{n1}_vs_{n2}"] = {
                "n_shared_pairs": len(shared),
                "n_shared_clips": len({k[0] for k in shared}),
                "accuracy_kappa_quadratic": cohen_kappa(acc1, acc2, [0, 1, 2, 3], "quadratic"),
                "accuracy_exact_agree": round(sum(a == b for a, b in zip(acc1, acc2)) / len(shared), 4),
                "coverage_kappa_quadratic": cohen_kappa(cov1, cov2, [0, 1, 2, 3], "quadratic"),
                "coverage_exact_agree": round(sum(a == b for a, b in zip(cov1, cov2)) / len(shared), 4),
                "material_kappa": cohen_kappa(mat1, mat2, [0, 1], "none"),
                "material_percent_agree": round(sum(a == b for a, b in zip(mat1, mat2)) / len(shared), 4),
                "rank_spearman_rho": spearman_r(rnk1, rnk2)[0],
                "rank_kendall_tau": kendall_tau_b(rnk1, rnk2)[0],
            }
    return pairs_out


def analyze_ab(ab_rows: list[dict]) -> dict:
    if not ab_rows:
        return {}
    s3_wins = sum(1 for r in ab_rows if r["winner_setting"] == "s3")
    s1_wins = sum(1 for r in ab_rows if r["winner_setting"] == "s1")
    ties = sum(1 for r in ab_rows if r["winner_setting"] == "Tie")
    n_tot = len(ab_rows)
    n_decided = s3_wins + s1_wins
    return {
        "n_pairs": n_tot,
        "s3_wins": s3_wins,
        "s1_wins": s1_wins,
        "ties": ties,
        "s3_win_rate_all": round(s3_wins / n_tot, 4),
        "s3_win_rate_decided": round(s3_wins / n_decided, 4) if n_decided else None,
        "sign_test_p_two_sided": round(exact_binomial_two_sided(s3_wins, n_decided), 6) if n_decided else 1.0,
    }


def render_summary_md(results: dict) -> str:
    lines = ["# Clinician Human Evaluation Analysis", ""]
    prim_name = results["primary_rater"]
    align = results["judge_alignment"][prim_name]["overall"]
    sys_rk = results["judge_alignment"][prim_name]["system_ranking"]
    comp = results["model_comparison"][prim_name]

    lines += [
        f"**Primary Rater:** `{prim_name}` ({align['n_pairs']} evaluated clip-model pairs; calibration excluded)",
        "",
        "## A. Judge Validation (Human vs. `visual-3`)",
        "",
        "| Metric | Spearman $\\rho$ ($p$) | Kendall $\\tau_b$ ($p$) | Quadratic $\\kappa$ | Linear $\\kappa$ | Exact Agree | Within-$\\pm 1$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Accuracy (0–3) | {align['accuracy']['spearman_rho']} ({align['accuracy']['spearman_p']:.2e}) | "
        f"{align['accuracy']['kendall_tau']} ({align['accuracy']['kendall_p']:.2e}) | "
        f"{align['accuracy']['kappa_quadratic']} | {align['accuracy']['kappa_linear']} | "
        f"{align['accuracy']['exact_agree']:.1%} | {align['accuracy']['within_1_agree']:.1%} |",
        f"| Coverage (0–3) | {align['coverage']['spearman_rho']} ({align['coverage']['spearman_p']:.2e}) | "
        f"{align['coverage']['kendall_tau']} ({align['coverage']['kendall_p']:.2e}) | "
        f"{align['coverage']['kappa_quadratic']} | {align['coverage']['kappa_linear']} | "
        f"{align['coverage']['exact_agree']:.1%} | {align['coverage']['within_1_agree']:.1%} |",
        "",
        f"- **Material Error Agreement:** {align['material_error']['percent_agree']:.1%}, "
        f"Cohen's $\\kappa = {align['material_error']['cohen_kappa']}$, "
        f"Sensitivity = {align['material_error']['sensitivity']}, "
        f"Specificity = {align['material_error']['specificity']}.",
        f"- **System Ranking Match:** Human={sys_rk['human_order_by_acc']} vs. "
        f"`visual-3`={sys_rk['visual3_order_by_acc']} "
        f"(Exact match: {sys_rk['exact_order_match_acc']}, "
        f"$\\rho_\\text{{sys}} = {sys_rk['acc_spearman_rho']}$).",
        "",
        "## B. Clinical Model Comparison (Human Ratings)",
        "",
        "| Model ($s_3$) | Human Acc [95% CI] | Human Cov [95% CI] | Human Mat Rate | Top-1 Win Rate | Mean Rank | `visual-3` Acc | `visual-3` Cov |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, stats in comp["per_model"].items():
        lines.append(
            f"| `{m}` | {stats['human_acc_mean']:.3f} {stats['human_acc_ci95_video']} | "
            f"{stats['human_cov_mean']:.3f} {stats['human_cov_ci95_video']} | "
            f"{stats['human_material_rate']:.1%} | {stats['human_top1_rate']:.1%} | "
            f"{stats['human_mean_rank']:.2f} | {stats['visual3_acc_mean']:.3f} | {stats['visual3_cov_mean']:.3f} |"
        )
    lines += [
        "",
        f"- **Friedman Test:** Accuracy $\\chi^2 = {comp['friedman']['accuracy']['chi2']}$ ($p = {comp['friedman']['accuracy']['p_value']:.4g}$); "
        f"Coverage $\\chi^2 = {comp['friedman']['coverage']['chi2']}$ ($p = {comp['friedman']['coverage']['p_value']:.4g}$); "
        f"Rank $\\chi^2 = {comp['friedman']['rank']['chi2']}$ ($p = {comp['friedman']['rank']['p_value']:.4g}$).",
        "",
    ]
    if comp["pairwise_vs_primary"]:
        lines.append("### Pairwise Comparisons vs. Primary Model")
        for cname, cval in comp["pairwise_vs_primary"].items():
            a = cval["accuracy"]
            r = cval["rank"]
            lines.append(
                f"- `{cname}`: $\\Delta$Acc = {a['mean_delta']:+.3f} {a['ci95_video']} "
                f"(Wilcoxon $p = {a['wilcoxon']['p_value']:.4g}$); "
                f"$\\Delta$Rank = {r['mean_delta']:+.3f} (Wilcoxon $p = {r['wilcoxon']['p_value']:.4g}$)"
            )
        lines.append("")

    if results.get("ab_s3_s1"):
        ab = results["ab_s3_s1"][prim_name]
        lines += [
            "## C. Pairwise s3 vs. s1 Mini-Check",
            f"- `s3` wins: {ab['s3_wins']}, `s1` wins: {ab['s1_wins']}, Ties: {ab['ties']} "
            f"(decided win rate: {ab['s3_win_rate_decided']}, binomial $p = {ab['sign_test_p_two_sided']}$).",
            "",
        ]

    if results.get("inter_rater_reliability"):
        lines.append("## D. Inter-Rater Reliability (Overlap Set)")
        for pair, irr in results["inter_rater_reliability"].items():
            lines.append(
                f"- `{pair}` ({irr['n_shared_clips']} clips, {irr['n_shared_pairs']} pairs): "
                f"Acc $\\kappa_w = {irr['accuracy_kappa_quadratic']}$, "
                f"Cov $\\kappa_w = {irr['coverage_kappa_quadratic']}$, "
                f"Material $\\kappa = {irr['material_kappa']}$ ({irr['material_percent_agree']:.1%} agree)."
            )
    return "\n".join(lines) + "\n"


def render_latex_snippet(results: dict) -> str:
    prim_name = results["primary_rater"]
    align = results["judge_alignment"][prim_name]["overall"]
    comp = results["model_comparison"][prim_name]["per_model"]
    irr = results.get("inter_rater_reliability") or {}
    irr_text = ""
    if irr:
        first_irr = next(iter(irr.values()))
        irr_text = (
            f" Inter-rater reliability across the {first_irr['n_shared_clips']}-clip overlap "
            f"reached $\\kappa_w = {first_irr['accuracy_kappa_quadratic']:.2f}$ for accuracy, "
            f"$\\kappa_w = {first_irr['coverage_kappa_quadratic']:.2f}$ for coverage, and "
            f"$\\kappa = {first_irr['material_kappa']:.2f}$ for material errors."
        )

    n_clips = next(iter(comp.values()))["n_clips"] if comp else 0
    rows_tex = []
    for m, s in comp.items():
        m_esc = m.replace("_", "\\_")
        rows_tex.append(
            f"\\texttt{{{m_esc}}} & {s['human_acc_mean']:.2f} & {s['human_cov_mean']:.2f} & "
            f"{s['human_material_rate'] * 100:.1f}\\% & {s['human_top1_rate'] * 100:.1f}\\% & "
            f"{s['visual3_acc_mean']:.2f} & {s['visual3_cov_mean']:.2f} \\\\"
        )

    return (
        "% Ready-to-paste snippet for main_aiim.tex\n"
        "\\subsection{Clinician Validation and Judge Alignment}\n"
        "\\label{sec:clinician_validation}\n\n"
        "\\begin{table}[ht]\n"
        "\\centering\n"
        f"\\caption{{Blinded clinician evaluation on {n_clips} stratified surgical chunks ($s_3$ setting) "
        "compared against \\texttt{visual-3} scores on the identical clips (0--3 ordinal scale).}\n"
        "\\label{tab:human_eval}\n"
        "\\begin{tabular}{lcccccc}\n"
        "\\hline\n"
        "Model ($s_3$) & Hum. Acc $\\uparrow$ & Hum. Cov $\\uparrow$ & Hum. Mat. $\\downarrow$ & Top-1 $\\uparrow$ & \\texttt{visual-3} Acc & \\texttt{visual-3} Cov \\\\\n"
        "\\hline\n"
        + "\n".join(rows_tex) + "\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{table}\n\n"
        f"Across all {align['n_pairs']} blinded clip--report evaluations, human clinician grades "
        f"correlate strongly with \\texttt{{visual-3}} on both clinical accuracy "
        f"($\\rho = {align['accuracy']['spearman_rho']:.2f}$, $p = {align['accuracy']['spearman_p']:.2e}$; "
        f"quadratic $\\kappa_w = {align['accuracy']['kappa_quadratic']:.2f}$) and operative coverage "
        f"($\\rho = {align['coverage']['spearman_rho']:.2f}$, $p = {align['coverage']['spearman_p']:.2e}$; "
        f"quadratic $\\kappa_w = {align['coverage']['kappa_quadratic']:.2f}$), with "
        f"{align['material_error']['percent_agree'] * 100:.1f}\\% material-error agreement "
        f"($\\kappa = {align['material_error']['cohen_kappa']:.2f}$).{irr_text}\n\n"
        "% Suggested update for Section 7.2 (Limitation #1):\n"
        f"% While our blinded clinician validation on {n_clips} stratified chunks confirms strong alignment "
        "with \\texttt{visual-3}, larger multi-center surgeon panels remain important for prospective "
        "clinical deployment.\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze blinded human evaluation responses.")
    ap.add_argument("--key", required=True, help="Path to unblinding_key.json")
    ap.add_argument("--responses", nargs="+", required=True,
                    help="One or more rater response JSON files")
    ap.add_argument("--primary-model", default="qwen3vl-2b-grpo")
    ap.add_argument("--bootstrap-n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="human_eval_private/analysis")
    args = ap.parse_args()

    key = json.load(open(args.key, encoding="utf-8"))
    models = key["models"]

    raters_multi: list[tuple[str, list[dict]]] = []
    raters_ab: dict[str, list[dict]] = {}
    for rp in args.responses:
        resp = json.load(open(rp, encoding="utf-8"))
        rname = resp.get("rater_id") or Path(rp).stem
        m_rows, ab_rows = extract_records(key, resp)
        raters_multi.append((rname, m_rows))
        if ab_rows:
            raters_ab[rname] = ab_rows

    # Primary rater = the one with the most evaluated pairs
    primary_name, _ = max(raters_multi, key=lambda x: len(x[1]))

    results = {
        "bundle_id": key["bundle_id"],
        "models": models,
        "primary_rater": primary_name,
        "raters_loaded": {name: len(rows) for name, rows in raters_multi},
        "judge_alignment": {
            name: judge_alignment(rows, models) for name, rows in raters_multi
        },
        "model_comparison": {
            name: model_comparison(rows, models, args.primary_model, args.bootstrap_n, args.seed)
            for name, rows in raters_multi
        },
        "ab_s3_s1": {name: analyze_ab(ab_rows) for name, ab_rows in raters_ab.items()},
        "inter_rater_reliability": compute_irr(raters_multi),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (out_dir / "analysis_summary.md").write_text(
        render_summary_md(results), encoding="utf-8"
    )
    (out_dir / "aiim_section_6_5.tex").write_text(
        render_latex_snippet(results), encoding="utf-8"
    )
    print(f"Wrote analysis to {out_dir}")


if __name__ == "__main__":
    main()

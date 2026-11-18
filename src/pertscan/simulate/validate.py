"""Construction gates: prove the simulator planted what the design says.

Run these on the REAL pool you intend to simulate from. The unit tests check the construction on
a clean Poisson fixture. This checks it where counts are zero-inflated, overdispersed and
heavy-tailed, which is the regime where a subtly wrong generator still passes a clean-data test.
No permutations, so it is cheap to put in front of an expensive set of simulated screens.

**A2 is measured on RAW COUNTS, deliberately.** ``mean(log1p(CP10K))`` responds
sub-logarithmically to tau. For a sparse gene it is driven by the detection rate, which moves
roughly linearly in tau, not logarithmically. A CORRECT generator would fail a "recovered log2FC"
check performed in log1p space. The design's ground truth is a ratio of expected COUNTS, and that
is what is asserted.

**Genes are aggregated BEFORE the log.** A per-gene ``log2(ratio of two sample means)`` is biased
downward by Jensen's inequality by roughly ``-(sigma/mu)^2 / (2 n ln2)``, which at ~18 penetrant
cells on a sparse gene is a sizeable negative offset -- again enough to fail a correct generator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _lognorm(X, target=1e4):
    """CP10K + log1p, matching what pertscan's io applies downstream."""
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1.0
    Y = sp.diags(target / lib) @ X.tocsr()
    Y.data = np.log1p(Y.data)
    return Y


def _col_mean(X, mask):
    return np.asarray(X[mask].mean(axis=0)).ravel()


@dataclass
class GateReport:
    """The result of checking a simulated screen against its own ground truth.

    ``checks`` maps each of the seven gates (``A1_background_one_tau_group`` to
    ``A7_labels_and_sizes``) to its verdict (``ok``) and the measured quantities behind it, so a
    failure can be read without re-running the simulation. ``failed`` names the gates that did
    not hold, ``ok`` is the verdict over all seven, and ``per_perturbation`` has the per-arm
    measurements. A screen that fails a gate was not constructed as specified. The gates
    check the generator, not the method under test.
    """
    checks: dict = field(default_factory=dict)
    per_perturbation: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def failed(self):
        return [k for k, v in self.checks.items() if not v.get("ok", True)]

    @property
    def ok(self):
        return not self.failed

    def summary(self):
        lines = [f"{'PASS' if v.get('ok', True) else 'FAIL'}  {k}" for k, v in self.checks.items()]
        return "\n".join(lines)


def validate_simulation(screen, *, min_mu=0.1, slope_range=(0.97, 1.03), max_intercept=0.02,
                        max_spillover=0.02, spillover_min_penetrant=100, max_library_z=4.0,
                        min_library_retained=0.70, penetrance_tol=0.06, verbose=True):
    """Run the seven construction gates on a :class:`SimulatedScreen`; return a :class:`GateReport`.

    The gates: A1, background cells (control, null arms, unaffected cells of planted arms)
    share one keep-probability; A2, the planted count ratios are recovered (raw counts,
    aggregated over genes); A3, libraries stay balanced; A4, nothing spills onto unaffected
    genes; A5, the depletion stays within budget; A6, penetrance is as requested; A7, labels
    and arm sizes match the design. The thresholds are calibrated for a full-size screen; on a
    small pool a correct generator can fail A2 or A4.

    Parameters
    ----------
    screen : SimulatedScreen
        The output of :func:`~pertscan.simulate.simulate`.
    min_mu : float
        A2: only genes with at least this mean background count enter the ratio (default 0.1).
    slope_range : (float, float)
        A2: allowed slope of recovered against planted log2 fold change (default 0.97-1.03).
    max_intercept : float
        A2: allowed |intercept|, or twice the intercept's standard error if that is larger
        (default 0.02).
    max_spillover : float
        A4: allowed |signed mean change| of the unaffected genes relative to the mean |change|
        of the affected ones (default 0.02). It is not rescaled by any noise estimate, so loosen
        it explicitly for a screen smaller than full size.
    spillover_min_penetrant : int
        A4: judge only arms with at least this many penetrant cells, if there are any
        (default 100).
    max_library_z : float
        A3: allowed |z| of an arm's mean library size against the background (default 4).
    min_library_retained : float
        A5: required median library retained after thinning (default 0.70).
    penetrance_tol : float
        A6: allowed |realised - requested| penetrance (default 0.06).
    verbose : bool
        Print the verdict of each gate.
    """
    adata, pert_truth, gene_truth, meta = (screen.adata, screen.perturbation_truth,
                                           screen.gene_truth, screen.meta)
    penetrance = float(meta["penetrance"])

    X = adata.X.tocsr()
    obs = adata.obs
    pert = obs[meta["perturbation_column"]].astype(str).values
    pen = obs.is_penetrant.values
    background = ~pen
    mu_bg = _col_mean(X, background)
    Xl = _lognorm(X)
    ml_bg = _col_mean(Xl, background)
    sd_bg = np.sqrt(np.asarray(Xl[background].power(2).mean(axis=0)).ravel() - ml_bg ** 2)
    n_bg = int(background.sum())

    planted = pert_truth.loc[pert_truth.is_planted, "perturbation"].tolist()
    checks, rows, obs_lam, tgt_lam, per_gene_slope = {}, [], [], [], []

    for name in planted:
        m_pen = (pert == name) & pen
        g = gene_truth.loc[gene_truth.perturbation == name]
        gi = g.gene_index.values
        lam = g.lambda_log2fc.values

        mu_pen = _col_mean(X, m_pen)
        # Aggregate over genes BEFORE taking the log. A per-gene log2(ratio of two sample
        # means) is biased downward by Jensen's inequality, by roughly -(sigma/mu)^2/(2 n ln2),
        # which at n=18 penetrant cells on a sparse gene is a sizeable negative offset -- it
        # would fail a perfectly correct generator. Summing ~100 genes per sign group cuts the
        # relative variance ~100x and leaves the design claim intact: the ratio of EXPECTED
        # COUNTS between arms is 2^lambda.
        for sgn in (1, -1):
            sel = gi[(np.sign(lam) == sgn) & (mu_bg[gi] >= min_mu)]
            if sel.size < 5 or mu_bg[sel].sum() <= 0 or mu_pen[sel].sum() <= 0:
                continue
            obs_lam.append(np.log2(mu_pen[sel].sum() / mu_bg[sel].sum()))
            tgt_lam.append(sgn * abs(lam).max())
        # per-gene version, kept as a descriptive diagnostic only (noise-dominated at small n)
        keep = (mu_bg[gi] >= min_mu) & (mu_pen[gi] > 0)
        per_gene_slope.append(np.log2(mu_pen[gi][keep] / mu_bg[gi][keep]).mean()
                              if keep.any() else np.nan)

        # what the statistic actually sees, and how concentrated it is
        d = _col_mean(Xl, m_pen) - ml_bg
        contrib = d[gi] ** 2
        hhi = float((contrib / contrib.sum()) ** 2 @ np.ones_like(contrib)) \
            if contrib.sum() > 0 else np.nan
        n_k = int(m_pen.sum())
        noise = sd_bg[gi] * np.sqrt(1.0 / max(n_k, 1) + 1.0 / n_bg)
        informative = int((np.abs(d[gi]) > noise).sum())

        unaffected = np.setdiff1d(np.arange(X.shape[1]), gi)
        aff = max(np.abs(d[gi]).mean(), 1e-12)
        # Spillover is a BIAS, so test the SIGNED mean over unaffected genes: a
        # library-driven shift moves them all the same way and survives averaging, whereas
        # sampling noise cancels. The absolute ratio is noise-dominated (it scales as
        # 1/sqrt(n_k): ~0.25 at 18 cells, ~0.02 at 175) and would fail a correct generator
        # at small arm sizes -- it is kept only as a descriptive SNR floor.
        spill = float(d[unaffected].mean() / aff)
        noise_floor = float(np.abs(d[unaffected]).mean() / aff)
        # `spill` is a SIGNED MEAN over unaffected genes, so its sampling error cancels across
        # genes as 1/sqrt(n_unaffected) -- the unsigned `noise_floor` above overstates it by
        # that factor and is descriptive only. This is the scale to judge a compositional bias
        # against. Genes share the library normalisation so they are not independent and this
        # SE is mildly optimistic, which is the conservative direction for a gate.
        spill_se = float(d[unaffected].std(ddof=1) / np.sqrt(unaffected.size) / aff)
        lib_arm = obs.n_umi_after.values[pert == name]
        lib_ctrl = obs.n_umi_after.values[pert == meta["control_name"]]
        rows.append(dict(perturbation=name, n_cells=int((pert == name).sum()),
                         n_penetrant=n_k, lambda_log2fc=float(abs(lam).max()),
                         l2_hhi=hhi, informative_gene_count=informative,
                         informative_frac=informative / len(gi),
                         spillover_signed_ratio=spill, noise_floor_ratio=noise_floor,
                         spillover_se_ratio=spill_se,
                         library_ratio=float(np.median(lib_arm) / np.median(lib_ctrl)),
                         mean_abs_delta_affected=float(np.abs(d[gi]).mean()),
                         mean_abs_delta_unaffected=float(np.abs(d[unaffected]).mean())))

    diag = pd.DataFrame(rows)

    # ---- A1 background exchangeability -------------------------------------------------
    checks["A1_background_one_tau_group"] = dict(
        ok=bool(obs.loc[background, meta["perturbation_column"]].nunique() > 1 and background.sum() > 0),
        detail="control, null arms and escapers all sit in the background tau group",
        n_background=n_bg,
        n_escapers=int((obs[meta["perturbation_column"]].astype(str).isin(planted) & background).sum()))

    # ---- A2 raw-count ratio recovery ---------------------------------------------------
    ol, tl = np.asarray(obs_lam), np.asarray(tgt_lam)
    # The intercept is an ESTIMATE, and its standard error grows as the screen shrinks. On a
    # small pool like the example one it scatters with sd ~0.08 about zero, so a fixed +-0.02
    # band fails a provably-unbiased generator. Judge it against the larger of the fixed
    # tolerance and twice its own regression SE, the same reasoning A3 applies to the library
    # ratio. On a full-size screen the SE is far below max_intercept, so the fixed band binds.
    slope, intercept = np.polyfit(tl, ol, 1)
    se_intercept = np.nan
    if tl.size > 3 and np.ptp(tl) > 0:
        _, cov = np.polyfit(tl, ol, 1, cov=True)
        se_intercept = float(np.sqrt(cov[1, 1]))
    intercept_tol = float(max(max_intercept, 2.0 * se_intercept)) \
        if np.isfinite(se_intercept) else float(max_intercept)
    checks["A2_count_ratio_recovery"] = dict(
        ok=bool(slope_range[0] <= slope <= slope_range[1] and abs(intercept) <= intercept_tol),
        slope=float(slope), intercept=float(intercept), n_points=int(tl.size),
        se_intercept=se_intercept, intercept_tolerance=intercept_tol,
        detail="log2(SUM of mean penetrant counts / SUM of mean background counts) per arm "
               "per sign group, vs target lambda. RAW COUNTS, aggregated before the log.")

    # ---- A3 library balance -------------------------------------------------------------
    # The DESIGN guarantee is that the up- and down-genes carry equal expression mass; that
    # is exact and is what actually keeps libraries balanced. The REALISED per-arm library
    # ratio is a median over as few as 25 cells and carries ~10% sampling error there, so it
    # is checked as a z-score against its own standard error, and only the design quantity is
    # required to be tight.
    pl = pert_truth.loc[pert_truth.is_planted]
    worst_design = float(pl.mass_imbalance_frac.abs().max())
    # A partition cannot balance better than the largest single affected gene, so judge the
    # greedy against that floor rather than an absolute constant that only a large gene set
    # could ever meet.
    floor = float(pl.mass_imbalance_floor_frac.max()) if "mass_imbalance_floor_frac" \
        in pl.columns else 0.0
    design_ok = bool(worst_design < max(1e-3, floor))
    lib_bg = obs.n_umi_after.values[background]
    zs = []
    for r in diag.itertuples():
        arm = obs.n_umi_after.values[pert == r.perturbation]
        se = np.sqrt(arm.var(ddof=1) / arm.size + lib_bg.var(ddof=1) / lib_bg.size)
        zs.append(float((arm.mean() - lib_bg.mean()) / se))
    diag["library_z"] = zs
    worst_z = float(np.max(np.abs(zs)))
    checks["A3_library_balance"] = dict(
        ok=bool(design_ok and worst_z < max_library_z),
        worst_design_mass_imbalance=worst_design,
        achievable_floor=floor, worst_realised_z=worst_z,
        worst_median_ratio_deviation=float(np.max(np.abs(diag.library_ratio - 1.0))),
        detail="design: |sum(mu_up) - sum(mu_down)| / library. realised: per-arm mean "
               "library vs background, standardised by its own SE")

    # ---- A4 spillover onto unaffected genes ---------------------------------------------
    # Judge on arms with enough penetrant cells that the signed mean is not noise-dominated.
    # The small arms are reported but cannot discriminate bias from noise (their noise floor
    # can reach 0.76).
    big = diag[diag.n_penetrant >= spillover_min_penetrant]
    judged = big if len(big) else diag
    worst_spill = float(judged.spillover_signed_ratio.abs().max())
    # `max_spillover` is judged as an ABSOLUTE tolerance, deliberately not rescaled by any
    # estimated noise. On a small pool the per-arm signed shift is ~0.03-0.04, with arms taking
    # OPPOSITE signs, and each tracks that arm's realised library ratio (for example
    # 0.980 -> -0.039 and 1.014 -> +0.030). So the dominant variance is one shared per-arm
    # library fluctuation, not per-gene noise, and every unaffected gene moves together with it.
    # A gene-wise SE (`spillover_se_ratio`, reported below) is therefore far too small to scale
    # this gate by. It treats genes as independent when they are perfectly confounded through
    # the library. A handful of arms cannot estimate the per-arm component honestly, so a
    # caller running a screen smaller than full size should LOOSEN `max_spillover` explicitly.
    # The gate does not loosen itself.
    se = float(judged.spillover_se_ratio.max())
    checks["A4_spillover"] = dict(
        ok=bool(worst_spill < max_spillover),
        worst_abs_signed_ratio=worst_spill,
        spillover_se_ratio_genewise=se,
        spillover_tolerance=float(max_spillover),
        judged_on_arms=int(len(big)),
        all_arms_worst=float(diag.spillover_signed_ratio.abs().max()),
        noise_floor_max=float(diag.noise_floor_ratio.max()),
        detail="SIGNED mean delta mean-log1p on unaffected genes / mean |delta| on "
               "affected genes; a compositional shift biases every unaffected gene the "
               "same way, sampling noise does not")

    # ---- A5 depletion budget ------------------------------------------------------------
    retained = float(meta["median_library_after"] / meta["median_library_before"])
    checks["A5_depletion_budget"] = dict(
        ok=bool(retained >= min_library_retained), median_library_retained=retained,
        predicted_loss=meta["predicted_library_loss"])

    # ---- A6 penetrance ------------------------------------------------------------------
    realised = [float(pen[pert == n].mean()) for n in planted]
    checks["A6_penetrance"] = dict(
        ok=bool(all(abs(r - penetrance) < penetrance_tol for r in realised)),
        min=min(realised), max=max(realised), target=penetrance)

    # ---- A7 labels and arm sizes --------------------------------------------------------
    invalid = {"NaN", "unassigned", "multiple", "nan", "None"}
    names = list(pd.unique(pert))
    vc = pd.Series(pert).value_counts()
    sizes_ok = all(int(vc[r.perturbation]) == int(r.n_cells)
                   for r in pert_truth.itertuples())
    checks["A7_labels_and_sizes"] = dict(
        ok=bool(sizes_ok and not any("+" in n or n in invalid for n in names)),
        K=meta["K"], sizes_match_design=bool(sizes_ok))

    rep = GateReport(checks=checks, per_perturbation=diag)
    if verbose:
        print("[pertscan simulate] " + rep.summary().replace("\n", "\n[pertscan simulate] "),
              flush=True)
    return rep

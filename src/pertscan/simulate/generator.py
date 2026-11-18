"""Plant synthetic perturbations with exact ground truth on a real control pool.

Cells are drawn from ONE population and assigned to arms at random, so every gene is null unless
an effect is planted -- the null is true by construction, not by assumption. Effects are planted
by binomial thinning of raw UMI counts BEFORE any preprocessing, so a planted effect passes
through normalisation exactly as a real one would.

The construction that makes this work with a SHARED control arm: tau is per (group, gene), not
per arm. Thinning can only remove counts, so up-regulating a gene for perturbation k means
thinning it in every cell EXCEPT k's penetrant ones. Every non-penetrant cell (control, null
arm, escaper) therefore carries an identical tau, which is why background depletion costs
POWER but never FDR VALIDITY.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import anndata as ad
import numpy as np
import pandas as pd

from .design import assign_arms, plan_sizes
from .genes import (DEFAULT_MIN_DETECTION, DEFAULT_N_STRATA, balance_signs,
                    draw_affected_genes, expression_strata)
from .pool import load_control_pool, pool_fingerprint
from .rng import make_streams, stream_fingerprint
from .thin import apply_ballast, build_tau, predict_library_loss, thin_counts


@dataclass
class SimulatedScreen:
    """A simulated screen and its exact ground truth."""
    adata: ad.AnnData
    perturbation_truth: pd.DataFrame
    gene_truth: pd.DataFrame
    meta: dict = field(default_factory=dict)

    def _as_tuple(self):
        return (self.adata, self.perturbation_truth, self.gene_truth, self.meta)

    def __iter__(self):
        """Unpack as ``adata, pert_truth, gene_truth, meta``."""
        return iter(self._as_tuple())

    def __getitem__(self, i):
        """Index like the 4-tuple ``(adata, perturbation_truth, gene_truth, meta)``."""
        return self._as_tuple()[i]

    def __len__(self):
        return 4

    def pertscan_kwargs(self, **overrides):
        """Arguments for :func:`pertscan.run_permutation_test` on this screen.

        Sets the min-cell filters to the SMALLEST arm. pertscan defaults them to 40, which would
        silently drop every arm below that -- a designed 25-cell probe would simply vanish.
        """
        kw = dict(partition_column=self.meta["partition_column"],
                  perturbation_column=self.meta["perturbation_column"],
                  control_condition=self.meta["control_name"],
                  already_normalized=False,
                  min_cells_per_perturbation=self.meta["min_arm_size"],
                  min_cells_per_pert_per_ct=self.meta["min_arm_size"])
        kw.update(overrides)
        return kw

    def write(self, out_dir, *, write_h5ad=False):
        import json, os
        os.makedirs(out_dir, exist_ok=True)
        written = []
        for name, df in (("truth_perturbation.tsv", self.perturbation_truth),
                         ("truth_gene.tsv", self.gene_truth)):
            df.to_csv(f"{out_dir}/{name}", sep="\t", index=False)
            written.append(f"{out_dir}/{name}")
        with open(f"{out_dir}/meta.json", "w") as fh:
            json.dump(self.meta, fh, indent=2, default=str)
        written.append(f"{out_dir}/meta.json")
        if write_h5ad:
            self.adata.write_h5ad(f"{out_dir}/simulated.h5ad")
            written.append(f"{out_dir}/simulated.h5ad")
        return written


def simulate(pool, probes, *, master_seed, n_control, null_probe_sizes=(), filler_sizes=(),
             penetrance=0.7, n_strata=DEFAULT_N_STRATA, min_detection=DEFAULT_MIN_DETECTION,
             max_library_loss=0.25, target_library_loss=None, max_planted_fraction=None,
             matched_null=False, perturbation_column="perturbation", control_name="control",
             name_format="sim_{:04d}", partition_column="partition", partition_value="all",
             thin_block_rows=4096, verbose=True):
    """Simulate one screen.

    Parameters
    ----------
    pool : AnnData, str or PathLike
        The control-cell pool, or the path of its ``.h5ad``. ``.X`` must be raw integer counts
        in canonical CSR (see :func:`~pertscan.simulate.pool.check_count_pool`).
    probes : sequence of :class:`~pertscan.simulate.design.Probe`
        The planted perturbations, IN THE ORDER the ``genes`` and ``penetrance`` RNG streams
        will consume them. Sorting or de-duplicating the list changes the output.
    master_seed : int
        Seed of every RNG stream (:func:`~pertscan.simulate.rng.make_streams`). The same pool,
        design, seed and numpy version give the same screen.
    n_control : int
        Cells in the shared control arm.
    null_probe_sizes : sequence of int
        Null arms (no effect) at fixed sizes, to measure false calls as a function of arm size.
    filler_sizes : sequence of int
        Sizes to draw further null arms from until the pool is used up, so that the fraction of
        planted perturbations is realistic. Empty (default): the median planted size.
    penetrance : float
        Fraction of a planted arm's cells that carry the effect (default 0.7), unless a probe
        sets its own.
    n_strata, min_detection : int, float
        Affected genes are drawn evenly across ``n_strata`` expression strata of the genes
        detected in at least ``min_detection`` of the pool's cells.
    max_library_loss : float
        Refuse a design whose predicted background library loss exceeds this (default 0.25).
    target_library_loss : float or None
        If set, rescale every keep-probability so that the background library loss is exactly
        this, the same for every design ("ballast"). Planted fold changes are unchanged. It
        must be at least the design's own loss and at most ``max_library_loss``, so a target
        above the default 0.25 needs ``max_library_loss`` raised as well.
    max_planted_fraction : float or None
        Refuse a design whose fraction of planted arms exceeds this.
    matched_null : bool
        Build the matched twin: identical arms, sizes and background tau, but no cell is
        penetrant. The effects -- and hence the background depletion -- are still built, so
        the two datasets differ ONLY in the tau applied to would-be penetrant cells. A twin
        with no thinning at all would confound signal leakage with sequencing depth.
    perturbation_column, control_name, name_format : str
        ``.obs`` column of the arm labels, the control arm's label, and the format of the other
        arms' labels (``sim_0001``, ...) unless a probe names itself.
    partition_column, partition_value : str
        ``.obs`` column of the screen's single partition level and its value.
    thin_block_rows : int
        Accepted but not used: the thinning step always runs in blocks of 4,096 rows.
    verbose : bool
        Print progress.

    Returns
    -------
    SimulatedScreen
        ``.adata`` (raw counts), ``.perturbation_truth``, ``.gene_truth`` and ``.meta``.
    """
    def log(m):
        if verbose:
            print(f"[pertscan simulate] {m}", flush=True)

    adata_pool = load_control_pool(pool, verbose=verbose)
    counts = adata_pool.X.tocsr()
    obs_index = np.asarray(adata_pool.obs_names, dtype=object)
    var = adata_pool.var
    fingerprint = pool_fingerprint(counts, adata_pool.obs_names, adata_pool.var_names)

    probes = list(probes)
    if not probes:
        raise ValueError("probes is empty -- a screen needs at least one planted perturbation")
    pi0 = bool(matched_null)

    rng = make_streams(master_seed)
    n_pool, n_genes = counts.shape

    planted_sizes = [int(p.n_cells) for p in probes]
    null_probe_sizes = [int(n) for n in null_probe_sizes]
    empirical_sizes = np.asarray(filler_sizes if len(filler_sizes) else [int(np.median(planted_sizes))],
                                 dtype=int)
    plan = plan_sizes(n_pool, n_control, planted_sizes, null_probe_sizes,
                      empirical_sizes, rng["sizes"])
    if max_planted_fraction is not None and len(probes) / len(plan) > max_planted_fraction:
        raise ValueError(
            f"planted fraction pi1 = {len(probes)}/{len(plan)} = {len(probes)/len(plan):.3f} "
            f"exceeds max_planted_fraction={max_planted_fraction}; a real screen's planted "
            f"fraction is small, and a high pi1 makes the pooled null unrepresentative")
    probe_names = {j: p.name for j, p in enumerate(probes, start=1) if p.name}
    arm, names = assign_arms(n_pool, n_control, plan, rng["arms"], control_name=control_name,
                             name_format=name_format, probe_names=probe_names)

    # Drop the unassigned remainder (< one realistic-null draw). These cells belong to no
    # arm; keeping them would fold them into whichever arm their index happened to hit.
    keep = arm >= 0
    if not keep.all():
        log(f"dropping {int((~keep).sum()):,} leftover cells that fit no arm")
        counts, arm, obs_index = counts[keep], arm[keep], obs_index[keep]
        n_pool = int(keep.sum())

    # Gene statistics come AFTER the drop so eligibility, strata and the library-loss
    # guardrail all describe the matrix actually being thinned.
    mu = np.asarray(counts.mean(axis=0)).ravel()               # mean raw count per gene
    detection = np.asarray((counts > 0).mean(axis=0)).ravel()
    eligible = np.flatnonzero((detection >= min_detection) & (mu > 0))
    log(f"{eligible.size:,}/{n_genes:,} genes eligible (detected in >= "
        f"{min_detection:.0%} of {n_pool:,} control cells)")

    n_planted = len(probes)
    log(f"K={len(plan)} perturbations "
        f"({n_planted} planted, {len(null_probe_sizes)} null size-probes, "
        f"{len(plan) - n_planted - len(null_probe_sizes)} realistic nulls), "
        f"pi1={n_planted / len(plan):.3f}, control={n_control:,}")

    # --- effects ------------------------------------------------------------------------
    strata = expression_strata(mu, eligible, n_strata)
    effects, gene_rows, pert_rows = [], [], []
    penetrant = np.zeros(n_pool, dtype=bool)
    stratum_of = np.full(n_genes, -1, dtype=np.int32)
    for i, s in enumerate(strata):
        stratum_of[s] = i

    for j, _p in enumerate(probes, start=1):
        lam, n_aff, n_cells = float(_p.log2fc), int(_p.n_affected_genes), int(_p.n_cells)
        pen = penetrance if _p.penetrance is None else float(_p.penetrance)
        genes = draw_affected_genes(strata, n_aff, rng["genes"])
        sign, mass_up, mass_down = balance_signs(genes, mu, rng["signs"])
        # The effects (and hence tau, and hence the BACKGROUND depletion) are built even for
        # the pi0 twin. Only the penetrant mask is withheld. That is what makes it a
        # *matched* twin: both datasets thin background cells identically, so they differ
        # ONLY in the tau applied to would-be penetrant cells, and any difference in the
        # nulls' z is attributable purely to planted signal leaking into the permutation
        # null. A twin with no thinning at all would confound leakage with sequencing depth.
        for g in genes:
            effects.append((j, int(g), float(sign[int(g)]) * lam))
        if not pi0:
            in_arm = np.flatnonzero(arm == j)
            k = int(round(pen * in_arm.size))
            penetrant[rng["penetrance"].choice(in_arm, size=k, replace=False)] = True
        for g in genes:
            sgn = sign[int(g)]
            gene_rows.append(dict(perturbation=names[j], gene_index=int(g),
                                  expression_stratum=int(stratum_of[g]),
                                  mu_control_counts=float(mu[g]), sign=int(sgn),
                                  lambda_log2fc=float(sgn * lam)))
        marginal = pen * 2.0 ** lam + (1.0 - pen)
        pert_rows.append(dict(
            perturbation=names[j], role="planted" if not pi0 else "planted_as_null",
            is_planted=(not pi0), n_cells=n_cells, n_affected_genes=n_aff,
            lambda_log2fc=float(lam), penetrance=pen if not pi0 else 0.0,
            marginal_log2fc_up=float(np.log2(marginal)),
            n_up=int(sum(1 for v in sign.values() if v > 0)),
            n_down=int(sum(1 for v in sign.values() if v < 0)),
            sum_mu_up=mass_up, sum_mu_down=mass_down,
            mass_imbalance_frac=float(abs(mass_up - mass_down) / mu.sum()),
            # no partition can beat the largest single affected gene's mass -- this is the
            # floor the greedy is judged against, not an arbitrary constant
            mass_imbalance_floor_frac=float(mu[genes].max() / mu.sum())))
    for j, (role, n_cells) in enumerate(plan, start=1):
        if role == "planted":
            continue
        pert_rows.append(dict(perturbation=names[j], role=role, is_planted=False,
                              n_cells=n_cells, n_affected_genes=0, lambda_log2fc=0.0,
                              penetrance=0.0, marginal_log2fc_up=0.0, n_up=0, n_down=0,
                              sum_mu_up=0.0, sum_mu_down=0.0, mass_imbalance_frac=0.0,
                              mass_imbalance_floor_frac=0.0))

    # --- tau, guardrail, thinning --------------------------------------------------------
    tau = build_tau(n_genes, effects, n_planted)
    loss = predict_library_loss(mu, tau[0])

    # --- ballast: hold sequencing depth constant across datasets ------------------------
    # Depletion depends on the design (sparsity, magnitude, how many arms share a gene), so
    # without this it is COLLINEAR with whichever axis varies between datasets. In the
    # magnitude-within design, where sparsity varies between datasets, sparsity and depth are
    # fully collinear. On one real pool, 99.6% / 97.9% / 92.2% / 69.2% of the library is
    # retained at S = 10 / 50 / 200 / 1000. "top-N 1000 wins at S=1000" then cannot be told
    # apart from "top-N 1000 wins at 69% depth".
    #
    # Ballast removes this exactly. Scaling the WHOLE tau matrix by a scalar c cancels in every
    # ratio tau[j,g]/tau[0,g], so every planted log2FC is preserved bit-for-bit while the
    # realised depth becomes a design constant. c <= 1 always, because depletion can only be
    # added. Every design is brought down to the depth of the most-depleted one, never the
    # reverse.
    ballast = 1.0
    if target_library_loss is not None:
        tau, ballast = apply_ballast(tau, mu, target_library_loss, loss)
        log(f"ballast {ballast:.4f}: background loss {loss:.1%} -> "
            f"{target_library_loss:.1%} (depth held constant across datasets)")
        loss = predict_library_loss(mu, tau[0])
    log(f"predicted background library loss {loss:.1%}")
    if loss > max_library_loss:
        raise ValueError(
            f"predicted background library loss {loss:.1%} exceeds max_library_loss "
            f"{max_library_loss:.1%}. The design is valid but runs at a much lower effective "
            f"depth than the real data; lower n_affected_genes or the largest lambda.")

    tau_group = np.zeros(n_pool, dtype=np.int32)
    tau_group[penetrant] = arm[penetrant]                # penetrant cells -> their own row
    thinned = thin_counts(counts, tau_group, tau, rng["thin"])

    lib_before = np.asarray(counts.sum(axis=1)).ravel()
    lib_after = np.asarray(thinned.sum(axis=1)).ravel()
    log(f"median library {np.median(lib_before):.0f} -> {np.median(lib_after):.0f} "
        f"({np.median(lib_after) / np.median(lib_before):.1%} retained); "
        f"nnz/cell {counts.nnz / n_pool:.0f} -> {thinned.nnz / n_pool:.0f}")

    obs = pd.DataFrame({
        perturbation_column: pd.Categorical([names[a] for a in arm]),
        **({partition_column: pd.Categorical([partition_value] * n_pool)}
           if partition_column else {}),
        "is_penetrant": penetrant,
        "n_umi_before": lib_before,
        "n_umi_after": lib_after,
    }, index=obs_index)
    adata = ad.AnnData(X=thinned, obs=obs)
    if var is not None and len(var) == adata.n_vars:
        # Without this the AnnData gets default integer var_names and the real gene names are
        # lost -- which breaks anything downstream that identifies genes by name.
        v = var.copy()
        v.index = pd.Index([str(x) for x in var.index])
        adata.var = v

    gene_truth = pd.DataFrame(gene_rows)
    if not gene_truth.empty:
        gene_truth["tau_background"] = tau[0, gene_truth.gene_index.values]
        jj = gene_truth.perturbation.map({names[j]: j for j in range(1, n_planted + 1)})
        gene_truth["tau_penetrant"] = tau[jj.values, gene_truth.gene_index.values]
        gene_truth["expected_count_ratio"] = (gene_truth.tau_penetrant
                                              / gene_truth.tau_background)
    sparsities = sorted({int(p.n_affected_genes) for p in probes})
    lams = sorted({float(p.log2fc) for p in probes})
    meta = dict(master_seed=master_seed, n_pool=int(n_pool), n_genes=int(n_genes),
                n_control=int(n_control), K=len(plan), n_planted=int(n_planted),
                pi1=float(n_planted / len(plan)), penetrance=float(penetrance),
                n_affected_genes=(sparsities[0] if len(sparsities) == 1 else sparsities),
                sparsities=sparsities, lambdas=lams,
                crossing=("sparsity_x_cells" if len(sparsities) > 1
                          else "magnitude_x_cells"),
                probe_sizes=sorted({int(p.n_cells) for p in probes}),
                null_probe_reps=len(null_probe_sizes), n_strata=int(n_strata),
                min_detection=float(min_detection), n_eligible_genes=int(eligible.size),
                target_library_loss=target_library_loss, ballast_factor=float(ballast),
                pi0=bool(pi0), predicted_library_loss=loss,
                median_library_before=float(np.median(lib_before)),
                median_library_after=float(np.median(lib_after)),
                nnz_per_cell_before=float(counts.nnz / n_pool),
                nnz_per_cell_after=float(thinned.nnz / n_pool))
    meta.update(perturbation_column=perturbation_column,
                partition_column=partition_column, control_name=control_name,
                matched_null=bool(pi0), min_arm_size=int(min(n for _, n in plan)),
                pool_fingerprint=fingerprint, rng_states=stream_fingerprint(rng))
    return SimulatedScreen(adata, pd.DataFrame(pert_rows), gene_truth, meta)
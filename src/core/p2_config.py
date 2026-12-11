"""
═══════════════════════════════════════════════════════════════════════════════
p2_config.py — phase-2: MCFL design study, robustness, baselines, confirmation
═══════════════════════════════════════════════════════════════════════════════

Single source of truth for phase 2, exactly as ab_config.py is for phase 1.
Requires the phase-1 zero-shot cache (caches/f000_r0) — every head-side
experiment runs on cached features, so each variant costs minutes, not hours.

HOW THIS MAPS TO THE PAPER
──────────────────────────
DESIGN_GRID        → the MCFL ablation table (+ the gate-vs-n_mods figure)
CONFIRM_*          → the "is the selection real?" table (fresh seeds)
AVAILABILITY       → the robustness-index paragraph
SUBGROUP / DCA     → the fairness + clinical-utility paragraphs
baselines          → the comparison table every medical-AI paper needs
═══════════════════════════════════════════════════════════════════════════════
"""
import os

import ab_config as C

P2_ROOT   = os.path.join(C.WORK_DIR, "phase2")
P2_RESULT = os.path.join(P2_ROOT, "results")
P2_FEAT   = os.path.join(P2_ROOT, "baseline_features")

# ── A. MCFL design grid ──────────────────────────────────────────────────────
# Every entry trains heads ONLY, on the retained zero-shot cache. ~9 min each.
DESIGN_GRID = [
    # the incumbent = exactly the phase-1 MCFL head (per-channel LayerScale)
    dict(gid="channel_g1e-3",  gate_type="channel", gate_init=1e-3),
    # init sensitivity
    dict(gid="channel_g1e-2",  gate_type="channel", gate_init=1e-2),
    dict(gid="channel_g1e-4",  gate_type="channel", gate_init=1e-4),
    # granularity: is per-channel structure needed at all?
    dict(gid="scalar_g1e-3",   gate_type="scalar",  gate_init=1e-3),
    # availability-conditioned gating — the new idea. softplus(MLP(delta)),
    # zero-initialised so it starts as a constant LayerScale and LEARNS the
    # delta-dependence. Hypothesis: gate opens as modalities are lost.
    dict(gid="delta_g1e-3",    gate_type="delta",   gate_init=1e-3),
    dict(gid="delta_g1e-2",    gate_type="delta",   gate_init=1e-2),
    # the decisive control: NO gate. If ungated MCFL matches gated MCFL, the
    # gate is not the contribution — report that honestly.
    dict(gid="nogate",         gate_type="none",    gate_init=1.0),
    # exact-zero init + 20 epochs of gate-only training (body frozen): the
    # classical warmup alternative to near-zero LayerScale init. Tests the
    # gradient-starvation argument in RadiomicsHead's gate docstring.
    dict(gid="channel_warm20", gate_type="channel", gate_init=0.0,
         gate_warmup=20),
    # capacity: is one MCFL block the bottleneck?
    dict(gid="channel_depth2", gate_type="channel", gate_init=1e-3,
         mcfl_depth=2),
    dict(gid="delta_depth2",   gate_type="delta",   gate_init=1e-3,
         mcfl_depth=2),
]
assert len({d["gid"] for d in DESIGN_GRID}) == len(DESIGN_GRID)

DESIGN_SEEDS    = [42, 1042]          # 2 seeds for the sweep
INCUMBENT_GID   = "channel_g1e-3"     # paired comparisons are vs THIS row
SELECTION_TASKS = ["idh", "grade"]    # codel is a chance-level negative
                                      # control, not a selection criterion

CONFIRM_TAGS  = ["f000_r0", "f100_r0"]                # zero-shot + best-Dice FT
CONFIRM_SEEDS = [42, 1042, 2042, 3042, 4042]          # 5 fresh seeds
# ── set AFTER seeing the design results ────────────────────────────────────
# All gated variants are statistically indistinguishable (spread ~0.003,
# Holm p >= 0.054) while nogate is consistently worst on AUC, ECE, AURC and
# the robustness scenarios. Confirming winner-vs-incumbent would re-prove a
# known null; the fresh-seed comparison worth running is GATE vs NO GATE.
CONFIRM_GIDS = ["channel_g1e-3", "nogate"]
# ── B. robustness scenarios ──────────────────────────────────────────────────
# Independent per-modality availability for the "realistic clinic" scenario.
AVAILABILITY = {"FLAIR": 0.95, "T1ce": 0.80, "T1": 0.90, "T2": 0.85}
SUBGROUP_MIN_N = 30
DCA_THRESHOLDS = [round(0.05 + 0.05 * i, 2) for i in range(19)]  # 0.05 … 0.95

# variants that get the expensive extras (subgroup tables, decision curves)
FOCUS_VARIANTS = ("frac0.00_mcfl0", "frac0.00_mcfl1", "design_channel_g1e-3",
                  "design_nogate", "design_delta_g1e-3")

for _d in (P2_ROOT, P2_RESULT, P2_FEAT):
    os.makedirs(_d, exist_ok=True)

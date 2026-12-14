#!/usr/bin/env python3
"""
simulate_ibs_project.py - M6 end-to-end IBS project simulation harness.

Runs a 50-component synthetic IBS project through the full AI + governance
pipeline TWICE per seed:

  Arm 1 - Blockchain-enabled
      Stage A (real XGBoost) -> Stage B (calibrated AP) -> Stage C rules
      -> on-chain governance (GovernanceEngine + ComplianceCertificate)

  Arm 2 - Manual baseline
      Literature-calibrated conventional-process figures from the project
      one-pager (no ML, no blockchain).

KPIs (five project targets):
  1. Contamination rate reduction (manual vs blockchain residual)
  2. Material recovery efficiency (reuse + recycle %)
  3. Compliance verification time (seconds)
  4. Surplus component traceability (registry query latency)
  5. Waste hotspot prediction accuracy (Stage A on simulated cohort)

Governance coherence rule (M6 - implement exactly):
  Stage B confidence BELOW 0.55 -> MANUAL_REVIEW, NO automated BatchRejected.
  Automated rejection ONLY when confidence >= 0.55 AND contamination condition met
  (ground-truth Moderate/High contamination AND condition score < 0.65).

  MANUAL_REVIEW items are excluded from KPI 1 and KPI 2 automated accounting;
  deferral rate is reported separately with a per-material breakdown.

Multi-seed stability:
  Decision/model KPIs (1, 2, 5) run across MULTI_SEEDS.
  On-chain timing KPIs (3, 4) run on-chain for ON_CHAIN_TIMING_SEED only
  (50 components x 5 txs is slow; other seeds use off-chain pipeline only).
  This split is documented in outputs and printed in the summary.

PREREQUISITES:
    Besu network running, registry + governance deployed.

USAGE (from the repository root):
    python scripts/simulate_ibs_project.py

Writes:
    outputs/kpi_results.json
    outputs/kpi_comparison.csv
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from eth_account import Account
from web3 import Web3
from web3.exceptions import ContractLogicError

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from integration_layer import (  # noqa: E402
    CONTAMINATION_CONDITION_MAX,
    GOVERNANCE_DEPLOYMENT_PATH,
    MANUFACTURER_KEY_PATH,
    MANUFACTURER_RPC,
    POC_ROOT,
    _connect,
    _load_key,
    _send_tx,
    stage_a_verdict,
    stage_b_verdict,
    stage_c_verdict,
    submit_verdicts_onchain,
)
from load_models import (  # noqa: E402
    STAGE_A_DATASET_PATH,
    STAGE_A_MODEL_PATH,
    load_stage_a_model,
    normalise_stage_b_material,
)
from stage_c_disposition import STAGE_B_CONFIDENCE_THRESHOLD  # noqa: E402

REGISTRY_DEPLOYMENT_PATH = POC_ROOT / "outputs" / "registry_deployment.json"
KPI_RESULTS_PATH = POC_ROOT / "outputs" / "kpi_results.json"
KPI_CSV_PATH = POC_ROOT / "outputs" / "kpi_comparison.csv"

# ---------------------------------------------------------------------------
# Simulation configuration
# ---------------------------------------------------------------------------

N_COMPONENTS = 50
MULTI_SEEDS = [42, 43, 44, 45, 46]
ON_CHAIN_TIMING_SEED = 42  # Representative seed for measured on-chain KPIs 3 & 4

# KPI targets (project one-pager / prior milestones)
TARGET_CONTAMINATION_REDUCTION_PCT = 50.0   # >= 50% reduction vs manual
TARGET_RECOVERY_EFFICIENCY_PCT = 80.0      # >= 80% reuse+recycle (blockchain)
TARGET_COMPLIANCE_TIME_SECONDS = 4 * 3600   # <= 4 hours
TARGET_TRACEABILITY_SECONDS = 60.0          # < 60 s registry lookup
TARGET_HOTSPOT_ACCURACY_PCT = 75.0          # >= 75% (expected ~77.65%)

# ---------------------------------------------------------------------------
# Manual baseline - literature-calibrated ranges from the project one-pager
# ---------------------------------------------------------------------------
# Source: IBS project one-pager (M6 manual baseline section). Conventional
# sorting / compliance processes without AI or blockchain traceability.
#
#   Contamination: manual sorting leaves 20-40% residual contamination.
#   Recovery: manual process achieves ~60-70% material recovery.
#   Compliance: manual reporting takes days to weeks.
#   Traceability: near-zero visibility (not queryable / very high lookup time).
#   Hotspot prediction: no predictive capability (N/A).
# ---------------------------------------------------------------------------

MANUAL_CONTAMINATION_RATE_RANGE = (0.20, 0.40)
MANUAL_RECOVERY_EFFICIENCY_RANGE = (0.60, 0.70)
MANUAL_COMPLIANCE_DAYS_RANGE = (3, 21)          # days to weeks
MANUAL_TRACEABILITY_SECONDS_RANGE = (86400, 604800)  # 1-7 days; not queryable on-chain


@contextlib.contextmanager
def _silence_stdout() -> Any:
    """Suppress verbose integration_layer prints during batch on-chain runs."""
    saved = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = saved


def _is_ground_truth_contaminated(contamination_level: str) -> bool:
    """Moderate/High contamination levels from the training dataset taxonomy."""
    return contamination_level in ("Moderate", "High")


def apply_governance_coherence(
    stage_b_confidence_0_100: int,
    stage_c_decision: str,
    contamination_level: str,
    condition_score: float,
) -> bool:
    """
    M6 governance coherence rule.

    Returns whether submitContaminationVerdict should set contaminated=True
    (triggering BatchRejected on-chain). Low-confidence detections NEVER
    auto-reject - they defer to MANUAL_REVIEW instead.
    """
    conf_float = stage_b_confidence_0_100 / 100.0

    # Rule 1: below automation threshold -> no automated rejection.
    if stage_c_decision == "MANUAL_REVIEW" or conf_float < STAGE_B_CONFIDENCE_THRESHOLD:
        return False

    # Rule 2: confident detection requires corroborating contamination signals.
    actually_contaminated = _is_ground_truth_contaminated(contamination_level)
    physical_risk = float(condition_score) < CONTAMINATION_CONDITION_MAX
    return actually_contaminated and physical_risk


def build_synthetic_project(seed: int, n: int = N_COMPONENTS) -> list[dict[str, Any]]:
    """
    Build a 50-component IBS project cohort.

    Feature vectors are bootstrapped from ibs_waste_hotspot_dataset.csv so
    Stage A receives inputs drawn from the same distributions as training.
    Each component also gets a simulated condition score and on-chain provenance.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    df = pd.read_csv(STAGE_A_DATASET_PATH)
    model = load_stage_a_model()
    feature_names = list(model.feature_names_in_)

    # Bootstrap rows - preserves joint feature distributions from training data.
    sampled = df.sample(n=n, replace=True, random_state=seed)

    components: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(sampled.iterrows()):
        # Condition skewed high (typical IBS surplus stock) with some poor items.
        condition_score = round(float(np_rng.beta(5.0, 1.8)), 3)

        is_surplus = bool(int(row.get("is_surplus", 0)))
        provenance = {
            "shipmentStatus": "surplus" if is_surplus else "manufactured",
            "componentType": str(row["component_type"]).lower().replace(" ", "_"),
            "age_days": int(rng.randint(5, 6000)),
        }

        material_raw = str(row["material"])
        stage_b_material = normalise_stage_b_material(material_raw)

        features = {col: row[col] for col in feature_names}

        components.append(
            {
                "sim_id": f"IBS-M6-{seed:04d}-{idx + 1:03d}",
                "dataset_row_id": str(row["component_id"]),
                "features": features,
                "material_raw": material_raw,
                "material": stage_b_material,
                "condition_score": condition_score,
                "provenance": provenance,
                "contamination_level": str(row["contamination_level"]),
                "high_waste_flag": int(row["high_waste_flag"]),
                "supplier_name": str(row.get("supplier_name", "Unknown")),
                "component_type": str(row["component_type"]),
            }
        )

    return components


def run_manual_baseline(seed: int) -> dict[str, Any]:
    """
    Model the conventional manual process using one-pager literature ranges.

    No ML inference - these are sampled baseline figures for comparison only.
    """
    rng = random.Random(seed + 10_000)

    contamination_rate = rng.uniform(*MANUAL_CONTAMINATION_RATE_RANGE)
    recovery_efficiency = rng.uniform(*MANUAL_RECOVERY_EFFICIENCY_RANGE)
    compliance_days = rng.uniform(*MANUAL_COMPLIANCE_DAYS_RANGE)
    traceability_seconds = rng.uniform(*MANUAL_TRACEABILITY_SECONDS_RANGE)

    return {
        "arm": "manual_baseline",
        "seed": seed,
        "contamination_residual_rate": round(contamination_rate, 4),
        "contamination_residual_pct": round(contamination_rate * 100, 2),
        "recovery_efficiency_rate": round(recovery_efficiency, 4),
        "recovery_efficiency_pct": round(recovery_efficiency * 100, 2),
        "compliance_verification_seconds": round(compliance_days * 86400, 1),
        "compliance_verification_hours": round(compliance_days * 24, 2),
        "traceability_query_seconds": round(traceability_seconds, 1),
        "traceability_query_ms": round(traceability_seconds * 1000, 1),
        "traceability_queryable": False,
        "hotspot_prediction_accuracy_pct": None,
        "hotspot_prediction_note": "No predictive hotspot capability (one-pager baseline)",
        "manual_review_deferral_rate_pct": None,
    }


def _ensure_registered(
    w3: Web3,
    registry: Any,
    oracle: Account,
    component: dict[str, Any],
) -> None:
    """Register component on ComponentRegistry if not already present."""
    cid = component["sim_id"]
    try:
        existing = registry.functions.getComponent(cid).call()
        if existing[8]:
            return
    except ContractLogicError:
        pass

    _send_tx(
        w3,
        oracle,
        registry.functions.registerComponent(
            cid,
            component.get("supplier_name", "IBS Plant"),
            component["material_raw"],
            component["component_type"],
            f"Slot-{component['sim_id'][-3:]}",
            component["provenance"]["shipmentStatus"],
            oracle.address,
        ),
        label="registerComponent",
    )


def run_blockchain_arm(
    components: list[dict[str, Any]],
    *,
    seed: int,
    on_chain: bool,
) -> dict[str, Any]:
    """
    Run the real integration pipeline for every component.

    When on_chain=True, register components, submit verdicts, issue certificates,
    and measure compliance + traceability timings on the live Besu network.
    """
    w3: Web3 | None = None
    registry = None
    governance = None
    oracle: Account | None = None

    if on_chain:
        w3 = _connect(MANUFACTURER_RPC)
        registry_deployment = json.loads(REGISTRY_DEPLOYMENT_PATH.read_text(encoding="utf-8"))
        governance_deployment = json.loads(GOVERNANCE_DEPLOYMENT_PATH.read_text(encoding="utf-8"))
        registry = w3.eth.contract(
            address=registry_deployment["contract_address"],
            abi=registry_deployment["abi"],
        )
        governance = w3.eth.contract(
            address=governance_deployment["governance_engine"]["contract_address"],
            abi=governance_deployment["governance_engine"]["abi"],
        )
        oracle = Account.from_key(_load_key(MANUFACTURER_KEY_PATH))

    per_component: list[dict[str, Any]] = []
    compliance_times: list[float] = []
    traceability_times_ms: list[float] = []

    stage_a_correct = 0
    manual_review_materials: Counter[str] = Counter()
    coherence_violations: list[str] = []

    for component in components:
        features = component["features"]
        condition = component["condition_score"]
        material = component["material"]
        provenance = component["provenance"]

        # --- Stage A: real XGBoost ---
        high_risk, score = stage_a_verdict(features)
        predicted_label = int(high_risk)
        actual_label = int(component["high_waste_flag"])
        if predicted_label == actual_label:
            stage_a_correct += 1

        a_out = {"highRisk": high_risk, "score": score}

        # --- Stage B: calibrated test-set AP (integration_layer) ---
        contaminated_raw, b_confidence, b_source = stage_b_verdict(material, condition)
        conf_float = round(b_confidence / 100.0, 4)

        # --- Stage C: existing rules engine ---
        c_out = stage_c_verdict(
            material=material,
            condition=condition,
            stage_b_confidence=conf_float,
            recovery=None,
            provenance=provenance,
        )
        decision = str(c_out["decision"])

        # --- M6 coherence rule: override on-chain contamination flag ---
        contaminated_onchain = apply_governance_coherence(
            b_confidence,
            decision,
            component["contamination_level"],
            condition,
        )

        batch_rejected = contaminated_onchain
        if decision == "MANUAL_REVIEW" and batch_rejected:
            coherence_violations.append(component["sim_id"])

        if decision == "MANUAL_REVIEW":
            manual_review_materials[material] += 1

        b_out = {
            "contaminated": contaminated_onchain,
            "contaminated_raw": contaminated_raw,
            "confidence": b_confidence,
            "confidence_float": conf_float,
            "source": b_source,
            "material": material,
        }

        cert_seconds: float | None = None
        trace_ms: float | None = None

        if on_chain and w3 is not None and registry is not None and oracle is not None:
            _ensure_registered(w3, registry, oracle, component)

            t0 = time.perf_counter()
            with _silence_stdout():
                submit_verdicts_onchain(component["sim_id"], a_out, b_out, c_out)
            cert_seconds = time.perf_counter() - t0
            compliance_times.append(cert_seconds)

            # Traceability KPI - registry lookup latency (milliseconds).
            tq0 = time.perf_counter()
            registry.functions.getComponent(component["sim_id"]).call()
            trace_ms = (time.perf_counter() - tq0) * 1000.0
            traceability_times_ms.append(trace_ms)

            # Post-hoc coherence check against on-chain rejection flag.
            rejected_onchain = governance.functions.isRejected(component["sim_id"]).call()
            if decision == "MANUAL_REVIEW" and rejected_onchain:
                coherence_violations.append(
                    f"{component['sim_id']}: MANUAL_REVIEW but isRejected=True on-chain"
                )
            if batch_rejected != rejected_onchain:
                coherence_violations.append(
                    f"{component['sim_id']}: model reject={batch_rejected} "
                    f"chain isRejected={rejected_onchain}"
                )

        per_component.append(
            {
                "sim_id": component["sim_id"],
                "material": material,
                "contamination_level": component["contamination_level"],
                "ground_truth_contaminated": _is_ground_truth_contaminated(
                    component["contamination_level"]
                ),
                "condition_score": condition,
                "stage_a": {"highRisk": high_risk, "score": score},
                "stage_b": b_out,
                "stage_c": {"decision": decision, "confidence": c_out.get("confidence")},
                "batch_rejected": batch_rejected,
                "manual_review": decision == "MANUAL_REVIEW",
                "compliance_seconds": cert_seconds,
                "traceability_query_ms": trace_ms,
            }
        )

    n = len(components)
    hotspot_accuracy_pct = round(100.0 * stage_a_correct / n, 2)

    # KPI denominators exclude MANUAL_REVIEW (automated accounting only).
    confident = [r for r in per_component if not r["manual_review"]]
    confident_n = len(confident)
    manual_review_n = n - confident_n
    deferral_rate_pct = round(100.0 * manual_review_n / n, 2)

    # KPI 1 - residual contamination among confident auto-processed components.
    if confident_n > 0:
        residual = sum(
            1
            for r in confident
            if r["ground_truth_contaminated"] and not r["batch_rejected"]
        )
        residual_contamination_rate = residual / confident_n
    else:
        residual_contamination_rate = 0.0

    # KPI 2 - recovery efficiency (reuse + recycle) among confident decisions.
    if confident_n > 0:
        recovered = sum(
            1
            for r in confident
            if r["stage_c"]["decision"] in ("REUSE", "RECYCLE")
        )
        recovery_efficiency_rate = recovered / confident_n
    else:
        recovery_efficiency_rate = 0.0

    return {
        "arm": "blockchain_enabled",
        "seed": seed,
        "on_chain": on_chain,
        "n_components": n,
        "manual_review_n": manual_review_n,
        "confident_n": confident_n,
        "manual_review_deferral_rate_pct": deferral_rate_pct,
        "manual_review_material_breakdown": dict(manual_review_materials),
        "residual_contamination_rate": round(residual_contamination_rate, 4),
        "residual_contamination_pct": round(residual_contamination_rate * 100, 2),
        "recovery_efficiency_rate": round(recovery_efficiency_rate, 4),
        "recovery_efficiency_pct": round(recovery_efficiency_rate * 100, 2),
        "hotspot_prediction_accuracy_pct": hotspot_accuracy_pct,
        "compliance_verification_seconds_mean": (
            round(statistics.mean(compliance_times), 3) if compliance_times else None
        ),
        "compliance_verification_seconds_max": (
            round(max(compliance_times), 3) if compliance_times else None
        ),
        "traceability_query_ms_mean": (
            round(statistics.mean(traceability_times_ms), 3) if traceability_times_ms else None
        ),
        "traceability_query_ms_max": (
            round(max(traceability_times_ms), 3) if traceability_times_ms else None
        ),
        "traceability_query_seconds_mean": (
            round(statistics.mean(traceability_times_ms) / 1000.0, 6)
            if traceability_times_ms
            else None
        ),
        "coherence_violations": coherence_violations,
        "per_component": per_component,
    }


def contamination_reduction_pct(manual_rate: float, blockchain_rate: float) -> float:
    """Percent reduction of residual contamination (manual vs blockchain)."""
    if manual_rate <= 0:
        return 0.0
    return round(100.0 * (manual_rate - blockchain_rate) / manual_rate, 2)


def _mean_sd(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "sd": None}
    if len(values) == 1:
        return {"mean": round(values[0], 4), "sd": 0.0}
    return {
        "mean": round(statistics.mean(values), 4),
        "sd": round(statistics.stdev(values), 4),
    }


def aggregate_multi_seed(
    manual_runs: list[dict[str, Any]],
    blockchain_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute mean ± SD across seeds for each KPI."""
    manual_contam = [r["contamination_residual_rate"] for r in manual_runs]
    manual_recovery = [r["recovery_efficiency_rate"] for r in manual_runs]
    manual_compliance = [r["compliance_verification_seconds"] for r in manual_runs]
    manual_trace_s = [r["traceability_query_seconds"] for r in manual_runs]

    bc_contam = [r["residual_contamination_rate"] for r in blockchain_runs]
    bc_recovery = [r["recovery_efficiency_rate"] for r in blockchain_runs]
    bc_accuracy = [r["hotspot_prediction_accuracy_pct"] for r in blockchain_runs]
    bc_deferral = [r["manual_review_deferral_rate_pct"] for r in blockchain_runs]

    reductions = [
        contamination_reduction_pct(m["contamination_residual_rate"], b["residual_contamination_rate"])
        for m, b in zip(manual_runs, blockchain_runs)
    ]

    # On-chain timing: only from runs where on_chain=True.
    on_chain_runs = [r for r in blockchain_runs if r.get("on_chain")]
    bc_compliance = [
        r["compliance_verification_seconds_mean"]
        for r in on_chain_runs
        if r.get("compliance_verification_seconds_mean") is not None
    ]
    bc_trace_s = [
        r["traceability_query_seconds_mean"]
        for r in on_chain_runs
        if r.get("traceability_query_seconds_mean") is not None
    ]

    # Material breakdown for MANUAL_REVIEW - aggregate across seeds.
    material_totals: Counter[str] = Counter()
    for run in blockchain_runs:
        for mat, count in run.get("manual_review_material_breakdown", {}).items():
            material_totals[mat] += count

    coherence_ok = all(len(r.get("coherence_violations", [])) == 0 for r in blockchain_runs)

    agg = {
        "seeds": [r["seed"] for r in blockchain_runs],
        "manual_baseline": {
            "contamination_residual_rate": _mean_sd(manual_contam),
            "recovery_efficiency_rate": _mean_sd(manual_recovery),
            "compliance_verification_seconds": _mean_sd(manual_compliance),
            "traceability_query_seconds": _mean_sd(manual_trace_s),
            "hotspot_prediction_accuracy_pct": {"mean": None, "sd": None},
        },
        "blockchain_enabled": {
            "residual_contamination_rate": _mean_sd(bc_contam),
            "recovery_efficiency_rate": _mean_sd(bc_recovery),
            "hotspot_prediction_accuracy_pct": _mean_sd(bc_accuracy),
            "manual_review_deferral_rate_pct": _mean_sd(bc_deferral),
            "compliance_verification_seconds": _mean_sd(bc_compliance),
            "traceability_query_seconds": _mean_sd(bc_trace_s),
        },
        "contamination_reduction_pct": _mean_sd(reductions),
        "manual_review_material_breakdown_total": dict(material_totals),
        "coherence_rule_held": coherence_ok,
    }
    return agg


def _target_met(value: float | None, target: float, *, higher_is_better: bool) -> bool | None:
    if value is None:
        return None
    if higher_is_better:
        return value >= target
    return value <= target


def build_kpi_table(agg: dict[str, Any], timing_note: str) -> list[dict[str, Any]]:
    """Rows for terminal table and CSV export."""
    manual = agg["manual_baseline"]
    bc = agg["blockchain_enabled"]
    red = agg["contamination_reduction_pct"]

    manual_contam_pct = (manual["contamination_residual_rate"]["mean"] or 0) * 100
    bc_contam_pct = (bc["residual_contamination_rate"]["mean"] or 0) * 100
    red_mean = red["mean"] or 0

    manual_recv_pct = (manual["recovery_efficiency_rate"]["mean"] or 0) * 100
    bc_recv_pct = (bc["recovery_efficiency_rate"]["mean"] or 0) * 100

    bc_compliance = bc["compliance_verification_seconds"]["mean"]
    manual_compliance_h = (manual["compliance_verification_seconds"]["mean"] or 0) / 3600

    bc_trace = bc["traceability_query_seconds"]["mean"]
    manual_trace_h = (manual["traceability_query_seconds"]["mean"] or 0) / 3600

    bc_acc = bc["hotspot_prediction_accuracy_pct"]["mean"]

    rows = [
        {
            "kpi": "1. Contamination Rate Reduction",
            "manual": f"{manual_contam_pct:.2f}% residual",
            "blockchain": f"{bc_contam_pct:.2f}% residual ({red_mean:.2f}% reduction)",
            "target": f">={TARGET_CONTAMINATION_REDUCTION_PCT:.0f}% reduction",
            "met": _target_met(red_mean, TARGET_CONTAMINATION_REDUCTION_PCT, higher_is_better=True),
            "blockchain_mean_sd": f"{bc_contam_pct:.2f}% ± {(bc['residual_contamination_rate']['sd'] or 0)*100:.2f}%",
        },
        {
            "kpi": "2. Material Recovery Efficiency",
            "manual": f"{manual_recv_pct:.2f}%",
            "blockchain": f"{bc_recv_pct:.2f}%",
            "target": f">={TARGET_RECOVERY_EFFICIENCY_PCT:.0f}%",
            "met": _target_met(bc_recv_pct, TARGET_RECOVERY_EFFICIENCY_PCT, higher_is_better=True),
            "blockchain_mean_sd": f"{bc_recv_pct:.2f}% ± {(bc['recovery_efficiency_rate']['sd'] or 0)*100:.2f}%",
        },
        {
            "kpi": "3. Compliance Verification Time",
            "manual": f"{manual_compliance_h:.1f} h (days-weeks)",
            "blockchain": (
                f"{bc_compliance:.3f} s mean" if bc_compliance is not None else "N/A"
            ),
            "target": f"<={TARGET_COMPLIANCE_TIME_SECONDS / 3600:.0f} h",
            "met": _target_met(bc_compliance, TARGET_COMPLIANCE_TIME_SECONDS, higher_is_better=False),
            "blockchain_mean_sd": (
                f"{bc_compliance:.3f} s (seed {ON_CHAIN_TIMING_SEED} only; {timing_note})"
                if bc_compliance is not None
                else "N/A"
            ),
        },
        {
            "kpi": "4. Surplus Component Traceability",
            "manual": f"{manual_trace_h:.1f} h (not queryable)",
            "blockchain": (
                f"{bc_trace * 1000:.2f} ms mean" if bc_trace is not None else "N/A"
            ),
            "target": f"<{TARGET_TRACEABILITY_SECONDS:.0f} s",
            "met": _target_met(bc_trace, TARGET_TRACEABILITY_SECONDS, higher_is_better=False),
            "blockchain_mean_sd": (
                f"{bc_trace * 1000:.2f} ms (seed {ON_CHAIN_TIMING_SEED} only; {timing_note})"
                if bc_trace is not None
                else "N/A"
            ),
        },
        {
            "kpi": "5. Waste Hotspot Prediction Accuracy",
            "manual": "N/A (no predictive capability)",
            "blockchain": f"{bc_acc:.2f}%" if bc_acc is not None else "N/A",
            "target": f">={TARGET_HOTSPOT_ACCURACY_PCT:.0f}%",
            "met": _target_met(bc_acc, TARGET_HOTSPOT_ACCURACY_PCT, higher_is_better=True),
            "blockchain_mean_sd": (
                f"{bc_acc:.2f}% ± {bc['hotspot_prediction_accuracy_pct']['sd'] or 0:.2f}%"
                if bc_acc is not None
                else "N/A"
            ),
        },
    ]
    return rows


def print_comparison_table(rows: list[dict[str, Any]], agg: dict[str, Any]) -> None:
    """Pretty-print the five-KPI comparison for the terminal."""
    print()
    print("=" * 100)
    print("M6 IBS PROJECT SIMULATION - KPI COMPARISON (manual baseline vs blockchain-enabled)")
    print("=" * 100)
    header = f"{'KPI':<42} {'Manual':<22} {'Blockchain':<28} {'Target':<18} {'Met?'}"
    print(header)
    print("-" * len(header))
    for row in rows:
        met = row["met"]
        met_str = "YES" if met is True else ("NO" if met is False else "N/A")
        print(
            f"{row['kpi']:<42} {row['manual']:<22} {row['blockchain']:<28} "
            f"{row['target']:<18} {met_str}"
        )

    deferral = agg["blockchain_enabled"]["manual_review_deferral_rate_pct"]
    d_mean = deferral["mean"]
    d_sd = deferral["sd"]
    print()
    print(
        f"MANUAL_REVIEW deferral rate: {d_mean:.2f}% ± {d_sd:.2f}% "
        f"(excluded from KPI 1 & 2 automated accounting)"
    )
    print("Material breakdown (MANUAL_REVIEW counts across all seeds):")
    breakdown = agg.get("manual_review_material_breakdown_total", {})
    if breakdown:
        total_mr = sum(breakdown.values())
        for mat, count in sorted(breakdown.items(), key=lambda x: -x[1]):
            pct = 100.0 * count / total_mr if total_mr else 0
            print(f"  {mat:<12} {count:>4}  ({pct:.1f}%)")
    else:
        print("  (none)")

    coherence = agg.get("coherence_rule_held", False)
    print()
    print(
        f"Governance coherence rule: {'HELD - no MANUAL_REVIEW + BatchRejected conflicts' if coherence else 'VIOLATED - see per_seed runs'}"
    )
    print("=" * 100)


def write_csv(rows: list[dict[str, Any]]) -> None:
    KPI_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["kpi", "manual", "blockchain", "target", "met", "blockchain_mean_sd"]
    with KPI_CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def main() -> None:
    print("=" * 100)
    print("M6 - 50-component IBS project simulation (blockchain vs manual baseline)")
    print("=" * 100)
    print(f"Components per project : {N_COMPONENTS}")
    print(f"Multi-seed runs        : {MULTI_SEEDS}")
    print(f"On-chain timing seed   : {ON_CHAIN_TIMING_SEED} (KPIs 3 & 4 measured live)")
    print(f"Stage A model          : {STAGE_A_MODEL_PATH}")
    print()

    # Verify network when we need on-chain path.
    if ON_CHAIN_TIMING_SEED in MULTI_SEEDS:
        try:
            w3 = _connect(MANUFACTURER_RPC)
            print(f"Besu RPC connected (block {w3.eth.block_number})")
        except ConnectionError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            print("Start the network: cd network && ./start_network.sh", file=sys.stderr)
            sys.exit(1)

    timing_note = (
        "on-chain timing KPIs measured for one representative seed only; "
        "decision KPIs aggregated across all seeds"
    )

    manual_runs: list[dict[str, Any]] = []
    blockchain_runs: list[dict[str, Any]] = []

    for seed in MULTI_SEEDS:
        print(f"\n--- Seed {seed} ---")
        components = build_synthetic_project(seed)
        manual = run_manual_baseline(seed)
        manual_runs.append(manual)

        on_chain = seed == ON_CHAIN_TIMING_SEED
        print(
            f"  Blockchain arm: {'on-chain (full pipeline)' if on_chain else 'off-chain (model/decision KPIs only)'}"
        )
        bc = run_blockchain_arm(components, seed=seed, on_chain=on_chain)
        blockchain_runs.append(bc)

        print(
            f"  Deferral {bc['manual_review_deferral_rate_pct']:.1f}% | "
            f"Recovery {bc['recovery_efficiency_pct']:.1f}% | "
            f"Residual contam {bc['residual_contamination_pct']:.2f}% | "
            f"Stage A acc {bc['hotspot_prediction_accuracy_pct']:.1f}%"
        )
        if bc["coherence_violations"]:
            print(f"  WARNING coherence violations: {bc['coherence_violations']}")

    agg = aggregate_multi_seed(manual_runs, blockchain_runs)
    table_rows = build_kpi_table(agg, timing_note)
    print_comparison_table(table_rows, agg)

    # Strip verbose per_component from JSON (keep summary per seed).
    seed_summaries = []
    for bc in blockchain_runs:
        summary = {k: v for k, v in bc.items() if k != "per_component"}
        summary["per_component_count"] = len(bc.get("per_component", []))
        seed_summaries.append(summary)

    output = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "simulate_ibs_project.py",
        "methodology": {
            "n_components": N_COMPONENTS,
            "multi_seeds": MULTI_SEEDS,
            "on_chain_timing_seed": ON_CHAIN_TIMING_SEED,
            "timing_kpi_note": timing_note,
            "governance_coherence_rule": (
                "confidence < 0.55 -> MANUAL_REVIEW, no BatchRejected; "
                "auto-reject only when confidence >= 0.55 AND Moderate/High "
                f"contamination AND condition < {CONTAMINATION_CONDITION_MAX}"
            ),
            "manual_baseline_source": "IBS project one-pager (M6 manual baseline ranges)",
            "kpi1_kpi2_exclusion": "MANUAL_REVIEW components excluded from automated accounting",
        },
        "targets": {
            "contamination_reduction_pct": TARGET_CONTAMINATION_REDUCTION_PCT,
            "recovery_efficiency_pct": TARGET_RECOVERY_EFFICIENCY_PCT,
            "compliance_verification_seconds": TARGET_COMPLIANCE_TIME_SECONDS,
            "traceability_query_seconds": TARGET_TRACEABILITY_SECONDS,
            "hotspot_prediction_accuracy_pct": TARGET_HOTSPOT_ACCURACY_PCT,
        },
        "aggregated": agg,
        "kpi_comparison_table": table_rows,
        "per_seed": {
            "manual_baseline": manual_runs,
            "blockchain_enabled": seed_summaries,
        },
    }

    KPI_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    KPI_RESULTS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    write_csv(table_rows)

    print(f"\nResults JSON : {KPI_RESULTS_PATH}")
    print(f"Comparison CSV: {KPI_CSV_PATH}")
    print("M6 simulation complete.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""R15.5.0: per-checkpoint causal identity controls for R14 primary aligners.

Evaluation only.  No PINN training, no alignment optimization, no objective
changes.  The script loads each saved Standard / PDE-reweighted aligner,
reconstructs the R14 locked test set, and evaluates:

* no-swap identity: donor = target -> target output;
* full-donor replacement: complete donor activation -> direct source output;
* DAS-mediated no-swap: the learned aligner mixes a target activation into
  itself -> target output.

Every control records the checkpoint and aligner hashes, the coordinate hash,
the frozen-weight check and mean/max discrepancies.  Failures are retained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import (  # noqa: E402
    make_coordinate_sets_deterministic,
)
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals,
)
from causal_alignment.das import (  # noqa: E402
    DASAligner, DASIntervention, capture_activation,
)
from causal_alignment.metrics import scaled_field_error  # noqa: E402
from experiments.r11_das_pinn import DEVICE, DTYPE  # noqa: E402
from experiments.r12_input_counterfactuals import (  # noqa: E402
    FullDonorHook, NoOpHook,
)
from experiments.r14_replicate_alignment import _load_custom_pinn  # noqa: E402

OUT = ROOT / "runs" / "r15_submission" / "identity_controls"
BASELINE = "689ca28"
ARCH = {"burgers": "fourier", "poisson": "tanh", "allen_cahn": "fourier"}
SEEDS = (7, 11, 22, 33, 42, 123)
MODES = ("standard_raw", "pde_norm")
INITS = (0, 1, 2)
LAYER = 1
VALUE_TOL = 1e-5
MAX_ABS_TOL = 1e-4


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_path(family: str, seed: int, arch: str) -> Path:
    r14 = (ROOT / "runs" / "r14_replication" / family / "checkpoints" /
           f"{family}_{arch}_seed{seed}" / "checkpoint.pt")
    if r14.exists():
        return r14
    r11 = (ROOT / "runs" / "r11_causal_alignment" / "pinn" /
           f"{family}_{arch}_seed{seed}" / "checkpoint.pt")
    if r11.exists():
        return r11
    raise FileNotFoundError(f"PINN checkpoint missing for {family} seed {seed}")


def _identity_stats(pred: torch.Tensor, target: torch.Tensor) -> dict:
    diff = pred - target
    scale = target.pow(2).mean().sqrt().clamp(min=1e-12)
    mean_scaled = float(
        scaled_field_error(pred, target, scale).mean()
    )
    return {
        "mean_scaled": mean_scaled,
        "max_abs": float(diff.abs().max()),
        "rms_abs": float(diff.pow(2).mean().sqrt()),
        "pass": bool(
            mean_scaled <= VALUE_TOL and
            float(diff.abs().max()) <= MAX_ABS_TOL
        ),
    }


def _load_aligner(path: Path, width: int, init_seed: int) -> DASAligner:
    state = torch.load(path, map_location="cpu", weights_only=True)
    aligner = DASAligner(width, k=1, boundless=False, init_seed=init_seed)
    aligner.load_state_dict(state, strict=True)
    aligner.eval()
    return aligner


def _run_control(model, layer: int, hook, z: torch.Tensor) -> torch.Tensor:
    handle = model.acts[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            return model(z)
    finally:
        handle.remove()


def evaluate_one(family: str, seed: int, mode: str, init: int) -> dict:
    arch = ARCH[family]
    aligner_path = ROOT / "runs" / "r14_replication" / family / f"seed{seed}" / f"{mode}_init{init}.pt"
    run_path = ROOT / "runs" / "r14_replication" / family / f"seed{seed}" / f"{mode}_init{init}.json"
    manifest_path = ROOT / "runs" / "r14_replication" / family / f"seed{seed}" / "manifest.json"
    rec = {
        "family": family, "arch": arch, "seed": seed, "mode": mode,
        "init": init, "layer": LAYER, "status": "error",
    }
    try:
        for p in (aligner_path, run_path, manifest_path):
            if not p.exists():
                raise FileNotFoundError(str(p))
        run = json.loads(run_path.read_text())
        man = json.loads(manifest_path.read_text())
        if (run.get("family"), run.get("pinn_seed"), run.get("mode"),
                run.get("init")) != (family, seed, mode, init):
            raise ValueError("run metadata does not match requested aligner")
        if run.get("source_path") != "coupled":
            raise ValueError("primary run is not coupled-source")
        if run.get("frozen_pinn_unchanged") is not True:
            raise ValueError("run does not record frozen PINN weights")

        ckpt = checkpoint_path(family, seed, arch)
        checkpoint_before = _sha256(ckpt)
        if checkpoint_before != man["checkpoint_sha256"]:
            raise ValueError("checkpoint hash does not match manifest")
        aligner_sha = _sha256(aligner_path)

        cfg, pde, model, splits, _state = _load_custom_pinn(
            family, arch, seed, ckpt.parent, layer=LAYER
        )
        coords = make_coordinate_sets_deterministic(
            pde, 256 * 8, 64 * 8, 12 * 8, DEVICE, DTYPE, seed=seed + 600
        )
        coordinate_match = coords["test_hash"] == man["coordinates"]["test"]
        if not coordinate_match:
            raise ValueError("reconstructed test coordinates do not match manifest")
        test = enumerate_counterfactuals(
            pde, splits["test"].tolist(), 8, DEVICE, DTYPE,
            seed=seed + 33, coords=coords["test"],
        )

        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            target = model(test.z_base)
            direct = model(test.z_src)
        h_src = capture_activation(model, test.z_src, LAYER)
        h_target = capture_activation(model, test.z_base, LAYER)
        no_swap = _run_control(model, LAYER, NoOpHook(), test.z_base)
        full_donor = _run_control(model, LAYER, FullDonorHook(h_src), test.z_base)

        width = int(h_target.shape[1])
        aligner = _load_aligner(aligner_path, width, seed + 101 * init)
        # The committed evidence is a CPU run, but the runner must also work
        # when the imported R11 module selected CUDA.
        aligner = aligner.to(h_target.device)
        orth_err = aligner.orthogonality_error()
        das_no_swap = _run_control(
            model, LAYER,
            DASIntervention(aligner, h_target, hard=True, detach_source=True),
            test.z_base,
        )

        checkpoint_after = _sha256(ckpt)
        frozen = all(
            torch.equal(before[k], model.state_dict()[k]) for k in before
        )
        no_swap_stats = _identity_stats(no_swap, target)
        full_stats = _identity_stats(full_donor, direct)
        das_stats = _identity_stats(das_no_swap, target)
        finite = all(
            torch.isfinite(v).all().item()
            for v in (target, direct, no_swap, full_donor, das_no_swap)
        )
        integrity = bool(
            checkpoint_before == checkpoint_after and coordinate_match and
            frozen and finite
        )
        rec.update({
            "run_json": str(run_path.relative_to(ROOT)),
            "aligner": str(aligner_path.relative_to(ROOT)),
            "checkpoint": str(ckpt.relative_to(ROOT)),
            "checkpoint_sha256": checkpoint_before,
            "aligner_sha256": aligner_sha,
            "coordinate_test_hash": coords["test_hash"],
            "coordinate_hash_match": coordinate_match,
            "n_test": int(test.z_base.shape[0]),
            "source_path": run["source_path"],
            "orthogonality_error": float(orth_err),
            "no_swap": no_swap_stats,
            "full_donor": full_stats,
            "das_no_swap": das_stats,
            "checkpoint_unchanged": bool(checkpoint_before == checkpoint_after),
            "frozen_pinn": bool(frozen),
            "finite": bool(finite),
            "integrity": integrity,
        })
        passed = bool(
            no_swap_stats["pass"] and full_stats["pass"] and
            das_stats["pass"] and integrity
        )
        rec["status"] = "pass" if passed else "fail"
    except Exception as exc:  # retain the failure in the record
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def _write_csv(path: Path, records: list[dict]) -> None:
    fields = [
        "family", "seed", "mode", "init", "status",
        "checkpoint_sha256", "aligner_sha256", "coordinate_test_hash",
        "coordinate_hash_match", "n_test",
        "no_swap_mean_scaled", "no_swap_max_abs", "no_swap_pass",
        "full_donor_mean_scaled", "full_donor_max_abs", "full_donor_pass",
        "das_no_swap_mean_scaled", "das_no_swap_max_abs", "das_no_swap_pass",
        "checkpoint_unchanged", "frozen_pinn", "finite", "integrity", "error",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            row = {k: r.get(k) for k in fields}
            for pre, key in (
                ("no_swap", "no_swap"), ("full_donor", "full_donor"),
                ("das_no_swap", "das_no_swap"),
            ):
                stats = r.get(key, {})
                row[f"{pre}_mean_scaled"] = stats.get("mean_scaled")
                row[f"{pre}_max_abs"] = stats.get("max_abs")
                row[f"{pre}_pass"] = stats.get("pass")
            w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="all")
    ap.add_argument("--seed", default="all")
    ap.add_argument("--mode", default="all", choices=("all",) + MODES)
    ap.add_argument("--init", default="all")
    args = ap.parse_args()

    families = list(ARCH) if args.family == "all" else [args.family]
    seeds = list(SEEDS) if args.seed == "all" else [int(args.seed)]
    modes = list(MODES) if args.mode == "all" else [args.mode]
    inits = list(INITS) if args.init == "all" else [int(args.init)]

    OUT.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    for family in families:
        fam_records = []
        for seed in seeds:
            for mode in modes:
                for init in inits:
                    rec = evaluate_one(family, seed, mode, init)
                    fam_records.append(rec)
                    all_records.append(rec)
                    print(f"{family} seed{seed} {mode} init{init}: {rec['status']}")
        (OUT / family).mkdir(parents=True, exist_ok=True)
        (OUT / family / "controls.json").write_text(
            json.dumps(fam_records, indent=2)
        )

    n_expected = len(families) * len(seeds) * len(modes) * len(inits)
    counts = {
        s: sum(r["status"] == s for r in all_records)
        for s in ("pass", "fail", "error")
    }
    summary = {
        "stage": "r15_identity_controls",
        "baseline_commit": BASELINE,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_expected": n_expected,
        "n_evaluated": len(all_records),
        "n_pass": counts["pass"],
        "n_fail": counts["fail"],
        "n_error": counts["error"],
        "tolerance": {"mean_scaled": VALUE_TOL, "max_abs": MAX_ABS_TOL},
        "records": all_records,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_csv(OUT / "summary.csv", all_records)

    checksum_paths = [OUT / "summary.json", OUT / "summary.csv"]
    checksum_paths += sorted(OUT.glob("*/controls.json"))
    lines = []
    for p in checksum_paths:
        lines.append(f"{_sha256(p)}  {p.relative_to(ROOT)}")
    (OUT / "checksums.sha256").write_text("\n".join(lines) + "\n")

    print(json.dumps({
        "n_expected": n_expected, "n_evaluated": len(all_records), **counts,
    }, indent=2))
    return 0 if counts["pass"] == n_expected else 1


if __name__ == "__main__":
    sys.exit(main())

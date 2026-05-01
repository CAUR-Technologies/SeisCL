#!/usr/bin/env python
"""
sh_repro.py — SH (ND=21) solver stability harness.

Runs a 2-D SH simulation on a homogeneous half-space with an Fy point
source and records vy at a receiver line. Writes stability metrics as
JSON to scripts/results/phase{N}.json so phases can be diff'd cleanly.

The harness is the regression gate for the multi-phase SH solver fix.
A passing run on the baseline (Phase 0) means: the solver runs to
completion without crashing, but the wavefield is broken (~1e-9 noise)
because the source isn't being injected. Subsequent phases (Bug fixes
for source-type, lm typo, PML buffer rename, freesurface kernel)
should each move the metrics closer to "stable + propagating".

Usage:
    python sh_repro.py --phase 0
    python sh_repro.py --phase 3 --freesurf 0
    python sh_repro.py --phase 4 --freesurf 1
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from SeisCL.SeisCL import SeisCL


def run_sh(freesurf: int = 0, src_type: int = 1) -> tuple[np.ndarray, float, int]:
    """Run a single SH-only simulation, return (vy, dt, NT).

    Geometry: 200x200 grid at dh=4 m (800x800 m), nab=20 (80 m PML).
    Interior is [80, 720] m on both axes. Source at center (400, 400).
    Receivers along z=400 m at lateral offsets 60-220 m — well inside
    the interior, so prepare_data's "out of model" check passes
    without monkey-patching.
    """
    seis = SeisCL()
    seis.workdir = tempfile.mkdtemp(prefix="sh_repro_")

    nx, nz = 200, 200
    dh = 4.0
    seis.N = np.array([nz, nx])
    seis.dh = dh
    seis.dt = 0.0005
    seis.NT = 1500
    seis.f0 = 15.0
    seis.ND = 21
    seis.nab = 20
    seis.VPPML = 1500.0
    seis.freesurf = int(freesurf)
    seis.abs_type = 1
    seis.FDORDER = 8
    seis.MAXRELERROR = 1
    seis.MPI_NPROC_SHOT = 1
    seis.with_mpi = False
    seis.NP = 1
    seis.nmax_dev = 1
    seis.seisout = 1
    seis.gradout = 0
    seis.inputres = 0

    cx = nx * dh / 2  # 400 m
    cz = nz * dh / 2  # 400 m
    seis.src_pos_all = np.array([
        [cx],
        [0.0],
        [cz],
        [0.0],
        [float(src_type)],
    ])

    rcv_offsets = np.array([60.0, 100.0, 140.0, 180.0, 220.0])
    n_rcv = len(rcv_offsets)
    rcv_x = cx + rcv_offsets
    seis.rec_pos_all = np.column_stack([
        rcv_x,
        np.zeros(n_rcv),
        np.full(n_rcv, cz),
        np.zeros(n_rcv),
        np.arange(1, n_rcv + 1, dtype=float),
        np.zeros(n_rcv),
        np.zeros(n_rcv),
        np.zeros(n_rcv),
    ]).T

    # Ricker centered at t=1.5/f0 so the wavelet starts near t=0
    t = (np.arange(seis.NT) - 1.5 / seis.f0 / seis.dt) * seis.dt
    a = (np.pi * seis.f0) ** 2
    wavelet = (1.0 - 2.0 * a * t ** 2) * np.exp(-a * t ** 2)
    seis.src_all = wavelet.astype(np.float32)[:, np.newaxis]

    vs = np.full((nz, nx), 600.0, dtype=np.float32)
    vp = np.full_like(vs, 1500.0)  # placeholder, SH ignores vp
    rho = np.full_like(vs, 2000.0)
    model = {
        "vp": vp,
        "vs": vs,
        "rho": rho,
        "taup": np.zeros_like(vp),
        "taus": np.zeros_like(vs),
    }

    seis.set_forward(seis.src_pos_all[3, :], model, withgrad=False)
    seis.execute()
    data = seis.read_data()
    vy = data[0]  # (NT, n_rcv)
    return vy, float(seis.dt), int(seis.NT)


def metrics(vy: np.ndarray, dt: float, NT: int) -> dict:
    """Compute stability metrics for a vy gather."""
    n_total = int(vy.size)
    n_nan = int(np.sum(~np.isfinite(vy)))
    is_finite = bool(n_nan == 0)

    finite = vy[np.isfinite(vy)]
    max_abs = float(np.max(np.abs(finite))) if finite.size else 0.0

    threshold_first = max(1e-3 * max_abs, 1e-12)
    nonzero_mask = np.any(np.abs(np.nan_to_num(vy)) > threshold_first, axis=1)
    t_first_nonzero = (
        float(np.argmax(nonzero_mask) * dt) if nonzero_mask.any() else None
    )

    blowup_mask = (
        np.any(np.abs(np.nan_to_num(vy, nan=np.inf)) > 1e3, axis=1)
    )
    t_blowup = float(np.argmax(blowup_mask) * dt) if blowup_mask.any() else None

    return {
        "is_finite": is_finite,
        "max_abs_amp": max_abs,
        "t_first_nonzero": t_first_nonzero,
        "t_blowup": t_blowup,
        "n_nan_samples": n_nan,
        "n_total_samples": n_total,
        "NT": NT,
        "dt": dt,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", type=int, required=True,
                   help="Phase number; names the output JSON file.")
    p.add_argument("--freesurf", type=int, default=0, choices=(0, 1),
                   help="0 = full PML (default), 1 = top free surface.")
    p.add_argument("--src-type", type=int, default=1,
                   help="SeisCL Python-wrapper source type "
                        "(0=Fx, 1=Fy, 2=Fz, 100=pressure). The "
                        "static sources.cl file uses a different "
                        "convention but is dead code; the live "
                        "source kernel is generated by "
                        "automatic_kernels.c which expects this one.")
    p.add_argument("--results-dir", type=Path,
                   default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.results_dir / f"phase{args.phase}.json"

    print(f"[sh_repro] phase={args.phase}  freesurf={args.freesurf}  "
          f"src_type={args.src_type}")
    try:
        vy, dt, NT = run_sh(freesurf=args.freesurf, src_type=args.src_type)
    except Exception as exc:
        result = {
            "phase": args.phase,
            "freesurf": args.freesurf,
            "src_type": args.src_type,
            "error": f"{type(exc).__name__}: {exc}",
            "is_finite": False,
            "max_abs_amp": 0.0,
            "t_first_nonzero": None,
            "t_blowup": None,
            "n_nan_samples": -1,
        }
        out_path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        sys.exit(1)

    result = {
        "phase": args.phase,
        "freesurf": args.freesurf,
        "src_type": args.src_type,
        **metrics(vy, dt, NT),
    }
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

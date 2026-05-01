#!/usr/bin/env python
"""
sh_repro_visco.py — SH viscoelastic (LVE>0) build/stability harness.

Same setup as sh_repro.py but with seis.L > 0, which triggers the
viscoelastic code path in update_s2D_SH.cl. The buggy line 341
(`f=lm*(1.0+ (float)LVE*ltausipjp);`) references lm and ltausipjp,
neither of which is declared in SH's local scope -- so the kernel
fails to build under NVRTC. The build error itself is the regression
gate: pre-fix it errors, post-fix it compiles.

Once compilation succeeds, the script also reports stability metrics
so we know the viscoelastic SH path actually runs cleanly (Q-tuned
stress relaxation should attenuate but not destabilize).

Usage:
    python sh_repro_visco.py --phase 2
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from SeisCL.SeisCL import SeisCL

import sh_repro  # for the metrics() helper


def run_sh_visco(L: int = 3) -> tuple[np.ndarray, float, int]:
    """Run a single SH viscoelastic simulation, return (vy, dt, NT).

    Reuses sh_repro.run_sh's geometry but turns on viscoelastic
    relaxation with L mechanisms. Mild taus to attenuate without
    swamping the propagating wave.
    """
    seis = SeisCL()
    seis.workdir = tempfile.mkdtemp(prefix="sh_repro_visco_")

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
    seis.freesurf = 0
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

    # Viscoelastic knobs
    seis.L = L
    # Relaxation frequencies: log-spaced around f0
    seis.FL = list(np.geomspace(seis.f0 / 10, seis.f0 * 10, L).astype(float))

    cx = nx * dh / 2
    cz = nz * dh / 2
    seis.src_pos_all = np.array([[cx], [0.0], [cz], [0.0], [1.0]])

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

    t = (np.arange(seis.NT) - 1.5 / seis.f0 / seis.dt) * seis.dt
    a = (np.pi * seis.f0) ** 2
    wavelet = (1.0 - 2.0 * a * t ** 2) * np.exp(-a * t ** 2)
    seis.src_all = wavelet.astype(np.float32)[:, np.newaxis]

    vs = np.full((nz, nx), 600.0, dtype=np.float32)
    vp = np.full_like(vs, 1500.0)
    rho = np.full_like(vs, 2000.0)
    taus = np.full_like(vs, 0.05)  # mild attenuation
    model = {
        "vp": vp,
        "vs": vs,
        "rho": rho,
        "taup": np.zeros_like(vp),
        "taus": taus,
    }

    seis.set_forward(seis.src_pos_all[3, :], model, withgrad=False)
    seis.execute()
    data = seis.read_data()
    vy = data[0]
    return vy, float(seis.dt), int(seis.NT)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", type=int, required=True)
    p.add_argument("--L", type=int, default=3,
                   help="Number of viscoelastic relaxation mechanisms.")
    p.add_argument("--results-dir", type=Path,
                   default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.results_dir / f"phase{args.phase}_visco.json"

    print(f"[sh_repro_visco] phase={args.phase}  L={args.L}")
    try:
        vy, dt, NT = run_sh_visco(L=args.L)
    except Exception as exc:
        result = {
            "phase": args.phase,
            "L": args.L,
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
        "L": args.L,
        **sh_repro.metrics(vy, dt, NT),
    }
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

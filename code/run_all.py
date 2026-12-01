"""
run_all.py - command-line front end of the simulation study
===========================================================
    python run_all.py --list                         # studies, their cells and models, and what they produce
    python run_all.py design                         # Table 1: truth, confounding bias, censoring, propensity range
    python run_all.py main --B 500 --n-jobs 36       # run a study (resumable; rerun the same line after an interruption)
    python run_all.py main --summary                 # write results/main_summary.csv and print the TMLE rows
    python run_all.py all --B 500 --n-jobs 36        # every study in turn
    python run_all.py csf --B 500 --n-jobs 36        # causal survival forest in R (needs Rscript and grf)

Options
    --models cox deeprmst     run only some of the study's models
    --quick                   tiny check: B = 2, n unchanged, DeepRMST limited to 5 epochs (results go to
                              results_quick/ unless RMST_RESULTS is set)

The studies and models are defined in simulation.py. Results are stored per model in results/raw/.
From Python or a notebook use the same functions directly::

    import simulation as sim
    sim.run("main", B=500, n_jobs=36)
    sim.summary("main")
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="DeepRMST simulation study")
    ap.add_argument("study", nargs="?", help="study name, 'all', 'csf' or 'design'")
    ap.add_argument("--list", action="store_true", help="list the studies and exit")
    ap.add_argument("--B", type=int, default=500, help="replications per cell (default 500)")
    ap.add_argument("--n-jobs", type=int, default=-1, help="parallel worker processes (-1 = all cores)")
    ap.add_argument("--models", nargs="+", default=None, help="subset of the study's models")
    ap.add_argument("--summary", action="store_true", help="summarize stored results instead of running")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test (B=2, DeepRMST 5 epochs)")
    a = ap.parse_args()

    if a.quick and "RMST_RESULTS" not in os.environ:
        os.environ["RMST_RESULTS"] = str(Path(__file__).resolve().parent.parent / "results_quick")
    import pandas as pd
    import simulation as sim
    from utils import RESULTS_DIR
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

    if a.list or a.study is None:
        sim.list_studies(); print("\nmodels:", ", ".join(sim.MODELS)); return
    if a.study == "design":
        import data_generator as dg
        t = dg.design_table()
        t.to_csv(RESULTS_DIR / "design_table.csv")
        print(t.round(3).to_string()); return

    B = 2 if a.quick else a.B
    epochs = dict(max_epochs=5, patience=2) if a.quick else {}
    studies = list(sim.STUDIES) if a.study == "all" else [a.study]
    for st in studies:
        if st == "csf":
            run_csf(sim, B, a.n_jobs, summary_only=a.summary)
            continue
        if not a.summary:
            sim.run(st, B=B, n_jobs=a.n_jobs, models=a.models, **epochs)
        s = sim.summary(st)
        if len(s):
            cols = ["cell", "model", "B", "bias", "mcse_bias", "emp_se", "rmse", "se_ratio", "cover95"]
            print(f"\n== {st}: TMLE (full table in {RESULTS_DIR / (st + '_summary.csv')}) ==")
            print(s[s["method"] == "tmle"][cols].round(3).to_string(index=False))


def run_csf(sim, B: int, n_jobs: int, summary_only: bool = False) -> None:
    """Export the main data sets, run csf_grf.R and import its output (Supplementary Section S6)."""
    from utils import RESULTS_DIR
    out_csv = RESULTS_DIR / "csf_out.csv"
    if not summary_only:
        in_dir = sim.export_csf(B=B)
        rscript = shutil.which("Rscript")
        if rscript is None:
            sys.exit("Rscript not found. Install R with the packages grf and data.table, or run\n"
                     f"  Rscript code/csf_grf.R {in_dir} {out_csv} <cores>\n"
                     "on a machine with R and then rerun this command with --summary.")
        script = Path(__file__).resolve().parent / "csf_grf.R"
        cores = os.cpu_count() if n_jobs in (-1, None) else n_jobs
        subprocess.run([rscript, str(script), str(in_dir), str(out_csv), str(cores)], check=True)
    sim.import_csf(out_csv)
    s = sim.summary("csf", methods=("csf",))
    print(s[["cell", "B", "bias", "emp_se", "rmse", "se_ratio", "cover95"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

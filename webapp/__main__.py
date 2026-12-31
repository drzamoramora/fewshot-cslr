"""python -m webapp [--run RUN_ID] [--gsl-run DIR | --no-gsl] [--host 127.0.0.1] [--port 8000]"""
import argparse
import os
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def main():
    ap = argparse.ArgumentParser(prog="python -m webapp", description="Sign language recognition web demo (LESCO; GSL when available)")
    ap.add_argument("--run", default=None, help="run id (prefix); default: runs/best.json")
    ap.add_argument("--gsl-run", default=None,
                    help="GSL run directory (default: artifacts/gsl/e28_k10_f1_r1); loaded when it and external/GSL exist")
    ap.add_argument("--no-gsl", action="store_true", help="serve LESCO only")
    ap.add_argument("--assets", default=None,
                    help="deployed mode: serve page data and videos from a snapshot made by tools/build_space.py")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    import uvicorn
    from lesco.system.__main__ import _run_dir
    from pathlib import Path

    from webapp import gsl
    from webapp.server import app, load_gsl, load_model, set_assets

    run_dir = _run_dir(a.run)
    print(f"Loading run {run_dir.name} ...")
    load_model(run_dir)
    if not a.no_gsl:
        gsl_dir = Path(a.gsl_run) if a.gsl_run else gsl.DEFAULT_RUN
        if a.assets and (gsl_dir / "run.json").exists():
            print(f"Loading GSL run {gsl_dir.name} (uploads only) ...")
            load_gsl(gsl_dir, upload_only=True)
        elif gsl.available(gsl_dir):
            print(f"Loading GSL run {gsl_dir.name} ...")
            load_gsl(gsl_dir)
        else:
            print("GSL run or data not found: serving LESCO only (see README, Data)")
    print(f"Open http://{a.host}:{a.port}")
    if a.assets:
        set_assets(Path(a.assets))
        print(f"Serving page data and videos from {a.assets}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

"""python -m webapp [--run RUN_ID] [--host 127.0.0.1] [--port 8000]"""
import argparse
import os
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def main():
    ap = argparse.ArgumentParser(prog="python -m webapp", description="LESCO recognition web demo")
    ap.add_argument("--run", default=None, help="run id (prefix); default: runs/best.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    import uvicorn
    from lesco.system.__main__ import _run_dir
    from webapp.server import app, load_model

    run_dir = _run_dir(a.run)
    print(f"Loading run {run_dir.name} ...")
    load_model(run_dir)
    print(f"Open http://{a.host}:{a.port}  (camera access needs localhost or https)")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

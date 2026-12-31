"""E18b. Calibration through the live app path (tools/desktop_app.py LiveRecognizer.add_calibration):
10 dictionary videos per signer -> calibrated mean; distance to the dictionary signer means
and SER on the 20 sentences (offline sentence features minus the calibrated mean).
Usage: .venv/bin/python experiments/signer_calibration.py"""
import sys, importlib.util, numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("app", ROOT / "tools" / "desktop_app.py"); app = importlib.util.module_from_spec(spec); spec.loader.exec_module(app)
from dataclasses import replace
from lesco.config import Config
from lesco.evaluation import compare, load_glosses, summarize
from lesco.features import nfc
from lesco.video import read_video
import cv2
cfg = replace(Config(), fp16=True); rec = app.LiveRecognizer(cfg); R = rec.rec
bank = torch.load(cfg.sign_bank_path, weights_only=False); A = R.norm.assign
E = torch.load(cfg.sentence_cache_path, weights_only=False)['entries']; G = load_glosses(cfg.glosses_file)
names = list(E); sig = {n: R.norm.signer_of(E[n]['appearance']) for n in names}
hf = R.features.hands
def stream(path):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, nt, i = [], 0.0, 0
    while True:
        ok, bgr = cap.read()
        if not ok: break
        t = i / fps; i += 1
        if t + 1e-6 >= nt:
            nt += 1 / cfg.target_fps
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); h, w = rgb.shape[:2]
            if h > app.WORK_H: rgb = cv2.resize(rgb, (round(w * app.WORK_H / h), app.WORK_H), interpolation=cv2.INTER_AREA)
            out.append((t, rgb))
    return [f for _, f in out], np.array([t for t, _ in out], np.float32)
def ser(meanfn, subset):
    rows = []
    for n in subset:
        e = E[n]; X = e['feats'].astype(np.float32) - meanfn(n)
        X = np.concatenate([X, hf.for_video(e['path'], len(X))], 1)
        segs, _ = R.transcribe_features(X, e['times'])
        ref = G[nfc(n)]['glosses']; hyp = [s.final_label for s in segs if s.status == 'confirmed']
        rows.append({**compare(ref, hyp), 'ref': ref, 'hyp': hyp})
    return summarize(rows)['SER']
rng = np.random.default_rng(7)
res = {k: [] for k in ('cluster', 'global', 'calib10')}
for rep in range(2):
    um = {}
    for c in range(3):
        rec.calib_feats = []
        for i in rng.choice(np.where(A == c)[0], 10, replace=False):
            fr, tm = stream(ROOT / bank['paths'][i])
            if len(fr) >= 8: rec.add_calibration(fr, tm)
        um[c] = rec.finish_calibration(None) and rec.user_mean
        d = [round(float(np.linalg.norm(um[c] - R.norm.seq_mean[j])), 2) for j in range(3)]
        print(f'rep {rep} cluster {c}: distance of calibrated mean to cluster means {d}', flush=True)
    res['calib10'].append(ser(lambda n: um[sig[n]], names))
print('cluster', ser(lambda n: R.norm.seq_mean[sig[n]], names))
print('global ', ser(lambda n: R.norm.seq_mean.mean(0), names))
print('calib10 (live path)', np.mean(res['calib10']), res['calib10'])

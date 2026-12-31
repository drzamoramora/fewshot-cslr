"""E18a. Signer normalisation for an unseen signer, simulated on the 20 sentences with the
offline features: own dictionary-signer mean, a wrong signer, the average of the signers,
and a mean estimated from k random dictionary videos of the signer (calibration).
Usage: .venv/bin/python experiments/signer_norm_sim.py"""
import sys, numpy as np, torch
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesco.config import Config
from lesco.pipeline import Recognizer
from lesco.evaluation import compare, load_glosses, summarize
from lesco.features import nfc
cfg = Config(); rec = Recognizer(cfg)
E = torch.load(cfg.sentence_cache_path, weights_only=False)['entries']
G = load_glosses(cfg.glosses_file)
bank = torch.load(cfg.sign_bank_path, weights_only=False)
seqs = [np.asarray(f, np.float32) for f in bank['seq_feats']]
A = rec.norm.assign
names = list(E); sig = {n: rec.norm.signer_of(E[n]['appearance']) for n in names}
hf = rec.features.hands
def ser(meanfn):
    rows = []
    for n in names:
        e = E[n]; X = e['feats'].astype(np.float32) - meanfn(n)
        X = np.concatenate([X, hf.for_video(e['path'], len(X))], 1)
        segs = rec.transcribe_features(X, e['times']); segs = segs[0] if isinstance(segs, tuple) else segs
        ref=G[nfc(n)]['glosses']; hyp=[s.final_label for s in segs if s.status == 'confirmed']; rows.append({**compare(ref, hyp), 'ref': ref, 'hyp': hyp})
    return summarize(rows)['SER']
print('own cluster mean', ser(lambda n: rec.norm.seq_mean[sig[n]]))
print('wrong cluster (avg of 2)', np.mean([ser(lambda n, d=d: rec.norm.seq_mean[(sig[n]+d) % 3]) for d in (1, 2)]))
print('mean of all clusters', ser(lambda n: rec.norm.seq_mean.mean(0)))
rng = np.random.default_rng(0)
for k in (3, 5, 10):
    r = []
    for rep in range(4):
        cm = {}
        for c in range(3):
            idx = rng.choice(np.where(A == c)[0], k, replace=False)
            cm[c] = np.concatenate([seqs[i] for i in idx]).mean(0)
        r.append(ser(lambda n: cm[sig[n]]))
    print(f'calibration k={k}: SER {np.mean(r):.3f} +- {np.std(r):.3f}', flush=True)

"""Regenerate every result reported in the paper, in order.

Each step is one of the experiment scripts, with the exact arguments used for the paper;
its log goes to artifacts/reproduce/<step>.log. Steps are skipped when their output already
exists unless --force is given. Requirements: requirements-lock.txt; the LESCO data in
LESCO-Signs/ and LESCO-Sentences/ (Zenodo 10.5281/zenodo.6345338, with the corrections in
data/); GSL in external/GSL (see experiments/gsl_extract.py). Steps marked GPU need the
V-JEPA 2.1 / VideoMAE / DINOv2 checkpoints and run on MPS or CUDA; all other steps run on CPU.

  python reproduce_paper.py --list
  python reproduce_paper.py                     # everything (about 8 h on an M-series Mac)
  python reproduce_paper.py --steps lesco_system baselines_isolated
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
A = ROOT / "artifacts"

# (name, description, command, output that marks the step as done)
STEPS = [
    ("vjepa_bank", "GPU: V-JEPA 2.1 dictionary bank + sentence features (MediaPipe caches are built on demand)",
     ["zsh", "-c", f"{PY} -m lesco embed-signs && {PY} -m lesco embed-sentences"], A / "sentence_features.pt"),
    ("encoder_banks", "GPU: VideoMAE / DINOv2 (224, 378 px) dictionary and sentence features (E10, E12)",
     ["zsh", "-c", f"{PY} experiments/encoder_baselines.py --sentences videomae dinov2 && "
                   f"{PY} experiments/encoder_baselines.py --sentences --res=378 dinov2"],
     A / "baselines" / "bank_dinov2_378.pt"),
    ("isolated_encoders", "Isolated signs, all encoders and landmark blocks (E10, E12, E15, E22)",
     [PY, "experiments/isolated_cv.py", "--repeats", "5", "--two", "--face", "--out", "isolated_cv_phaseA",
      "--extra", "videomae", "dinov2", "dinov2_378"], A / "isolated_cv_phaseA" / "results.json"),
    ("sentences_encoders", "Sentences, V-JEPA vs DINOv2, with and without hands, 3 seeds (E11, E12, E22)",
     ["zsh", "-c", f"{PY} experiments/encoder_sentences.py --encoders vjepa dinov2 dinov2_378 && "
                   f"{PY} experiments/encoder_sentences.py --no-hands --encoders vjepa dinov2 dinov2_378"],
     A / "encoders" / "dinov2_378_nohands" / "evaluation_seed15.json"),
    ("sentences_landmarks", "Sentences, MediaPipe only (E19)",
     [PY, "experiments/encoder_sentences.py", "--no-visual", "--face-zones", "--two-hand", "--encoders", "vjepa"],
     A / "encoders" / "vjepa_novisual_face_2h" / "evaluation_seed15.json"),
    ("paired_ci", "Paired bootstrap CIs for the sentence comparisons",
     ["zsh", "-c", " && ".join(f"{PY} experiments/encoder_sentences_ci.py {a} {b}" for a, b in [
         ("vjepa", "dinov2"), ("vjepa", "dinov2_378"), ("vjepa_nohands", "dinov2_nohands"),
         ("vjepa_nohands", "dinov2_378_nohands"), ("vjepa_nohands", "vjepa"), ("dinov2_nohands", "dinov2"),
         ("vjepa_novisual_face_2h", "vjepa"), ("vjepa_novisual_face_2h", "dinov2")])],
     A / "encoders" / "paired_ci_vjepa_novisual_face_2h_vs_dinov2.json"),
    ("face_identity", "Facial expression identifies the signer (E19)",
     [PY, "experiments/face_identity.py"], None),
    ("lesco_system", "Served landmark-only system: CV, threshold, sentences, live gate (E20)",
     [PY, "-m", "lesco.system", "train", "--features", "hands+zones+2h"], None),
    ("baselines_isolated", "Isolated baselines: Extra Trees, SPOTER-like (E22)",
     [PY, "experiments/baselines_isolated.py"], A / "baselines_isolated" / "results.json"),
    ("baselines_sentences", "Sentence baselines: CTC, framewise BiLSTM, full system (E22)",
     [PY, "experiments/ctc_sentences.py"], A / "ctc_sentences" / "results.json"),
    ("replicate_2022", "CONTIE 2022 protocol and leakage (E21)",
     [PY, "experiments/replicate_2022.py"], A / "replicate_2022.log"),
    ("gsl_landmarks", "GSL: MediaPipe landmarks of all sentences",
     [PY, "experiments/gsl_extract.py"], ROOT / "external" / "GSL" / "landmarks" / "police5_signer7_rep5_sentences.npz"),
    ("gsl_curve", "GSL: learning curve on SI dev (1, 3, 5, 10 examples per gloss) (E23)",
     ["zsh", "scripts/paper/e23_gsl_curve.sh"], A / "gsl" / "curve_k10" / "decode.json"),
    ("gsl_blank_spoter", "GSL + LESCO: blank penalty and SPOTER verifier, same settings on both (E24, E25)",
     ["zsh", "scripts/paper/e25_blank_spoter.sh"], A / "gsl" / "curve_k3_spoter" / "sweep.log"),
    ("gsl_iso_landmarks", "GSL isolated clips (dataset Google Drive): MediaPipe landmarks (E26)",
     [PY, "experiments/gsl_extract.py", "--kind", "isolated"],
     ROOT / "external" / "GSL" / "landmarks_iso" / "police5_signer7_rep5_glosses.npz"),
    ("gsl_isolated", "GSL isolated SI recognition, GRU vs SPOTER, k = 1, 3, 5, 10, all (E26)",
     [PY, "experiments/gsl_isolated.py", "--k", "1", "3", "5", "10", "all", "--arch", "gru", "spoter"],
     A / "gsl_isolated" / "results.json"),
    ("gsl_iso_dictionary", "GSL sentences with a dictionary of isolated clips (E26)",
     ["zsh", "scripts/paper/e26_iso_dictionary.sh"], A / "gsl" / "iso_k10" / "sweep.log"),
    ("gsl_boundaries", "GSL gloss boundaries in the sentences, from the isolated release (E27)",
     [PY, "experiments/gsl_boundaries.py"], ROOT / "external" / "GSL" / "gloss_boundaries.json"),
    ("gsl_truecuts", "GSL dictionary cut at the annotated boundaries: upper bound of cutting (E27)",
     ["zsh", "scripts/paper/e27_truecuts.sh"], A / "gsl" / "true_k3" / "sweep.log"),
    ("realign_cuts", "Re-alignment: cut-quality diagnostic, k = 3 and 10, F = 1 and 2 (E28)",
     ["zsh", "-c", "zsh scripts/paper/e28_cuts_diag.sh && zsh scripts/paper/e28_stage2.sh"],
     A / "gsl" / "e28_cuts_k10_f2" / "cuts.json"),
    ("realign_wer", "Re-alignment: WER on GSL SI dev (k = 10; k = 3, seeds 14, 15) and LESCO (E28)",
     ["zsh", "-c", f"zsh scripts/paper/e28_stage3.sh && zsh scripts/paper/e28_seeds_k3.sh && "
                   f"{PY} experiments/lesco_variant.py --set realign_rounds=1"],
     A / "gsl" / "e28_k3_r1_s15" / "sweep.log"),
    ("unified_candidate", "SPOTER + blank + re-alignment on GSL SI dev and LESCO (E29)",
     ["zsh", "-c", "zsh scripts/paper/e29_gsl_combo.sh && zsh scripts/paper/e29_lesco_combo.sh"],
     A / "gsl" / "e29_k10_spoter_r1_s13" / "sweep.log"),
    ("gsl_ctc", "GSL: CTC baselines with the same data budget, SI dev only (E30)",
     ["zsh", "-c", f"{PY} experiments/gsl_ctc.py --run e28_k3_f1_r1 --train real synth real+synth --epochs 150 --eval-every 10 && "
                   f"{PY} experiments/gsl_ctc.py --run e28_k10_f1_r1 --train real real+synth --epochs 150 --eval-every 10 && "
                   f"{PY} experiments/gsl_ctc.py --run e28_k10_f1_r1 --train all --epochs 80 --eval-every 10"],
     A / "gsl_ctc" / "e28_k10_f1_r1_all_s13.json"),
    ("signing_speed", "Signing speed in GSL and LESCO, and GSL dev error by speed (E31)",
     [PY, "experiments/signing_speed.py"], A / "signing_speed.json"),
    ("efficiency", "CPU time per stage, model sizes (run with the CPU otherwise idle)",
     [PY, "experiments/efficiency.py", "--gsl-run", "artifacts/gsl/e28_k3_r1_s15"],
     A / "efficiency" / "results.json"),
    ("gsl_final_test", "Final GSL SI test, sentences (frozen method) + isolated (run once)",
     ["zsh", "scripts/paper/final_gsl_test.sh"], A / "gsl_final" / "test.json"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--steps", nargs="*")
ap.add_argument("--force", action="store_true")
ap.add_argument("--list", action="store_true")
args = ap.parse_args()
if args.list:
    for name, desc, _, _ in STEPS:
        print(f"{name:22s} {desc}")
    sys.exit()
logs = A / "reproduce"
logs.mkdir(parents=True, exist_ok=True)
for name, desc, cmd, done in STEPS:
    if args.steps and name not in args.steps:
        continue
    if done is not None and done.exists() and not args.force:
        print(f"[skip] {name}: {done.relative_to(ROOT)} exists")
        continue
    print(f"[run ] {name}: {desc}", flush=True)
    t0 = time.time()
    with open(logs / f"{name}.log", "w") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"[fail] {name} (exit {r.returncode}); see {logs / (name + '.log')}")
    print(f"[done] {name} in {time.time() - t0:.0f}s")

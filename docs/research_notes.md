# Research notes: the V-JEPA pipeline and its experiments

> Detailed notes of the research code (`python -m lesco`, `experiments/`). The deployed
> landmark-only system and the web demo are described in the main README.md; the
> chronological experiment log is RESEARCH_LOG.md.

This console application recognises LESCO signs in continuous signing (sentences). It uses
frozen **V-JEPA 2.1** video features (`davevanveen/vjepa2.1-vitb-fpc64-384`) and a
**BiLSTM temporal segmenter** that labels every time step. Where each sign starts and ends
comes out of that labelling, so there is no sliding window.

Class names stay in Spanish (`arboles`, `nopermiso`, `talar`, …) because they are the
target glosses of the sign-to-text translation.

**Research question:** do self-supervised V-JEPA features carry enough information about
hand shape, location and movement to find dictionary signs inside sentences?

## Data

| Folder | Content |
|---|---|
| `LESCO-Signs/<gloss>/<gloss>_{1,2,3}.mp4` | Dictionary: 39 signs × 3 examples, ~1.3–1.6 s each, recorded by a few signers; each video is treated as an independent example (the same person can appear in several examples of a sign). 8 files have a corrupt h264 packet and are partly recovered through a PyAV fallback. |
| `LESCO-Sentences/<service>_<Spanish sentence>.mp4` | 20 emergency sentences (bomberos, cruz, policía, tránsito), 5–16 s, signed by the same signers as the dictionary but recorded separately and with a different framing. |
| `data/sentence_glosses.json` | Reference sequence of dictionary signs for each sentence. `verified: false` marks a draft written from the Spanish sentence. A LESCO signer must check those drafts. |

## Pipeline

```
video ─► 15 fps ─► signer crop (square around the signing space, 384²)
      ─► V-JEPA 2.1 ViT-B, frozen, chunks of 16 frames ─► tokens [8 steps × 576 patches × 768]
      ─► keep the 20 % of patches that move most (hands/arms)
            ├─ mean over time ─────────► clip embedding (isolated signs)
            └─ mean per step ──────────► dense sequence: 1 vector / 2 frames (0.13 s)
      ─► signer normalisation (subtract the mean of the signer's appearance cluster)
            ├─ prototype classifier (cosine)               ─► isolated-sign recognition
            ├─ subsequence DTW vs every dictionary sign    ─► training-free probe
            └─ BiLSTM per-step tagger {39 signs + <blank>} ─► segments (gloss, start, end)
                                                             └─ fused with prototype score
```

### Design decisions, each backed by a measurement

| Decision | Why | Isolated-sign LOO top-1 |
|---|---|---|
| Mean of all tokens, padded frame (naive baseline) | Embeddings cluster by **signer**, not by sign: same-sign cosine was −0.13 | 4.3 % |
| Fix the V-JEPA 2.1 loading (see below) | Interleaved RoPE nearly doubled accuracy | 17 % → 31 % |
| Pool only the most-moving patches | Removes clothing and background; keeps the hands | 4 % → 15 % |
| Signer normalisation (k-means on appearance, label-free) | Removes each signer's offset | 15 % → 31 % |
| Crop around the signing space | Signer is bigger in frame; position and zoom are normalised | 31 % → 44 % (center crop)\* |

\*Measured with a center crop; the signer crop was adopted because a fixed center crop cuts
off the hands in the sentence videos. Chance is 2.6 %. The leave-one-out test is
**leave-one-video-out**: each video is classified with prototypes built from the other two
videos of its class, whoever signed them.

### V-JEPA 2.1 checkpoint fixes (`lesco/encoder.py`)

Released `transformers` (5.23) loads this 2.1 checkpoint with the V-JEPA 2 code. That code
silently:
1. leaves `encoder.layernorm` randomly initialised. The trained norm is stored as
   `encoder.distillation_norms.0`, so it is copied over.
2. ignores `video_mod_embed`. It is added to every token with a forward hook.
3. uses non-interleaved RoPE although the config sets `use_rope_interleave: true`. This is patched.

### BiLSTM segmenter (`lesco/segmenter.py`)

The sentences have no frame-level labels, so training data is synthetic. Each synthetic
sentence:
- has 2–5 random dictionary signs, each cropped to its moving part and time-stretched 0.75–1.3×;
- joins the signs with **co-articulation transitions** (steps interpolated from one sign to the next) labelled `<blank>`;
- adds rest segments at the ends and feature noise.

Training uses weighted cross-entropy per step. Decoding smooths the probabilities, takes
argmax runs, drops runs that are too short or not confident enough, and merges the same
label when it repeats within 0.7 s. Each segment is then re-scored against the
prototypes, with `final = 0.6·P_lstm + 0.4·P_proto`.

## Results (20 sentences)

**Training-free probe** (`probe`): subsequence DTW of each dictionary sign against the
sentence, then a ranking of the 39 classes.

| | mean rank of reference signs | MRR | recall@5 | recall@10 |
|---|---|---|---|---|
| random | 20.0 | – | 0.13 | 0.26 |
| V-JEPA + signer normalisation | **5.6** | 0.49 | **0.68** | **0.85** |

**Hand channel (MediaPipe, default on).** V-JEPA sees a hand as ~4×4 of 576 patches, so
`yo` (index pointing at the chest) and `mi` (flat palm on the chest) got almost the same
embedding: a `yo` was closer to a `mi` (cosine 0.26) than to another `yo` (0.17).
`lesco/hands.py` runs MediaPipe hand + pose landmarks on the same frames as V-JEPA. Per
step and per hand (dominant first, mirrored so left-handed signers look alike) it adds:
- hand shape: normalised landmarks, finger extension, palm normal;
- location: wrist and index tip relative to the shoulders.

This block is appended to the V-JEPA features for the BiLSTM, the prototypes and DTW
(146 dims, scaled to the same norm as the V-JEPA block). `--no-hands` turns it off.

| | isolated top-1 | `yo` / `mi` isolated | held-out frame-acc | sentence SER ↓ | P | R | F1 | exact |
|---|---|---|---|---|---|---|---|---|
| V-JEPA only | 0.282 | 0.00 / 0.33 | 0.584 | 0.333 | 0.878 | 0.717 | 0.789 | 6/20 |
| **V-JEPA + hands** | **0.385** | **1.00 / 0.67** | **0.655** | **0.283** | 0.833 | **0.750** | 0.789 | **7/20** |

Isolated top-1 uses the mean of active steps. The sentence columns use confirmed signs
with t = 0.6; leave-one-sentence-out CV also chooses t ≈ 0.6 for this model
(SER 0.283). Effects:
- `yo` is detected in 2/4 sentences (before 0/4);
- "Me duele el estómago" and "Mi padre está ebrio y violento" are now exact.

**Movement over time.** A sign is a movement, not a pose: `ahi` and `ellos` share hand
and place and differ only by the circular movement of `ellos`. Two changes:
- **trajectory features** in the hand channel: wrist and index-tip velocity; signed
  turning, straightness and path length over ~0.6 s and ~1.1 s windows; net direction;
- a **temporal sign classifier** (`lesco/temporal.py`: temporal convolutions, BiGRU and
  attention pooling, trained with speed/boundary/noise augmentation). It replaces the
  mean-vector prototype as the segment verifier (`--verifier prototype` restores it).

| isolated signs (each video tested unseen) | top-1 | top-3 |
|---|---|---|
| V-JEPA, mean vector (prototype) | 0.274 | 0.521 |
| V-JEPA, DTW | 0.265 | – |
| V-JEPA, temporal classifier | 0.496 | 0.692 |
| V-JEPA + hands, mean vector | 0.393 | 0.581 |
| **V-JEPA + hands + trajectory, temporal classifier** | **0.496** | **0.786** |

With the same V-JEPA features, modelling the sequence instead of its mean raises top-1
from 27 % to 50 %: the movement information is in V-JEPA, and averaging discarded it.

| sentences, confirmed signs | SER ↓ | P | R | F1 | exact | false positives |
|---|---|---|---|---|---|---|
| hands, no trajectory | 0.267 | 0.855 | 0.783 | 0.817 | 9/20 | 8 |
| + trajectory, 0.5 s window | 0.250 | 0.873 | 0.800 | 0.835 | 9/20 | 8 |
| + trajectory at 0.6 s and 1.1 s + direction | 0.200 | 0.923 | 0.800 | 0.857 | 10/20 | 4 |
| **same model, corrected reference VECINO AHI FUEGO (current)** | **0.183** | **0.942** | **0.817** | **0.875** | **10/20** | **3** |

The sentence gain comes from the trajectory features in the BiLSTM. With either
verifier (temporal or prototype) the confirmed output is the same. "Hay una persona
fallecida en la calle" is now exact (`AHI` detected). The last row changes only the
reference of "Se incendia la casa de mi vecino" (`VECINO AHI FUEGO` instead of
`VECINO CASA FUEGO`); the model is the same, and its `AHI` is now counted as correct.

**Dictionary fix.** `madre_1.mp4` actually showed *MI MADRE*, which taught the model
that the palm on the chest (`mi`) is part of `madre`. The video was trimmed to the `madre`
part (from 0.83 s); the original is kept in `data/original_videos/`. Other multi-sign
videos can be split without editing them through `data/sign_segments.json`.

**Dictionary fix 2.** `esposa/esposa_3.mp4` showed *ESPOSO*: the ring followed by both hands
gripping each other, instead of the ring followed by the earring pinch at the ear. A LESCO
signer confirmed it. The video was moved to `esposo/esposo_4.mp4`, so `esposa` has 2
examples and `esposo` 4. The original is kept in `data/original_videos/esposa/`, and the
results from before the fix are in `artifacts/before_esposa_fix/`.

| V-JEPA + hands | SER ↓ | P | R | F1 | exact | `mi` detected | `madre` false positives |
|---|---|---|---|---|---|---|---|
| before the trim | 0.283 | 0.833 | 0.750 | 0.789 | 7/20 | 5/11 | 3 |
| **after the trim (current)** | **0.267** | **0.855** | **0.783** | **0.817** | **9/20** | **8/11** | **0** |

Remaining errors:
- `yo` 2/4: missed in "estoy vomitando", read as `mi` in "colisión";
- never detected: `ahi`, `atropellar` (read as `chocar`), `fosforo`, `tener`, `ataquecorazon`;
- false positives `hermana`×2 and `ellos`×2.

The tables below were measured without the hand channel.

**V-JEPA only, 19/20 references verified, 38 classes.** `agredir` and `violento` are
the same LESCO sign, so `agredir` is an alias of `violento` (`LABEL_ALIASES` in
`lesco/config.py`), which gives `violento` 6 examples. The models with 39 classes and
draft references are kept in `artifacts/v39_with_agredir/`.

| | SER ↓ | precision | recall | F1 | exact | false positives |
|---|---|---|---|---|---|---|
| single BiLSTM, t = 0.6 (default) | **0.333** | 0.878 | 0.717 | 0.789 | 6/20 | 8 |
| ensemble, t = 0.6 | 0.550 | 0.966 | 0.467 | 0.629 | 1/20 | 1 |
| ensemble, t chosen by leave-one-sentence-out CV (≈0.35) | 0.333 | 0.833 | 0.750 | 0.789 | 6/20 | 10 |
| single, t chosen by CV for precision ≥ 0.9 (≈0.65) | 0.333 | 0.915 | 0.717 | 0.804 | 6/20 | 6 |

Isolated-sign leave-one-out: top-1 0.333, top-3 0.573. Probe: mean rank 5.0 of 38, recall@10
0.879. A recalibrated ensemble ties the single model, so the single model stays the
default. Signs never detected: `yo` (0/4, read as `mi`/`madre`), `ahi` (0/2),
`ataquecorazon`, `ebrio`, `fosforo`, `tener`. The most frequent false positive is
`hijo` in transitions.

The tables below were measured earlier with draft references and 39 classes.

**Transcription** (`evaluate`). Every segment proposed by the BiLSTM is scored by three
sources: LSTM probabilities, prototype cosine, and subsequence DTW against every
dictionary example. The scores are fused with weights 0.5 / 0.25 / 0.25. Then:
- **confidence tiers** on the LSTM confidence: below 0.4 discarded, 0.4–0.6 uncertain
  (shown as `(hijo?)`), 0.6 and above confirmed;
- **duration prior**: a segment shorter than 40 % of the sign's median duration in the
  dictionary is marked uncertain. This removes 0.4 s `hijo` blips (typical `hijo` is
  1.7 s) without penalising short pronouns (`mi`/`yo` are 0.67 s).

Ablation, confirmed signs only (`artifacts/ablation_*.json`):

| configuration | SER ↓ | precision | recall | F1 | exact | confirmed correct | false positives |
|---|---|---|---|---|---|---|---|
| single BiLSTM | 0.443 | 0.796 | 0.705 | 0.748 | 5/20 | 43/56 | 13 |
| **+ duration prior (default)** | **0.410** | 0.860 | **0.705** | **0.775** | **6/20** | 43/52 | 9 |
| + DTW in the fusion | 0.410 | 0.860 | 0.705 | 0.775 | 6/20 | 43/52 | 9 |
| + DTW must agree (`--dtw-agree`) | 0.410 | 0.886 | 0.639 | 0.743 | 4/20 | 39/44 | 5 |
| 3-model signer ensemble (`train --ensemble`) | 0.541 | 0.941 | 0.525 | 0.674 | 3/20 | 32/36 | 4 |
| ensemble + duration + DTW must agree | 0.525 | **0.969** | 0.508 | 0.667 | 2/20 | 31/32 | 1 |

Findings:
- **The duration prior is a free improvement.** Precision rises from 0.80 to 0.86 and
  false positives drop from 13 to 9, with no loss of recall.
- **DTW agrees with the LSTM, so it rarely changes the label.** It identifies the correct
  sign (e.g. `agredir` cost 0.26 against 0.37 for the runner-up) and disagrees with false
  blips. As a veto (`--dtw-agree`) it gives a high-precision mode.
- **The ensemble is the most precise.** 31 of its 32 confirmed signs are correct, but
  averaging three models flattens the probabilities, so fewer segments reach the 0.6
  threshold. With confirmed and uncertain signs together it reaches SER 0.443 and
  F1 0.713. The confirm threshold would need recalibrating for the ensemble.
- The default favours balance (single model with the duration prior). For an
  emergency operator who should only see near-certain signs, raise the threshold
  (`transcribe --confirm 0.75`). After recalibration the ensemble gives the same results
  (see below).

**Threshold calibration** (`experiments/calibrate_threshold.py` → `artifacts/calibration.json`).
The confirm threshold was swept for both segmenters. It was chosen three ways: by matching the
confirmation rate (no labels used), by leave-one-sentence-out CV, and by an oracle on all 20
sentences.

| configuration | t | SER | precision | recall | F1 | FP |
|---|---|---|---|---|---|---|
| single, default | 0.60 | **0.410** | 0.860 | 0.705 | **0.775** | 9 |
| single, high precision | 0.75 | 0.426 | 0.907 | 0.639 | 0.750 | 6 |
| ensemble, default | 0.60 | 0.541 | 0.941 | 0.525 | 0.674 | 4 |
| ensemble, rate-matched (label-free) | 0.58 | 0.508 | 0.921 | 0.574 | 0.707 | 5 |
| ensemble, recalibrated | 0.53 | 0.443 | 0.907 | 0.639 | 0.750 | 6 |
| ensemble, CV-chosen + DTW must agree | ≈0.48 | 0.443 | 0.902 | 0.607 | 0.725 | 4 |

- **Once recalibrated, the ensemble is not better than the single model.** At the same
  precision (0.907) both have recall 0.639 and 6 false positives. The ensemble only shifts
  the confidence scale: its t ≈ 0.53 corresponds to the single model's t ≈ 0.75.
- The single model's curve is flat between t = 0.48 and 0.70. A threshold chosen by CV
  did not beat the fixed a-priori 0.6, so 0.6 stays the default. One sign is
  1.6 points of recall (61 reference signs), so the differences in this range are noise.

The thresholds and the weights were set a priori or calibrated on the dictionary (DTW
temperature). Only one sentence reference is verified, so all sentence metrics are
provisional. Use `python -m lesco annotate` to verify the references.

SER is sign error rate (edit distance / reference length, like WER).

Verified sentence *"Están cortando árboles sin permiso"*: both methods independently
produce **ARBOLES (0.7–2.6 s) → TALAR (2.6–4.4 s) → NOPERMISO (5.5–7.5 s)**. A LESCO
signer confirmed this order; the confirmed-sign SER is 0.0.

The remaining errors are:
- `yo` read as `mi`;
- `mi` read as `madre` before a family member;
- the never-detected classes `ataquecorazon`, `fosforo`, `tener`.

### Confirming by agreement of the two verifiers

A segment whose BiLSTM confidence is below 0.6 (or that is too short) is *uncertain*. If
both independent verifiers — the temporal classifier and DTW — vote for the same sign as
the fused label, the segment is confirmed (`confirm_by_agreement`, on by default;
`--no-agreement` turns it off). Only uncertain segments are affected; nothing is relabelled.

| confirmed signs | SER ↓ | P | R | F1 | exact | false positives |
|---|---|---|---|---|---|---|
| without agreement | 0.183 | 0.942 | 0.817 | 0.875 | 10/20 | 3 |
| **with agreement (current)** | **0.150** | **0.944** | **0.850** | **0.895** | **11/20** | **3** |

It confirmed 2 segments, both correct: `FOSFORO` ("Estan quemando basura") and `YO`
("estoy vomitando mucho", now exact). None of the 12 remaining uncertain segments has
both verifiers agreeing with its label. Caveat: the rule was found by inspecting these
20 sentences, so this gain is optimistic until it is checked on new sentences.

### Possessive rule (LESCO grammar)

The CENAREC descriptive grammar of LESCO states that the first-person possessive (Pro1.Pos,
palm on the chest) usually precedes the noun it modifies ("Es usual que la seña Pro1.Pos …
preceda a la seña nominal a la cual modifica"). With `possessive_rule` (on by default;
`--no-possessive-rule` turns it off), a confirmed `MI` whose next segment (confirmed or
uncertain) is not a noun, or that ends the sentence, is demoted to uncertain. The noun
classes (`NOUN_CLASSES` in `lesco/config.py`) were fixed a priori from the meaning of each
sign, not tuned on the sentences.

Result: one segment changed. *"A mi mamá le está dando un ataque cardíaco"* goes from
`MI MADRE MI` to `MI MADRE (mi?)`, and no correct `MI` was demoted (`mi` stays 10/11).
SER, precision and F1 do not change (0.150 / 0.944 / 0.895): the extra `MI` sat where
`ATAQUECORAZON` should be, so the error only changes from a substitution to a deletion,
and precision counts each sign once per sentence. The gain is that the output no longer
asserts a sign that is not there. `MI` for `YO` in *"tuve una colisión"* is followed by
`CARRO`, so the rule correctly does not apply (MI CARRO is grammatical).

### Decoding durations (no change)

`experiments/decode_sweep.py` sweeps the segment decoding with the model fixed: smoothing
1–5 steps (0.13–0.67 s), minimum segment 2–4 steps (0.27–0.53 s), minimum confidence
0.30–0.45 and merge gap 0.4–1.0 s (180 settings).

| setting | SER ↓ | P | R | F1 | acc | exact |
|---|---|---|---|---|---|---|
| **default** (smooth 3, min 3 steps, conf 0.40, merge 0.7 s) | **0.150** | 0.944 | 0.850 | 0.895 | 0.850 | 11/20 |
| best on all 20 (min 2 steps, merge 1.0 s; optimistic) | 0.133 | 0.945 | 0.867 | 0.904 | 0.867 | 12/20 |
| leave-one-sentence-out CV (chosen on 19) | 0.183 | 0.926 | 0.833 | 0.877 | 0.817 | 9/20 |

The only gain is one 0.27 s `MI` in *"Mi hermana está inconsciente"*, and the same change
with a 0.7 s merge gap loses the `MI` of *"Mi esposa va a dar a luz"*. Chosen without
the scored sentence, the setting is worse than the default, so the defaults stay. No
setting recovers `ataquecorazon`: the remaining errors are not caused by the durations.

### Location jitter (negative result)

In *"Se incendia la casa de mi vecino"* the signer makes `fuego` at face height. All three
dictionary examples are at chest height (wrist ≈ 0.6–0.8 shoulder widths lower), and the
one sign the dictionary has at face height with that signer is `talar`. The BiLSTM outputs
`(talar?)`; the temporal classifier says `fuego`. Across signers the same sign varies in
height by only ≈ 0.13 shoulder widths (median within-class spread of the wrist position),
so this `fuego` is an outlier.

`--loc-jitter σ` shifts the body-relative hand location (wrist and index tip, both hands)
of every training sign by a random (dx, dy) ~ N(0, σ) shoulder widths, for the BiLSTM and
the temporal classifier. Shape and motion features are translation-invariant and V-JEPA
is not changed.

| σ (shoulder widths) | SER ↓ | P | R | F1 | exact | `mi` detected | `yo` detected |
|---|---|---|---|---|---|---|---|
| **0 (current)** | **0.183** | **0.942** | **0.817** | **0.875** | **10/20** | **10/11** | **2/4** |
| 0.15 | 0.300 | 0.898 | 0.733 | 0.807 | 5/20 | 6/11 | 1/4 |
| 0.30 | 0.317 | 0.896 | 0.717 | 0.796 | 4/20 | 6/11 | 1/4 |

Location is what separates many signs (`mi` = palm on the chest, `yo` = pointing at the
chest), so blurring it costs much more than it gains (`atropellar` and `esposo` were
detected once). `fuego` stays `(violento?)`. The default is σ = 0; the fix for a sign
made at an unusual height is a dictionary example made that way.

### Isolated-sign cross-validation

`experiments/isolated_cv.py`: stratified 3-fold (one video per class held out), repeated 5×, with confusion matrices in `artifacts/isolated_cv/`. Temporal classifier, V-JEPA + hands: top-1 0.460 ± 0.027, top-3 0.708, macro-F1 0.435. With the same protocol, VideoMAE-base reaches 0.272 and DINOv2-base 0.424, against 0.419 for V-JEPA (temporal, no hands; `experiments/encoder_baselines.py`). 95 % bootstrap CIs: `experiments/bootstrap_ci.py`. Details and the research history are in `RESEARCH_LOG.md`.

## Usage

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate

python -m lesco                    # interactive menu
python -m lesco info
python -m lesco embed-signs        # sign bank (~3 min on Apple M-series / MPS)
python -m lesco eval-signs -v      # isolated-sign LOO accuracy
python -m lesco embed-sentences    # dense features of the sentences
python -m lesco probe --json artifacts/probe.json        # training-free sign spotting
python -m lesco train              # BiLSTM, validated on a held-out signer
python -m lesco train --no-holdout # final model with all signers
python -m lesco transcribe --json artifacts/report.json  # all sentences + metrics
python -m lesco evaluate --json artifacts/evaluation.json # full evaluation report
python -m lesco annotate           # a LESCO signer verifies the reference glosses
python -m lesco --dtw-agree transcribe                    # high-precision mode
python -m lesco transcribe "LESCO-Sentences/cruz_Me duele el estómago.mp4"
python -m lesco classify LESCO-Signs/fuego/fuego_1.mp4
```

Global options go before the command:
- `--device mps|cuda|cpu`, `--fp16`, `--resolution`, `--fps`, `--chunk-frames`
- `--resize-mode signer|pad|center|squash`, `--sentence-norm signer|self`
- `--no-mod-embed`, `--no-rope-interleave`, `--artifacts DIR`

Each cache stores the encoder settings it was built with and refuses to load if they changed.

### MediaPipe only (no V-JEPA) and facial expression

```bash
.venv/bin/python -m lesco --no-visual --face-zones --two-hand train --no-holdout   # landmarks only
.venv/bin/python -m lesco --face-expr ...       # add facial expression (MediaPipe face blendshapes)
.venv/bin/python experiments/encoder_sentences.py --encoders vjepa --no-visual --face-zones --two-hand
```

Use a separate `--artifacts` folder so the default models are not overwritten
(`encoder_sentences.py` does this). On the 20 sentences, landmarks with body zones and
two-hand features match V-JEPA + hands (SER 0.178 in both). Recognition is ~50× faster
(0.03 s per sentence) and needs no GPU. Facial expression mostly encodes who is signing:
it hurts isolated signs and is neutral on sentences. See RESEARCH_LOG E19.

## Desktop live demo and recorder (`tools/desktop_app.py`)

```bash
.venv/bin/python lesco-app.py                          # webcam 0
.venv/bin/python lesco-app.py --camera 1 --signer ana  # other camera; signer id for recordings
.venv/bin/python lesco-app.py --source "LESCO-Sentences/cruz_estoy vomitando mucho.mp4"   # video as camera
.venv/bin/python lesco-app.py --source video.mp4 --headless                               # print only
```

A window shows the camera (hand skeletons, dashed *rest line*) and a panel with the
recognised signs (confirmed in white, uncertain in grey with `?`), a confidence bar per
sign, and the history.
- **Phrases.** A phrase starts when a hand rises above the rest line. It ends after 3 s
  at rest: signers drop their hands between signs, so shorter pauses split sentences.
  The result refreshes while signing, and again 0.8 s after the hands drop.
- **Recognition.** The phrase, with 1.5 s of context on each side, goes through the same
  recogniser as `transcribe`. V-JEPA runs in fp16 (3× faster, cosine 0.9999 to fp32).
  A 5 s phrase takes ~1.5 s to compute.
- **Modes.** Key `m` switches between `frase` (sequence of signs) and `seña` (top-3 of
  the temporal classifier for one sign; 1.2 s rest).
- **Recording.** `r` records a new sign and `f` a new sentence: type the label or sentence,
  then sign after a 3-second countdown. Videos are saved at full camera resolution in
  `data/recordings/` (staging, plus `recordings.jsonl` with signer, date, fps and size).
  Review them before moving them into `LESCO-Signs/` / `LESCO-Sentences/`, or pass
  `--save-to-dataset`. Then run `embed-signs` and `train`.
- **Calibration (new signer).** Press `k` the first time someone signs. The app asks for
  10 dictionary signs, one at a time, and learns that person's appearance mean, which
  replaces the dictionary signers' means in the signer normalisation. It is saved as
  `data/recordings/calibration/<signer>.npy` and reloaded with `--signer <name>`.
  - Without calibration, the camera uses the average of the dictionary signers.
  - `n` switches between calibrated, average and nearest-dictionary-signer normalisation,
    for comparing them live.
  - Rationale and numbers: RESEARCH_LOG E18.
- **Other keys:** `space` starts/stops a phrase by hand, `+`/`-` moves the rest line,
  `c` clears, `q` quits.

**Setup for live use.**
- Frame the signer like the dataset videos, upper body with the shoulders visible. The
  panel warns when the shoulders are not visible.
- Use plain light and background.
- Rest the hands low, below the dashed line, between phrases.

macOS asks for camera permission for the app the command runs in (Terminal, iTerm or
VS Code) the first time. The app waits up to 30 s for it. If permission was refused,
enable it in System Settings > Privacy & Security > Camera, then restart that app.

**Check against the offline system** (`experiments/live_check.py`, `experiments/live_sweep.py`):
the 20 sentence videos are played as the camera.
- On whole videos, the live feature path (MediaPipe on the full frame, fp16) gives exactly
  the offline output for all 20.
- With phrase detection, a short rest time (0.8 s) splits sentences where the signer drops
  their hands for ~2 s between signs (SER 0.28–0.33).
- With 3 s and 1.5 s of context, every video is one phrase, and SER is 0.167 against 0.178
  offline (within 1–2 sign errors).

## Code map

| File | Role |
|---|---|
| `lesco/config.py` | all settings |
| `lesco/video.py` | decoding (OpenCV with PyAV fallback), resampling, signer crop, motion |
| `lesco/encoder.py` | V-JEPA 2.1 loading fixes, motion-patch pooling, dense features |
| `lesco/features.py` | sign bank and sentence feature caches |
| `lesco/temporal.py` | temporal sign classifier (segment verifier) and its cross-validation |
| `lesco/hands.py` | MediaPipe hand/pose landmarks (cached in `artifacts/hands.pt`) and hand-shape features |
| `lesco/normalize.py` | signer clustering and normalisation |
| `lesco/classifier.py` | prototype classifier, leave-one-out |
| `lesco/probe.py` | subsequence-DTW sign spotting |
| `lesco/segmenter.py` | BiLSTM, synthetic sentences, training, decoding |
| `lesco/pipeline.py` | recogniser: ensemble BiLSTM + prototype + DTW fusion, duration prior |
| `lesco/evaluation.py` | SER, precision, recall, F1 |
| `lesco/cli.py` | console app (subcommands and interactive menu) |
| `tools/desktop_app.py` | live camera demo (real-time recognition) and recorder for new examples |
| `lesco/face.py` | MediaPipe Face Landmarker: facial-expression and head-pose block (`--face-expr`) |

## Next steps

* Verify `data/sentence_glosses.json` with a LESCO signer, including sign order.
* With verified sentence glosses, fine-tune the BiLSTM on the real sentences with a CTC
  loss. Sentence-level labels are enough for CTC, and they would teach the model real
  co-articulation.
* Add more dictionary examples. With 3 examples per sign, `mi`/`madre` and
  `atropellar`/`chocar` remain confused even with the hand channel.
* Try a hand-crop V-JEPA stream (the hand at 384 px) to test whether JEPA captures hand
  shape when it has enough resolution.

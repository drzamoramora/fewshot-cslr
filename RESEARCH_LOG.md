# Research log: LESCO sign recognition with frozen V-JEPA 2.1

Running record of experiments, results and decisions, kept to write the paper on
Costa Rican Sign Language (LESCO) recognition. Newest entries go at the end. Every entry
lists the script, the artifacts and the numbers, so each claim can be traced and rerun.
`README.md` documents the system; this file documents the research.

## Research question and hypothesis

Do frozen, self-supervised video embeddings (V-JEPA 2.1, never fine-tuned) carry enough
information on hand shape, location and movement to recognise LESCO signs, isolated and
inside continuous sentences, with only 3 dictionary examples per sign?

## Data

| Set | Content |
|---|---|
| LESCO-Signs | Dictionary: 117 videos, 39 folders × 3. `agredir` is the same sign as `violento` (alias), so there are **38 classes**; `violento` has 6 examples. Each class has **one video per signer**: the label-free appearance clustering puts `<sign>_1/2/3` in 3 different signer clusters. ~1.3–1.6 s per video. |
| LESCO-Sentences | 20 emergency sentences (bomberos, cruz, policía, tránsito), 5–16 s, same signers, different recording and framing. Reference gloss sequences in `data/sentence_glosses.json`, verified by a LESCO signer. |

## Method (current system)

1. Video at 15 fps, signer crop 384², frozen V-JEPA 2.1 ViT-B (`davevanveen/vjepa2.1-vitb-fpc64-384`, with three loading fixes, see README).
2. Per step (2 frames ≈ 0.13 s): mean of the 20 % most-moving patches, signer normalisation.
3. MediaPipe hand channel: shape, body-relative location, trajectory (0.6 s and 1.1 s windows).
4. Sentences: a BiLSTM per-step tagger trained only on synthetic sentences built from the dictionary; each segment is verified by a temporal classifier (conv + BiGRU + attention) and subsequence DTW. The scores are fused 0.5 / 0.25 / 0.25 and given confidence tiers. Two rules follow: agreement of both verifiers, and the possessive rule from the CENAREC grammar.

## Metrics

- **Isolated signs**: top-1 accuracy, top-3 accuracy, macro-F1 and a confusion matrix.
- **Sentences**: SER (sign error rate = edit distance / reference length) is the primary metric, and sign accuracy = 1 − SER. Set-based precision, recall and F1 are complements. Exact sentences are also counted. Confirmed signs only, unless stated otherwise.

---

## Log

### E1. Encoder setup and pooling (isolated, leave-one-video-out, prototype)

Each step was kept because it improved the isolated top-1. Chance is 2.6 %.

| Step | top-1 |
|---|---|
| Naive mean of all tokens | 4.3 % |
| Fix V-JEPA 2.1 loading (interleaved RoPE, layernorm, modality embedding) | 17 → 31 % |
| Pool only the most-moving patches | 4 → 15 % |
| Label-free signer normalisation | 15 → 31 % |
| Crop around the signing space | 31 → 44 % (center crop) |

**Finding:** raw V-JEPA embeddings cluster by signer, not by sign (same-sign cosine −0.13). Signer normalisation is essential.

### E2. Training-free probe on sentences (subsequence DTW)

The reference signs rank at a mean of 5.6 of 39 (random 20), with recall@10 = 0.85. **Finding:** the frozen features localise dictionary signs inside sentences without any training.

### E3. Hand channel (MediaPipe)

In V-JEPA a hand covers only about 16 of 576 patches, so `yo` and `mi` had nearly the same embedding.

| | isolated top-1 | sentence SER |
|---|---|---|
| V-JEPA only | 0.282 | 0.333 |
| V-JEPA + hands | 0.385 | 0.283 |

### E4. Movement over time: temporal classifier and trajectory features

| Isolated signs (fixed 3-fold) | top-1 | top-3 |
|---|---|---|
| V-JEPA, mean vector | 0.274 | 0.521 |
| V-JEPA, temporal classifier | 0.496 | 0.692 |
| V-JEPA + hands + trajectory, temporal | 0.496 | 0.786 |

**Finding (central to the hypothesis):** with the same frozen V-JEPA features, modelling the sequence instead of its mean almost doubles top-1. The movement information is in the embeddings, and averaging discards it.

With trajectory features in the BiLSTM, sentence SER went from 0.267 to 0.200.

### E5. Dictionary and reference corrections

- `madre_1.mp4` actually contained MI MADRE and was trimmed. SER went from 0.283 to 0.267, and `madre` false positives from 3 to 0.
- The reference "Se incendia la casa de mi vecino" was corrected to VECINO AHI FUEGO, giving SER 0.183.
- Annotation notes from a LESCO signer (2026-11-27), no change to the references:
  - In "Se incendia la casa de mi vecino", `AHI` is a locative point: one hand holds the outline of the house while the other points at it ("there, at the neighbour's house"). It is a real `AHI`, so VECINO AHI FUEGO stands. For the paper: this `AHI` points at a referent placed in the signing space, not at a real location, which is why it looks different from the dictionary `ahi`.
  - In "A mi mamá le está dando un ataque cardíaco", the final palm on the chest is not a sign. The reference was already MI MADRE ATAQUECORAZON. The models only show it as an unconfirmed `(mi?)` candidate, which does not count in the confirmed metrics. The video is left untouched, because editing a test input would have to be reported.
  - `atropellar`: the non-dominant hand holds the index finger up (the person). The dominant hand starts as a horizontal V/"scissors" handshape (index and middle finger extended), moves in and **closes into a fist at the moment it hits** the index finger. Checked frame by frame: all 3 dictionary videos close the hand on contact (atropellar_1 at ≈1.0 s, _2 at ≈0.5 s, _3 at ≈1.5 s). In the sentence "Atropellé a una persona" the hand closes more loosely (curled fingers) and holds the contact for ≈1.5 s. `chocar` starts with the same V/claw handshapes on both hands, but they meet without closing. So the cues that separate `atropellar` from `chocar` are (a) one static index finger against a moving hand, versus two moving hands, and (b) the open-to-closed handshape change at contact. Both are short, local hand events, which explains the `atropellar` → `chocar` confusion. They are the kind of cue the two-hand block (contact, pinch gap) is meant to capture.

### E6. Verifier agreement and the possessive rule

- An uncertain segment is confirmed when the temporal classifier and DTW agree. SER went from 0.183 to **0.150**, F1 from 0.875 to 0.895, and exact sentences from 10/20 to 11/20. Caveat: this rule was found on these 20 sentences.
- **Possessive rule** (CENAREC: Pro1.Pos precedes its noun): a confirmed MI with no following noun is demoted to uncertain. One segment changed, `MI MADRE MI` → `MI MADRE (mi?)`, and the metrics did not change.

### E7. Negative or neutral results (keep for the paper)

- **Location jitter** (random shift of the hand location during training): σ = 0.15 gave SER 0.300 and σ = 0.3 gave 0.317, against 0.183. Location separates signs (`mi` / `yo`), so blurring it hurts.
- **Decoding durations** (180 settings, `experiments/decode_sweep.py`): the best setting reached SER 0.133 on all 20 sentences, but leave-one-sentence-out CV gives 0.183 against 0.150 for the defaults. The defaults are kept, so the system is not tuned on the test sentences.
- **Signer ensemble** of BiLSTMs: once recalibrated it is no better than the single model.

**Sentence results at this point (confirmed signs, seed 13):** SER 0.150, P 0.944, R 0.850, F1 0.895, sign accuracy 0.850, exact 11/20. Superseded by E11 (report the mean over 3 seeds) and E15 (after the dictionary fix: SER 0.178 ± 0.008).

### E8. Isolated signs: repeated stratified 3-fold cross-validation (2026-11-25)

**Question:** can two dictionary videos of a sign predict the third? For example, `ataquecorazon_1` + `ataquecorazon_2` → `ataquecorazon_3`, and its permutations.

**Protocol** (`experiments/isolated_cv.py` → `artifacts/isolated_cv/`):
- Stratified 3-fold: each fold holds out one video per class (two for `violento`) and trains on the rest.
- The assignment of videos to folds is shuffled per class and repeated 5 times (seeds 100–104), so every video is tested 5 times against different training partners.
- Results are given as mean ± std over repetitions. Confusion matrices are summed over repetitions.
- Signer normalisation and hand standardisation are fitted label-free on all videos. Classifier statistics are fitted on train only.

| Classifier / features | top-1 | top-3 | macro-F1 |
|---|---|---|---|
| prototype / V-JEPA | 0.292 ± 0.016 | 0.528 ± 0.018 | 0.275 ± 0.016 |
| prototype / hands | 0.409 ± 0.026 | 0.600 ± 0.010 | 0.349 ± 0.020 |
| prototype / V-JEPA + hands | 0.395 ± 0.010 | 0.614 ± 0.008 | 0.349 ± 0.017 |
| temporal / V-JEPA | 0.419 ± 0.015 | 0.685 ± 0.015 | 0.396 ± 0.022 |
| temporal / hands | **0.474 ± 0.016** | 0.668 ± 0.017 | 0.426 ± 0.017 |
| **temporal / V-JEPA + hands** | 0.460 ± 0.027 | **0.708 ± 0.017** | **0.435 ± 0.028** |

Chance is 0.026 (top-1) and 0.079 (top-3).

**Findings**

1. **Every video is tested on an unseen signer for its class.** Each class has exactly one video per signer, so the other two videos are always by the other two signers. This protocol is therefore *cross-signer* within each class. It is stricter than a random split and is the right number to report for generalisation to new signers.
2. **Frozen V-JEPA alone reaches 16× chance** (top-1 0.419, temporal). Modelling time again beats the mean vector, here by +0.13. This confirms E4 under repeated sampling.
3. **Hands and V-JEPA are complementary in ranking, not at top-1.** Top-1 is similar (0.474 vs 0.460, within about 1 std), but the combination gives the best top-3 (0.708) and macro-F1 (0.435). A short list of candidates is what the sentence pipeline uses: the verifiers and the BiLSTM rerank it.
4. **The errors are minimal pairs, made worse by signer identity.** The most frequent confusions, over 5 repetitions, are:
   - `esposa ↔ esposo` (15 and 13): esposa is never right; esposo is almost always read as esposa;
   - `hijo ↔ nacerbebe` (10 and 8);
   - `tio → madre` (7), `pistola → padre` (6), `personaacostada ↔ ebrio`, `ahi ↔ ellos`, `basura → calle`.

   For `esposa`/`esposo` the training set always contains the *other* sign made by the *same* signer as the test video. The model picks that match over the same sign made by another signer. With 2 examples per class, signer appearance and style still outweigh the small difference (location) between minimal pairs.
5. **Per-class F1** (temporal, V-JEPA + hands):
   - perfect or high: `fuego` 1.00, `tener` 0.89, `chocar` 0.88, `arboles` 0.82, `hermana` 0.80;
   - zero: `esposa`, `desmayar`, `fosforo`, `inconsciente`;
   - near zero: `hijo`, `pistola`, `tio`, `personaacostada`, `esposo`, `atropellar`.

   These are the signs that need more dictionary examples or finer features, such as hand location relative to the face.
6. **Consistency with E4:** the earlier single fixed 3-fold split gave 0.487. The repeated estimate is 0.460 ± 0.027, so a single split is within the sampling noise, and reporting mean ± std is necessary.

**Paper figure:** `artifacts/isolated_cv/confusion_temporal_vjepa_hands.png`, the confusion matrix normalised by row, with recall on the diagonal.

**Rerun:** `.venv/bin/python experiments/isolated_cv.py --repeats 5` (about 8 min on Apple MPS/CPU). `--quick` runs only the prototypes.

### E9. 95 % bootstrap confidence intervals (2026-11-25)

**Protocol** (`experiments/bootstrap_ci.py` → `artifacts/bootstrap_ci.json` / `.log`):
- Percentile bootstrap, B = 10 000.
- Sentences: the 20 sentences are resampled.
- Isolated signs: the 117 videos are resampled, using the per-video predictions of E8/E10 (`artifacts/isolated_cv/predictions.npz`).
- Comparisons between classifiers are **paired**: both are scored on the same resampled videos. p = share of resamples with difference ≤ 0, one-sided.

**Sentences (current system, confirmed signs, n = 20)**

| Metric | Value | 95 % CI |
|---|---|---|
| SER ↓ | 0.150 | [0.081, 0.226] |
| Sign accuracy | 0.850 | [0.774, 0.919] |
| Precision | 0.944 | [0.879, 1.000] |
| Recall | 0.850 | [0.774, 0.919] |
| F1 | 0.895 | [0.830, 0.949] |
| Exact sentences | 0.55 (11/20) | [0.35, 0.75] |

The intervals are wide, about ±0.07 on SER. Differences between system variants smaller than that are within noise on 20 sentences: agreement rule, possessive rule, decoding sweep, and the jump from 0.183 to 0.150. This is why a new blind sentence set is needed.

**Isolated signs:** the CIs are in the E10 table.

### E10. Encoder comparison: V-JEPA 2.1 vs VideoMAE vs DINOv2 (2026-11-25)

**Question:** is the result specific to V-JEPA, or would any frozen self-supervised encoder do?

**Protocol** (`experiments/encoder_baselines.py` → `artifacts/baselines/bank_<name>.pt`, then `experiments/isolated_cv.py --extra videomae dinov2`). Only the encoder changes:
- same decoded frames (15 fps, signer crop);
- chunks of 16 frames, one step per 2 frames;
- the same 20 % most-moving-patch pooling;
- the same signer normalisation, reusing the V-JEPA signer clusters;
- the same active-step masks;
- the same E8 folds (5 repetitions);
- the hand block rescaled to the same relative weight.

Encoders, all frozen and base-size (~86 M parameters):

| Name | Checkpoint | Type | Pre-training | Input |
|---|---|---|---|---|
| V-JEPA 2.1 | `davevanveen/vjepa2.1-vitb-fpc64-384` | video | latent prediction | 384 px |
| VideoMAE | `MCG-NJU/videomae-base` | video | masked pixel reconstruction, Kinetics-400, not fine-tuned | 224 px |
| DINOv2 | `facebook/dinov2-base` | image | self-distillation | per frame, 224 px; a step is the mean of 2 frames |

Top-1, top-3 and macro-F1, each with its 95 % bootstrap CI over videos:

| Classifier / features | top-1 | top-3 | macro-F1 |
|---|---|---|---|
| prototype / VideoMAE | 0.171 [0.113, 0.232] | 0.332 [0.255, 0.410] | 0.156 [0.105, 0.191] |
| prototype / V-JEPA | 0.292 [0.219, 0.369] | 0.528 [0.443, 0.612] | 0.274 [0.203, 0.317] |
| prototype / DINOv2 | 0.338 [0.262, 0.417] | 0.602 [0.520, 0.682] | 0.306 [0.241, 0.350] |
| prototype / hands | 0.409 [0.326, 0.492] | 0.600 [0.515, 0.685] | 0.353 [0.277, 0.402] |
| temporal / VideoMAE | 0.272 [0.207, 0.342] | 0.520 [0.448, 0.595] | 0.246 [0.189, 0.283] |
| temporal / V-JEPA | 0.419 [0.345, 0.494] | 0.685 [0.614, 0.754] | 0.397 [0.325, 0.437] |
| temporal / DINOv2 | 0.424 [0.350, 0.499] | 0.675 [0.602, 0.747] | 0.393 [0.329, 0.434] |
| temporal / hands | 0.474 [0.393, 0.556] | 0.668 [0.591, 0.742] | 0.425 [0.349, 0.473] |
| temporal / VideoMAE + hands | 0.390 [0.318, 0.467] | 0.653 [0.583, 0.721] | 0.348 [0.286, 0.387] |
| temporal / V-JEPA + hands | 0.460 [0.385, 0.535] | 0.708 [0.639, 0.773] | 0.436 [0.362, 0.480] |
| temporal / DINOv2 + hands | 0.463 [0.390, 0.537] | **0.771 [0.704, 0.832]** | 0.434 [0.371, 0.474] |

Paired differences (A − B), 95 % CI:

| Comparison | Δ top-1 | Δ top-3 | Δ macro-F1 |
|---|---|---|---|
| temporal − prototype, V-JEPA | **+0.126** [+0.062, +0.195] | **+0.157** [+0.089, +0.227] | **+0.123** [+0.064, +0.180] |
| temporal − prototype, V-JEPA + hands | **+0.065** [+0.002, +0.132] | **+0.094** [+0.022, +0.168] | **+0.086** [+0.029, +0.146] |
| V-JEPA − VideoMAE (temporal) | **+0.147** [+0.087, +0.209] | **+0.166** [+0.101, +0.231] | **+0.151** [+0.095, +0.197] |
| V-JEPA − DINOv2 (temporal) | −0.005 [−0.065, +0.055] | +0.010 [−0.041, +0.062] | +0.003 [−0.054, +0.052] |
| V-JEPA + hands − DINOv2 + hands | −0.003 [−0.058, +0.051] | **−0.063** [−0.113, −0.015] | +0.003 [−0.050, +0.044] |
| V-JEPA + hands − hands (temporal) | −0.014 [−0.087, +0.060] | +0.039 [−0.038, +0.115] | +0.011 [−0.053, +0.073] |
| V-JEPA + hands − V-JEPA (temporal) | +0.041 [−0.009, +0.092] | +0.022 [−0.026, +0.070] | +0.039 [−0.007, +0.084] |
| hands − V-JEPA (temporal) | +0.055 [−0.038, +0.147] | −0.017 [−0.113, +0.077] | +0.028 [−0.045, +0.102] |

Bold = CI excludes 0.

**Findings (these change how the hypothesis must be stated)**

1. **Modelling time is the robust result.** The temporal classifier beats the mean vector significantly for every encoder (V-JEPA: +0.126 top-1, CI excludes 0).
2. **V-JEPA beats VideoMAE clearly** (+0.15 top-1 and macro-F1). Frozen masked-pixel features are poor without fine-tuning, which is consistent with the literature on MAE linear probing. Latent-prediction pre-training gives far more usable frozen features.
3. **V-JEPA and DINOv2 are statistically tied** on isolated signs (Δ top-1 −0.005, CI [−0.07, +0.06]). This holds even though DINOv2 sees each frame independently, at a lower resolution, and with no video pre-training. The temporal classifier recovers the motion from the sequence of frames. With hands, DINOv2 even has a higher top-3 (0.771 vs 0.708, CI excludes 0).
4. **The hand channel alone ties V-JEPA alone.** The visual encoder and the pose channel each reach about 0.42–0.47 top-1 and are complementary in ranking.
5. **Resulting claim for the paper (isolated only; see E11 for sentences).** Frozen self-supervised visual features, modelled as sequences, reach about 16× chance for 38 LESCO signs with 2 training examples and an unseen signer. V-JEPA 2.1 is among the best frozen encoders tested and far above VideoMAE, but **on isolated signs it is not better than a strong image encoder (DINOv2)**. The advantage of a video encoder, if any, must be shown on continuous sentences, where co-articulation and timing matter: it is, see E11. **Revised by E19:** MediaPipe landmarks alone (with body zones and two-hand features) match V-JEPA + hands on sentences and are slightly better on isolated signs.

**Caveats**
- Resolution differs: V-JEPA uses 384 px, the others 224 px.
- DINOv2 is only compared on isolated signs; the sentence pipeline still uses V-JEPA.
- All CIs are over 117 videos of 3 signers.

### E11. Encoder comparison on continuous sentences: V-JEPA 2.1 vs DINOv2 (2026-11-25)

**Question:** E10 found V-JEPA and DINOv2 tied on isolated signs. Does a video encoder help in continuous signing?

**Protocol** (`experiments/encoder_sentences.py` → `artifacts/encoders/<name>/`; paired CI with `experiments/encoder_sentences_ci.py` → `artifacts/encoders/paired_ci.json`):
- The full sentence pipeline is retrained from scratch with each encoder's features (`train --no-holdout`, then `evaluate`): BiLSTM on synthetic sentences, temporal verifier, DTW, agreement and possessive rules, MediaPipe hand channel.
- Everything else is identical: frames, signer crop (the same box per sentence), step grid, active masks, hand cache, signer clusters, hyper-parameters.
- 3 training seeds per encoder (13, 14, 15). Seed 13 is the default and reproduces the current model exactly.
- New CLI flag: `--seed`.

| Encoder | seed | SER ↓ | P | R | F1 | exact | probe mean rank ↓ |
|---|---|---|---|---|---|---|---|
| V-JEPA 2.1 | 13 | 0.150 | 0.944 | 0.850 | 0.895 | 11/20 | 4.8 |
| V-JEPA 2.1 | 14 | 0.167 | 0.915 | 0.900 | 0.908 | 10/20 | 4.8 |
| V-JEPA 2.1 | 15 | 0.217 | 0.895 | 0.850 | 0.872 | 9/20 | 4.8 |
| **V-JEPA 2.1, mean ± std** | | **0.178 ± 0.028** | | | **0.891 ± 0.015** | **0.50 ± 0.04** | |
| DINOv2 | 13 | 0.333 | 0.894 | 0.700 | 0.785 | 6/20 | 5.6 |
| DINOv2 | 14 | 0.317 | 0.875 | 0.700 | 0.778 | 8/20 | 5.6 |
| DINOv2 | 15 | 0.317 | 0.857 | 0.700 | 0.771 | 6/20 | 5.6 |
| **DINOv2, mean ± std** | | **0.322 ± 0.008** | | | **0.778 ± 0.006** | **0.33 ± 0.05** | |

Paired bootstrap over the 20 sentences, pooling the 3 seeds of each encoder, B = 10 000:
- SER, DINOv2 − V-JEPA = **+0.144**, 95 % CI [+0.041, +0.243], p = 0.004;
- F1, V-JEPA − DINOv2 = **+0.114**, 95 % CI [+0.035, +0.195], p = 0.002.

**Findings**

1. **On continuous signing the video encoder is clearly better.** SER is 0.178 vs 0.322; the CI excludes 0 and the result is consistent across all seeds. The training-free probe (DTW, no training at all) also ranks the reference signs better with V-JEPA (4.8 vs 5.6 of 38).
2. **Where the difference comes from: short pronouns and possessives.** With DINOv2 the pipeline loses `MI` in 5 sentences (hijo, padre ebrio, ataque cardíaco, tío, and partly padre desmayado) and `YO` in 2 (estómago, vomitando). These are brief (~0.3–0.6 s) body-contact gestures inside the flow of signing. Per-frame features of an image encoder, even with the hand channel, do not separate them from the transitions around them. V-JEPA's spatio-temporal tokens encode the short movement toward the chest.
3. **DINOv2 is better in 3 sentences** (accidente: AHI instead of ELLOS; fallecida: no `(hijo?)` blips; marido: ESPOSO correct), so the effect is not uniform. On balance it is clearly in favour of V-JEPA.
4. **Seed variance of the current system:** V-JEPA SER ranges 0.150–0.217 over seeds. The paper should report **0.178 ± 0.028 (3 seeds)**, not only the default seed's 0.150.

**Revised main claim (replaces E10, finding 5):**
- On isolated, segmented signs a strong image encoder (DINOv2), modelled as a sequence, matches V-JEPA 2.1.
- In continuous sentences, where signs must be found and separated from co-articulation, frozen V-JEPA 2.1 features give a significantly lower error (SER −0.14, p < 0.01), mainly by detecting short pronoun and possessive signs.
- The benefit of video self-supervised pre-training therefore appears in continuous recognition, not in isolated classification.

**Caveats**
- The sentence set is small (20 sentences) and the same set was used to design the decoding rules. The rules were designed with V-JEPA, which could favour it slightly, though the probe has no rules and agrees.
- Resolution is 384 vs 224 px. A resolution-matched run (DINOv2 at 378 px) would close this objection.

### E12. Controls for E11: input resolution and the hand channel (2026-11-25)

**Questions:**
- Is V-JEPA's advantage in E11 only its higher input resolution (384 vs 224 px)?
- Does it hold without the MediaPipe hand channel, comparing the pure encoders?

**Protocol**
- DINOv2 was re-extracted at **378 px** (27 × 27 = 729 patches; `encoder_baselines.py --sentences --res=378`).
- The full sentence pipeline was retrained with 3 seeds each:
  - for DINOv2-378 with hands;
  - for V-JEPA, DINOv2-224 and DINOv2-378 without hands (`encoder_sentences.py --no-hands`).
- Isolated CV was also run for DINOv2-378 (E8 protocol).
- Chain script: `artifacts/encoders/run_all.sh`. Paired CIs: `encoder_sentences_ci.py A B` → `artifacts/encoders/paired_ci_<A>_vs_<B>.json`.

**Sentences: SER ↓ / F1 / exact, mean ± std over 3 seeds**

| Encoder | with hands | without hands | probe mean rank ↓ |
|---|---|---|---|
| **V-JEPA 2.1 (384 px)** | **0.178 ± 0.028** / 0.891 / 0.50 | **0.278 ± 0.021** / 0.820 / 0.32 | **4.8** |
| DINOv2 (224 px) | 0.322 ± 0.008 / 0.778 / 0.33 | 0.372 ± 0.008 / 0.751 / 0.25 | 5.6 |
| DINOv2 (378 px) | 0.361 ± 0.044 / 0.767 / 0.27 | 0.439 ± 0.021 / 0.703 / 0.18 | 8.1 |

**Paired bootstrap over sentences (3 seeds pooled)**

| Comparison | Δ SER (B − A) [95 % CI] | p |
|---|---|---|
| with hands: DINOv2-224 − V-JEPA | **+0.144** [+0.041, +0.243] | 0.004 |
| with hands: DINOv2-378 − V-JEPA | **+0.183** [+0.078, +0.291] | < 0.001 |
| no hands: DINOv2-224 − V-JEPA | +0.094 [−0.047, +0.210] | 0.088 |
| no hands: DINOv2-378 − V-JEPA | **+0.161** [+0.027, +0.282] | 0.010 |
| V-JEPA: with hands − without | **−0.100** [−0.189, −0.023] | hands help |
| DINOv2-224: with hands − without | −0.050 [−0.126, +0.022] | n.s. |

**Isolated signs (temporal classifier, E8 protocol)**
- DINOv2-378: top-1 0.393, or 0.431 with hands.
- DINOv2-224: 0.424 (0.463 with hands).
- V-JEPA: 0.419 (0.460 with hands).
- DINOv2-378 vs V-JEPA: top-1 −0.026 [−0.082, +0.031], n.s.; top-3 −0.056, significant.

**Findings**

1. **Resolution does not explain the result.** At matched resolution (378 px), DINOv2 is *worse* than at 224 px, on both isolated signs and sentences. The gap to V-JEPA in sentences grows (Δ SER +0.18, p < 0.001). Higher resolution gives an image encoder more texture and background detail, not more sign information.
2. **Without hands, V-JEPA is still the best encoder on sentences.** SER is 0.278 vs 0.372 for DINOv2-224 (p = 0.09, a trend, not significant at 0.05 with 20 sentences) and vs 0.439 for DINOv2-378 (p = 0.01). The training-free probe, which has no training and no rules, ranks V-JEPA first (4.8 vs 5.6 vs 8.1).
3. **V-JEPA and the hand channel are synergistic.** Hands reduce V-JEPA's SER by 0.10, which is significant, but DINOv2's by only 0.05, which is not. The video features and explicit hand pose carry complementary information; the per-frame image features overlap more with the pose.
4. **Final claim for paper 1:**
   - Across three controls (seeds, resolution, hand channel), frozen V-JEPA 2.1 features give the lowest continuous-signing error of the encoders tested.
   - The difference is significant in the full system (p ≤ 0.004) and against the resolution-matched image encoder, and a consistent trend without hands.
   - On isolated signs the encoders are tied (E10), so the benefit of video pre-training lies in continuous recognition.

**Remaining limitation:** all of this is on 20 sentences by 3 signers. The no-hands comparison with DINOv2-224 is underpowered (p = 0.09). The blind sentence set is the next step.

### E13. Body-zone features: hand position relative to the face and body (2026-11-25)

**Question:** do explicit body-zone features separate signs that differ in location, such as `esposa`/`esposo`, `tio`/`madre` and `fuego` at face height?

**Features** (`--face-zones`, `cfg.face_zones`, off by default; `lesco/hands.py`, block version `z1`). They are computed from the MediaPipe pose face points already in the cache (nose, eyes, mouth corners, ears), which are detected in 99.9 % of frames, so nothing is re-extracted. Per hand, 16 dims:

| Group | Dims | Content |
|---|---|---|
| Face-relative position | 4 | Index tip and hand centre relative to the nose, in shoulder widths. |
| Normalised height | 2 | 0 = nose, 1 = shoulder line. |
| Face contact | 1 | Smallest distance of index tip, thumb tip or hand centre to the face. |
| Zone memberships | 9 | Soft (Gaussian) membership for forehead, eyes, nose, mouth, chin, side of head/ears, neck, chest, abdomen. |

The block is appended to the hand channel. Without the flag the features and checkpoints are unchanged.

**Isolated signs** (E8 protocol, `isolated_cv.py --face --out isolated_cv_face`; paired bootstrap over videos):

| Temporal classifier | top-1 | macro-F1 | Δ top-1 [95 % CI] | Δ macro-F1 [95 % CI] |
|---|---|---|---|---|
| hands | 0.474 | 0.426 | | |
| hands + zones | 0.496 | 0.451 | +0.022 [−0.009, +0.053] | +0.026 [−0.004, +0.050], p = 0.045 |
| V-JEPA + hands | 0.460 | 0.435 | | |
| V-JEPA + hands + zones | 0.443 | 0.411 | −0.017 [−0.048, +0.012] | −0.018 [−0.044, +0.010] |

Per class, with hands only:
- improved: `nacerbebe` 0.08 → 0.33, `tio` 0.40 → 0.54, `muerto` +0.26, `yo` 0.76 → 0.85;
- `esposa` and `esposo` did not change (0.15 and 0.00);
- worse: `vomitar` −0.29, `hermana` −0.14.

With V-JEPA + hands the net effect is slightly negative and not significant.

**Sentences** (`encoder_sentences.py --face-zones --encoders vjepa`, 3 seeds; paired bootstrap over sentences):

| | SER ↓ | F1 | exact |
|---|---|---|---|
| V-JEPA + hands (current) | 0.178 ± 0.028 | 0.891 | 0.50 |
| V-JEPA + hands + zones | **0.161 ± 0.021** | 0.891 | **0.58** |
| Δ SER | −0.017, 95 % CI [−0.045, +0.011], p = 0.16 | | |

Changes, per sentence:
- **Better:**
  - "Se incendia la casa de mi vecino": `fuego` (at face height) now comes out as `(fuego?)` instead of `(talar?)` in some seeds;
  - the spurious `PERSONAACOSTADA` in "árboles" disappears;
  - "Mi esposa va a dar a luz" is exact in all seeds.
- **Worse:** "Estan quemando basura" (`ellos` lost), "Mi hermana está inconsciente" (an extra `(desmayar?)`), and "Hay un accidente" (`AHI` → `ELLOS ELLOS`).
- **Unchanged:** `esposo` in "Mi marido" is correct in 2/3 seeds with and without zones.

**Findings**

1. **Zones help location-defined signs a little, but not significantly.** The trend is positive on sentences: SER −0.017 and more exact sentences, but p = 0.16. On isolated signs it is positive with hands only (macro-F1 p = 0.045) and neutral or slightly negative with V-JEPA.
2. **They do not fix `esposa`/`esposo`.** In the dictionary the two signs overlap in height and face contact across signers. Each pair made by the same signer differs by about as much as the same sign made by two signers. Location relative to the face is therefore **not** the cue that separates them in this data; the difference must be hand shape, orientation or movement. To be confirmed with a LESCO signer.
3. **Decision:** keep `face_zones` **off by default**. The gain is within noise on 20 sentences, and adopting it would be tuning on the test set. Re-evaluate on the blind sentence set and with a larger vocabulary (paper 2), where more location-defined signs make the feature more likely to pay off.

### E14. Two-hand relation features, and a dictionary labelling problem in `esposa` (2026-11-25)

**LESCO description (from the user, a LESCO-informed researcher).** Both signs are **compounds** that share a first part, the ring ("married"). Only the second part distinguishes them:
- `esposa`: the hand then goes to the ear and pinches it (an earring, "jewellery");
- `esposo`: the two hands then grip each other (gable grip).

So the cues are the ear location plus a pinch handshape (`esposa`) and contact between the two hands (`esposo`), both in the second half of the sign.

**Features** (`--two-hand`, `cfg.two_hand`, off by default; `lesco/hands.py`, block version `h1`), 7 dims per step:
- smallest distance between the two hands, plus a soft contact indicator;
- non-dominant wrist relative to the dominant wrist;
- both-hands-present flag;
- thumb–index pinch gap of each hand.

**Isolated signs** (E8 protocol, `isolated_cv.py --face --two --out isolated_cv_2h`). Δ is against the same classifier without the new blocks, with paired bootstrap 95 % CIs:

| Temporal classifier | top-1 | macro-F1 | Δ macro-F1 | `esposa` / `esposo` F1 |
|---|---|---|---|---|
| hands | 0.474 | 0.426 | | 0.15 / 0.00 |
| hands + 2h | 0.496 | 0.457 | **+0.032** [+0.004, +0.058] | 0.05 / 0.00 |
| hands + face + 2h | 0.497 | 0.456 | +0.031 [−0.001, +0.062] | 0.11 / 0.00 |
| V-JEPA + hands | 0.460 | 0.435 | | 0.00 / 0.11 |
| V-JEPA + hands + 2h | 0.460 | 0.438 | +0.001 [−0.031, +0.035] | 0.00 / 0.21 |
| V-JEPA + hands + face + 2h | 0.456 | 0.431 | −0.005 [−0.038, +0.027] | 0.00 / 0.17 |

The two-hand block helps the hand-only classifier overall, but the `esposa`/`esposo` confusion remains.

**Why: `esposa_3.mp4` shows the `esposo` sign.** The frame sheets of all six videos were inspected:

| Video | Second part |
|---|---|
| `esposa_1`, `esposa_2` | Ring, then the hand pinches the ear: correct `esposa`. |
| `esposo_1`, `esposo_2`, `esposo_3` | Ring, then the hands grip each other: correct `esposo`. |
| **`esposa_3`** | Ring, then the hands **grip each other** (gable grip, 1.1–2.1 s), the same movement as `esposo_3` by the same signer. **It does not show the earring.** |

Consequences:
- Signer 3 has no real `esposa` example and two `esposo` examples.
- In cross-validation, `esposa_3` is identical to the other class, and it also teaches the models that `esposa` can end in a grip. This explains a large part of the `esposa`/`esposo` confusion in E8–E13, independently of the features.

**Resolved (user, 2026-11-25):** `esposa_3` is a labelling error; the video is `esposo`. It was moved to `esposo/esposo_4.mp4`, and the original is kept in `data/original_videos/esposa/`. Re-evaluation: E15.

**Signer variation (user):** `esposa_2` is a valid **three-step variant**: ring, then the hands close as in `esposo`, then the ear is touched. LESCO signers sometimes sign the same word differently. So:
- the grip is *not* specific to `esposo`;
- the cue that always separates the two signs is the **final earring pinch at the ear**;
- the relevant features are the body zones (ear) **together with** the pinch from the two-hand block (`--face-zones --two-hand`).

**Lesson for the dataset (paper 2):**
- Audit every dictionary video against its sign description.
- Document signer variants explicitly, as variant labels or notes per video: a compound can have a different number of parts across signers (`esposa_2`).
- With 2–3 examples per sign, one variant is a third of the class. More examples per variant are needed so the model learns the part that is shared across variants. E5 (`madre_1` contained MI MADRE) and this case show that a single wrong example among three distorts a class.

### E15. Re-evaluation after the `esposa_3` fix, and body zones + two-hand together (2026-11-25)

**Change:** `esposa/esposa_3.mp4` (which shows `esposo`) was moved to `esposo/esposo_4.mp4`, so `esposa` has 2 examples and `esposo` 4 (E14). Then:
- the sign bank was rebuilt (1 video re-encoded);
- the main model was retrained (`train --no-holdout`);
- everything was re-evaluated with the same protocols.

Results before the fix are in `artifacts/before_esposa_fix/`; the chains are `artifacts/esposa_fix_chain.sh` and `artifacts/esposa_fix_chain2.sh`.

**Sentences** (3 seeds, mean ± std):

| System | SER ↓ | F1 | exact | "Mi marido" → ESPOSO | "Mi esposa…" exact |
|---|---|---|---|---|---|
| V-JEPA + hands, before fix | 0.178 ± 0.028 | 0.891 | 0.50 | 2/3 seeds | 2/3 |
| **V-JEPA + hands, after fix (current default)** | **0.178 ± 0.008** | 0.881 | 0.53 | **3/3** | **3/3** |
| + two-hand | 0.189 ± 0.021 | 0.877 | 0.50 | | |
| + body zones + two-hand | 0.172 ± 0.028 | 0.877 | 0.53 | | |

Bootstrap CIs:
- Current system, seed 13, over sentences: SER 0.183 [0.089, 0.286], F1 0.864 [0.786, 0.934].
- Paired, against the current default: two-hand Δ SER +0.011 [−0.042, +0.074]; zones + two-hand −0.006 [−0.067, +0.061]. Neither is significant.

**Isolated signs** (temporal classifier, E8 protocol, 5 repetitions):

| Features | before fix | after fix | Δ vs same base after fix [95 % CI] |
|---|---|---|---|
| V-JEPA | 0.419 | **0.451** | |
| hands | 0.474 | 0.491 | |
| V-JEPA + hands | 0.460 | 0.455 | |
| hands + two-hand | 0.496 | **0.523** | top-1 **+0.032** [+0.003, +0.065] vs hands |
| V-JEPA + hands + two-hand | 0.460 | 0.479 | +0.024 [−0.009, +0.056] |
| V-JEPA + hands + zones + two-hand | 0.456 | **0.499** (top-3 0.738) | top-1 **+0.044** [+0.012, +0.080], macro-F1 **+0.038** [+0.006, +0.071] |
| V-JEPA + hands + zones | 0.443 | 0.446 | −0.009 [−0.038, +0.021] |

**Findings**

1. **The fix resolves `esposa`/`esposo` where it matters, in continuous sentences.** Both sentences are now correct in all 3 seeds. Mean SER is unchanged (0.178), but the variance across seeds drops from 0.028 to 0.008, so the system is more stable.
2. **Isolated accuracy rises after removing the wrong example.** V-JEPA alone goes from 0.419 to 0.451.
3. **Isolated `esposa` is now structurally unlearnable in this protocol.** With 2 examples, each fold trains on a single `esposa`, and one of the two is the three-step variant that contains the `esposo` grip. Its F1 stays about 0. This is a data limit, not a feature limit: more `esposa` examples per signer are needed.
4. **Body zones and the two-hand block are complementary.** Neither helps V-JEPA + hands alone (zones −0.009; two-hand +0.024, n.s.). Together they give a significant isolated gain (+0.044 top-1, +0.038 macro-F1) and the best top-3 (0.738). This matches the LESCO description: the distinguishing information is *where* a hand goes **and** *what the two hands do*.
5. **On sentences the blocks are neutral** (SER 0.172 vs 0.178, n.s.). With 20 sentences the gain on isolated signs does not show up in continuous recognition.

**Decision:** the current default stays V-JEPA + hands (zones and two-hand off). The default is not changed on the strength of the 20 test sentences. **Candidate for the blind set and for paper 2:** `--face-zones --two-hand`. It is significantly better on isolated signs, which is the setting that grows with the vocabulary.

**Consistency note:** the encoder comparisons E10–E12 used the dictionary before this fix (1 of 117 videos mislabelled). Their conclusions are not expected to change, but for the paper they should be rerun on the fixed dictionary (about 2 h: `encoder_baselines.py --sentences` for each encoder, then `encoder_sentences.py` and `isolated_cv.py --extra …`).

---

### E16. Hand-closure dynamics for `atropellar` vs `chocar` (2026-11-27)

**Motivation.** A LESCO signer described `atropellar` this way: the dominant hand starts in a V ("scissors") handshape and closes into a fist as it hits the raised index finger of the other hand (see E5). `chocar` starts with similar V/claw handshapes on both hands, which meet without closing. The existing hand features describe each finger's extension frame by frame, but not when the hand closes, nor whether the closing happens at contact.

**Block** (`--closure`, `cfg.closure`, version "c1", 8 dims, appended last). Hand size and fingertip distances are computed in 3-D, so they do not collapse when the hand points at the camera; openness is clipped to [0, 2.5].

| Feature | Dims | Description |
|---|---|---|
| Openness | 2 | Mean fingertip-to-palm-centre distance / hand size, per hand. |
| Closing | 4 | Change of openness over ±2 and ±4 frames (~0.27 s and ~0.53 s), per hand. |
| Close-on-hit | 1 | Soft contact between the hands × closing speed of the dominant hand. |
| Asymmetry | 1 | (dominant − non-dominant wrist speed) / sum, over ~0.6 s. |

**Sanity check on the dictionary.**
- In `atropellar_1` and `atropellar_3` the dominant hand visibly closes (openness drops by 0.5–1.8).
- In `atropellar_2` the camera is very close and MediaPipe barely registers the closing (openness 0.84–0.95).
- `chocar` also closes somewhat as the hands meet (close-on-hit 0.33–0.61).

**Isolated signs, temporal classifier** (stratified 3-fold CV, 5 repeats, `artifacts/isolated_cv_close/`; paired bootstrap over videos, B = 10 000):

| Features | Without closure | With closure | Δ top-1 [95 % CI] | p |
|---|---|---|---|---|
| hands | 0.491 | 0.482 | −0.009 [−0.038, +0.019] | 0.74 |
| V-JEPA+hands | 0.455 | 0.455 | +0.000 [−0.031, +0.031] | 0.52 |
| hands+2h | 0.523 | 0.499 | −0.024 [−0.051, +0.002] | 0.97 |
| V-JEPA+hands+2h | 0.479 | 0.444 | **−0.034** [−0.065, −0.005] | 0.99 |
| V-JEPA+hands+face+2h | 0.499 | 0.503 | +0.003 [−0.031, +0.038] | 0.44 |

`atropellar` recall does not improve: with hands only it drops from 0.33 to 0.13, and with V-JEPA+hands it rises from 0.00 to 0.07. `chocar` recall stays at 0.93–1.00 in every configuration.

**Sentences** (3 seeds; paired bootstrap over sentences, pooled seeds):

| System | SER | Δ vs default [95 % CI] | F1 | exact |
|---|---|---|---|---|
| V-JEPA+hands (default) | 0.178 ± 0.008 | | 0.881 | 0.53 |
| + closure | 0.172 ± 0.021 | +0.006 [−0.042, +0.054], p = 0.45 | 0.881 | 0.52 |
| + face + 2h + closure | 0.167 ± 0.014 | +0.011 [−0.057, +0.082], p = 0.41 | 0.883 | 0.53 |

In "Atropellé a una persona", `ATROPELLAR` is confirmed in 1 of 3 seeds with each closure configuration, against 0 of 3 for the default. "A mi mamá le está dando un ataque cardíaco" gets `ATAQUECORAZON` with face+2h+closure. Both changes are within seed noise.

**Conclusion.** This is a negative result. Explicit closure dynamics do not help with 2 training examples per class: one of the three `atropellar` videos does not show the closing in the landmarks, and `chocar` partly closes too. The 8 extra dimensions add noise to the temporal model. The handshape-change cue is real, as the signer's description and the frames show, but learning it needs more (and better framed) examples. This goes to the recording protocol for paper 2: keep both hands fully in frame, at a camera distance that keeps MediaPipe hand tracking stable. Defaults are unchanged; `--closure` stays as an option.

### E17. Live demo app: does real-time capture reproduce the offline recogniser? (2026-11-27)

**What.** `lesco-app.py` is a camera demo and recorder (see README).
- **Live capture.** MediaPipe runs live on the full camera frame at 15 fps, and its landmarks are mapped into the signer-crop coordinates afterwards. V-JEPA runs in fp16: 3.1× faster than fp32, with per-step cosine to the fp32 features ≥ 0.9999.
- **Phrase detection.** A phrase opens when a hand rises above a rest line (shoulders + k shoulder widths) and closes after a rest time.
- **Recognition.** Each phrase goes through the unchanged offline recogniser (`Recognizer.transcribe_features`).

**Check** (`experiments/live_check.py`, `experiments/live_sweep.py`, `artifacts/live_check.json`, `artifacts/live_sweep*.json`): the 20 sentence videos are played as if they were the camera.

| Path | SER | F1 | Phrases per video |
|---|---|---|---|
| Offline (`evaluate`, seed 13) | 0.183 | 0.864 | – |
| Live features, whole video | 0.183 (identical output in 20/20) | 0.864 | – |
| Live, k = 1.3, rest 0.8 s, context 0.5/0.4 s (first version) | 0.317 | 0.785 | 1.90 |
| Live, k = 2.0, rest 3.0 s, context 0.5/0.4 s | 0.200 | 0.852 | 1.00 |
| **Live, k = 2.0, rest 3.0 s, context 1.5/1.5 s (default)** | **0.167** | **0.889** | 1.00 |

**Findings.**
- **The live feature path is equivalent to the offline one.** Its output is identical on all 20 videos.
- **The losses came from the phrase detector.**
  - In these recordings the signer drops their hands out of the frame for ~2.3 s between signs. A 0.8 s rest therefore splits sentences, and a lone MI is demoted by the possessive rule.
  - DOLORESTOMAGO is signed at the abdomen, below a k = 1.3 line.
  - Lines lower than k = 1.6 make no difference.
- **The context length is noise.** The differences between 0.5, 1.0 and 1.5 s of context are 1–3 sign errors out of 60, so 1.5 s was chosen to resemble the rest in the recordings.

These settings were chosen on the test sentences. They are UI settings and do not enter any paper metric; the offline evaluation does not use them.

**Latency.** A 5–8 s phrase takes 1.3–2.6 s to compute on an Apple M-series GPU (MPS). The result is refreshed while signing and 0.8 s after the hands drop, and becomes final after 3 s at rest.

**Use for paper 2.** The app records new signs and sentences at full camera resolution, with signer id, date and fps, into `data/recordings/` (staging) for review before they enter the dataset. This follows the recording protocol above.

### E18. Signer normalisation for a new person in front of the camera (2026-11-27)

**Why.** The live demo is meant for anyone signing in front of a webcam. Signer normalisation subtracts the signer's mean V-JEPA feature, and doubled isolated accuracy (15 → 31 %). The offline system assigns each video to the nearest of the 3 dictionary signer clusters. A new person (new face, clothes, background, light) has no cluster, and the nearest one can be wrong.

**Simulation on the 20 sentences** (seed-13 models; offline sentence features; `experiments/signer_norm_sim.py`, `experiments/signer_calibration.py`). The sentence videos fall into clusters 8 / 4 / 8.

| Mean subtracted from the sentence features | SER |
|---|---|
| Own dictionary-signer cluster (offline default) | 0.183 |
| A wrong cluster (average of the 2 wrong ones) | **0.325** |
| Average of the 3 cluster means ("global") | 0.183 |
| The sentence's own temporal mean | 0.367 |
| Mean of the other 19 sentences (session mean) | 0.317 |
| Calibration: k random dictionary videos of the signer, offline features | k=3: 0.263 ± 0.041 · k=5: 0.267 ± 0.020 · k=10: 0.192 ± 0.008 (4 draws) |
| Calibration: 10 dictionary videos through the live app path (fp16, live crops) | 0.242 (0.233, 0.250; 2 draws) |

The calibrated mean from the live path lies 0.7–1.1 from the signer's own cluster mean and 3.5–4.4 from the other clusters.

**Findings.**
- **Assigning the wrong signer is costly.** SER rises from 0.183 to 0.325.
- **The average of the dictionary signers is as good as the right cluster** for the recorded signers (0.183), and cannot be "wrong". It is the app's default for the camera.
- **Means taken from sentences hurt** (0.317–0.367). They include rest and transitions, unlike the dictionary sign videos that define the classifier's space.
- **A 10-sign calibration recovers the right signer mean** (distance ≈ 0.9 against ≈ 4 between signers). It costs some accuracy from estimation noise (0.19–0.24 against 0.183).
- **For an unseen person this is untested.** If their appearance is far from all three dictionary signers, as their distances suggest for a new setting, calibration should beat the global mean. This is a hypothesis for the blind test.

**App.**
- Key `k` asks for 10 random dictionary signs, one at a time. Their raw V-JEPA features are averaged into the person's mean, which is saved as `data/recordings/calibration/<signer>.npy` and reloaded with `--signer`.
- Key `n` switches between calibrated, global and nearest-cluster normalisation live.
- `--source` replays keep the nearest cluster, so E17 is reproduced unchanged: `live_check` gives SER 0.183 whole and 0.167 by phrases.

**Next.** In the blind test, record each new signer's calibration and report SER with global and with calibrated normalisation. Each new signer is both the real test of the demo and a test of signer generalisation for the paper.

### E19. MediaPipe only (no V-JEPA): hands, body and face (2026-12-04)

**Question.** Does the system need V-JEPA, or are MediaPipe landmarks (hands, pose, face) enough?

**Changes.**
- `--no-visual` (`cfg.use_visual`): the V-JEPA features are dropped and only the MediaPipe blocks feed the segmenter, the temporal verifier and DTW. V-JEPA's 2-frame step grid is kept only as a time grid.
- `--face-expr` (`cfg.face_expr`, `lesco/face.py`): a new facial-expression block from the MediaPipe Face Landmarker, with 58 dims per frame:
  - the 51 blendshapes (brows, eyes, mouth, cheeks, jaw);
  - head yaw, pitch and roll relative to the video median, and their frame-to-frame change;
  - a face-present flag.

  The face is run on the same 512 px signer crop as the hands and cached in `artifacts/face.pt`. It is detected in 97.9 % of frames; `fosforo_3` and `llavecarro_3` show no face.
- "face" in earlier entries (`--face-zones`) means hand position relative to the face, from pose points. `--face-expr` describes the face itself.

**Sentences** (3 seeds, `experiments/encoder_sentences.py --no-visual [...]`). Paired bootstrap over sentences, seeds pooled, with `experiments/encoder_sentences_ci.py`:

| Features | SER ↓ | F1 | exact | vs V-JEPA+hands (current), Δ SER [95 % CI] |
|---|---|---|---|---|
| V-JEPA + hands (current default) | 0.178 ± 0.008 | 0.881 | 0.53 | — |
| V-JEPA + hands + zones + 2h (E15) | 0.172 ± 0.028 | 0.877 | 0.53 | |
| V-JEPA + hands + zones + 2h + expr | **0.167 ± 0.027** | **0.896** | 0.55 | vs without expr: −0.006 [−0.058, +0.044] |
| **MediaPipe: hands** | 0.200 ± 0.014 | 0.841 | 0.60 | +0.022 [−0.099, +0.148] |
| **MediaPipe: hands + zones + 2h** | 0.178 ± 0.008 | 0.857 | 0.63 | 0.000 [−0.119, +0.122] |
| **MediaPipe: hands + zones + 2h + expr** | 0.172 ± 0.008 | 0.884 | 0.55 | −0.006 [−0.102, +0.094] |

**Isolated signs** (temporal classifier, E8 protocol, 5 repetitions; `experiments/isolated_cv.py --two --expr --out isolated_cv_expr`; paired bootstrap over videos in `artifacts/isolated_cv_expr/paired_ci.txt`):

| Features | top-1 | top-3 | macro-F1 |
|---|---|---|---|
| V-JEPA | 0.451 | 0.680 | 0.414 |
| hands | 0.491 | 0.685 | 0.445 |
| V-JEPA + hands | 0.455 | 0.701 | 0.420 |
| **hands + zones + 2h** | **0.518** | 0.728 | **0.467** |
| V-JEPA + hands + zones + 2h | 0.499 | **0.738** | 0.460 |
| hands + expr | 0.422 | 0.634 | 0.380 |
| hands + zones + 2h + expr | 0.463 | 0.682 | 0.428 |
| V-JEPA + hands + expr | 0.467 | 0.720 | 0.426 |
| V-JEPA + hands + zones + 2h + expr | 0.479 | 0.720 | 0.446 |

Paired Δ top-1:
- V-JEPA + hands − hands: −0.036 [−0.109, +0.039];
- V-JEPA + hands + zones + 2h − hands + zones + 2h: −0.019 [−0.089, +0.051];
- hands + expr − hands: **−0.068 [−0.125, −0.014]**;
- hands + zones + 2h + expr − hands + zones + 2h: **−0.055 [−0.108, −0.003]**.

**Why the facial expression hurts isolated signs** (`experiments/face_identity.py`). For each dictionary video, we find the nearest other video by its per-video blendshape summary (1-NN):

| Features | Same signer | Same sign |
|---|---|---|
| Blendshapes | 0.86 | 0.07 |
| Blendshapes centred per video | 0.74 | 0.03 |
| Hands, for reference | 0.39 | 0.43 |
| Chance | 0.37 | 0.03 |

The blendshapes describe the person, not the sign. The cross-signer protocol, where each test video's signer is never in that class's training set, punishes exactly this.

**Speed.** Recognition from cached landmarks takes 0.03 s per sentence (max 0.05 s for 9.5 s of video). With V-JEPA in the live app it takes 1.3–2.6 s per phrase (E17), and needs a GPU.

**Findings.**
- **On these data V-JEPA adds nothing measurable over MediaPipe landmarks.**
  - Sentences: MediaPipe hands + zones + 2h equals the current V-JEPA + hands system, SER 0.178 in both.
  - Isolated signs: the landmarks are better without V-JEPA. The difference is not significant, but its sign is negative in every pair.
  - This revises how to read E11. V-JEPA + hands (0.178) beats DINOv2 + hands (0.322), but the basic hand block alone already gives 0.200. So the E11 gap is mostly DINOv2 features *hurting* the hand channel, not V-JEPA adding to it. The richer landmark blocks (zones, two-hand), added after E11, then close the remaining 0.022.
- **Body zones and the two-hand relation carry the location and contact information** that V-JEPA was supplying. Without them, landmarks alone are worse on sentences (0.200).
- **Facial expression:**
  - It does not help isolated signs and identifies the signer instead (above).
  - On sentences it gives the best F1 with and without V-JEPA (0.884–0.896) and higher precision (0.91–0.93), but n.s.
  - A plausible reason is that in the sentence recordings expression is linguistic (pain, urgency) and helps the BiLSTM place boundaries. With 20 sentences this cannot be shown.
- **All sentence differences are within ±1 sign error per seed out of 60.** The 20-sentence test set cannot separate these systems; the blind set is needed.

**Implications.**
- **Paper 1.** Report MediaPipe-only as a strong baseline: frozen V-JEPA is not needed for this vocabulary and these 3 signers. The contribution is the sequence pipeline (synthetic-sentence BiLSTM + verifiers + rules) and the landmark design, not the encoder. Keep E10–E12 as the encoder comparison when the hand block is basic.
- **Live app.** Landmarks only would remove the GPU and the 1.5–2.5 s wait, and would also remove the need for signer calibration (E18), because there is no appearance feature.
- **Paper 2 hypothesis.** With more signers and backgrounds, landmarks should generalise better than appearance features (cf. E18: a wrong signer cluster costs 0.14 SER with V-JEPA). V-JEPA may matter again for signs that MediaPipe tracks poorly: fast movement, hands overlapping the face, closed fists.

### E20. Deployed landmark-only system, model registry and web demo (2026-12-04)

**Question.** Can the E19 result (landmarks alone match V-JEPA + landmarks) be turned into a
retrainable system with a live webcam demo? And how should the live demo avoid false positives:
skip recognition when the hands do not move, or recognise as usual but show nothing when confidence
is low?

**Changes.**
- `lesco/system/`: a landmark-only pipeline that needs no V-JEPA at all.
  - The dictionary bank is built from the MediaPipe cache plus a motion-mask cache.
  - Recogniser: the research `Recognizer` (BiLSTM, temporal verifier, DTW, rules).
  - Similarity search for one sign: temporal classifier + DTW, plus the nearest dictionary example of each candidate.
  - Training: isolated-sign CV, final models, sentence evaluation and a run registry (`runs/<id>/`, `runs/best.json`).
  - CLI: `python -m lesco.system train|runs|select|evaluate|recognize`.
- `webapp/`: FastAPI server with two modes.
  - Live webcam: frames go over a WebSocket; MediaPipe and the phrase detector run on the server.
  - Video file: plays the video with the signs revealed over time.
- Live phrase detector (`lesco/system/live.py`):
  - a phrase starts only when a hand is above the rest line **and moving**;
  - it ends after 1.2 s (sign mode) or 3 s (sentence mode) with the hands down, or 1 s / 3 s with the hands up but still;
  - **motion gate**: a phrase is recognised only if the fastest hand peaks at ≥ 0.45 shoulder widths/s with ≥ 0.2 s above 0.35.
- **Rejection threshold** for one-sign results: chosen on the CV predictions as the score above which the top-1 is more often right than wrong.
- Fusion weight (temporal vs DTW): chosen on the CV predictions by the mean of top-1 and top-3, because the demo shows the 3 most similar signs. Selecting by top-1 alone picked w = 0.25: top-1 0.521, but top-3 fell to 0.660.

**Results.**

Training sweep, seed 13, CV repeated 5×:

| features | isolated top-1 | top-3 | sentence SER | F1 | exact |
|---|---|---|---|---|---|
| hands | 0.482 | 0.694 | 0.200 | 0.850 | 13/20 |
| hands + zones | 0.499 | 0.716 | 0.167 | 0.855 | 14/20 |
| **hands + zones + 2h (served)** | **0.511** | **0.730** | **0.167** | **0.857** | 12/20 |

- **Fusion weight.** The chosen weight is w = 1.0: the temporal classifier alone. DTW alone gets top-1 0.451; fusing it adds at most +0.01 top-1 and costs top-3. DTW now only picks the dictionary example shown for each candidate.
- **Replication of E19.** Sentence SER 0.167 is within the E19 seed spread (0.178 ± 0.008).
- **Speed.** Recognition takes 0.05 s per sentence after landmark extraction; a whole uploaded 5 s sentence takes ~2.5 s, including MediaPipe.
- **Live path vs offline.** Sentence videos were replayed through the WebSocket as if they were the camera, at 640 px and 15 fps.
  - Sentence mode: 5 sentences tested; 4 of them give exactly the offline output, and "Hay una persona fallecida…" gives AHI CALLE PERSONAACOSTADA MUERTO, against ELLOS … offline.
  - A 1.5 s still-timeout split "Mi automóvil no arranca" into 3 phrases, so the sentence-mode timeout is 3 s.
  - One-sign mode: the dictionary clips tested (`casa`, `yo`, `padre`, `ellos`) give the right top-1 at 0.75–0.83. These clips are in the training set, so this only checks the mechanics.
- **Rejection threshold.** It is 0.527. On the CV predictions, 51.5 % of signs get an answer, and 73.4 % of those are right (all signs: 51.1 %). Other points on the coverage curve:

  | threshold | coverage | precision |
  |---|---|---|
  | 0.3 | 0.75 | 0.62 |
  | 0.5 | 0.54 | 0.72 |
  | 0.7 | 0.34 | 0.85 |

**Motion gate vs confidence threshold.**
- *Real signs pass the gate.* In the dictionary, the fastest hand of a sign peaks at a median of 1.96 shoulder widths/s (1st percentile 0.27). Holds inside a sign last ≤ 0.8 s (99th percentile 0.6 s). 97.4 % of dictionary signs pass the gate. The 3 that fail are clips that start with the hand already in place (`inconsciente_3` 0.13, `nopermiso_2` 0.24, `ataquecorazon_2` 0.42). Live, the rise of the hand into the sign adds movement.
- *Still hands with the gate on.* Test: a mid-sign frame held for 10 s with camera noise (σ = 4) and 1-px shake, for 4 poses × 2 modes. **No sign was recognised.** The jitter opened 6 phrases, and the gate dropped all of them.
- *Still hands with the gate off.* Same frames held for 4 s, then the hands drop out of view. Every case is recognised **with high confidence, above the rejection threshold**: `padre` 0.74, `casa` 0.73, `mi` 0.68, `dolorestomago` 0.78 in one-sign mode; sentence mode also outputs `casa` and `dolorestomago`.

**Conclusion.**
- The confidence threshold cannot replace the motion gate. A still hand in a sign's place looks like that sign (location and hand shape match), so it gets a confident score. Example: a palm resting on the chest is `mi`.
- The gate removes "not signing"; the threshold removes "signing, but unsure". The demo uses both. Below the threshold it shows "No clear match", and a checkbox can show the low-confidence guesses in grey.

**Caveats.**
- The fusion weight and the threshold are chosen on the same CV predictions they are reported on.
- The "rest windows with a visible hand" proxy for false triggers is weak: only 8 windows, mostly the hands moving into or out of the sign.
- The live demo has not yet been measured on new signers. That needs the blind test set.

### E21. Re-implementing the 2022 CONTIE baseline: why 88–92 % then and ~0.5 now (2026-12-26)

**Question.** The 2022 CONTIE paper ("Costa Rican Sign Language Recognition using MediaPipe")
used the same 117 dictionary videos and the same classes, with video-level cross-validation, and
reported 87.9 % (Extra Trees) and 92.0 % (Manhattan distance). E8 and E20 report top-1 ≈ 0.51 on
the same videos. Where does the difference come from?

**Method** (`experiments/replicate_2022.py` → `artifacts/replicate_2022.log`). The method is
re-implemented in the spirit of the 2022 paper: MediaPipe landmarks per video, then Extra Trees
(500 trees) or 1-NN with the Manhattan distance. The exact 2022 features are not available, so
two encodings × two aggregations are tested:
- *raw*: image coordinates of both hands plus the upper-body pose;
- *wrist*: hand points relative to their wrist, i.e. hand shape only;
- *seq*: 20 resampled frames concatenated;
- *stats*: per-dimension mean and std over frames.

The protocols are:
- *strat3*: the E8 protocol, repeated stratified 3-fold by video;
- *loo*: leave-one-video-out;
- two leaky protocols that put information from the test video into training:
  - *frames*: frames as samples, random 3-fold;
  - *aug*: 10 augmented copies of each video made before a 3-fold split.

**Results** (38 classes, chance 0.026):

| Features | Classifier | strat3 | loo |
|---|---|---|---|
| raw / seq | Extra Trees | 0.294 | 0.231 |
| raw / seq | 1-NN L1 | 0.301 | 0.274 |
| raw / stats | Extra Trees | 0.301 | 0.188 |
| raw / stats | 1-NN L1 | 0.301 | 0.256 |
| wrist / seq | Extra Trees | 0.479 | 0.393 |
| wrist / seq | 1-NN L1 | 0.458 | 0.419 |
| wrist / stats | Extra Trees | **0.530** | 0.444 |
| wrist / stats | 1-NN L1 | 0.444 | 0.385 |
| *E20 served system (temporal classifier, hands + zones + 2h)* | | *0.511* | |

| Leaky protocol (raw coordinates) | Extra Trees | 1-NN L1 |
|---|---|---|
| frames: random split over frames | 0.959 | 0.940 |
| aug: augmentation before the split | 0.972 | 0.943 |

**Findings.**
- **A clean video-level split does not reproduce 88–92 %.** The best 2022-style variant reaches
  0.53, and the variants with raw coordinates 0.19–0.30. Each class has one video per signer, so
  holding out a video always tests a signer that class never saw.
- **Both leaky protocols reproduce the 2022 range (0.94–0.97).** In those protocols the classifier
  recognises the video or the signer, not the sign. The 2022 number is consistent with
  information from the test video reaching training, for example:
  - augmentation or windowing before the split;
  - frames or clips of one video on both sides;
  - feature selection or hyperparameters tuned on the whole set.

  Confirm with the 2022 code before stating the cause in the paper.
- **Leave-one-out is lower than 3-fold (0.39–0.44 vs 0.46–0.53 for the wrist features).** With
  leave-one-out, the other classes keep the test signer's own video, and the classifier matches
  the signer's appearance and style instead of the sign. This is the same signer effect as E8,
  finding 4.
- **On isolated signs, a simple baseline matches the served system.** Extra Trees on hand-shape
  statistics gets 0.530, against 0.511 for the temporal classifier; the E9 intervals are about ±0.08.
  - The contribution of this paper is therefore not isolated-sign accuracy. It is the
    dictionary-to-sentence pipeline (synthetic-sentence BiLSTM, verifiers, rules) and the
    encoder comparison.
  - The paper must report this baseline, on isolated signs and, as a verifier, inside the sentence
    pipeline.

**Implications for the paper.**
- Report the 2022 method under the strict protocol (this table) and explain the change of
  protocol. The leaky numbers can go in a supplement as an illustration of why the split matters.
- Next: try Extra Trees on wrist statistics as the segment verifier in the sentence pipeline, and
  add bootstrap CIs to this table.

### E22. Phase A: E10–E12 on the fixed dictionary, one code path, and new baselines (2026-12-27)

**Why.** E10–E12 used the dictionary before the `esposa_3` → `esposo_4` fix (E15). The isolated
numbers also differed between the research path and the served system (0.518 vs 0.511). And
the paper needs standard baselines next to our method.

**1. E10–E12 rerun** (`artifacts/phaseA/e10_e12.sh`, log `artifacts/phaseA/e10_e12.log`).
- The VideoMAE / DINOv2 / DINOv2-378 dictionary banks were re-extracted (52 s, 81 s and
  220 s on MPS).
- Sentence features do not depend on the dictionary, so they were reused.
- Old results: `artifacts/before_esposa_fix/{encoders_e10_e12, baselines, isolated_cv_e12}`.
- The V-JEPA + hands sentence runs were already redone after the fix in E15.

Sentences, SER (3 seeds, mean ± std):

| Encoder | with hands | without hands |
|---|---|---|
| V-JEPA 2.1 (384 px) | **0.178 ± 0.008** (E15) | **0.267 ± 0.036** |
| DINOv2 (224 px) | 0.311 ± 0.008 | 0.406 ± 0.044 |
| DINOv2 (378 px) | 0.378 ± 0.055 | 0.444 ± 0.008 |
| MediaPipe only (hands + zones + 2h, E19) | 0.178 ± 0.008 | — |

Paired bootstrap over sentences (seeds pooled):

| Comparison | Δ SER [95 % CI] | p |
|---|---|---|
| DINOv2 − V-JEPA, with hands | **+0.133** [+0.044, +0.220] | 0.002 |
| DINOv2-378 − V-JEPA, with hands | **+0.200** [+0.105, +0.304] | < 0.001 |
| DINOv2 − V-JEPA, no hands | +0.139 [−0.012, +0.260] | 0.04 (one-sided; CI touches 0) |
| DINOv2-378 − V-JEPA, no hands | **+0.178** [+0.045, +0.301] | 0.005 |
| V-JEPA: with − without hands | −0.089 [−0.216, +0.022] | n.s. (it was significant in E12) |
| DINOv2: with − without hands | **−0.094** [−0.167, −0.022] | |
| DINOv2 − MediaPipe only | +0.133 [0.000, +0.275] | 0.03 |
| MediaPipe only − V-JEPA + hands | 0.000 [−0.122, +0.119] | n.s. |

Isolated signs (temporal classifier, E8 protocol; `artifacts/isolated_cv_phaseA/`, paired CIs in
`artifacts/phaseA/isolated_paired_ci.txt`):

| Features | top-1 | top-3 | macro-F1 |
|---|---|---|---|
| VideoMAE | 0.284 | 0.506 | 0.250 |
| DINOv2-378 | 0.402 | 0.644 | 0.369 |
| DINOv2 | 0.421 | 0.687 | 0.392 |
| V-JEPA | 0.451 | 0.680 | 0.414 |
| V-JEPA + hands | 0.455 | 0.701 | 0.420 |
| DINOv2 + hands | 0.475 | **0.761** | 0.437 |
| hands | 0.491 | 0.685 | 0.445 |
| V-JEPA + hands + zones + 2h | 0.499 | 0.738 | 0.460 |
| **hands + zones + 2h** | **0.518** | 0.728 | **0.467** |

Paired Δ top-1:
- V-JEPA − VideoMAE: **+0.168** [+0.104, +0.232];
- V-JEPA − DINOv2: +0.031 [−0.029, +0.091];
- V-JEPA + hands − DINOv2 + hands: −0.021 (top-3 **−0.060** [−0.115, −0.007]);
- hands + zones + 2h − V-JEPA + hands + zones + 2h: +0.019 [−0.051, +0.089].

**Conclusion: every E10–E12 conclusion holds on the fixed dictionary.**
- V-JEPA ≫ VideoMAE on isolated signs.
- V-JEPA ≈ DINOv2 on isolated signs.
- V-JEPA < DINOv2 in SER on sentences with hands, and against DINOv2-378 without hands.
- Landmarks alone ≈ V-JEPA + hands.
- One change: the benefit of the hand channel for V-JEPA on sentences is no longer
  significant (−0.089, CI includes 0). E12 finding 3 ("synergy") should not be claimed.

**2. One code path for isolated numbers.**
- The research path (`experiments/isolated_cv.py`) and the system (`lesco/system/train.py`)
  compute the **same features up to a global factor**: the research path multiplies the hand
  block by the gain that matches it to V-JEPA's norm (0.398; residual after scaling 2·10⁻⁴).
  The active masks differ in 0.08 % of steps.
- `train_temporal` re-standardises its input, so the factor only acts through the `+1e-3`
  added to the std, on near-constant dimensions. Hence 0.518 vs 0.511, within seed noise
  (± 0.015).
- **For the paper:** landmark-only numbers come from the system path
  (`experiments/baselines_isolated.py`, `experiments/ctc_sentences.py`, `python -m lesco.system`).
  Encoder comparisons come from the research path, where every block has the same scale.

**3. Isolated baselines on the served inputs and folds** (`experiments/baselines_isolated.py`,
features hands + zones + 2h, 5 repetitions, the same folds as the system):

| Method | top-1 | top-3 | macro-F1 | train + test time |
|---|---|---|---|---|
| temporal classifier (served) | 0.511 ± 0.014 | 0.730 | 0.460 | 195 s |
| Extra Trees, wrist coords (E21) | 0.521 ± 0.030 | **0.752** | 0.471 | 4 s |
| Extra Trees, mean + std of system features | 0.547 ± 0.015 | 0.742 | 0.496 | 6 s |
| **SPOTER-like transformer** | **0.556 ± 0.005** | 0.733 | **0.502** | 103 s |

Paired Δ top-1 vs the served classifier:
- SPOTER-like: **+0.044** [+0.010, +0.080];
- Extra Trees: +0.036 [−0.021, +0.094] (n.s.).

**4. Sentence baselines trained on the same synthetic sentences** (`experiments/ctc_sentences.py`,
3 seeds, the 20 dev sentences):

| Method | SER ↓ | F1 | exact |
|---|---|---|---|
| CTC BiLSTM (gloss targets, greedy) | 0.267 ± 0.014 | 0.796 | 0.47 |
| framewise BiLSTM, argmax only (no verifier / DTW / rules) | 0.283 ± 0.024 | 0.845 | 0.40 |
| **full system** (segmenter + verifier + DTW + rules) | **0.178 ± 0.016** | **0.850** | **0.60** |

**Findings.**
1. **On isolated signs, the served temporal classifier is not the best classifier.**
   - A SPOTER-like transformer is significantly better (+0.044).
   - Extra Trees on simple statistics is equally good (n.s.) and 30× faster.
   - With 2 training examples per class, the model's architecture matters less than the
     features. For the paper, report the baselines honestly. Consider SPOTER as the verifier
     in the sentence pipeline (to test on GSL val, not on the LESCO dev sentences).
2. **On sentences, the decoding stage matters.** The verifier, DTW and rules lower SER by
   about 0.10 over the bare segmenter or CTC.
   - Caveat: those stages were designed on these 20 sentences (E5, E6), so part of this gain
     is optimistic.
   - The GSL test (signer-independent, method frozen) is the unbiased measurement.
3. **CTC is a reasonable baseline** (SER 0.267, exact 0.47). It does not need frame labels in
   the synthetic sentences, but loses short signs (recall 0.78 vs 0.85).

**Next:**
- GSL adapter (download complete: 17 files, md5 verified, 37 GB).
- Efficiency benchmarks, with the CPU otherwise idle.
- `reproduce_paper.py`.

### E23. GSL external benchmark: adapter, diagnostics and learning curve on SI dev (2026-12-27)

**Goal.** Run the frozen LESCO landmark pipeline on GSL (Greek Sign Language, Zenodo 4756317) in
its signer-independent (SI) split. Only SI dev is used here. SI test (signer3, 881 sentences) is
run once, after the method is frozen.

**Setup.**
- **Landmarks** (`experiments/gsl_extract.py`):
  - same extraction as LESCO: 15 fps, square crop centred on the GSL bounding box, resized to
    512 px, MediaPipe hands and pose, motion mask;
  - all 525 folders in 1,776 s (8 workers), 208 MB.
- **No isolated clips.** No GSL release (3941811, 4756317) has isolated signs or gloss
  boundaries; the Depth zips hold depth maps. So the dictionary is cut from training sentences
  (`experiments/gsl_run.py`):
  - per gloss, pick k training sentences from distinct signers, shortest first;
  - cut each into its known number of glosses with a DP. The cost is low hand speed at the
    cuts plus a length prior. Option `--refine`: re-cut with the trained verifier's
    log-probabilities;
  - then train the featurizer, verifier and segmenter on that dictionary, exactly as for LESCO;
    LESCO-specific rules are off.
- **Data facts that matter for the paper:**
  - train vocabulary 306 glosses, no test OOV;
  - 879/881 SI-test sentences also occur in training (only 296 unique training sentences);
  - only 15 glosses appear as single-gloss sentences.
  - So supervised published GSL numbers (sentence-level training on 8.8 k sentences) are an
    upper reference, not a like-for-like comparison: our system sees only k cut examples per
    gloss.
- **Metric:** WER = word-level error rate (`summarize()["SER"]`).

**Debug runs** (first 100 SI dev sentences, k = 3):

| Variant | WER | P | R |
|---|---|---|---|
| margin 4, no refine | 0.795 | 0.75 | 0.21 |
| margin 0 | 0.857 | | |
| refine 1 (726/849 sentences re-cut) | 0.792 | | |
| decode sweep (min_conf 0.1–0.2, confirm 0.2, min_steps 1) | 0.706 | 0.55 | 0.31 |

- Under-segmentation: 1.57 predicted segments vs 3.71 reference glosses. About half the steps
  are blank; mean max sign probability 0.345, below the LESCO min_confidence 0.4.
- **Oracle-count diagnostic:** cut each dev sentence with the true number of glosses and
  classify each piece. Top-1 is 0.326, top-5 0.536. The main limit is recognising 306 glosses
  from 3 noisy cross-signer examples, not segmentation.

**Learning curve** (`artifacts/gsl/curve.sh`; full SI dev, 588 sentences, seed 13, no refine).
The decode sweep (`experiments/gsl_decode_sweep.py`, 12 configs) is tuned on SI dev itself.

| k (examples/gloss) | dictionary examples | signers/gloss | WER (LESCO decode) | P | R | WER (tuned decode) | P | R | train time |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 306 | 1.00 | 0.915 | 0.48 | 0.09 | 0.871 | 0.27 | 0.14 | 216 s |
| 3 | 916 | 2.99 | 0.825 | 0.66 | 0.18 | 0.760 | 0.43 | 0.26 | 286 s |
| 5 | 1,526 | 4.99 | 0.780 | 0.73 | 0.22 | 0.700 | 0.50 | 0.32 | 382 s |
| 10 | 3,051 | 5.98 | 0.732 | 0.83 | 0.27 | 0.660 | 0.57 | 0.36 | 737 s |

"With uncertain" WER (LESCO decode): 0.888, 0.779, 0.727, 0.681.

**Findings.**
1. **More examples help steadily:** from 0.87 WER at k = 1 to 0.66 at k = 10 (tuned decode).
   There is no plateau yet. At k = 10 only six training signers exist, so most extra examples
   come from the same signers (5.98 signers per gloss).
2. **The error is mostly deletions.** Precision is high (0.83 at k = 10 with the LESCO decode)
   but recall is low (0.27): the system misses signs rather than inventing them. The tuned
   decode trades precision for recall.
3. **The best decode is the same for every k** (min_conf 0.1, confirm 0.2, min_steps 1). It
   lies at the low edge of the reduced grid, so lower thresholds should be tried (on dev).
4. In absolute terms GSL is far harder for this few-shot system than LESCO (SER 0.18 on 20
   sentences). Reasons: 306 vs 14 classes, a cross-signer test, and dictionary examples cut
   from sentences with no boundaries.

**Next (still on SI dev only):**
- extend the decode grid below its edge;
- SPOTER-like verifier in the sentence pipeline;
- refinement at k = 10;
- then freeze and run SI test once.

### E24. GSL decode thresholds below the E23 grid edge (2026-12-27)

**Question.** In E23 the best decode (min_conf 0.1, confirm 0.2) lay at the low edge of the
grid. Do lower thresholds raise recall further?

**Setup.**
- `experiments/gsl_decode_sweep.py <tag> --extend --mc 0 0.05 0.1 --ct 0 0.1 0.2 --ms 1`;
  `--extend` adds the new points to the grid already in `decode.json`.
- Full SI dev, 588 sentences; models curve_k1 … curve_k10 from E23 (no retraining).
- Previous decode files kept as `decode_e23.json`.

**Results** (best WER over the whole grid, E23 points included):

| k | E23 best WER | Best WER at the lower thresholds | Best config now |
|---|---|---|---|
| 1 | 0.871 | 0.870 | mc 0, ct 0 |
| 3 | 0.760 | 0.760 | unchanged (mc 0.1, ct 0.2) |
| 5 | 0.700 | 0.700 | unchanged |
| 10 | 0.660 | 0.660 | mc 0, ct 0 |

- Every point with min_conf ≤ 0.1 and confirm ≤ 0.2 gives the same WER to within ±0.001.
- Recall stays at 0.36 (k = 10) even with both thresholds at 0.

**Finding.** The thresholds are saturated: below 0.1 / 0.2 almost no segment is discarded or left
uncertain. The missing signs never become segments, because the segmenter labels those steps
blank (E23: about half of all steps). Recall can now only improve through the segmenter
(blank bias at decoding, smoothing, refinement) or through better recognition (more examples,
SPOTER verifier). The low-edge configs are equivalent, so the frozen decode is the E23 value
(mc 0.1, ct 0.2, min_steps 1), which keeps the "uncertain" band meaningful.

### E25. Blank penalty and SPOTER verifier, on both corpora (2026-12-27)

**Rule from now on (user decision):** one method must serve LESCO and GSL. A change is adopted
only if it helps, or at least does not hurt, both corpora with the same setting.

**Changes (defaults keep the previous system):**
- `Config.blank_scale` (default 1.0): multiplies the blank probability before the argmax in
  `decode_segments`. Values below 1 turn more steps into sign runs.
- `Config.verifier_arch` (default `"gru"`): the temporal verifier network, `"gru"` (conv +
  BiGRU + attention) or `"spoter"` (SPOTER-like transformer, moved from
  `experiments/baselines_isolated.py` into `lesco/temporal.py`; windows longer than 256 steps
  are resampled).
- Scripts:
  - `experiments/gsl_swap_verifier.py` retrains only the verifier of a GSL run;
  - `experiments/lesco_variant.py` trains the LESCO system with config overrides (3 seeds)
    and appends to `artifacts/lesco_variants/results.json`;
  - chain: `artifacts/e25/run.sh`.

**GSL, SI dev (588 sentences), decode mc 0.1, ct 0.2, min_steps 1:**

Blank penalty, curve_k10 (GRU verifier):

| blank_scale | 1.0 | 0.8 | 0.6 | 0.5 | 0.4 | 0.3 | 0.2 |
|---|---|---|---|---|---|---|---|
| WER | 0.660 | 0.655 | 0.654 | 0.648 | 0.647 | 0.642 | 0.636 |
| recall | 0.364 | 0.371 | 0.378 | 0.386 | 0.390 | 0.397 | 0.406 |

- min_steps 2 is slightly worse (0.658 at 0.8, 0.657 at 0.6). The sweep was stopped after
  those two points to free the CPU, and k = 1, 3, 5 were not swept.
- The best value is again at the grid edge (0.2).

SPOTER verifier (same dictionary, featurizer and segmenter):

| Run | GRU, blank 1.0 | SPOTER, blank 1.0 | SPOTER, blank 0.5 |
|---|---|---|---|
| k = 10 | 0.660 | 0.659 | 0.648 |
| k = 3 | 0.760 | 0.758 | 0.748 |

**LESCO, 20 development sentences, 3 seeds (13–15), LESCO decode (mc 0.4, ct 0.6):**

| Variant | SER (mean ± sd) | Per seed | Isolated top-1 (E8 CV) |
|---|---|---|---|
| baseline | 0.178 ± 0.016 | 0.167, 0.167, 0.200 | 0.511–0.518 |
| SPOTER verifier | 0.167 ± 0.014 | 0.167, 0.150, 0.183 | 0.556–0.557 |
| blank_scale 0.5 | 0.172 ± 0.008 | 0.167, 0.167, 0.183 | 0.511–0.518 |
| SPOTER + blank 0.5 | **0.161 ± 0.008** | 0.167, 0.150, 0.167 | 0.556–0.557 |

**Findings.**
1. **Neither change hurts either corpus, and both help a little in both.** On GSL the blank
   penalty matters (−0.012 to −0.024 WER), the verifier does not (−0.001). On LESCO the
   verifier helps isolated signs clearly (+0.045 top-1, as in E22) and sentences slightly.
   The sentence differences on LESCO (20 sentences, 3 seeds) are within noise.
2. **The verifier hardly matters inside GSL sentences.** Its weight in the fusion is 0.25, and
   the GSL error is mostly deletions: the verifier only relabels segments that exist.
3. Candidate unified method: SPOTER verifier and blank_scale 0.5. One open difference remains:
   the decode thresholds (LESCO 0.4 / 0.6, GSL 0.1 / 0.2). It must be settled before freezing.
   Check LESCO at 0.1 / 0.2, or choose thresholds relative to the number of classes.

**Follow-up: LESCO with the GSL thresholds** (SPOTER + blank 0.5 + mc 0.1, ct 0.2, min_steps 1):
- SER 0.183 ± 0.014 (0.200, 0.167, 0.183); precision falls (0.825–0.852), exact 0.55–0.60.
- Worse than with the LESCO thresholds (0.161) and no better than the baseline (0.178).
- So a single absolute threshold does not fit both corpora. LESCO has 38 signs + blank,
  GSL 306 + blank.
- **Proposal: thresholds relative to chance**, threshold = α / n_classes with α taken from
  LESCO: α_mc = 0.4 × 39 = 15.6, α_ct = 0.6 × 39 = 23.4. For GSL (307 classes) this gives
  mc 0.051, ct 0.076, inside the saturated region of E24 (all points with mc ≤ 0.1, ct ≤ 0.2
  give WER 0.660 at k = 10). One rule, set on LESCO, gives the right value on both. To verify
  exactly on GSL dev before freezing.

### E26. GSL isolated clips: the published comparison point and an isolated dictionary (2026-12-28)

**Data.**
- `GSL_isolated.tar.gz` (26.6 GB) from the dataset's Google Drive (linked from
  https://vcl.iti.gr/dataset/gsl/), extracted to `external/GSL/iso_extract/`: 40,830 clips in
  525 folders, 648×480 JPG at 30 fps.
- Landmarks: `experiments/gsl_extract.py --kind isolated` (same extraction as the sentences),
  2,124 s, 175 MB. All clips of the three split CSVs are covered.
- The clips are short: median 8 frames at 15 fps (0.55 s, about 4 feature steps).
- The isolated split is signer-independent:
  - train: signers 1, 2, 4–7, 34,995 clips, 310 glosses;
  - val: signer3, 2,331 clips;
  - test: signer3, 3,500 clips.
- The archive also has `extracted_timestamps*.csv` and `extracted_annotations*.csv`
  (millisecond and frame ranges). These may be gloss boundaries in the continuous
  recordings; not yet checked.

**A. Isolated signs, SI val** (`experiments/gsl_isolated.py`, seed 13; the LESCO features and
verifier, k clips per gloss from distinct signers, or all training clips with batches of 512
and 30 epochs):

| Training clips per gloss | Verifier (GRU): top-1 / top-5 | SPOTER-like: top-1 / top-5 | Train time (GRU / SPOTER) |
|---|---|---|---|
| 1 | 0.205 / 0.424 | 0.256 / 0.474 | 53 / 22 s |
| 3 | 0.412 / 0.668 | 0.489 / 0.765 | 120 / 52 s |
| 5 | 0.506 / 0.775 | 0.577 / 0.846 | 179 / 91 s |
| 10 | 0.606 / 0.874 | 0.666 / 0.900 | 414 / 228 s |
| all (34,995) | 0.923 / 0.995 | **0.937 / 0.996** | 2,251 / 864 s |

- **Published (RGB, end to end, GPU), presumably test:** I3D 89.74 %, 3D-ResNet 86.23 %,
  GoogLeNet+TConvs 86.03 %.
- Our landmark-only verifier on CPU reaches 93.7 % on val. It must be confirmed on the
  isolated test split (run once, frozen) before any claim.
- SPOTER-like beats GRU at every k (+5 to +8 points few-shot), as on LESCO (E22, E25).

**B. Sentences with the dictionary from isolated clips** (`gsl_run.py --dict isolated`,
`artifacts/e26/curve_iso.sh`, GRU verifier, SI dev 588 sentences):

| k | WER, LESCO decode | WER, best decode (mc 0.1, ct 0.2) | blank of best | P / R at best | Cuts dictionary (E23/E25), best |
|---|---|---|---|---|---|
| 1 | 0.934 | 0.893 | 1.0 | 0.21 / 0.12 | 0.870 |
| 3 | 0.879 | 0.831 | 1.0 | 0.30 / 0.20 | 0.760 |
| 5 | 0.863 | 0.808 | 1.0 | 0.35 / 0.23 | 0.700 |
| 10 | 0.820 | 0.733 | 0.5 | 0.44 / 0.32 | 0.636 (blank 0.2) |

**Findings.**
1. **The isolated dictionary is worse for sentences** (by 0.07–0.11 WER) than cuts from
   training sentences, even though it gives a far better isolated classifier. Likely causes:
   - the clips are short isolated cuts without coarticulation;
   - the segmenter is trained on synthetic sentences built by concatenating them, so it never
     sees real transitions;
   - sentence cuts are in-domain: same signing speed and context as the test sentences.
2. In LESCO the dictionary is isolated videos and the sentences are separate recordings, so
   the cut dictionary is not available there. For a single method, the dictionary is "the
   examples you have". In GSL the in-domain cut examples are better.
3. **Few-shot vs supervised.** With all 35 k clips the same features and verifier are at or
   above the published RGB results on isolated signs. The sentence gap (0.64 vs 0.06 WER
   published) therefore comes from the few-shot sentence setting (segmenter on synthetic
   sentences, k examples per gloss), not from the landmark features.

**Next candidates (SI dev only):**
- check whether the timestamp files give gloss boundaries in the continuous recordings; if
  so, train the segmenter on real GSL sentences (supervised regime);
- verifier trained on all isolated clips inside the sentence pipeline;
- dictionary = cuts + isolated clips.

### E27. Gloss boundaries in the GSL sentences, recovered from the isolated release (2026-12-28)

**Question.** Do the timestamp files shipped with the isolated clips give gloss boundaries
inside the continuous sentences? GSL was believed to have none (E23).

**What the files are** (`external/GSL/iso_extract/Greek_isolated/GSL_isol/`):
- `extracted_timestamps<SC><n>.csv`, with SC = AST (police), KEP, YGEIA (health) and n = 1–5.
  Columns: start_ms, end_ms, mid_ms, then cumulative frame start / end / mid.
- They are row-aligned with `extracted_annotations_<SC><n>.csv` (`<recording>_glosses/glossesNNNN | gloss`).
- The times are positions in the original recording. Within a recording, the isolated clips
  come in sentence order. Each sentence folder spans from its first gloss's start to its last
  gloss's end; between glosses there are gaps (median 9 frames).

**Alignment** (`experiments/gsl_boundaries.py` → `external/GSL/gloss_boundaries.json`):
- The clips of sentence j are the next len(glosses_j) clips of its recording.
- Gloss frame offset = round((start_ms − sentence start_ms) × 30 / 1000).
- **Checks:**
  - 498/525 recordings have exactly as many clips as sentence glosses; the other 27 are left out;
  - in those, 9,741/9,795 sentences have a frame count within 2 of the timestamp span (most
    differ by 1);
  - pixel check: in 52 of 60 random clips, the first frame matches the sentence frame at the
    predicted offset best; in the other 8, the frame at ±1 does;
  - 8 % of glosses are named differently in the isolated annotations. These are mostly
    variants: ΠΩΣ / ΠΩΣ;, ΒΟΗΘΩ / ΒΟΗΘΕΙΑ, ΙΚΑ(Δ.Α.) / ΙΚΑ (Δ.Α.), ΔΟΥΛΕΥΩ / ΔΟΥΛΕΙΑ.
    Sentences where more than half differ (likely misaligned) are left out. Labels come from
    the continuous split.
- **Result:** 9,698 sentences with gloss boundaries, accurate to ±1 frame at 30 fps:
  - SI train 8,280/8,821;
  - SI dev 563/588;
  - SI test 855/881.
- Median gloss length is 17 frames (0.57 s).

**What this enables (SI dev only, test untouched):**
1. **Cut quality:** compare the DP cuts of E23 with the true boundaries. Also build the
   dictionary from true cuts of k sentences per gloss; this is the upper bound of the cutting step.
2. **Supervised regime:** train the BiLSTM segmenter on real GSL training sentences (frame
   labels from the boundaries) instead of synthetic ones. This is the GSL analogue of the
   published supervised setting. LESCO has no such labels for training (its 20 sentences are
   the dev set), so this would be a GSL-only upper reference, not the unified method.
3. Boundaries on SI dev allow a segmentation metric (boundary F1, frame accuracy) to tell
   segmentation errors from recognition errors.

**Note:** the pixel check shows that the isolated clips are exactly these gloss segments of the
sentence recordings (same frames). The E26 "isolated dictionary" was therefore true tight cuts
with no context margin. The E23 DP cuts kept 4 frames of context on each side (removing it
cost +0.06 WER in E23).

**Quality of the E23 DP cuts** (internal cuts of the dictionary sentences vs the annotated
boundaries; true cut = midpoint of the gap between glosses; frames at 15 fps):

| Run | Internal cuts | Median error | Within 2 frames | Within 4 frames | Gloss IoU median | IoU ≥ 0.5 |
|---|---|---|---|---|---|---|
| curve_k3 | 2,770 | 4.25 | 0.195 | 0.498 | 0.50 | 0.533 |
| curve_k10 | 8,238 | 4.0 | 0.198 | 0.516 | 0.50 | 0.545 |

- The median error is 4 frames (0.27 s), half of a median gloss (8.5 frames).
- Almost half of the dictionary examples overlap their true gloss by less than 50 %.
- The cutting step is a major error source. Next: `gsl_run.py --dict truecuts` (same
  selection, annotated cuts, same margin), k = 10 and 3 (`artifacts/e27/truecuts.sh`).

**True-cut dictionary (upper bound of the cutting step), GSL SI dev, GRU verifier.** Same
selection rule, cuts at the gap midpoints of the annotated boundaries, margin 4. Training
sentences are limited to those with boundaries (8,280 of 8,821). Runs:
`artifacts/gsl/true_k{10,3}`.

| k | Dictionary | WER, LESCO decode | WER, best decode | P | R |
|---|---|---|---|---|---|
| 10 | DP cuts (E23/E25) | 0.732 | 0.636 | – | 0.406 |
| 10 | **true cuts** | **0.648** | **0.559** | 0.603 | 0.490 |
| 10 | isolated clips, no margin (E26) | – | 0.733 | – | – |
| 3 | DP cuts (E23/E25) | 0.825 | 0.760 (GRU, bs 1.0) | – | – |
| 3 | **true cuts** | **0.740** | **0.669** | 0.475 | 0.391 |
| 3 | isolated clips, no margin (E26) | – | 0.831 | – | – |

Best decode: mc 0.1, ct 0.2, ms 1, blank_scale 0.2 in both runs; blank 0.2 is better than 0.5
and 1.0 at both k.

- Perfect cuts lower the WER by 8–9 points at both k (0.636 → 0.559 and 0.760 → 0.669),
  mostly through recall.
- With perfect cuts the WER is still 0.56. The rest of the error is in the segmenter, trained on
  synthetic sentences, and in the verifier.
- True cuts with a margin (0.559) are far better than tight true cuts, the isolated clips
  (0.733). The context margin matters as much as cut accuracy.
- The annotations do not exist for LESCO, so true cuts cannot be part of the unified method.
  They show that better alignment would pay off. Candidate: refine the DP cuts with the verifier
  (iterative re-alignment), applicable to both corpora.

### E28. Verifier-based re-alignment of the DP cuts (2026-12-28)

**Notation:** k = dictionary examples per gloss (`--per-gloss`); F = cross-fitting folds of the
refinement (`--refine-folds`). These are unrelated.

**Method** (`experiments/gsl_run.py --refine R --refine-folds F`):
1. Train a verifier on the current dictionary.
2. Re-cut every selected sentence by DP.
   - Score: sum of the verifier log p(gloss_i | segment_i), plus the hand-speed cut cost and
     the length prior.
   - Segments are scored with the same ±4-frame context margin used in training.
   - All windows of a sentence are scored in one batch (`TemporalClassifier.log_probabilities_batch`).
3. With F = 2, each half of the sentences is re-cut by a verifier trained on the other half.

Changes from the E23 `--refine`: margin-consistent scoring, batching, optional cross-fitting,
and a cut-quality diagnostic per round. The annotated boundaries (E27) are used only for that
diagnostic, never by the method. `--cuts-only` stops after cutting.

**Cut quality** (training sentences of the dictionary, 15 fps frames; `artifacts/e28/*.log`):

| k | F | Round | Median error | ≤ 2 | ≤ 4 | IoU median | IoU ≥ 0.5 |
|---|---|---|---|---|---|---|---|
| 3 | – | 0 (DP) | 4.25 | 0.195 | 0.498 | 0.50 | 0.537 |
| 3 | 1 | 1 | 3.75 | 0.240 | 0.553 | 0.53 | 0.574 |
| 3 | 1 | 2 | 3.75 | 0.227 | 0.547 | 0.53 | 0.569 |
| 3 | 2 | 1 | 4.25 | 0.203 | 0.498 | 0.50 | 0.518 |
| 3 | 2 | 2 | 4.25 | 0.203 | 0.494 | 0.50 | 0.525 |
| 10 | – | 0 (DP) | 4.00 | 0.198 | 0.516 | 0.50 | 0.550 |
| 10 | 1 | 1 | 3.50 | 0.253 | 0.595 | 0.54 | 0.606 |
| 10 | 1 | 2 | 3.50 | 0.248 | 0.594 | 0.55 | 0.618 |
| 10 | 2 | 1 | 3.75 | 0.235 | 0.561 | 0.53 | 0.582 |
| 10 | 2 | 2 | 3.75 | 0.241 | 0.574 | 0.54 | 0.598 |

- Re-alignment moves the cuts toward the true boundaries. This is measured against the
  annotations, so the gain is real and not only the verifier confirming its own training cuts.
- F = 1 beats F = 2 at both k. With F = 2 each verifier sees half the examples (1–2 per gloss
  at k = 3, too few). The diagnostic shows that self-scoring is not a problem here.
- One round is enough; a second round changes little (k = 10) or nothing (k = 3).
- The gain grows with k (a better verifier aligns better).
- Chosen setting, the same for every k: F = 1, 1 round.

**WER, GSL SI dev, GRU verifier,** decode mc 0.1, ct 0.2, ms 1:

| k | Dictionary | blank 1.0 | blank 0.5 | blank 0.2 |
|---|---|---|---|---|
| 3 | DP cuts | 0.760 | 0.749 | 0.749 |
| 3 | **re-aligned (F 1, R 1)** | 0.752 | **0.737** | 0.738 |
| 3 | true cuts (E27) | 0.677 | 0.672 | 0.669 |
| 10 | DP cuts | 0.660 | 0.648 | 0.636 |
| 10 | **re-aligned (F 1, R 1)** | 0.633 | 0.619 | **0.606** |
| 10 | true cuts (E27) | 0.579 | 0.568 | 0.559 |

With the LESCO decode: k = 3, 0.825 (DP) vs 0.821 (re-aligned); k = 10, 0.732 vs 0.717.

- Re-alignment gains 1.2 points at k = 3 and 3.0 points at k = 10 (best decode), at every
  blank scale. That is about 15 % and 40 % of the gap to true cuts (seed 13; seeds below).
- The gain grows with k, as the cut quality does. At k = 10 recall rises from 0.406 to 0.421
  at similar precision.
**Seeds at k = 3** (seed changes the sentence selection and all training;
`artifacts/e28/seeds_k3.sh`). WER, GSL SI dev, decode mc 0.1, ct 0.2, ms 1:

| Seed | DP, blank 1.0 | DP, blank 0.2 | DP, best | Re-aligned, blank 1.0 | Re-aligned, blank 0.2 | Re-aligned, best | Δ best |
|---|---|---|---|---|---|---|---|
| 13 | 0.760 | 0.749 | 0.749 | 0.752 | 0.738 | 0.737 | −0.012 |
| 14 | 0.761 | 0.753 | 0.752 | 0.738 | 0.723 | 0.723 | −0.029 |
| 15 | 0.748 | 0.734 | 0.734 | 0.740 | 0.715 | 0.715 | −0.019 |
| **Mean** | 0.756 | 0.745 | 0.745 ± 0.008 | 0.743 | 0.725 | **0.725 ± 0.009** | **−0.020 ± 0.007** |

Re-alignment lowers the WER on every seed (paired), at every blank scale. Cut quality moves
the same way on seeds 14 and 15 (median error 4.25 → 3.75 and 4.00 → 3.75).

**LESCO check** (active-span re-alignment, `lesco/system/realign.py`, config
`realign_rounds=1`, `realign_window=3`):
- Same score as on GSL: verifier log p with a ±2-step margin, plus the hand-speed cost at the
  span edges.
- Search space: each isolated clip's span within ±3 steps of the motion-mask span.
- The isolated CV keeps the motion-mask spans, so a held-out clip's span is never chosen with
  its own label. Only the final model (sentences) uses the re-aligned spans.
- Run: `experiments/lesco_variant.py --set realign_rounds=1`.

| Variant | Seed 13 | Seed 14 | Seed 15 | SER | Isolated top-1 |
|---|---|---|---|---|---|
| Baseline | 0.167 | 0.167 | 0.200 | 0.178 ± 0.016 | 0.511–0.518 |
| **Re-aligned spans** | 0.150 | 0.150 | 0.183 | **0.161 ± 0.016** | 0.511–0.518 |

One gloss (of 60) better on every seed. Re-alignment helps on both corpora with the same
setting (F 1, one round, same score), so it enters the unified method. Next: combine it with
the other changes that help both corpora (SPOTER verifier, blank 0.5).
- Cost: one extra verifier training plus batched scoring, about 2.5 min at k = 3 and 9 min at
  k = 10 (CPU).

### E29. Unified candidate and frozen method (2026-12-30)

Combinations of the changes that helped both corpora (E25, E28). The tables give each run's
best decode at mc 0.1, ct 0.2, ms 1; blank 0.2 was best in every GSL run.
Scripts: `artifacts/e29/{gsl_combo,lesco_combo,decide}.sh`.

**GSL SI dev, WER:**

| Setting | k = 3, s13 | s14 | s15 | k = 3 mean | k = 10, s13 | k = 10, s14 | k = 10 mean |
|---|---|---|---|---|---|---|---|
| DP cuts, GRU | 0.749 | 0.752 | 0.734 | 0.745 | 0.636 | – | – |
| Re-aligned, GRU | 0.737 | 0.723 | 0.715 | 0.725 | 0.606 | 0.624 | 0.615 |
| Re-aligned, SPOTER | 0.731 | 0.712 | 0.704 | 0.716 | 0.624 | 0.620 | 0.622 |

**LESCO, SER on the 20 sentences** (3 seeds):

| Setting | s13 | s14 | s15 | Mean |
|---|---|---|---|---|
| Baseline (GRU) | 0.167 | 0.167 | 0.200 | 0.178 ± 0.016 |
| Re-aligned, GRU, blank 1.0 | 0.150 | 0.150 | 0.183 | 0.161 ± 0.016 |
| **Re-aligned, GRU, blank 0.2** | 0.150 | 0.150 | 0.183 | **0.161 ± 0.016** |
| SPOTER, blank 0.5 (E25) | 0.167 | 0.150 | 0.167 | 0.161 ± 0.008 |
| Re-aligned, SPOTER, blank 0.5 | 0.167 | 0.167 | 0.183 | 0.172 ± 0.008 |
| Re-aligned, SPOTER, blank 0.2 | 0.150 | 0.167 | 0.183 | 0.167 ± 0.014 |

**Verifier choice:** SPOTER vs GRU in sentences:
- −0.009 at k = 3 (better on every seed);
- +0.007 at k = 10 (2 seeds, opposite signs);
- +0.006 on LESCO.

It is not consistently better, so by the adoption rule it is not adopted. GRU stays as the
sentence verifier. In isolated recognition SPOTER is clearly better on both corpora:
- GSL val, all clips: 0.937 vs 0.923;
- LESCO isolated top-1: 0.556 vs 0.511.

Both architectures are reported for the isolated benchmark.

**Unified decode rule** (no new tuning; replaces per-corpus thresholds):
- min_confidence = 15.2 / K and confirm_threshold = 22.8 / K, with K the number of classes
  (chance-relative);
- min_segment_steps = round(0.3 × median active steps of the dictionary examples).

On LESCO (K = 38, median 10 steps) this gives exactly the current 0.4 / 0.6 / 3. On GSL
(K = 306, median 7) it gives 0.050 / 0.074 / 2. WER with blank 0.2:

| GSL run (re-aligned, GRU) | Tuned 0.1 / 0.2 / 1 | Rule 0.05 / 0.074 / 2 |
|---|---|---|
| k = 3, s13 | 0.738 | 0.742 |
| k = 3, s14 | 0.723 | 0.723 |
| k = 3, s15 | 0.715 | 0.717 |
| k = 10, s14 | 0.624 | 0.628 |

The rule costs at most 0.004 WER relative to thresholds tuned on GSL dev.

**Frozen method:**
- features hands+zones+2h; GRU temporal verifier; BiLSTM segmenter on synthetic sentences;
  DTW; fusion 0.5 / 0.25 / 0.25;
- verifier-based re-alignment of the dictionary (F 1, one round): DP cuts for GSL sentences,
  active spans for LESCO clips;
- blank_scale 0.2;
- the decode rule above.

LESCO dev with the frozen method: SER 0.161 ± 0.016. GSL SI dev: k = 3 0.727 (seeds
13–15, rule), k = 10 0.628 (s14, rule).

**Efficiency** (`experiments/efficiency.py`, Apple M5, CPU only, otherwise idle; LESCO: 20
sentence videos through the whole offline path; GSL: 100 SI dev sentences from cached landmarks):

| | LESCO (38 classes) | GSL k = 3 (306 classes) |
|---|---|---|
| Segmenter / verifier parameters | 1.87 M / 0.33 M | 1.97 M / 0.40 M |
| Model files | 10.6 MB | 21.8 MB |
| Video decode + crop | 3.8 ms/frame | – |
| MediaPipe hands + pose | 11.6 ms/frame | – |
| Features | 0.04 ms/frame | 1.1 ms per video second |
| Recognition (segmenter, verifier, DTW, decode) | 5 ms per video second | 40 ms per video second |
| Whole offline path | 0.24 × real time | – |

1 and 8 torch threads give the same times: the models are too small to benefit. MediaPipe
dominates. Recognition grows with the vocabulary, mainly through DTW over the dictionary.

### Final test: GSL SI test, run once with the frozen method (2026-12-30)

`artifacts/final/test.sh`, log `artifacts/final/test.log`. The method and the runs were fixed
on SI dev (E29) before the test was read. No retraining: the five pre-declared run
directories, the frozen decode rule (0.050 / 0.074 / 2 steps, blank 0.2).
Output: `artifacts/gsl_final/test.json`.

**Sentences** (881, signer 3; WER with a 95 % bootstrap interval over sentences):

| Run | Dev WER | Test WER [95 % CI] | Test P | Test R | Exact |
|---|---|---|---|---|---|
| k = 3, s13 | 0.742 | 0.743 [0.727, 0.757] | 0.406 | 0.284 | 0.086 |
| k = 3, s14 | 0.723 | 0.725 [0.708, 0.739] | 0.443 | 0.304 | 0.086 |
| k = 3, s15 | 0.717 | 0.720 [0.704, 0.735] | 0.440 | 0.313 | 0.106 |
| **k = 3, mean** | 0.727 ± 0.011 | **0.729 ± 0.010** | | | |
| k = 10, s13 | 0.613 | 0.617 [0.601, 0.633] | 0.582 | 0.409 | 0.099 |
| k = 10, s14 | 0.628 | 0.624 [0.607, 0.639] | 0.591 | 0.411 | 0.094 |
| **k = 10, mean** | 0.620 ± 0.008 | **0.620 ± 0.003** | | | |

Test equals dev within 0.004: the decisions taken on dev did not overfit it.

**Isolated** (3,500 clips, signer 3; trained on the SI isolated training split, signers 1, 2, 4–7):

| k (clips per gloss) | GRU top-1 / top-5 | SPOTER top-1 / top-5 |
|---|---|---|
| 1 | 0.214 / 0.422 | 0.261 / 0.480 |
| 3 | 0.418 / 0.677 | 0.487 / 0.753 |
| 5 | 0.505 / 0.773 | 0.588 / 0.835 |
| 10 | 0.610 / 0.880 | 0.665 / 0.894 |
| all (34,995) | 0.927 / 0.994 | **0.933 / 0.997** |

- Published SI isolated test accuracy (RGB, end to end): I3D 89.74, 3D-ResNet 86.23,
  GoogLeNet+TConvs 86.03.
- The landmark verifier is above all three: SPOTER 93.3, GRU 92.7. It is a small model trained
  in 13–26 min on CPU.
- Val and test agree (SPOTER 0.937 / 0.933, GRU 0.923 / 0.927).

**Reading for the paper:**
- *Isolated, with the full training set:* above the published RGB models, with landmarks and
  CPU training.
- *Continuous, few-shot:* WER 0.73 (k = 3) and 0.62 (k = 10) from a dictionary of k cut
  examples per gloss, with no sentence-level training.
  - The published SI WERs (6–25 %) come from end-to-end training on 8.8 k sentences, which
    contain 879 of the 881 test sentences.
  - These are different tasks; the published numbers are an upper reference, not a
    like-for-like comparison.

### E30. CTC baselines with the same data budget on GSL (2026-12-31; SI dev only)

`experiments/gsl_ctc.py` → `artifacts/gsl_ctc/`. Question raised while writing: our GSL
dictionary is cut from labeled training sentences (849 for k = 3, 2,539 for k = 10, of
8,821), so would a standard CTC model trained on those same sentences do better?
Same features (the run's featurizer), the BiLSTM of the segmenter (2 × 192), CTC, greedy
decoding, seed 13, last epoch (150; 80 for "all"). Dev WER, split into dev sentences whose
gloss sequence occurs among the training sentences ("seen") or not ("unseen").

GSL has only ~300 distinct sentences: the 849 k = 3 sentences hold 216 distinct sequences
and cover 481 of the 588 dev sentences (82 %); the full training split covers 583.

| k | system | training data | all | seen | unseen |
|---|---|---|---|---|---|
| 3 | ours (frozen, s13) | dictionary | 0.742 | 0.701 | 0.868 |
| 3 | CTC synthetic | dictionary | 0.881 | 0.858 | 0.951 |
| 3 | CTC real | 849 sentences | 0.265 | 0.146 | 0.632 |
| 3 | CTC real + synthetic | both | 0.259 | 0.175 | 0.521 |
| 10 | ours (frozen, s13) | dictionary | 0.613 | 0.584 | 0.708 |
| 10 | CTC real | 2,539 sentences | 0.156 | 0.039 | 0.542 |
| 10 | CTC real + synthetic | both | 0.129 | 0.058 | 0.362 |
| all | CTC real | 8,814 sentences | 0.021 | 0.018 | (5 sentences) |

- **Dictionary only** (our target setting): our method beats CTC on the same synthetic
  sentences (0.742 vs 0.881), as on LESCO (0.161 vs 0.267, E22).
- **With labeled sentences**: CTC is far better, partly by memorizing repeated sentences
  (seen 0.146), but also on unseen sentences (0.632 vs 0.868): whole sentences teach real
  transitions at real speed (E31), which the dictionary method lacks.
- **All sentences**: the landmark features with a plain BiLSTM-CTC reach 0.021 on SI dev
  (not comparable to the published 0.061 on test; the test split was not used).
- Consequence for the paper: the method is for the dictionary-only stage of a new language;
  once a few hundred labeled sentences exist, train on them. Written into Section VII-C
  (Table X), the abstract, the contributions, the limitations and the conclusion.

### E31. Signing speed: why cutting GSL sentences is hard (2026-12-31)

`experiments/signing_speed.py` → `artifacts/signing_speed.json`. No test data.

- **GSL** (SI training split, annotated boundaries of E27, 6,822 sentences):
  - 1.25 signs per second (median, first sign start to last sign end);
  - median duration of a sign inside a sentence: 0.57 s;
  - median pause between two consecutive signs: 0.30 s; 41 % of pauses last 0.27 s or
    less, and 6 % at most 0.13 s (one step).
- **LESCO** (20 sentences, reference signs over the active span of the motion mask):
  0.41 signs per second; a dictionary sign signed alone lasts 1.33 s (median).
- GSL signers sign about **three times faster** than in the LESCO sentences, and a sign
  inside a GSL sentence is less than half as long as a LESCO dictionary sign. The median
  cut error of the GSL dictionary (E28: 3.5–4.25 frames at 15 fps, 0.23–0.28 s) is close to
  the median pause between signs and to half a sign.
- **Error vs speed inside GSL** (frozen method, SI dev, 462 sentences with matching
  boundaries, thirds by signing rate 0.97 / 1.15 / 1.43 signs/s):
  - k = 3 s13: WER 0.749 / 0.712 / 0.754;
  - k = 10 s13: WER 0.620 / 0.586 / 0.608.
  The error does **not** grow with speed inside GSL: the whole dataset is in the fast
  regime relative to the dictionary and the synthetic sentences, so the difficulty is
  shared by all its sentences. Speed explains the gap between the corpora, not the
  differences between GSL sentences.

## Scaling to more signs (plan for a second paper)

The goal of this first paper is a method that generalises, so a later paper can grow the vocabulary. This section records what in the current system is vocabulary-independent and what must be revisited when signs are added.

**Scales automatically with new dictionary folders**

| Component | Notes |
|---|---|
| V-JEPA encoder, motion pooling, signer normalisation | Frozen and label-free. |
| Hand channel | Pose features with no class knowledge. |
| Temporal verifier and BiLSTM | Classes are read from `LESCO-Signs/<gloss>/`. Training sentences are synthesised from the dictionary, so no new sentence annotation is needed. |
| DTW verifier, duration prior | Built from the dictionary examples. |
| Evaluation scripts | `isolated_cv.py`, `bootstrap_ci.py` and `encoder_sentences.py` take the class list from the data. |

**Vocabulary-specific, revisit for every new sign**

| Item | What to check |
|---|---|
| `NOUN_CLASSES` in `lesco/config.py` | List the nouns among the new signs, a priori from their meaning. Used by the possessive rule. |
| `LABEL_ALIASES` | Folders that are the same LESCO sign (like `agredir` = `violento`). |
| `data/sentence_glosses.json` | References for new sentences, verified by a LESCO signer. |
| Decoding thresholds | The confirm threshold of 0.6 and the minimum confidence of 0.4 were set a priori. With more classes the softmax spreads, so re-check them with a leave-one-sentence-out sweep (`calibrate_threshold.py`, `decode_sweep.py`), never on the test set. |

**Expected difficulties with a larger vocabulary**

- **More minimal pairs.** Every new sign may be a minimal pair of an existing one (E8: `esposa`/`esposo`, `hijo`/`nacerbebe`). Isolated top-1 will fall as classes grow, so report top-k and macro-F1 alongside it, plus per-class F1.
- **Signer identity vs sign.** With one video per signer per class, the closest training example is often the same signer making a different sign (E8, finding 4). More examples per signer and more signers matter more than more classes.

**Recording protocol suggested for the next dataset**

0. **Audit every video against a written description of the sign** (hand shape, location, movement, parts of compounds) before training. E5 and E14 found two mislabelled or contaminated dictionary videos.
1. At least **5 signers**. Each signs every dictionary sign at least twice. Keep at least one signer completely out of training for a true leave-one-signer-out test.
2. **Sentences by held-out signers** and new sentences never used to design rules (the blind test set from E9 and E11).
3. Record the **same framing** for dictionary and sentences, or at least note it. The signer crop normalises it, but location features are sensitive.
4. Prioritise known minimal pairs, and signs at unusual heights (E7: `fuego` at face height).
5. Keep a **fixed split file** (train, validation and test signers and sentences) under version control from the start, so the results of both papers are comparable.

**Metrics to keep identical across papers**

- Isolated: stratified CV top-1, top-3 and macro-F1 with bootstrap CIs (E8–E10).
- Sentences: SER, P/R/F1 and exact sentences, as mean ± std over 3 seeds with paired bootstrap CIs (E11).

## Open questions and next experiments

- **Blind sentence test set** (10–20 new sentences): E9 shows ±0.07 SER intervals on 20 sentences.
- **Leave-one-signer-out with signer labels.** E8 is already cross-signer per class, but other classes keep all signers. A full leave-one-signer-out (cluster-level) would give the strictest number.
- **Minimal pairs.** Add hand location relative to the face (MediaPipe face landmarks) for `esposo` / `esposa`, `tio` / `madre` and `padre` / `pistola`. Measure it with E8 and on the sentences.
- **More dictionary examples** for the zero-F1 classes. Expected to help the most.
- Review the dictionary videos of `ataquecorazon`, `tener` and `atropellar`, which are often missed in sentences.
- ~~Pending gloss question: the final palm on the chest in "ataque cardíaco".~~ Resolved (E5): it is not a sign.
- `atropellar` vs `chocar`: the closure block did not help with 2 examples per class (E16). Revisit it with more examples.
- With verified glosses, fine-tune the BiLSTM on the real sentences (CTC), evaluated with leave-one-sentence-out.

## Paper plan (2026-12-26; replaces the earlier outline)

**Target:** IEEE Access, or a similar applied journal.

**Main message.** Among frozen video encoders, V-JEPA 2.1 is the best (E10–E12). But
landmarks designed around sign phonology match it (E19): hand shape, body zone and the
two-hand relation. With them a dictionary of 3 examples per sign is enough to recognise
continuous sentences on a CPU, in a web app.

**Working title:** "Do video foundation models help low-resource sign language recognition?
Continuous LESCO recognition from a three-example dictionary".

**Contributions:**
1. The first evaluation of V-JEPA for sign recognition, controlled against VideoMAE, DINOv2
   and landmarks.
2. Continuous recognition trained only on the dictionary, through synthetic sentences.
3. A lightweight landmark-only web system on CPU.
4. Error analysis: minimal pairs, and facial expression encoding the signer instead of the sign.

**Data:**
- *LESCO* (Zenodo 10.5281/zenodo.6345338, CC BY 4.0; 39 folders = 38 signs, because
  `agredir` = `violento`). The 20 sentences are the **development set**: E5 and E6 were
  decided on them.
  - Our corrections to v1.0 must be published, as a Zenodo v1.1 or a script that applies
    them: `madre_1` trimmed, `esposa_3` → `esposo_4`, `data/sentence_glosses.json`,
    `data/sign_segments.json`.
- *GSL* (Adaloglou et al., Zenodo 4756317, CC BY 4.0): the **external test**, with 7
  signers, 310 glosses and the signer-independent split.
  - Dictionary: 3 isolated examples per gloss from the training signers.
  - Segmenter: trained on synthetic sentences only.
  - Test: the unseen signer's sentences, **run once after the method is frozen**. Tuning
    uses the GSL validation split only.
  - Published fully supervised results serve as an upper reference.
  - Its isolated clips are cut from sentences (not citation form): state this in the paper.
  - **Published comparison point** (dataset page https://vcl.iti.gr/dataset/gsl/; Adaloglou
    et al., "A Comprehensive Study on Deep Learning-Based Methods for Sign Language Recognition",
    IEEE Trans. Multimedia, vol. 24, pp. 1750-1762, 2022, doi:10.1109/TMM.2021.3070438;
    preprint arXiv:2007.12530; reference verified 2026-12-30).
    The GSL numbers below were checked on 2026-12-30 against arXiv v1 (2020) and v2 (the TMM version):
    Tables II, IV and VI are identical in both. Useful extra points from v2:
    - Without isolated pretraining (Kinetics only), I3D+BLSTM gets GSL SI WER 33.94 / 34.52 (Tables III and IV).
    - The published continuous WERs use proximal pretraining on GSL isolated plus training on 8,821 SI sentences.
    - Depth-only I3D+BLSTM gets 31.96 / 29.03 (Table VII).
    - The authors attribute the low SI WER to GSL having only 331 unique sentences, so "all models
      tend to predict combination of glosses similar to the ones seen during training" (Sec. VI-C).
      This supports our framing that the published SI WER reflects sentence memorization. All methods are RGB, fully supervised and trained end to end.

    | Task | Metric | SubUNets | GoogLeNet+TConvs | 3D-ResNet | I3D |
    |---|---|---|---|---|---|
    | GSL isolated, SI (signer3 held out), test | accuracy % | n/a | 86.03 | 86.23 | 89.74 |
    | GSL SI continuous, dev / test | WER % | 21.65 / 20.62 | 6.99 / 6.75 | 25.58 / 24.01 | 6.63 / 6.10 |
    | GSL SD continuous, dev / test | WER % | 52.79 / 54.31 | 38.92 / 42.33 | 57.88 / 61.64 | 49.89 / 49.99 |

    - The page says SI test gloss sequences do not occur in training. Our own check of the
      released CSVs contradicts this: 879/881 SI-test and 583/588 SI-dev sentences occur
      in SI training (296 unique training sentences). SI WER being far lower than SD WER fits
      this. The SI continuous numbers measure recognition of seen sentences by an unseen
      signer. State this in the paper, with the check reproducible from the CSVs.
    - The isolated split is also signer-independent (train: signers 1, 2, 4–7, 34,995 clips;
      val 2,331 and test 3,500 clips, both signer3). It is the cleanest comparison point for
      the verifier: same task as our isolated evaluation, but with ~5,800 training clips per
      signer instead of k per gloss.
    - The isolated clips (`<scenario>_signer<k>_rep<r>_glosses/glossesNNNN`, with
      `bbox_for_gsl_isolated.txt`) are **not** in the Zenodo download (which holds only
      `_sentences` folders). They are on the dataset's Google Drive. With them the GSL
      dictionary would come from real isolated clips, as in LESCO, instead of cuts from
      sentences (E23).
- Expanding LESCO (new signers, a blind sentence set) is **future work**.

**Phase A (no new data):**
- Rerun E10–E12, E19 and E20 on the fixed dictionary, from a single code path. The isolated
  numbers differ today between `experiments/isolated_cv.py` and `lesco/system/train.py`.
- `reproduce_paper.py` regenerates every table and figure; pinned requirements.
- Baselines: a pose transformer (SPOTER-like), CTC on the same synthetic sentences, and
  Extra Trees (E21) as a verifier.
- Efficiency: per-component CPU time, model size, live latency.
- A license for the code.

**Outline:**
1. Introduction.
2. Related work: few-shot recognition, sign spotting, self-supervised video encoders,
   prior LESCO work (CONTIE 2019, 2022; E21 explains the protocol change).
3. Data.
4. Method.
5. Experiments:
   - encoders on isolated signs and sentences;
   - landmark blocks;
   - baselines;
   - GSL;
   - efficiency.
6. Discussion and limitations.
7. Conclusion and future work.

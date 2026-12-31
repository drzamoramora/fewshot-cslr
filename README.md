# fewshot-cslr: sign language recognition from a small dictionary

Code for a lightweight method that recognizes **continuous sign language** (whole signed
sentences) after seeing only **a few videos of each sign**. It was developed on
**Costa Rican Sign Language (LESCO)** and then tested, without changes, on
**Greek Sign Language (GSL)**.

Most sign language recognition systems learn from thousands of labeled sentences. Many
sign languages, such as LESCO, do not have that kind of data. What many communities do
have, or can record in a few days, is a *dictionary*: a short video of each sign. This
repository asks how far you can get with that dictionary alone. In machine learning this
setting is called *few-shot* learning, because the system sees only a few examples (*k*)
of each sign.

The method:
- runs on a laptop CPU (no GPU), about four times faster than real time;
- has model files of 10 to 22 MB;
- includes a web demo that recognizes signs in videos.

**Online demo:** https://huggingface.co/spaces/doczamora/fewshot-cslr (sample sentences and the
dictionary for LESCO and GSL; to try your own videos, run the demo locally as described below).

## How it works

1. **Landmarks.** [MediaPipe](https://ai.google.dev/edge/mediapipe) finds the hands and the
   upper body in every frame, at 15 frames per second.
2. **Features.** Simple measurements describe how signs are formed: the shape of the hand,
   where the hand is on the body (body zones), how it moves, and how the two hands relate
   to each other.
3. **Segmenter.** A BiLSTM (a recurrent neural network that reads the sequence in both
   directions) marks where each sign starts and ends. It never sees a real sentence during
   training: it learns from *synthetic* sentences built by joining random dictionary
   examples.
4. **Two verifiers.** Each detected sign is checked by a GRU classifier and by dynamic time
   warping (DTW, which compares the motion with each dictionary example while allowing
   for different speeds). A sign is confirmed when both agree.
5. **Re-alignment.** When the dictionary examples are cut from longer videos, their
   boundaries are rough. The verifiers re-cut the examples once, which cleans up the
   dictionary.

One configuration serves both languages. The only setting that changes is the decision
threshold, and it is scaled by the vocabulary size with a fixed rule, not tuned on each
dataset.

## Results

**LESCO** (38 signs, about 3 videos per sign, 20 sentences never seen in training):

| | Result |
|---|---|
| Isolated signs, top-1 accuracy (GRU, 3-fold cross-validation × 5) | 0.511 (chance 0.026) |
| Sentences, sign error rate (SER) | 0.161 ± 0.016 |

**GSL**, signer-independent test (306 glosses; the test signer never appears in training).
The test was run **once**, after the method was frozen on the development set:

| | Result |
|---|---|
| Sentences, word error rate (WER), 3 examples per gloss | 0.729 ± 0.010 |
| Sentences, WER, 10 examples per gloss | 0.620 ± 0.003 |
| Isolated signs, top-1 accuracy, all training clips (SPOTER / GRU) | 93.3 % / 92.7 % |

SER and WER count the errors (wrong, missing and extra signs) and divide by the number of
signs in the correct sentence. Lower is better; 0 is perfect. A *gloss* is a word label
that names a sign.

`RESEARCH_LOG.md` lists every experiment behind these numbers (E1–E29), including the
ones that did not work.

## Repository contents

| Path | What it holds |
|---|---|
| `lesco/system/` | The method: features, segmenter, verifiers, re-alignment, training, evaluation, model registry, live phrase detector |
| `webapp/` | Browser demo: recognizes LESCO and GSL signs in video files |
| `lesco/` | Research pipeline (`python -m lesco`), including the comparison with a video foundation model (V-JEPA 2.1) |
| `experiments/` | Scripts behind each table of the paper: baselines, cross-validation, bootstrap confidence intervals, GSL runs, efficiency |
| `scripts/paper/` | Shell scripts that chain the GSL experiments; called by `reproduce_paper.py` |
| `reproduce_paper.py` | Runs every experiment of the paper in order |
| `data/` | Reference sign sequences of the LESCO sentences and corrections to the dataset |
| `models/` | MediaPipe model files (hand, pose and face landmarkers) |
| `tools/` | An older OpenCV desktop demo with a recorder for new examples |
| `docs/research_notes.md` | Notes on the research pipeline |
| `RESEARCH_LOG.md` | Chronological log of every experiment |

## Setup

Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

To reproduce the paper's numbers exactly, install `requirements-lock.txt` instead. It pins
the versions that were used.

## Data

The videos are not included in this repository. Download them from their sources.

**LESCO.** Zenodo, [doi:10.5281/zenodo.6345338](https://doi.org/10.5281/zenodo.6345338).
Place the files like this:

```
LESCO-Signs/<sign>/<sign>_<n>.mp4                  dictionary: one folder per sign (38 signs, 117 videos)
LESCO-Sentences/<service>_<Spanish sentence>.mp4   20 emergency sentences
```

`data/sentence_glosses.json` holds the reference sign sequence of each sentence, and
`data/sign_segments.json` holds the corrections to the dictionary videos (for example,
videos that contain more than one sign).

**GSL.** Greek Sign Language dataset by Adaloglou et al.
([project page](https://vcl.iti.gr/dataset/gsl/), Zenodo 4756317). Place it in
`external/GSL/`:
- `external/GSL/frames/`: the continuous sentences (folders of JPG frames);
- `external/GSL/meta/`: the official splits and signer bounding boxes;
- `external/GSL/iso_extract/`: the isolated clips (`GSL_isolated.tar.gz`, from the
  dataset's Google Drive), needed only for the isolated-sign results and the gloss
  boundaries.

Then extract the landmarks:

```bash
.venv/bin/python experiments/gsl_extract.py                    # sentences
.venv/bin/python experiments/gsl_extract.py --kind isolated    # isolated clips
.venv/bin/python experiments/gsl_boundaries.py                 # gloss boundaries inside the sentences
```

The docstring at the top of each script gives the details.

## Reproduce the paper

```bash
.venv/bin/python reproduce_paper.py --list                # list the steps
.venv/bin/python reproduce_paper.py                       # run everything (about 8 hours on an M-series Mac)
.venv/bin/python reproduce_paper.py --steps lesco_system  # run selected steps
```

Each step writes its log to `artifacts/reproduce/<step>.log`. A step is skipped when its
output already exists; `--force` runs it again. Steps marked GPU (the video foundation
model comparisons) need a GPU (CUDA or Apple MPS) and download their checkpoints from
Hugging Face on first use. All other steps run on a CPU.

The step `gsl_final_test` runs the GSL test split. In the paper it was run once, after the
method was frozen. If you change the method, tune it on the development split
(`--split dev`), not on the test split.

## Train and use the LESCO system

```bash
.venv/bin/python -m lesco.system train            # default features (hands + body zones + two hands)
.venv/bin/python -m lesco.system runs             # all runs and their metrics (* = served)
.venv/bin/python -m lesco.system select --by isolated_top1    # or --run <id>
.venv/bin/python -m lesco.system recognize "LESCO-Sentences/cruz_estoy vomitando mucho.mp4"
```

Each `train` writes a folder `runs/<date>_<features>_s<seed>/` with the models
(`segmenter.pt`, `sign_classifier.pt`, `featurizer.pt`, `bank.pt`), the settings and
metrics (`run.json`, `metrics.json`) and a readable report (`report.md`).
`runs/best.json` names the run that the web demo serves.

A run measures:
1. **Isolated signs**: 3-fold cross-validation repeated 5 times, with one example of each
   sign held out each time. It reports top-1, top-3 and macro-F1.
2. **Sentences**: SER, precision, recall and F1 on the LESCO sentences. The models never
   see these videos during training.

Selecting a run by a sentence metric means choosing on the test set, so do not report
that number as a test result.

**Adding signs.** Put new examples in `LESCO-Signs/<sign>/` (a new folder is a new sign)
and run `train` again. Only new or changed videos go through MediaPipe; the landmarks of
the others are cached in `artifacts/`.

## Web demo

```bash
.venv/bin/python -m webapp                  # serves runs/best.json at http://127.0.0.1:8000
.venv/bin/python -m webapp --run 2026120    # a specific run (id prefix)
.venv/bin/python -m webapp --no-gsl         # LESCO only
```

The online demo is a static copy of this page made by `tools/build_space.py --static`
(pre-computed results for the sample sentences, no upload). `tools/build_space.py` without
`--static` builds a Docker version with uploads, for hosts that run containers.

A selector in the header switches between **LESCO** and **GSL** (`http://127.0.0.1:8000/?lang=gsl`
opens GSL directly). GSL appears when its trained run (`artifacts/gsl/e28_k10_f1_r1`, made by
`experiments/gsl_run.py`; another one with `--gsl-run <dir>`) and the GSL data in
`external/GSL/` are present. For GSL:
- the sample sentences come from a signer the model never saw in training (the
  signer-independent development split). The test split is never shown;
- the model uses the same frozen settings as the paper's GSL test, with 10 dictionary
  examples per gloss;
- the dictionary tab shows each gloss with an example cut from a training sentence at the
  boundaries found by re-alignment.

The page has two tabs:
- **Video file.** Upload a video or pick one of the sample sentences. The page plays it and
  shows each recognized sign when playback reaches it, with a timeline, alternatives, a
  dictionary example of each sign, the hand landmarks, and the comparison with the correct
  sentence for the samples.
- **Dictionary.** Every sign the model knows, with one example.

## Citation

If you use this code, please cite the paper (the full reference will be added on
publication):

> J. Zamora-Mora, "Few-Shot Continuous Sign Language Recognition From a Small Dictionary:
> A Lightweight Method Tested on Costa Rican and Greek Sign Languages," submitted to
> *IEEE Access*.

Earlier work on LESCO:
- J. Zamora-Mora and M. Chacón-Rivas, "Real-time hand detection using convolutional neural
  networks for Costa Rican Sign Language recognition," *CONTIE 2019*,
  doi:[10.1109/CONTIE49246.2019.00042](https://doi.org/10.1109/CONTIE49246.2019.00042).
- J. Zamora-Mora and M. Chacón-Rivas, "Costa Rican Sign Language recognition using
  MediaPipe," *CONTIE 2022*,
  doi:[10.1109/CONTIE56301.2022.10004438](https://doi.org/10.1109/CONTIE56301.2022.10004438).

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their own
licenses: LESCO (Zenodo record above) and GSL (see its project page). The MediaPipe model
files in `models/` are distributed by Google under the Apache 2.0 License.

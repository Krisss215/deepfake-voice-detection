# Deepfake Voice Detection

Course project for *Advanced Topics in Machine Learning* (HIT): can a classifier detect synthetic speech, including speech made by a spoofing method it never saw during training?

## Quick start

### 1. Download the code and install the packages

```bash
git clone https://github.com/Krisss215/deepfake-voice-detection.git
cd deepfake-voice-detection
pip install -r requirements.txt
```

Use Python 3.10 or newer (a conda or venv environment is recommended). `run_stage4.py` also
needs [ffmpeg](https://ffmpeg.org) on the PATH for the MP3 degradation (`brew install ffmpeg` on macOS).

### 2a. Score your own audio with the trained model (5 minutes)

The trained competition model is in the repository (`models/final_model.joblib`); it only needs
the frozen WavLM model. `download_models.py` fetches it (and wav2vec2, ~760 MB in total) into `data/models/`:

```bash
python download_models.py
python predict.py path/to/audio_folder --out predictions.csv
```

`predictions.csv` has one row per file: `file`, `score` (probability that the clip is fake, 0-1)
and `label` (`spoof` / `bonafide`). Any wav/flac/mp3/ogg/m4a file at any sample rate works.

### 2b. Reproduce every result (several hours)

Run the steps in this order; each one uses the output of the one before:

```bash
python build_dataset.py --out data                      # 1. dataset -> data/train.csv + data/wav/   (1-2 h)
python build_dataset.py --out data --only librispeech   #    real-only source (M-AILABS is offline)
python download_models.py                               # 2. wav2vec2-base + WavLM-base-plus -> data/models/
python run_experiments.py --data data \
    --ssl-models data/models/wav2vec2-base data/models/wavlm-base-plus   # 3. stages 1-3 -> results/
python run_stage4.py --data data --model data/models/wavlm-base-plus     # 4. stage 4 -> results/stage4_*
python train_final.py --data data --config wavlm --aug  # 5. competition model -> models/final_model.joblib
python make_figures.py                                  # 6. figures -> figures/
```

On a laptop CPU steps 3 and 4 take about an hour each, mostly for the WavLM features. Both can be
stopped and resumed: add `--cache results/cache --budget 600` and run the same command again until it
finishes. `stage1_data_analysis.ipynb` (data review and baseline) can be opened in Jupyter or PyCharm
once `data/` exists.

## Files

| File | What it does |
| --- | --- |
| `build_dataset.py` | Builds the training set (1,520 clips, 4 s, 16 kHz mono) from the public corpora and writes `data/train.csv` |
| `download_models.py` | Downloads the two pretrained speech models used by approach B (wav2vec 2.0, WavLM) |
| `stage1_data_analysis.ipynb` | Stage 1: data analysis, baseline and shortcut checks |
| `features.py` | Feature extraction: MFCC, LFCC, log-spectrogram, self-supervised (SSL) embeddings |
| `run_experiments.py` | Every experiment in the stage 2 plan; writes results to `results/` |
| `augment.py` | Audio degradations: noise, MP3, telephone band (test attacks) and random training augmentation |
| `run_stage4.py` | Stage 4: robustness to degradations, augmentation, WavLM+LFCC fusion; writes `results/stage4_*` |
| `train_final.py` | Trains the competition model on all clips and saves `models/final_model.joblib` |
| `predict.py` | Scores a folder (or CSV) of audio files with the saved model -> `predictions.csv` |
| `demo_pair.py` | Picks a real/fake clip pair of one speaker for the presentation demo (`demo_pair/`, not committed) |
| `make_figures.py` | Draws the figures in `figures/` from the CSV files in `results/` |
| `requirements.txt` | Python packages for all scripts |
| `AI_USAGE.md` | How AI tools were used, with the main prompts |

## Building the data (details)

```bash
pip install numpy pandas soundfile soxr requests pyarrow huggingface_hub remotezip
python3 build_dataset.py --out data
python3 download_models.py
```

The script does not save the full corpora (over 100 GB), only the selected clips (about 200 MB in the end). It reads the archives as streams and stops once it has enough clips, so the actual transfer is roughly 3–10 GB and a run can take one to two hours.

| Source | Taken | From |
| --- | --- | --- |
| ASVspoof 5, dev set | 300 bonafide + 300 spoof (A09–A16, split evenly) | Zenodo, record 14498691 |
| CodecFake | 300 spoof, from 10 codecs | Hugging Face: rogertseng/CodecFake |
| VCTK 0.92 | 300 bonafide – the original recordings CodecFake was made from | Edinburgh DataShare |
| M-AILABS, en_US | 320 bonafide, at most 10 clips per book | data.solak.de |
| *or* LibriSpeech dev-clean | 320 bonafide, at most 8 per speaker and 4 per chapter | OpenSLR 12 |

**M-AILABS substitute.** In November 2026 both M-AILABS download servers (data.solak.de, caito.de) were unreachable, and no other copy of the real en_US audio exists (the GitHub repo is a placeholder; MLAAD contains only the fakes). M-AILABS is built from LibriVox audiobooks, so its role – real, read audiobook speech with no matching fakes – is filled by LibriSpeech dev-clean, which comes from LibriVox too (40 speakers, ~340 MB):

```bash
python3 build_dataset.py --out data --only librispeech
```

In `train.csv` these rows have `source=LibriSpeech`; the analysis treats every real-only source the same way.

If one source fails, rerun only that one, e.g. `python3 build_dataset.py --out data --only mailabs`.
If you downloaded an archive in the browser, pass its local path instead of the URL (see `--help`).

## Running the experiments (details)

```bash
pip install librosa scikit-learn torch transformers
python3 run_experiments.py --data data --ssl-models data/models/wav2vec2-base data/models/wavlm-base-plus
```

All scores are out-of-fold with speaker-disjoint folds, and hyperparameters (regularization strength, SSL layer) are chosen by nested cross-validation.

## Results (first full run, 1,484 clips, speaker-disjoint 5-fold CV)

![EER by model](figures/1_eer_by_model.png)

![Cross-dataset](figures/2_cross_dataset.png)

![Unseen systems](figures/3_unseen_systems.png)


| Features + logistic regression | EER all [95% CI] | within ASVspoof 5 | within CodecFake | train CodecFake → test ASVspoof 5 | train ASVspoof 5 → test CodecFake |
| --- | --- | --- | --- | --- | --- |
| MFCC (baseline) | 29.6% [26.7–32.1] | 19.3% | 43.7% | 45.0% | 48.3% |
| LFCC | 22.6% [20.3–25.3] | 13.3% | 36.0% | 53.0% | 46.3% |
| log-spectrogram | 17.1% [14.9–19.2] | 16.8% | 22.5% | 58.8% | 60.3% |
| wav2vec2-base (frozen) | 8.0% [6.5–9.6] | 1.5% | 17.3% | 15.7% | 30.7% |
| WavLM-base-plus (frozen) | **7.3% [5.7–8.8]** | 1.7% | **14.3%** | **8.2%** | **24.5%** |

Shortcut checks: silence-only 52.2%, source-only 40.8%, random split 29.7% (vs 29.6% speaker split).
Full tables are in `results/` (summary, per system, cross-dataset, leave-one-system-out), and
`stage1_data_analysis.ipynb` is saved with its outputs. The notebook's baseline uses a fixed C=1
(EER 29.3%); `run_experiments.py` tunes C by nested CV (29.6%).

## Stage 4: robustness, augmentation, fusion

```bash
python3 run_stage4.py --data data --model data/models/wavlm-base-plus
```

![Robustness](figures/4_robustness.png)

EER under degradations applied to the test clips (same speaker-disjoint 5-fold CV; "+aug" = training
folds also hold one randomly degraded copy of every clip):

| Model | clean | noise 20 dB | noise 10 dB | MP3 32 kb/s | telephone |
| --- | --- | --- | --- | --- | --- |
| LFCC | 22.6% | 40.3% | 41.6% | 33.8% | 43.4% |
| log-spectrogram | 17.1% | 39.0% | 39.9% | 32.7% | 43.8% |
| WavLM | 7.3% | 26.2% | 35.8% | 9.5% | 10.7% |
| **WavLM +aug** | **6.7%** | **14.0%** | 17.9% | **9.2%** | 8.9% |
| WavLM+LFCC | 6.4% | 26.2% | 34.7% | 13.9% | 12.6% |
| WavLM+LFCC +aug | 6.7% | 14.0% | **17.5%** | 9.4% | **8.5%** |

- Noise is the real weakness; MP3 and the phone band barely affect WavLM but break the handcrafted features.
- Augmentation halves the error under noise and costs nothing on clean audio.
- Fusion with LFCC does not help: without augmentation it hurts cross-dataset transfer (38%/33% vs 25%/8%).
- Unseen DAC codecs stay the hardest case (20-34% even with augmentation).

Full tables: `results/stage4_robustness.csv`, `stage4_cross_dataset.csv`, `stage4_unseen_codecs.csv`.

## Competition model

WavLM-base-plus (frozen, layer 4) + logistic regression, trained with augmentation
(out-of-fold EER 6.7%).

```bash
python3 train_final.py --data data --config wavlm --aug          # -> models/final_model.joblib
python3 predict.py path/to/test_audio --out predictions.csv      # file, score, label
```

`predict.py` reads wav/flac/mp3/ogg/m4a (any sample rate), cuts files longer than 6 s into
4 s windows and averages them. `score` is the probability of a fake; use it for EER.

## Data decisions

- **Length:** source clips shorter than 3 s are skipped, and longer ones are cut to a random 4 s window. Otherwise long zero-padding would be an easy cue for identifying the corpus.
- **CodecFake and VCTK:** the project brief lists 300 real and 300 fake CodecFake clips. The real ones are VCTK recordings of the same speakers, so in `train.csv` both are marked `source=CodecFake`, and the `corpus` column keeps the true origin.
- **Speaker:** the `speaker` column includes the corpus name (`ASVspoof5:D_0123`), so speakers from different corpora are never merged in the split.
- **Audio is not included in this repository.** The data is used for the course only; run `build_dataset.py` to recreate it.

## Sources

- ASVspoof 5 – Wang et al., 2024 (CC BY 4.0)
- CodecFake – Wu, Tseng & Lee, Interspeech 2024 (CC BY 4.0)
- VCTK Corpus 0.92 – University of Edinburgh (CC BY 4.0)
- M-AILABS Speech Dataset (M-AILABS license)
- LibriSpeech – Panayotov et al., ICASSP 2015 (CC BY 4.0)

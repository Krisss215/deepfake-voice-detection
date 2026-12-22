#!/usr/bin/env python3
"""
predict.py - scores new audio with the saved competition model.

    python predict.py INPUT --model models/final_model.joblib --wavlm data/models/wavlm-base-plus --out predictions.csv

INPUT is a folder (searched recursively for .wav .flac .mp3 .ogg .m4a) or a CSV with a
column `file` (paths relative to the CSV). Output CSV columns:
    file, score  (probability that the clip is fake, 0-1), label  (spoof / bonafide)
For EER only the score matters; the label uses the threshold saved at training time
(the equal-error point of out-of-fold scores), or --threshold.

Audio is converted to 16 kHz mono. The model was trained on 4-second clips, so longer
files are cut into 4-second windows and the window log-odds are averaged.
"""
import argparse, glob, os, sys
import joblib
import numpy as np
import pandas as pd

import features as F
import run_stage4 as S

EXT = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
WIN = 4 * F.SR


def list_inputs(path):
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
                       if f.lower().endswith(EXT))
        return files, files
    df = pd.read_csv(path)
    base = os.path.dirname(os.path.abspath(path))
    return list(df["file"]), [os.path.join(base, f) for f in df["file"]]


def windows(y):
    if len(y) <= WIN * 1.5:
        return [y]
    return [y[i:i + WIN] for i in range(0, len(y) - WIN // 2, WIN) if len(y[i:i + WIN]) >= WIN // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--model", default="models/final_model.joblib")
    ap.add_argument("--wavlm", default="data/models/wavlm-base-plus")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--threshold", type=float)
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    clf, L, cfg = bundle["classifier"], bundle["layer"], bundle["config"]
    thr = a.threshold if a.threshold is not None else bundle["threshold"]
    names, paths = list_inputs(a.input)
    if not paths:
        sys.exit(f"no audio found in {a.input}")
    print(f"{len(paths)} files; model: {cfg}{' +aug' if bundle['aug'] else ''}, layer {L}, threshold {thr:.3f}")
    fe, m = S._load_wavlm(a.wavlm)

    rows = []
    for k, (name, p) in enumerate(zip(names, paths)):
        try:
            y = F.load(p)
        except Exception as e:                      # unreadable file: neutral score, flagged
            print(f"  could not read {p}: {e}")
            rows.append(dict(file=name, score=0.5, label="bonafide", error=str(e)))
            continue
        logits = []
        for w in windows(y):
            feats = {"wavlm": S.wavlm_embed(w, fe, m)[:, None, :], "lfcc": F.lfcc(w)[None, :]}
            x = S.representation(cfg, feats)[L]
            logits.append(clf.decision_function(x)[0])
        sc = float(1 / (1 + np.exp(-np.mean(logits))))
        rows.append(dict(file=name, score=sc, label="spoof" if sc >= thr else "bonafide", error=""))
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(paths)}")
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {int((out.label == 'spoof').sum())} spoof / {int((out.label == 'bonafide').sum())} bonafide")


if __name__ == "__main__":
    main()

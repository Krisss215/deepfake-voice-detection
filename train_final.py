#!/usr/bin/env python3
"""
train_final.py - trains the competition model on all labelled clips and saves it.

    python train_final.py --data data --config wavlm+lfcc --aug --out models/final_model.joblib

The model: frozen WavLM-base-plus (one layer, chosen by speaker-grouped CV) mean-pooled,
optionally concatenated with LFCC, standardised, logistic regression. With --aug the
training set also holds one randomly degraded copy of every clip (see augment.py);
its features must already exist (run_stage4.py writes them to data/features/s4_aug.npz).

Also stores the decision threshold at the equal-error point of out-of-fold scores, so
predict.py can output hard labels as well as scores.
"""
import argparse, json, os, time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import features as F
import run_stage4 as S
from run_experiments import eer, eer_threshold, log, OUTER, SEED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--config", default="wavlm+lfcc", choices=["wavlm", "wavlm+lfcc"])
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--model-dir", default="data/models/wavlm-base-plus")
    ap.add_argument("--out", default="models/final_model.joblib")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.data, "train.csv"))
    y = (df.label == "spoof").astype(int).values
    g = df.speaker.astype(str).values
    clean = {"lfcc": F.extract(df, a.data, "lfcc"),
             "wavlm": np.load(os.path.join(a.data, "features", "ssl_wavlm-base-plus.npy"),
                              mmap_mode="r")[:S.N_LAYERS + 1].astype(np.float32)}
    Xc = S.representation(a.config, clean)
    Xa = None
    if a.aug:
        Xa = S.representation(a.config, dict(np.load(os.path.join(a.data, "features", "s4_aug.npz"))))

    # 1. honest estimate + threshold: out-of-fold scores with the same recipe
    oof = np.full(len(y), np.nan)
    layers = []
    for tr, te in StratifiedGroupKFold(OUTER, shuffle=True, random_state=SEED).split(Xc[0], y, g):
        Xtr, ytr, gtr = S.train_set(Xc, Xa, tr, y, g, a.aug)
        m, L, C = S.fit(Xtr, ytr, gtr, True)
        oof[te] = m.predict_proba(Xc[L][te])[:, 1]
        layers.append(L)
    thr = eer_threshold(y, oof)
    log(f"out-of-fold EER {eer(y, oof):.4f}, layers per fold {layers}, threshold {thr:.3f}")

    # 2. final fit on everything
    idx = np.arange(len(y))
    Xtr, ytr, gtr = S.train_set(Xc, Xa, idx, y, g, a.aug)
    model, L, C = S.fit(Xtr, ytr, gtr, True)
    log(f"final model: layer {L}, C={C}, trained on {len(ytr)} rows")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    joblib.dump(dict(classifier=model, layer=L, C=C, config=a.config, aug=a.aug, threshold=thr,
                     oof_eer=float(eer(y, oof)), n_layers=S.N_LAYERS, sr=F.SR,
                     trained=time.strftime("%Y-%m-%d %H:%M")), a.out)
    json.dump(dict(config=a.config, aug=a.aug, layer=L, C=C, threshold=thr, oof_eer=float(eer(y, oof)),
                   fold_layers=layers), open(a.out.replace(".joblib", ".json"), "w"), indent=1)
    log(f"saved {a.out}")


if __name__ == "__main__":
    main()

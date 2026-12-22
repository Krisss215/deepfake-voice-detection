#!/usr/bin/env python3
"""
run_stage4.py - stage 4: robustness, augmentation and feature fusion.

    python run_stage4.py --data data --model data/models/wavlm-base-plus --cache results/cache4 --budget 150

Questions:
  H5  Do the detectors survive simple degradations of the test audio
      (noise 20/10 dB, MP3 32 kb/s, telephone band)?
  H6  Does training on randomly degraded copies (augmentation) make them more robust,
      and does it help on unseen systems / the other dataset?
  H7  Does adding LFCC to the WavLM embedding (feature fusion) help, especially on
      the codec fakes (DAC) that WavLM alone misses?

Protocol is the stage-2 one: speaker-disjoint 5-fold outer CV, C and the WavLM layer
chosen by inner CV on the training folds only. Degradations are applied to the whole
clip; augmented copies are only ever added to the training side of a fold.

Resumable: features are saved every 50 clips and every fitted fold is cached, so
`--budget N` stops after ~N s and the same command continues where it stopped.
"""
import argparse, json, os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import augment as A
import features as F
import run_experiments as R
from run_experiments import eer, bootstrap_ci, make_model, pick_C, log, OUTER, INNER, SEED

warnings.filterwarnings("ignore")
N_LAYERS = 6                       # WavLM layers 0..6 (stage 3 always picked 2-4)
CONDITIONS = ["clean"] + list(A.ATTACKS)


# --------------------------------------------------------------------------- features
def _load_wavlm(model_dir):
    import torch
    from transformers import AutoFeatureExtractor, AutoModel
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    fe = AutoFeatureExtractor.from_pretrained(model_dir)
    m = AutoModel.from_pretrained(model_dir).eval()
    m.encoder.layers = m.encoder.layers[:N_LAYERS]      # deeper layers are never used: skip them
    return fe, m


def wavlm_embed(y, fe, m):
    """Mean-pooled hidden states 0..N_LAYERS -> (N_LAYERS+1, 768)."""
    import torch
    with torch.no_grad():
        hs = m(**fe(y, sampling_rate=F.SR, return_tensors="pt"), output_hidden_states=True).hidden_states
    return torch.stack([h[0].mean(0) for h in hs]).numpy()


def degraded(cond, i, y):
    """Audio of clip i under a condition. Seeds depend on the clip, so reruns are identical."""
    if cond == "aug":
        return A.random_augment(y, np.random.default_rng(10_000 + i))
    return A.ATTACKS[cond](y, np.random.default_rng(20_000 + i))


def extract_condition(df, data_dir, cond, model_dir, wavlm_state):
    """LFCC, log-spectrogram and WavLM features of every clip under `cond` (cached, resumable)."""
    path = os.path.join(data_dir, "features", f"s4_{cond}.npz")
    part = path.replace(".npz", "_partial.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    out = {k: [] for k in ("lfcc", "logspec", "wavlm")}
    if os.path.exists(part):
        z = np.load(part)
        out = {k: list(z[k]) for k in out}
    start = len(out["lfcc"])
    if start:
        log(f"  {cond}: resuming at {start}/{len(df)}")
    if wavlm_state.get("m") is None:
        wavlm_state["fe"], wavlm_state["m"] = _load_wavlm(model_dir)
    fe, m = wavlm_state["fe"], wavlm_state["m"]
    for i, f in enumerate(df["file"]):
        if i < start:
            continue
        if R.DEADLINE and time.time() > R.DEADLINE:
            np.savez(part, **{k: np.stack(v) for k, v in out.items()})
            raise R.OutOfTime(f"features {cond} {i}/{len(df)}")
        y = degraded(cond, i, F.load(os.path.join(data_dir, f)))
        out["lfcc"].append(F.lfcc(y))
        out["logspec"].append(F.logspec(y))
        out["wavlm"].append(wavlm_embed(y, fe, m).astype(np.float32))
        if (i + 1) % 50 == 0:
            np.savez(part, **{k: np.stack(v) for k, v in out.items()})
            if (i + 1) % 250 == 0:
                log(f"  {cond}: {i + 1}/{len(df)}")
    res = {k: np.stack(v) for k, v in out.items()}
    res["wavlm"] = res["wavlm"].transpose(1, 0, 2)          # -> (layers, clips, dim)
    np.savez(path, **res)
    if os.path.exists(part):
        os.remove(part)
    return res


def representation(name, feats):
    """2-D (clips, dim) or 3-D (layers, clips, dim) matrix of one representation."""
    if name == "lfcc":
        return feats["lfcc"]
    if name == "logspec":
        return feats["logspec"]
    if name == "wavlm":
        return feats["wavlm"]
    if name == "wavlm+lfcc":   # fusion: every layer concatenated with LFCC, layer still picked by CV
        W, L = feats["wavlm"], feats["lfcc"]
        return np.concatenate([W, np.broadcast_to(L, (W.shape[0],) + L.shape)], axis=2)
    raise KeyError(name)


# --------------------------------------------------------------------------- fitting
def fit(Xtr, ytr, gtr, layers):
    """Inner-CV choice of layer (if 3-D) and C; returns (fitted model, layer, C)."""
    L = None
    if layers:
        cv = StratifiedGroupKFold(INNER, shuffle=True, random_state=SEED)
        errs = []
        for l in range(Xtr.shape[0]):
            errs.append(np.mean([eer(ytr[te], make_model(0.01).fit(Xtr[l][tr], ytr[tr]).predict_proba(Xtr[l][te])[:, 1])
                                 for tr, te in cv.split(Xtr[l], ytr, gtr)]))
        L = int(np.argmin(errs))
        Xtr = Xtr[L]
    C = pick_C(Xtr, ytr, gtr)
    return make_model(C).fit(Xtr, ytr), L, C


def take(X, idx):
    return X[:, idx] if X.ndim == 3 else X[idx]


def score(model, X, idx, L):
    Z = take(X, idx)
    return model.predict_proba(Z[L] if L is not None else Z)[:, 1]


def train_set(Xc, Xa, idx, y, g, aug):
    """Training rows: clean clips of idx, plus their augmented copies when aug is on."""
    if not aug:
        return take(Xc, idx), y[idx], g[idx]
    ax = 1 if Xc.ndim == 3 else 0
    return (np.concatenate([take(Xc, idx), take(Xa, idx)], axis=ax),
            np.concatenate([y[idx], y[idx]]), np.concatenate([g[idx], g[idx]]))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="data/models/wavlm-base-plus")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default="results/cache4")
    ap.add_argument("--budget", type=float)
    a = ap.parse_args()
    R.CACHE_DIR = a.cache
    os.makedirs(a.cache, exist_ok=True)
    if a.budget:
        R.DEADLINE = time.time() + a.budget
    try:
        experiments(a)
    except R.OutOfTime as e:
        log(f"time budget reached ({e}); rerun the same command to continue")
        sys.exit(3)


def experiments(a):
    df = pd.read_csv(os.path.join(a.data, "train.csv"))
    y = (df.label == "spoof").astype(int).values
    g = df.speaker.astype(str).values
    log(f"{len(df)} clips, {df.speaker.nunique()} speakers")

    # clean features come from stage 2/3; degraded ones are extracted here
    clean = {"lfcc": F.extract(df, a.data, "lfcc"), "logspec": F.extract(df, a.data, "logspec"),
             "wavlm": np.load(os.path.join(a.data, "features", "ssl_wavlm-base-plus.npy"),
                              mmap_mode="r")[:N_LAYERS + 1].astype(np.float32)}
    feats, state = {"clean": clean}, {}
    for cond in list(A.ATTACKS) + ["aug"]:
        log(f"features: {cond}")
        feats[cond] = extract_condition(df, a.data, cond, a.model, state)
    state.clear()

    reps = ["lfcc", "logspec", "wavlm", "wavlm+lfcc"]
    X = {c: {r: representation(r, feats[c]) for r in reps} for c in feats}
    cv = list(StratifiedGroupKFold(OUTER, shuffle=True, random_state=SEED).split(clean["lfcc"], y, g))

    # ---- 1. robustness (H5), augmentation (H6) and fusion (H7) on the same folds
    rows, picked = [], {}
    for rep in reps:
        for aug in (False, True):
            name = f"{rep}{' +aug' if aug else ''}"
            S = {c: np.full(len(y), np.nan) for c in CONDITIONS}
            picked[name] = []
            for k, (tr, te) in enumerate(cv):
                def job():
                    Xtr, ytr, gtr = train_set(X["clean"][rep], X["aug"][rep], tr, y, g, aug)
                    m, L, C = fit(Xtr, ytr, gtr, X["clean"][rep].ndim == 3)
                    return {c: score(m, X[c][rep], te, L) for c in CONDITIONS}, dict(layer=L, C=C)
                s, p = R.memo(f"s4|{name}|fold{k}", job)
                for c in CONDITIONS:
                    S[c][te] = s[c]
                picked[name].append(p)
            for c in CONDITIONS:
                ci = bootstrap_ci(y, S[c], g, n=300)
                cf = (df.source == "CodecFake").values
                rows.append(dict(model=name, representation=rep, augmented=aug, condition=c,
                                 EER=eer(y, S[c]), CI_low=ci[0], CI_high=ci[1],
                                 EER_ASVspoof5=eer(y[(df.source == "ASVspoof5").values], S[c][(df.source == "ASVspoof5").values]),
                                 EER_CodecFake=eer(y[cf], S[c][cf])))
            log(f"{name}: " + "  ".join(f"{r['condition']}={r['EER']:.3f}" for r in rows[-len(CONDITIONS):]))
    robust = pd.DataFrame(rows)

    # ---- 2. cross-dataset (train on one source, test clean on the other)
    two = [s for s in sorted(df.source.unique()) if df.loc[df.source == s, "label"].nunique() == 2]
    cross = []
    for rep in ["wavlm", "wavlm+lfcc"]:
        for aug in (False, True):
            name = f"{rep}{' +aug' if aug else ''}"
            for trs in two:
                for tes in two:
                    if trs == tes:
                        continue
                    tr = np.flatnonzero((df.source == trs).values)
                    te = np.flatnonzero((df.source == tes).values)
                    def job():
                        Xtr, ytr, gtr = train_set(X["clean"][rep], X["aug"][rep], tr, y, g, aug)
                        m, L, C = fit(Xtr, ytr, gtr, True)
                        return score(m, X["clean"][rep], te, L)
                    s = R.memo(f"s4cross|{name}|{trs}|{tes}", job)
                    cross.append(dict(model=name, train=trs, test=tes, EER=eer(y[te], s)))
            log(f"cross-dataset done: {name}")

    # ---- 3. unseen codec systems (leave-one-system-out inside CodecFake)
    loso = []
    for rep in ["wavlm", "wavlm+lfcc"]:
        for aug in (False, True):
            name = f"{rep}{' +aug' if aug else ''}"
            Ls = [p["layer"] for p in picked[name]]
            L = max(set(Ls), key=Ls.count)       # fixed layer keeps this affordable (as in stage 3)
            Xc, Xa = X["clean"][rep][L], X["aug"][rep][L]
            for sysname in sorted(df.loc[(df.source == "CodecFake") & (df.label == "spoof"), "system"].unique()):
                this = ((df.source == "CodecFake") & (df.system == sysname)).values
                evalm = ((df.source == "CodecFake") & ((df.label == "bonafide") | (df.system == sysname))).values
                s = np.full(len(y), np.nan)
                for k, (tr, te) in enumerate(cv):
                    tr = tr[~this[tr]]                         # never train on the held-out system
                    def job():
                        Xtr, ytr, gtr = train_set(Xc, Xa, tr, y, g, aug)
                        C = pick_C(Xtr, ytr, gtr)
                        return make_model(C).fit(Xtr, ytr).predict_proba(Xc[te])[:, 1]
                    s[te] = R.memo(f"s4loso|{name}|{sysname}|fold{k}", job)
                loso.append(dict(model=name, system=sysname, layer=L, EER_unseen=eer(y[evalm], s[evalm])))
            log(f"unseen codecs done: {name}")

    os.makedirs(a.out, exist_ok=True)
    robust.to_csv(os.path.join(a.out, "stage4_robustness.csv"), index=False)
    pd.DataFrame(cross).to_csv(os.path.join(a.out, "stage4_cross_dataset.csv"), index=False)
    pd.DataFrame(loso).to_csv(os.path.join(a.out, "stage4_unseen_codecs.csv"), index=False)
    json.dump(dict(robustness=rows, cross_dataset=cross, unseen_codecs=loso, picked=picked,
                   conditions=CONDITIONS, n=len(df)),
              open(os.path.join(a.out, "stage4_results.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 200)
    print(robust.pivot(index="model", columns="condition", values="EER")[CONDITIONS].round(3).to_string())
    print(pd.DataFrame(cross).round(3).to_string())
    print(pd.DataFrame(loso).pivot(index="system", columns="model", values="EER_unseen").round(3).to_string())
    log("stage 4 done")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
demo_pair.py - picks the two clips for the presentation's opening question
("which one is real?"): a real VCTK recording (A) and a CodecFake fake of the same speaker (B).

    python demo_pair.py                  # -> demo_pair/A.wav (real), demo_pair/B.wav (fake)
    python predict.py demo_pair --out demo_pair.csv

If fake.csv and real.csv from predict.py exist, it picks the pair the model separates best,
so the reveal at the end works; otherwise it picks a random same-speaker pair.
"""
import argparse, os, shutil
import pandas as pd


def scores(path):
    if not os.path.exists(path):
        return {}
    d = pd.read_csv(path)
    return dict(zip(d.file.map(os.path.basename), d.score))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="demo_pair")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.data, "train.csv"))
    df["spk"] = df.speaker.astype(str).str.split(":").str[-1]
    df["name"] = df.file.map(os.path.basename)
    fake = df[(df.corpus == "CodecFake") & (df.label == "spoof")].copy()
    real = df[(df.corpus == "VCTK") & (df.label == "bonafide")].copy()
    fs, rs = scores("fake.csv"), scores("real.csv")
    fake["score"] = fake.name.map(fs)
    real["score"] = real.name.map(rs)
    pairs = fake.merge(real, on="spk", suffixes=("_fake", "_real"))
    if pairs.empty:
        raise SystemExit("no speaker has both a CodecFake and a VCTK clip")
    if pairs.score_fake.notna().any() and pairs.score_real.notna().any():
        pairs = pairs.dropna(subset=["score_fake", "score_real"])
        pairs["gap"] = pairs.score_fake - pairs.score_real
        best = pairs.sort_values("gap", ascending=False).iloc[a.seed]
    else:
        best = pairs.sample(1, random_state=a.seed).iloc[0]

    os.makedirs(a.out, exist_ok=True)
    shutil.copy(os.path.join(a.data, best.file_real), os.path.join(a.out, "A.wav"))
    shutil.copy(os.path.join(a.data, best.file_fake), os.path.join(a.out, "B.wav"))
    print(f"speaker {best.spk}: A = real {best.name_real}, B = fake {best.name_fake} (codec {best.system_fake})")
    if "gap" in best:
        print(f"model scores: A {best.score_real:.2f}, B {best.score_fake:.2f}")
    print(f"listen to both, then: python predict.py {a.out} --out {a.out}.csv")


if __name__ == "__main__":
    main()

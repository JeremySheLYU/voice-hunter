"""Fit a compact band-mask estimator on contributor-separated speech and backgrounds."""
import argparse
from pathlib import Path

import numpy as np

from benchmarks.round4 import scenes
from benchmarks.round5.music.fit import music_sources, voices
from voicehunter.music_mask import EDGES, band_power, frame_features, sigmoid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SEED = 6007


def powers(rows, root, path_key):
    return [band_power(scenes.source(root / r[path_key], r["sha256"]).astype("f4")) for r in rows]


def make_training(cache_root, rng):
    voice = powers(voices("train"), scenes.DATA, "relative_path")
    instruments = powers([r for r in music_sources() if r["partition"] == "train"], cache_root, "path")
    environment = powers([r for r in scenes.read_manifest("environment.csv")
                          if r["split"] == "train" and r["category"] != "crying_baby"], scenes.DATA, "path")
    xs, targets, importance = [], [], []
    for i in range(900):
        pool = environment if i % 4 == 0 else instruments
        background = pool[rng.integers(len(pool))]
        speech = voice[rng.integers(len(voice))] * 10**(rng.uniform(-8, 8)/10)
        background = np.roll(background, int(rng.integers(len(background))), axis=0)
        mix = speech + background
        chosen = rng.choice(len(mix), 60, replace=False)
        xs.append(frame_features(mix)[chosen])
        targets.append((speech / np.maximum(mix, 1e-10))[chosen])
        # Emphasize active time-frequency regions but retain quieter consonants.
        w = (mix[chosen] / max(mix.mean(), 1e-12) + .001)**.38
        importance.append(w / w.mean())
    return [np.concatenate(v).astype("f4") for v in (xs, targets, importance)]


def train(x, target, importance, rng):
    mean, scale = x.mean(0), np.maximum(x.std(0), .1)
    x -= mean
    x /= scale
    sizes = [x.shape[1], 160, 160, len(EDGES)-1]
    params = {}
    for layer, (src, dst) in enumerate(zip(sizes[:-1], sizes[1:]), 1):
        params["w" + str(layer)] = rng.normal(0, np.sqrt(2/src), (src, dst)).astype("f4")
        params["b" + str(layer)] = np.zeros(dst, dtype="f4")
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(w) for k, w in params.items()}
    step = 0
    for epoch in range(12):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 256):
            ids = order[start:start + 256]
            data = x[ids]
            h1 = np.maximum(data @ params["w1"] + params["b1"], 0)
            h2 = np.maximum(h1 @ params["w2"] + params["b2"], 0)
            pred = sigmoid(h2 @ params["w3"] + params["b3"])
            error = (pred - target[ids]) * importance[ids] / (len(ids) * target.shape[1])
            d2 = (error @ params["w3"].T) * (h2 > 0)
            d1 = (d2 @ params["w2"].T) * (h1 > 0)
            gradients = {"w3": h2.T @ error, "b3": error.sum(0),
                         "w2": h1.T @ d2, "b2": d2.sum(0), "w1": data.T @ d1, "b1": d1.sum(0)}
            step += 1
            lr = (.001 if epoch < 8 else .0004) * np.sqrt(1-.999**step) / (1-.9**step)
            for k, g in gradients.items():
                m[k] *= .9
                m[k] += .1 * g
                v[k] *= .999
                v[k] += .001 * g * g
                params[k] -= lr * m[k] / (np.sqrt(v[k]) + 1.e-8)
        print("epoch", epoch+1, flush=True)
    return {**params, "mean": mean, "scale": scale}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=ROOT)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    data = make_training(args.cache_root.resolve(), rng)
    print("training frames", len(data[0]), flush=True)
    model = train(*data, rng)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.weights, **{k: val.astype("f2") for k, val in model.items()})


if __name__ == "__main__":
    main()

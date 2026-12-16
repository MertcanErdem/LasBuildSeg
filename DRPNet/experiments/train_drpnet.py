# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
train_drpnet.py
===============
Reproducible training of DRP-Net (the PolygonDLSS network in osmregulirizeai.py).

Follows UltimateBuildingRegularizer.train_dlss exactly (1,500 OSM polygons,
128 vertices, 10 augmentations each: Gaussian noise sigma=0.03, rotation
jitter +-5 deg, scale jitter +-10 %; MSE loss, Adam lr=0.005, batch 64,
40 epochs), but fixes the random seeds, holds out 300 further OSM polygons
for validation and logs the loss per epoch so that the training curve can
be reported.

USAGE
-----
python train_drpnet.py --cache osm_data_cache.pkl --out ../results
"""
import argparse, json, os, sys, time, pickle

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "drpnet"))
from osmregulirizeai import PolygonDLSS, UltimateBuildingRegularizer

N_TRAIN, N_VAL, N_AUG, N_PTS = 1500, 300, 10, 128


def load_cache(path):
    # The cache was pickled under NumPy 2; let NumPy 1.x read it too.
    if not hasattr(np, "_core"):
        import numpy.core as _core
        sys.modules["numpy._core"] = _core
        sys.modules["numpy._core.multiarray"] = _core.multiarray
    with open(path, "rb") as f:
        return pickle.load(f)


def make_samples(reg, polys, rng):
    X, Y = [], []
    for p in polys:
        r = reg.resample_polygon(p, N_PTS)
        n, _, _ = reg.normalize_poly(r)
        for _ in range(N_AUG):
            noisy = n.T + rng.normal(0, 0.03, (2, N_PTS))
            theta = rng.uniform(-np.pi / 36, np.pi / 36)
            R = np.array([[np.cos(theta), -np.sin(theta)],
                          [np.sin(theta),  np.cos(theta)]])
            noisy = (R @ noisy) * rng.uniform(0.9, 1.1)
            X.append(noisy)
            Y.append(n.T)
    return (torch.tensor(np.array(X), dtype=torch.float32),
            torch.tensor(np.array(Y), dtype=torch.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    reg = UltimateBuildingRegularizer()
    clean = load_cache(a.cache)
    print(f"OSM polygons in cache: {len(clean)}")

    t0 = time.time()
    reg.extract_geometry_rules(clean)
    print(f"Geometry rules: eps={reg.learned_eps:.4f} "
          f"w_ortho={reg.learned_ortho_weight:.2f} "
          f"w_fid={reg.learned_fid_weight:.2f} ({time.time()-t0:.0f}s)")

    Xtr, Ytr = make_samples(reg, clean[:N_TRAIN], rng)
    Xva, Yva = make_samples(reg, clean[N_TRAIN:N_TRAIN + N_VAL], rng)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr, Ytr), batch_size=64, shuffle=True)

    model = PolygonDLSS(N_PTS)
    n_params = sum(p.numel() for p in model.parameters())
    opt = optim.Adam(model.parameters(), lr=0.005)
    mse = nn.MSELoss()

    with torch.no_grad():
        identity_val = mse(Xva, Yva).item()     # error if the network did nothing
    log = []
    for ep in range(1, a.epochs + 1):
        model.train(); tot, nb = 0.0, 0
        for bx, by in loader:
            opt.zero_grad()
            loss = mse(model(bx), by)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        model.eval()
        with torch.no_grad():
            val = mse(model(Xva), Yva).item()
        log.append({"epoch": ep, "train_mse": tot / nb, "val_mse": val})
        print(f"epoch {ep:2d}  train {tot/nb:.5f}  val {val:.5f}")

    torch.save(model.state_dict(), os.path.join(a.out, "drpnet_weights.pth"))
    info = {"n_osm_polygons": len(clean), "n_train_polygons": N_TRAIN,
            "n_val_polygons": N_VAL, "n_train_samples": len(Xtr),
            "n_val_samples": len(Xva), "n_params": n_params,
            "identity_val_mse": identity_val,
            "learned_eps": float(reg.learned_eps),
            "learned_ortho_weight": float(reg.learned_ortho_weight),
            "learned_fid_weight": float(reg.learned_fid_weight),
            "seed": a.seed, "log": log}
    with open(os.path.join(a.out, "drpnet_training.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"params={n_params}  identity val MSE={identity_val:.5f}  "
          f"final val MSE={log[-1]['val_mse']:.5f}")


if __name__ == "__main__":
    main()

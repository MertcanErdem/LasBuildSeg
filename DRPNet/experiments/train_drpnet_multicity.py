# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
train_drpnet_multicity.py
=========================
DRP-Net trained on OpenStreetMap outlines from ten cities on six continents
(150 per city, 1500 in all), instead of 1500 outlines from Kuala Lumpur.

Everything else follows train_drpnet.py: 128 vertices, ten perturbations per
outline (Gaussian noise sigma 0.03, rotation within +-5 deg, scale within
+-10 %), MSE loss, Adam (learning rate 0.005, batch 64), 40 epochs, seed 0.
Validation: the same 300 Kuala Lumpur outlines as before (cache positions
1500-1799), so Kuala Lumpur is now a city not seen in training.

Outlines are stored in longitude/latitude. Each is first projected to a local
plane (longitude scaled by the cosine of its latitude), so that right angles
stay right angles away from the equator.

The inference constants (epsilon, w_o, w_f) are not re-derived: they come from
the whole corpus and are copied from the existing drpnet_training.json.

USAGE
-----
python train_drpnet_multicity.py --cache osm_data_cache.pkl \
    --index results_multicity/multicity_idx.json --rules results/drpnet_training.json \
    --out results_multicity
"""
import argparse, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "drpnet"))
from osmregulirizeai import PolygonDLSS, UltimateBuildingRegularizer
from train_drpnet import load_cache, make_samples, N_TRAIN, N_VAL, N_PTS


def local_plane(p):
    p = np.asarray(p, dtype=float)
    lat0 = np.radians(p[:, 1].mean())
    return np.c_[(p[:, 0] - p[:, 0].mean()) * np.cos(lat0), p[:, 1] - p[:, 1].mean()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", default="results_multicity")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    pick = json.load(open(a.index))
    cache = load_cache(a.cache)
    n_cache = len(cache)
    train = [local_plane(cache[i]) for city in pick for i in pick[city]]
    val = [local_plane(p) for p in cache[N_TRAIN:N_TRAIN + N_VAL]]   # Kuala Lumpur
    del cache
    assert len(train) == N_TRAIN, len(train)
    print(f"{len(train)} training outlines from {len(pick)} cities, {len(val)} for validation")

    rules = json.load(open(a.rules))
    reg = UltimateBuildingRegularizer()
    Xtr, Ytr = make_samples(reg, train, rng)
    Xva, Yva = make_samples(reg, val, rng)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr, Ytr), batch_size=64, shuffle=True)

    model = PolygonDLSS(N_PTS)
    n_params = sum(p.numel() for p in model.parameters())
    opt = optim.Adam(model.parameters(), lr=0.005)
    mse = nn.MSELoss()
    with torch.no_grad():
        identity_val = mse(Xva, Yva).item()
    log = []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tot, nb = 0.0, 0
        for bx, by in loader:
            opt.zero_grad()
            loss = mse(model(bx), by)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        model.eval()
        with torch.no_grad():
            val_mse = mse(model(Xva), Yva).item()
        log.append({"epoch": ep, "train_mse": tot / nb, "val_mse": val_mse})
        print(f"epoch {ep:2d}  train {tot/nb:.5f}  val {val_mse:.5f}")

    torch.save(model.state_dict(), os.path.join(a.out, "drpnet_weights.pth"))
    info = {"n_osm_polygons": n_cache, "n_train_polygons": N_TRAIN,
            "n_val_polygons": N_VAL, "n_train_samples": len(Xtr),
            "n_val_samples": len(Xva), "n_params": n_params,
            "training_cities": {c: len(v) for c, v in pick.items()},
            "validation_city": "Kuala Lumpur",
            "identity_val_mse": identity_val,
            "learned_eps": rules["learned_eps"],
            "learned_ortho_weight": rules["learned_ortho_weight"],
            "learned_fid_weight": rules["learned_fid_weight"],
            "seed": a.seed, "train_time_s": time.time() - t0, "log": log}
    json.dump(info, open(os.path.join(a.out, "drpnet_training.json"), "w"), indent=1)

    # the published (Kuala Lumpur) network on the same validation pairs
    old = PolygonDLSS(N_PTS)
    old.load_state_dict(torch.load(os.path.join(os.path.dirname(a.rules), "drpnet_weights.pth"),
                                   weights_only=True))
    old.eval()
    with torch.no_grad():
        old_val = mse(old(Xva), Yva).item()
    print(f"params={n_params}  identity val MSE={identity_val:.5f}  "
          f"new val MSE={log[-1]['val_mse']:.5f}  Kuala Lumpur network val MSE={old_val:.5f}")


if __name__ == "__main__":
    main()

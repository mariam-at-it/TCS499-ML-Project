"""Ablation runner reusing the project's own trainer functions (fl/pipeline.py).
Mirrors run_federated_training(): same sampling, clipping, secure aggregation, DP noise,
best-on-validation model selection; additionally evaluates the test set at checkpoints."""
import argparse, json, secrets, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)          # fl/ project dir
ap.add_argument('--mode', choices=['fl', 'central'], default='fl')
ap.add_argument('--dp', choices=['on', 'off'], default='on')
ap.add_argument('--rounds', type=int, default=20)
ap.add_argument('--checkpoints', default='5,10,15,20')
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--z", type=float, default=1.1)
ap.add_argument('--out', required=True)
ap.add_argument('--state', default=None)
a = ap.parse_args()
sys.path.insert(0, str(Path(a.root) / 'trainer'))
from trainer.fl import pipeline as P
from trainer.fl.accounting import compute_privacy_budget

torch.manual_seed(a.seed); np.random.seed(a.seed)
cfg = {"client_sampling_rate": 1.0, "local_epochs": 2, "batch_size": 64, "learning_rate": 0.001,
       "secure_aggregation_enabled": True, "secure_aggregation_degree": 2, "secure_aggregation_mask_scale": 4.0,
       "dp_enabled": a.dp == 'on', "noise_multiplier": a.z, "clipping_norm": 1.0}
root = Path(a.root)
hh = pd.read_csv(root / 'data/fixture/households.csv')
rows = [{"id": i + 1, "household_code": r.household_id, "region_code": r.region_code} for i, r in enumerate(hh.itertuples())]
art = root / 'data/artifacts/datasets/fixture-20260407152824'
t0 = time.time()
parts = P.prepare_client_partitions(artifact_root=art, household_rows=rows)
out = {"args": vars(a), "config": cfg, "clients": len(parts),
       "train_windows": int(sum(len(p.train_X) for p in parts)), "val_windows": int(sum(len(p.val_X) for p in parts)),
       "test_windows": int(sum(len(p.test_X) for p in parts)), "prep_s": time.time() - t0, "rounds": [], "checkpoints": {}}
def dump(): Path(a.out).write_text(json.dumps(out, indent=1))
dump()
if a.mode == 'central':
    t = time.time(); out["central_test"] = P.run_centralized_baseline(parts, cfg); out["central_s"] = time.time() - t; dump(); sys.exit()

cks = {int(x) for x in a.checkpoints.split(',')}
gp = P.state_dict_to_ndarrays(P.MultiOutputLSTM(input_size=len(P.FEATURE_COLUMNS)))
best, best_mae = [x.copy() for x in gp], float('inf')
start = 1
if a.state and Path(a.state).exists():
    st = np.load(a.state, allow_pickle=True)
    n = len(gp); gp = [st[f'g{i}'] for i in range(n)]; best = [st[f'b{i}'] for i in range(n)]
    best_mae = float(st['best_mae']); prev = json.loads(str(st['out']))
    out['rounds'], out['checkpoints'] = prev['rounds'], prev['checkpoints']; start = len(out['rounds']) + 1
    print('resumed at round', start, flush=True)
def save_state():
    if a.state:
        np.savez(a.state, best_mae=best_mae, out=json.dumps(out), **{f'g{i}': x for i, x in enumerate(gp)}, **{f'b{i}': x for i, x in enumerate(best)})
dp = cfg["dp_enabled"]; z = cfg["noise_multiplier"] if dp else 0.0; C = cfg["clipping_norm"]
nonce = secrets.token_bytes(16)
for r in range(start, a.rounds + 1):
    t = time.time(); ups = []; clipped = 0
    for p in P._sample_partitions(parts, sample_rate=1.0, round_number=r):
        res = P._train_local_partition(p, global_parameters=gp, config=cfg)
        u = [l - g for l, g in zip(res["parameters"], gp)]
        n = float(np.sqrt(sum(float(np.sum(x.astype(np.float64) ** 2)) for x in u)))
        if dp:
            u, _ = P._clip_update(u, C); clipped += n > C
        ups.append({"client_id": p.household_id, "update": u, "num_examples": res["num_examples"], "train_loss": res["train_loss"], "raw_update_norm": n})
    gp, _ = P._aggregate_updates(gp, ups, dp_enabled=dp, clipping_norm=C, noise_multiplier=z, round_seed=20_000 + r,
                                 secure_aggregation_enabled=True, secure_aggregation_degree=2, secure_aggregation_mask_scale=4.0,
                                 secure_aggregation_nonce=nonce)
    _, vm = P._evaluate_global(gp, parts, 64)
    if vm["mae"] < best_mae: best_mae, best = vm["mae"], [x.copy() for x in gp]
    out["rounds"].append({"round": r, "val": vm, "mean_update_norm": float(np.mean([u["raw_update_norm"] for u in ups])),
                          "clipped_clients": int(clipped), "duration_s": time.time() - t})
    if r in cks:
        out["checkpoints"][r] = {"test": P._evaluate_test(best, parts, 64), "best_val_mae": best_mae,
                                 "epsilon": compute_privacy_budget(noise_multiplier=z, sample_rate=1.0, rounds=r)["epsilon"] if dp else None}
    dump(); save_state(); print(r, vm, round(time.time() - t), 's', flush=True)
dump()

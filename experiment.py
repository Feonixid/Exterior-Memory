"""Sweep script for the exterior-memory experiments (see Exterior-Memory.tex).

Trains MeanMLP, Attention, SymmetricMemory, and ExteriorMemory on two
tasks: recall (single-hop key/value lookup) and accum (skew-symmetric
signal aggregated over the whole sequence, no single position holds the
answer). Writes results to results_full.csv, read by make_figures.py.

--quick runs a small smoke test instead of the full sweep.
"""

import argparse
import csv
import math
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

# sweep config
SEEDS = [0, 1, 2, 3, 4]
RECALL_G_SWEEP = [6, 10, 14, 18, 22, 26]
ACCUM_LEN_SWEEP = [8, 16, 32]          # sequence lengths were chosen because they are powers of 2
MODEL_NAMES = ["MeanMLP", "Attention", "SymmetricMemory", "ExteriorMemory"]
CAPACITY_CONFIGS = [
    {"memory_dim": 16, "heads": 2},
    {"memory_dim": 32, "heads": 4},
]

BASE_CONFIG = {
    "d_model": 32,
    "batch_size": 64,
    "steps": 15000,
    "warmup_steps": 300,
    "lr": 1e-3,
    "vocab_size": 40,   #random number that must exceed RECALL_G_SWEEP
}
assert BASE_CONFIG["vocab_size"] > max(RECALL_G_SWEEP)

NUM_GPUS = torch.cuda.device_count()
print(f"Detected {NUM_GPUS} CUDA device(s).")

_init_lock = threading.Lock()


def set_seed_global(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# recall task is single-hop key+value bound at the same position

def make_recall_batch(batch_size, num_pairs, vocab_size, device, gen):
    # num_pairs random (key, value) pairs plus one query key drawn from
    # among them; label is the value bound to that key
    rand_scores = torch.rand(batch_size, vocab_size, generator=gen)
    keys = rand_scores.argsort(dim=1)[:, :num_pairs]
    vals = torch.randint(0, vocab_size, (batch_size, num_pairs), generator=gen)
    qi = torch.randint(0, num_pairs, (batch_size, 1), generator=gen)
    query_key = keys.gather(1, qi).squeeze(1)
    labels = vals.gather(1, qi).squeeze(1)
    key_ids = torch.cat([keys, query_key.unsqueeze(1)], dim=1)
    mask_col = torch.full((batch_size, 1), vocab_size, dtype=torch.long)
    val_ids = torch.cat([vals, mask_col], dim=1)
    return key_ids.to(device), val_ids.to(device), labels.to(device)

class RecallEmbed(nn.Module):
    def __init__(self, vocab_size, d_model, seq_len, device):
        super().__init__()
        self.key_embed = nn.Embedding(vocab_size, d_model)
        self.val_embed = nn.Embedding(vocab_size + 1, d_model)
        self.role_embed = nn.Embedding(2, d_model)
        self.pos_embed = nn.Embedding(seq_len, d_model)
        roles = torch.zeros(seq_len, dtype=torch.long)
        roles[-1] = 1
        self.register_buffer("roles", roles.to(device))
        self.register_buffer("positions", torch.arange(seq_len, device=device))

    def forward(self, key_ids, val_ids):
        return (self.key_embed(key_ids) + self.val_embed(val_ids)
                + self.role_embed(self.roles).unsqueeze(0)
                + self.pos_embed(self.positions).unsqueeze(0))

ACCUM_FEATS = 4        # slots per token
ACCUM_FEAT_RANGE = 5   # each feature slot is an integer in [-2, 2] so 5 total


def make_accum_batch(batch_size, seq_len, device, gen):
    # label = sign(sum_t feat0_t*feat3_t - feat1_t*feat2_t), a skew-symmetric
    # bilinear form over the whole sequence -- no single position has the
    # answer, so this is aggregation, not recall
    raw = torch.randint(0, ACCUM_FEAT_RANGE, (batch_size, seq_len, ACCUM_FEATS), generator=gen)
    feats = raw.float() - (ACCUM_FEAT_RANGE - 1) / 2.0   
    signal = (feats[:, :, 0] * feats[:, :, 3] - feats[:, :, 1] * feats[:, :, 2]).sum(dim=1)
    labels = (signal > 0).long()   
    return raw.to(device), labels.to(device)


class AccumEmbed(nn.Module):
    def __init__(self, d_model, seq_len, device):
        super().__init__()
        self.feat_embeds = nn.ModuleList(
            [nn.Embedding(ACCUM_FEAT_RANGE, d_model) for _ in range(ACCUM_FEATS)]
        )
        self.pos_embed = nn.Embedding(seq_len, d_model)
        self.register_buffer("positions", torch.arange(seq_len, device=device))

    def forward(self, raw):
    
        h = sum(self.feat_embeds[i](raw[:, :, i]) for i in range(ACCUM_FEATS))
        return h + self.pos_embed(self.positions).unsqueeze(0)


class AccumModel(nn.Module):
    
    def __init__(self, mixer, d_model, n_classes=2):
        super().__init__()
        self.mixer = mixer
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                   nn.Linear(d_model, n_classes))
    def forward(self, x_embed):
        h = self.mixer(x_embed) if self.mixer is not None else x_embed
        pooled = h.mean(dim=1)
        return self.head(pooled)


class RecallModel(nn.Module):
    def __init__(self, mixer, d_model, vocab_size):
        super().__init__()
        self.mixer = mixer
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                   nn.Linear(d_model, vocab_size))

    def forward(self, x_embed):
        h = self.mixer(x_embed) if self.mixer is not None else x_embed
        return self.head(h[:, -1, :])


# shared mixer layers

class ExteriorMemoryLayer(nn.Module):
    def __init__(self, d_model, memory_dim=16, heads=2, dropout=0.0, mode="skew"):
        super().__init__()
        assert memory_dim % heads == 0 and mode in ("skew", "symmetric")
        self.heads = heads
        self.hd = memory_dim // heads
        self.memory_dim = memory_dim
        self.mode = mode
        self.a_proj = nn.Linear(d_model, memory_dim, bias=False)
        self.b_proj = nn.Linear(d_model, memory_dim, bias=False)
        self.q_proj = nn.Linear(d_model, memory_dim, bias=False)
        self.out_proj = nn.Linear(memory_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        a = self.a_proj(x).view(B, T, self.heads, self.hd).permute(0, 2, 1, 3)
        b = self.b_proj(x).view(B, T, self.heads, self.hd).permute(0, 2, 1, 3)
        q = self.q_proj(x).view(B, T, self.heads, self.hd).permute(0, 2, 1, 3)
        ab = torch.einsum("bhti,bhtj->bhij", a, b)
        ba = torch.einsum("bhti,bhtj->bhij", b, a)
        if self.mode == "skew":
            M = 0.5 * ((ab - ba) - (ab - ba).transpose(-1, -2))
        else:
            M = 0.5 * ((ab + ba) + (ab + ba).transpose(-1, -2))
        M = torch.tanh(M / math.sqrt(T * self.hd))
        if self.mode == "skew":
            M = 0.5 * (M - M.transpose(-1, -2))
        else:
            M = 0.5 * (M + M.transpose(-1, -2))
        h = torch.einsum("bhti,bhij->bhtj", q, M)
        h = h.permute(0, 2, 1, 3).reshape(B, T, self.memory_dim)
        return self.norm(x + self.dropout(self.out_proj(h)))


class AttentionMixer(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, 4, 2 * d_model, batch_first=True,
                                            activation="gelu", norm_first=True)
        try:
            self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        except TypeError:
            self.enc = nn.TransformerEncoder(layer, 1)

    def forward(self, x):
        return self.enc(x)


class MLPMixer(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, d_model))

    def forward(self, x):
        return self.net(x)


def build_mixer(name, d_model, capacity):
    if name == "MeanMLP":
        return MLPMixer(d_model)
    if name == "Attention":
        return AttentionMixer(d_model)
    if name == "SymmetricMemory":
        return ExteriorMemoryLayer(d_model, capacity["memory_dim"], capacity["heads"], mode="symmetric")
    if name == "ExteriorMemory":
        return ExteriorMemoryLayer(d_model, capacity["memory_dim"], capacity["heads"], mode="skew")
    raise ValueError(name)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# training and eval parametrized over task

def run_single(task, model_name, seed, size, capacity, device_str):
    device = torch.device(device_str)
    cfg = dict(BASE_CONFIG)
    d = cfg["d_model"]

    with _init_lock:
        set_seed_global(seed)
        if task == "recall":
            seq_len = size + 1
            embed = RecallEmbed(cfg["vocab_size"], d, seq_len, device).to(device)
            mixer = build_mixer(model_name, d, capacity)
            model = RecallModel(mixer, d, cfg["vocab_size"]).to(device)
        else:
            seq_len = size
            embed = AccumEmbed(d, seq_len, device).to(device)
            mixer = build_mixer(model_name, d, capacity)
            model = AccumModel(mixer, d, n_classes=2).to(device)

    gen = torch.Generator()
    tag = hash((task, model_name, capacity["memory_dim"])) % 9973
    gen.manual_seed(seed * 100003 + tag + size)

    params = list(embed.parameters()) + list(model.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
    warmup = cfg["warmup_steps"]

    def lr_lambda(step):
        return (step + 1) / warmup if step < warmup else 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    tagstr = f"task={task:6s} model={model_name:16s} mem={capacity['memory_dim']:2d} seed={seed} size={size:3d} dev={device_str}"
    print(f"[start] {tagstr}", flush=True)

    embed.train(); model.train()
    for step in range(1, cfg["steps"] + 1):
        if task == "recall":
            key_ids, val_ids, y = make_recall_batch(cfg["batch_size"], size, cfg["vocab_size"], device, gen)
            logits = model(embed(key_ids, val_ids))
        else:
            raw, y = make_accum_batch(cfg["batch_size"], size, device, gen)
            logits = model(embed(raw))
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0:
            print(f"[progress] {tagstr} step={step:5d}/{cfg['steps']} loss={loss.item():.4f}", flush=True)

    embed.eval(); model.eval()
    ok = tot = 0
    nll_sum = 0.0
    with torch.no_grad():
        for _ in range(40):
            if task == "recall":
                key_ids, val_ids, y = make_recall_batch(128, size, cfg["vocab_size"], device, gen)
                logits = model(embed(key_ids, val_ids))
            else:
                raw, y = make_accum_batch(128, size, device, gen)
                logits = model(embed(raw))
            loss = F.cross_entropy(logits, y, reduction="sum")
            nll_sum += loss.item()
            ok += (logits.argmax(-1) == y).sum().item()
            tot += y.numel()
    acc, nll = ok / tot, nll_sum / tot

    n_params = count_params(embed) + count_params(model)
    print(f"[done] {tagstr} acc={acc:.4f} nll={nll:.4f}", flush=True)
    return {
        "task": task, "model": model_name, "memory_dim": capacity["memory_dim"],
        "heads": capacity["heads"], "seed": seed, "size": size,
        "device": device_str, "params": n_params, "acc": acc, "nll": nll,
    }


def _worker(args):
    task, model_name, seed, size, capacity, gpu_id = args
    device_str = f"cuda:{gpu_id}" if NUM_GPUS > 0 else "cpu"
    return run_single(task, model_name, seed, size, capacity, device_str)


def parse_args():
    p = argparse.ArgumentParser(description="Exterior memory ablation sweep")
    p.add_argument("--steps", type=int, default=BASE_CONFIG["steps"],
                    help=f"Training steps per run (default: {BASE_CONFIG['steps']})")
    p.add_argument("--seeds", type=str, default=",".join(str(s) for s in SEEDS),
                    help=f"Comma-separated seed list (default: {SEEDS})")
    p.add_argument("--out", type=str, default="results_full.csv",
                    help="Output CSV path (default: results_full.csv)")
    p.add_argument("--quick", action="store_true",
                    help="Fast smoke test: 1 seed, ~200 steps, reduced size sweep. "
                         "Overrides --steps/--seeds.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.quick:
        BASE_CONFIG["steps"] = 200
        BASE_CONFIG["warmup_steps"] = 20
        seeds = [0]
        recall_sweep = RECALL_G_SWEEP[:2]
        accum_sweep = ACCUM_LEN_SWEEP[:2]
        print("Running in --quick mode: 1 seed, 200 steps, reduced size sweep "
              "(results are NOT meaningful, just a smoke test).")
    else:
        BASE_CONFIG["steps"] = args.steps
        seeds = [int(s) for s in args.seeds.split(",")]
        recall_sweep = RECALL_G_SWEEP
        accum_sweep = ACCUM_LEN_SWEEP

    jobs = []
    for capacity in CAPACITY_CONFIGS:
        for model_name in MODEL_NAMES:
            for seed in seeds:
                for g in recall_sweep:
                    jobs.append(("recall", model_name, seed, g, capacity))
                for L in accum_sweep:
                    jobs.append(("accum", model_name, seed, L, capacity))

    print(f"Total runs: {len(jobs)}")
    n_workers = max(NUM_GPUS, 1)
    jobs_with_gpu = [(t, m, s, sz, cap, i % n_workers) for i, (t, m, s, sz, cap) in enumerate(jobs)]

    ex = ThreadPoolExecutor(max_workers=n_workers)
    results = list(ex.map(_worker, jobs_with_gpu))
    ex.shutdown(wait=True)

    out_path = args.out
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "model", "memory_dim", "heads",
                                                 "seed", "size", "device", "params", "acc", "nll"])
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"\nWrote {out_path}")

    print("\n" + "=" * 90)
    print(f"{'task':7s} {'model':16s} {'mem':4s} {'size':5s} {'acc_mean':9s} {'acc_std':8s} {'nll_mean':9s} {'nll_std':8s}")
    all_sizes = {"recall": recall_sweep, "accum": accum_sweep}
    for capacity in CAPACITY_CONFIGS:
        for task in ["recall", "accum"]:
            for model_name in MODEL_NAMES:
                for size in all_sizes[task]:
                    rows = [r for r in results if r["task"] == task and r["model"] == model_name
                            and r["size"] == size and r["memory_dim"] == capacity["memory_dim"]]
                    if not rows:
                        continue
                    accs = torch.tensor([r["acc"] for r in rows])
                    nlls = torch.tensor([r["nll"] for r in rows])
                    print(f"{task:7s} {model_name:16s} {capacity['memory_dim']:4d} {size:5d} "
                          f"{accs.mean():9.4f} {accs.std():8.4f} {nlls.mean():9.4f} {nlls.std():8.4f}")

    print("\nCheck does ExteriorMemory beat or match SymmetricMemory on accum")
    
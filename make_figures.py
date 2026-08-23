import csv
import statistics as st
from collections import defaultdict
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results_full.csv")))
for r in rows:
    r["acc"] = float(r["acc"])
    r["nll"] = float(r["nll"])
    r["size"] = int(r["size"])
    r["memory_dim"] = int(r["memory_dim"])

colors = {"MeanMLP": "#888888", "Attention": "#2b6cb0", "SymmetricMemory": "#2f855a", "ExteriorMemory": "#c53030"}
labels = {"MeanMLP": "MeanMLP", "Attention": "Attention", "SymmetricMemory": "Symmetric Memory", "ExteriorMemory": "Exterior Memory"}

def agg(task, model, mem):
    pts = defaultdict(list)
    for r in rows:
        if r["task"] == task and r["model"] == model and r["memory_dim"] == mem:
            pts[r["size"]].append((r["acc"], r["nll"]))
    sizes = sorted(pts)
    acc = [st.mean(a for a, n in pts[s]) for s in sizes]
    nll = [st.mean(n for a, n in pts[s]) for s in sizes]
    return sizes, acc, nll

# recall
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for m in colors:
    sizes, acc, nll = agg("recall", m, 16)
    ax[0].plot(sizes, acc, marker="o", label=labels[m], color=colors[m])
    ax[1].plot(sizes, nll, marker="o", label=labels[m], color=colors[m])
ax[0].set_xlabel("g"); ax[0].set_ylabel("Accuracy"); ax[0].set_title("Recall: accuracy"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[1].set_xlabel("g"); ax[1].set_ylabel("NLL"); ax[1].set_title("Recall: NLL"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig("fig_recall.pdf"); plt.close()

# aggregation
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for m in colors:
    sizes, acc, nll = agg("accum", m, 16)
    ax[0].plot(sizes, acc, marker="o", label=labels[m], color=colors[m])
    ax[1].plot(sizes, nll, marker="o", label=labels[m], color=colors[m])
ax[0].set_xlabel("sequence length"); ax[0].set_ylabel("Accuracy"); ax[0].set_title("Aggregation: accuracy"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[1].set_xlabel("sequence length"); ax[1].set_ylabel("NLL"); ax[1].set_title("Aggregation: NLL"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig("fig_accum.pdf"); plt.close()

# boundary: exterior minus symmetric, both tasks
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for mem, ls in [(16, "-"), (32, "--")]:
    sizes, acc_s, _ = agg("recall", "SymmetricMemory", mem)
    _, acc_e, _ = agg("recall", "ExteriorMemory", mem)
    ax[0].plot(sizes, [e - s for e, s in zip(acc_e, acc_s)], marker="o", linestyle=ls, color="#c53030", label=f"mem={mem}")
for mem, ls in [(16, "-"), (32, "--")]:
    sizes, acc_s, _ = agg("accum", "SymmetricMemory", mem)
    _, acc_e, _ = agg("accum", "ExteriorMemory", mem)
    ax[1].plot(sizes, [e - s for e, s in zip(acc_e, acc_s)], marker="s", linestyle=ls, color="#2f855a", label=f"mem={mem}")
ax[0].axhline(0, color="black", linewidth=0.8); ax[0].set_title("Recall gap"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[1].axhline(0, color="black", linewidth=0.8); ax[1].set_title("Aggregation gap"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig("fig_boundary.pdf"); plt.close()


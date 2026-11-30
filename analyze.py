"""Turn results.jsonl into plots + a summary table.

Usage: python analyze.py results/results.jsonl results/

Scaling efficiency is reported per strategy, relative to that strategy's own
smallest GPU count (DDP: 1 GPU, FSDP: 2 GPUs, HSDP: 8 GPUs), computed on
per-GPU throughput. Speedups compare strategies at the same GPU count.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
plots = os.path.join(out, "plots")
os.makedirs(plots, exist_ok=True)
rows = [json.loads(l) for l in open(src) if l.strip()]
rows = [r for r in rows if r.get("tag") != "check"]

latest = {}
for r in rows:
    latest[(r["model"], r["strategy"], r["gpus"], r["micro_bs"], r.get("tag", ""))] = r
rows = sorted(latest.values(), key=lambda r: (float(r["model"].rstrip("m")), r.get("tag", ""), r["strategy"], r["gpus"]))
main = [r for r in rows if r["status"] == "ok" and r.get("tag", "") == ""]

COL = {"ddp": "#56677A", "fsdp": "#C8471F", "hsdp": "#2E6E60"}
MK = {"ddp": "o", "fsdp": "s", "hsdp": "^"}
GPUS = [1, 2, 4, 8, 16]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def series(model, field):
    s = {}
    for r in main:
        if r["model"] == model:
            s.setdefault(r["strategy"], []).append((r["gpus"], r[field]))
    return {k: sorted(v) for k, v in s.items()}


def eff(r):
    own = [x for x in main if x["model"] == r["model"] and x["strategy"] == r["strategy"]]
    base = min(own, key=lambda x: x["gpus"])
    return r["tokens_per_s_per_gpu"] / base["tokens_per_s_per_gpu"] * 100, base["gpus"]


models = sorted({r["model"] for r in main}, key=lambda m: float(m.rstrip("m")))
for m in models:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for strat, pts in series(m, "tokens_per_s_per_gpu").items():
        axes[0].plot([p[0] for p in pts], [p[1] / 1e3 for p in pts], marker=MK[strat], color=COL[strat], lw=2, label=strat.upper())
    for strat, pts in series(m, "mfu").items():
        axes[1].plot([p[0] for p in pts], [p[1] * 100 for p in pts], marker=MK[strat], color=COL[strat], lw=2, label=strat.upper())
    for strat, pts in series(m, "peak_mem_GiB").items():
        axes[2].plot([p[0] for p in pts], [p[1] for p in pts], marker=MK[strat], color=COL[strat], lw=2, label=strat.upper())
    axes[0].set_title(f"GPT-2 {m.upper()}: per-GPU throughput"); axes[0].set_ylabel("thousand tokens/s per GPU")
    axes[1].set_title("MFU (vs 312 TFLOPS bf16 peak)"); axes[1].set_ylabel("%")
    axes[2].set_title("Peak memory per GPU"); axes[2].set_ylabel("GiB")
    axes[2].axhline(39.5, ls="--", color="#999", lw=1); axes[2].text(1.05, 37.5, "A100 40 GB limit", color="#777")
    for ax in axes:
        ax.set_xscale("log", base=2); ax.set_xticks(GPUS); ax.set_xticklabels(GPUS)
        ax.set_xlabel("GPUs"); ax.grid(alpha=.25); ax.legend(frameon=False)
        ax.axvline(5.66, color="#999", lw=1, ls=":")  # node boundary between 4 and 8
    fig.tight_layout(); fig.savefig(os.path.join(plots, f"scaling_{m}.png"), dpi=150); plt.close(fig)

# speedup vs DDP at 16 GPUs
fig, ax = plt.subplots(figsize=(8, 4.6))
w = 0.26
for i, strat in enumerate(["ddp", "fsdp", "hsdp"]):
    vals = []
    for m in models:
        d = next(r for r in main if r["model"] == m and r["strategy"] == "ddp" and r["gpus"] == 16)
        s = next((r for r in main if r["model"] == m and r["strategy"] == strat and r["gpus"] == 16), None)
        vals.append(s["tokens_per_s"] / d["tokens_per_s"] if s else 0)
    xs = [j + (i - 1) * w for j in range(len(models))]
    ax.bar(xs, vals, w, color=COL[strat], label=strat.upper())
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.01, f"{v:.2f}x", ha="center", fontsize=10)
ax.set_xticks(range(len(models))); ax.set_xticklabels([f"GPT-2 {m.upper()}" for m in models])
ax.set_ylabel("throughput vs DDP"); ax.set_ylim(0.8, 1.45); ax.set_title("Speedup over DDP on 16 GPUs (4 nodes)")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(plots, "speedup_16gpu.png"), dpi=150); plt.close(fig)

# summary table
hdr = ["model", "strategy", "gpus", "micro_bs", "tag", "status", "tokens_per_s", "tokens_per_s_per_gpu",
       "tflops_per_gpu", "mfu", "peak_mem_GiB", "nccl_share"]
lines = ["| " + " | ".join(hdr + ["scaling_eff (vs own smallest run)"]) + " |", "|" + "---|" * (len(hdr) + 1)]
for r in rows:
    e = ""
    if r["status"] == "ok" and r.get("tag", "") == "":
        v, g = eff(r)
        e = f"{v:.1f}% (vs {g} GPU)"
    lines.append("| " + " | ".join(str(r.get(h, "")) for h in hdr) + f" | {e} |")
open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\nWrote plots to {plots} and summary.md to {out}")

"""Download a slice of OpenWebText and tokenize it with GPT-2 BPE (tiktoken)
into memory-mapped uint16 binaries: train.bin and val.bin.

We only need enough tokens for throughput benchmarking (short timed runs),
so we take the first ~100k documents (~112M tokens).

Usage: python prepare_data.py --out $SCRATCH/owt --num_docs 100000
"""
import argparse
import os
import numpy as np
import tiktoken
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--num_docs", type=int, default=100_000)
p.add_argument("--num_proc", type=int, default=8)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

enc = tiktoken.get_encoding("gpt2")

ds = load_dataset("Skylion007/openwebtext", data_files="plain_text/train-00000-of-00080.parquet", split="train")
ds = ds.select(range(min(args.num_docs, len(ds))))
split = ds.train_test_split(test_size=0.005, seed=2357, shuffle=True)
split["val"] = split.pop("test")


def tok(ex):
    ids = enc.encode_ordinary(ex["text"])
    ids.append(enc.eot_token)
    return {"ids": ids, "len": len(ids)}


for name, d in split.items():
    d = d.map(tok, remove_columns=["text"], num_proc=args.num_proc, desc=f"tokenizing {name}")
    total = int(np.sum(d["len"], dtype=np.uint64))
    path = os.path.join(args.out, f"{name}.bin")
    arr = np.memmap(path, dtype=np.uint16, mode="w+", shape=(total,))
    idx = 0
    shards = 64
    for i in range(shards):
        batch = d.shard(num_shards=shards, index=i, contiguous=True).with_format("numpy")
        chunk = np.concatenate(batch["ids"])
        arr[idx: idx + len(chunk)] = chunk
        idx += len(chunk)
    arr.flush()
    print(f"{name}: {total:,} tokens -> {path}")

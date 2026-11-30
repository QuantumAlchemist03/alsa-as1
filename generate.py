"""ALSA - AS1 inference: sample text from a trained checkpoint.

Usage:
    python generate.py
    python generate.py --prompt "ROMEO:" --tokens 500 --temperature 0.8
"""
import argparse
import json
import os

import torch

from model import GPT, GPTConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="out")
    p.add_argument("--ckpt", default="ckpt.pt", help="ckpt.pt = best val loss, ckpt_last.pt = final step")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8, help="lower = safer, higher = wilder")
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(os.path.join(args.out_dir, args.ckpt), map_location=device)
    with open(os.path.join(args.out_dir, "vocab.json"), encoding="utf-8") as f:
        chars = json.load(f)
    stoi = {ch: i for i, ch in enumerate(chars)}

    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    if "step" in ckpt:
        print(f"[loaded {args.ckpt}: step {ckpt['step']}, val loss {ckpt['val_loss']:.3f}]")
    model.eval()

    unknown = [c for c in args.prompt if c not in stoi]
    if unknown:
        raise SystemExit(f"Prompt has characters the model never saw: {unknown}")
    idx = torch.tensor([[stoi[c] for c in args.prompt]], dtype=torch.long, device=device)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print("".join(chars[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()

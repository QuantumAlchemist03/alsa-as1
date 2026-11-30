"""ALSA - AS1 stage 1 training: character-level LM on a single text file.

Usage:
    python train.py                      # downloads Tiny Shakespeare and trains
    python train.py --data my_text.txt   # train on your own text
    python train.py --max_iters 500      # quick test run
"""
import argparse
import json
import os
import time
import urllib.request

import torch

from model import GPT, GPTConfig

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/input.txt")
    p.add_argument("--out_dir", default="out")
    p.add_argument("--preset", choices=["auto", *PRESETS], default="auto",
                   help="auto = 'gpu4gb' on CUDA, 'cpu' otherwise; explicit flags below override it")
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    for name, typ in [("max_iters", int), ("batch_size", int), ("block_size", int), ("n_layer", int),
                      ("n_head", int), ("n_embd", int), ("dropout", float), ("lr", float)]:
        p.add_argument(f"--{name}", type=typ, default=None)
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision on CUDA")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


# gpu4gb: sized for a 4 GB laptop GPU (e.g. RTX 2050). ~10.7M params; estimated peak ~1 GB with AMP
#         (not yet measured on the real card; the script prints peak memory at the end).
# cpu:    small enough to train in ~10 minutes on a 4-core CPU.
PRESETS = {
    "gpu4gb": dict(max_iters=5000, batch_size=32, block_size=256, n_layer=6, n_head=6, n_embd=384, dropout=0.2, lr=6e-4),
    "cpu": dict(max_iters=3000, batch_size=32, block_size=128, n_layer=4, n_head=4, n_embd=128, dropout=0.1, lr=1e-3),
}


def apply_preset(args, device):
    name = args.preset if args.preset != "auto" else ("gpu4gb" if device == "cuda" else "cpu")
    for k, v in PRESETS[name].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    return name


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"  # Apple Silicon Macs
    return "cpu"


def load_text(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print(f"Downloading Tiny Shakespeare to {path} ...")
        urllib.request.urlretrieve(DATA_URL, path)
    with open(path, encoding="utf-8") as f:
        return f.read()


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = pick_device()
    preset = apply_preset(args, device)
    # Mixed precision: bf16 on Ampere+ (the RTX 2050 is an Ampere chip), else fp16 with loss scaling.
    use_amp = device == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_ctx = lambda: torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp)
    print(f"Using device: {device} | preset: {preset} | amp: {amp_dtype if use_amp else 'off'}")

    # --- Tokenizer: every distinct character gets a number ---
    text = load_text(args.data)
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"{len(text):,} characters, vocabulary of {len(chars)}")

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([d[i : i + args.block_size] for i in ix])
        y = torch.stack([d[i + 1 : i + 1 + args.block_size] for i in ix])  # targets = next char
        return x.to(device), y.to(device)

    # --- Model ---
    cfg = GPTConfig(
        vocab_size=len(chars), block_size=args.block_size, n_layer=args.n_layer,
        n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    print(f"Model has {model.num_params() / 1e6:.2f}M parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_iters)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                with amp_ctx():
                    _, loss = model(*get_batch(split))
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(chars, f)

    def save(name, step, val_loss):
        torch.save(
            {"model": model.state_dict(), "config": cfg.__dict__, "step": step, "val_loss": val_loss},
            os.path.join(args.out_dir, name),
        )

    # --- Training loop ---
    t0 = time.time()
    best_val, best_step = float("inf"), None
    for it in range(args.max_iters + 1):
        if it % args.eval_interval == 0 or it == args.max_iters:
            losses = estimate_loss()
            is_best = losses["val"] < best_val
            print(
                f"step {it:5d} | train loss {losses['train']:.3f} | val loss {losses['val']:.3f} | "
                f"{time.time() - t0:.0f}s{'  *best' if is_best else ''}"
            )
            save("ckpt_last.pt", it, losses["val"])
            if is_best:
                best_val, best_step = losses["val"], it
                save("ckpt.pt", it, best_val)
        if it == args.max_iters:
            break
        x, y = get_batch("train")
        with amp_ctx():
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

    if device == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print(f"Best val loss {best_val:.3f} at step {best_step}, saved to {args.out_dir}/ckpt.pt (latest: ckpt_last.pt).")
    print("Try: python generate.py")


if __name__ == "__main__":
    main()

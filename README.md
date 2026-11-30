# ALSA - AS1

An open source language model built from scratch in PyTorch, starting tiny and scaled up in stages.
AS1 stage 1 is a character-level, GPT-2-style decoder-only transformer trained on Tiny Shakespeare.
See [ROADMAP.md](ROADMAP.md) for the path to a BPE-tokenized base model and a chat fine-tune.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                       # fetches Tiny Shakespeare (~1 MB) into data/, writes out/ckpt.pt
python generate.py --prompt "ROMEO:"
```

Device is picked automatically: CUDA, then MPS (Apple Silicon), then CPU. On Windows, install the CUDA build of PyTorch from pytorch.org rather than the default wheel, then check `python -c "import torch; print(torch.cuda.is_available())"`.

### Presets

| Preset | Picked when | Model | Batch x context | Notes |
|---|---|---|---|---|
| `gpu4gb` | CUDA available | 6 layers, 6 heads, 384 dim, ~10.7M params | 32 x 256 | bf16 autocast (fp16 + GradScaler if bf16 unsupported), TF32 on. Sized for a 4 GB RTX 2050 |
| `cpu` | no CUDA | 4 layers, 4 heads, 128 dim, ~0.82M params | 32 x 128 | fp32 |

Any explicit flag overrides the preset, e.g. `--batch_size 64` if you have VRAM headroom (the script prints peak GPU memory at the end), or `--batch_size 16` if you hit OOM. `--no_amp` turns mixed precision off.

## Architecture (`model.py`)

- Learned token + absolute position embeddings, dropout
- `n_layer` pre-LayerNorm blocks: causal multi-head self-attention via `F.scaled_dot_product_attention(is_causal=True)` (uses Flash/mem-efficient kernels where available), then a 4x GELU MLP; residual around each
- Final LayerNorm, LM head weight-tied to the token embedding
- N(0, 0.02) init; `generate()` does temperature + top-k sampling with a sliding `block_size` context

## Training (`train.py`)

- Char vocab built from the corpus (`sorted(set(text))`), saved to `out/vocab.json`; 90/10 train/val split
- Random contiguous windows per batch, AdamW (wd 0.1), cosine LR decay, grad clipping at 1.0
- Eval every `--eval_interval` steps. `out/ckpt.pt` is the checkpoint with the **best val loss** so far; `out/ckpt_last.pt` is the most recent one. Both hold `state_dict`, config, step and val loss
- `generate.py` loads the best checkpoint by default; use `--ckpt ckpt_last.pt` for the final one

- Mixed precision via `torch.autocast` on CUDA; peak GPU memory printed at the end

Main flags: `--preset`, `--data`, `--max_iters`, `--batch_size`, `--block_size`, `--n_layer`, `--n_head`, `--n_embd`, `--dropout`, `--lr`, `--no_amp`. Run `python train.py -h` for all.

## Measured so far

**RTX 2050 laptop (4 GB), `gpu4gb` preset, 5000 steps:** 671 s (~11 min), peak GPU memory 917 MiB, final train loss 1.025 / val loss 1.466.
The train/val gap means the 10.7M-param model is starting to memorise the 1 MB corpus, so more data (stage 2) helps more than a bigger model here.

Sample (`python generate.py --prompt "ROMEO:" --tokens 400`):

```
ROMEO:
That the dear broke mine honour off:
Come, dear Juliet by the loss to grant
The reservation of the heavens of majesty
Disproportion with the two bain of it fools,
The disgracious country in the vantage of war:
And stay to the sacrament of blood of thy sire,
Jove to a happy present power: I would have you done
To be right by the heaven of the gods.
Where is the court, time our deeds consent,
```

With the `cpu` preset on a 4-core CPU, 600 steps took 131 s and val loss went 4.23 to 2.26 (so the 3000-step default is about 11 minutes on that machine). Sample at that point:

```
ROMEO:
Men, tond:
Ou eneak t bocke befoncter ationg alat I anof bee
Thit omal se parees yis hemurt ount somenely
```

## Layout

| File | Purpose |
|---|---|
| `model.py` | `GPTConfig`, attention, MLP, block, `GPT` with `generate()` |
| `train.py` | Data loading, char tokenizer, training loop, checkpointing |
| `generate.py` | Load checkpoint + vocab, sample text |
| `ROADMAP.md` | Stages 1 to 5 |

## Credits

Architecture follows GPT-2; the stage 1 setup is inspired by Andrej Karpathy's nanoGPT. Tiny Shakespeare comes from his char-rnn repo.

## License

MIT, see [LICENSE](LICENSE).

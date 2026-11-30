# ALSA - AS1 roadmap

The plan is to start with something tiny that trains in minutes on a laptop, understand every line, and then grow it one step at a time. Each stage ends with something that works and can be published.

> Dev machine: MSI laptop, Intel Core i7, 16 GB RAM, RTX 2050 (4 GB VRAM), 1.5 TB storage.
> Numbers marked **(estimate)** are back-of-envelope and haven't been measured on that machine yet.

## How far the laptop goes

| Stage | On the RTX 2050? | Why |
|---|---|---|
| 1. Char GPT (~1M to 11M) | Yes, minutes | Uses well under the 4 GB of VRAM with AMP |
| 2. BPE + TinyStories (10M to 30M) | Yes, hours | Fits with AMP; stream tokens from a `np.memmap` on disk so 16 GB RAM isn't a limit |
| 3. Base model (~100M) | Borderline | Weights + AdamW state alone are ~1.6 GB, so it needs micro-batches of a few sequences plus gradient accumulation. A few billion tokens would take days to weeks on this card **(estimate)**; a rented A100/H100 does it in hours |
| 4. Chat fine-tune of the ~100M model | Yes | Fine-tuning needs far fewer tokens than pretraining |
| 5. 300M to 1B+ | No | Doesn't fit in 4 GB for training; needs cloud GPUs |

Practical tips for the 4 GB card: keep AMP on, prefer gradient accumulation over a bigger batch, close other GPU-heavy apps, keep the laptop plugged in and cool (laptop GPUs throttle when hot), and tokenize datasets once to `.bin` files on the 1.5 TB disk.

## Stage 1: Tiny character-level GPT (this repo, now)
- **What:** A ~1M to 11M parameter transformer, written from scratch in PyTorch, that predicts the next *character*. `gpu4gb` preset for the RTX 2050, `cpu` preset as fallback.
- **Data:** Tiny Shakespeare (~1 MB of public domain text).
- **Hardware:** The RTX 2050, roughly 10 to 20 minutes for the default 5000 steps **(estimate)**.
- **Cost:** Free.
- **Done when:** It generates text that "looks like" Shakespeare: real-ish words, line breaks, character names.

## Stage 2: Real tokenizer + bigger data
- Swap characters for a **BPE tokenizer** (like GPT-2's, via `tiktoken`, or train your own).
- Train on a bigger public dataset, e.g. **TinyStories** (simple children's stories, ideal for small models) or a slice of **FineWeb-Edu**.
- Model: ~10M to 30M parameters.
- Add: validation tracking, checkpoints you can resume, a config file per experiment.
- **Hardware:** The RTX 2050 laptop (free Colab/Kaggle GPUs as backup). **Cost:** free.
- **Done when:** It writes short coherent stories.

## Stage 3: A proper small base model (~100M parameters)
- Modern architecture upgrades: RoPE positions, RMSNorm, SwiGLU, gradient accumulation, resumable training.
- Data: a few billion tokens of FineWeb-Edu.
- **Hardware:** Prototype and debug on the laptop at small scale, then do the full run on a rented A100/H100 for several hours. **Cost (estimate):** roughly $20 to $100.
- Add evaluation benchmarks (HellaSwag etc.) so progress is measurable.
- **Publish:** first release of weights on **Hugging Face** + code on GitHub.

## Stage 4: Make it a chat assistant
- **Supervised fine-tuning (SFT)** on open instruction/chat datasets so it answers questions instead of just continuing text.
- Optionally preference tuning (DPO) later.
- Add a simple chat UI (command line first, then a web page).

## Stage 5: Scale up (300M to 1B+ parameters)
- Multi-GPU training, more data, longer context.
- Community contributions: issues, PRs, a model card, a CONTRIBUTING guide.
- **Cost:** hundreds of dollars and up, so this stage depends on budget or sponsorship.

## Ongoing, every stage
- Keep the code small and readable (a learning project people can follow).
- Write down every experiment: settings, loss, sample outputs.
- License: code under **MIT** (or Apache-2.0); check each dataset's license before publishing weights.

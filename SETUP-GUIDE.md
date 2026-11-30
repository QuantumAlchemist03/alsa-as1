# ALSA - AS1: run it on your laptop and put it on GitHub

Written for Windows on the MSI laptop (RTX 2050). Commands go in **PowerShell**.

## Part 1: Run it locally

### 1. Install the tools (one time)
- **Python 3.12**: https://www.python.org/downloads/ (tick "Add python.exe to PATH" in the installer).
- **Git**: https://git-scm.com/download/win (defaults are fine; it includes Git Credential Manager for GitHub sign-in).
- **NVIDIA driver**: update it through the NVIDIA App / GeForce Experience. You don't need to install the CUDA Toolkit separately, because PyTorch brings its own.

Check in a new PowerShell window:
```powershell
python --version
git --version
nvidia-smi          # should list "NVIDIA GeForce RTX 2050"
```

### 2. Get the code
Download these files from the project's Library (folder `alsa-as1`) into a new folder, e.g. `D:\Doc\Projects\alsa-as1`:
`model.py`, `train.py`, `generate.py`, `README.md`, `ROADMAP.md`, `LICENSE`, `requirements.txt`, `.gitignore`

> `.gitignore` starts with a dot, so Windows may hide it. If it doesn't download, create it in the folder with these lines:
> `__pycache__/`, `*.pyc`, `.venv/`, `venv/`, `data/`, `out/` (one per line)

### 3. Create a virtual environment and install PyTorch with CUDA
```powershell
cd D:\Doc\Projects\alsa-as1
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If PowerShell says scripts are disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

Install the **CUDA** build of PyTorch. Get the exact command from https://pytorch.org/get-started/locally/ (Stable, Windows, Pip, Python, latest CUDA). It looks like `pip install torch --index-url https://download.pytorch.org/whl/cuXXX`. Then:
```powershell
pip install numpy
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
You want `True` and `NVIDIA GeForce RTX 2050`. If it says `False`, you installed the CPU wheel: `pip uninstall torch` and use the pytorch.org command.

### 4. Train
```powershell
python train.py
```
It downloads Tiny Shakespeare, picks the `gpu4gb` preset, and prints loss every 250 steps. It ends with `Peak GPU memory: ... MiB`. **Send that line and the last loss line back in the thread** so the preset can be tuned.

Useful variants:
```powershell
python train.py --max_iters 300            # quick smoke test
python train.py --batch_size 16            # if you hit "CUDA out of memory"
python train.py --data my_text.txt         # train on your own text
```

### 5. Generate
```powershell
python generate.py --prompt "ROMEO:" --tokens 500
python generate.py --temperature 1.0 --top_k 0   # wilder output
```

Next time, you only need `cd D:\Doc\Projects\alsa-as1` and `.\.venv\Scripts\Activate.ps1`.

## Part 2: Put it on GitHub

### 1. Create the empty repo
On https://github.com/new: name it `alsa-as1`, set it to **Public**, and **don't** add a README, .gitignore or license (you already have them). Click Create.

### 2. Push from your laptop
```powershell
cd D:\Doc\Projects\alsa-as1
git config --global user.name "Your Name"
git config --global user.email "you@example.com"    # or your GitHub noreply address

git init -b main
git add .
git status            # check that .venv, data and out are NOT listed
git commit -m "ALSA - AS1 stage 1: char-level GPT with RTX 2050 preset"
git remote add origin https://github.com/QuantumAlchemist03/alsa-as1.git
git push -u origin main
```
The first push opens a browser window to sign in to GitHub. After that, pushes just work.

### 3. Make it look good on GitHub
- On the repo page, click the gear next to **About**, add a one-line description and topics like `llm`, `transformer`, `pytorch`, `gpt`, `from-scratch`.
- After each training run, add your loss numbers and a sample output to the README, then push:
```powershell
git add README.md
git commit -m "Add RTX 2050 training results"
git push
```

## Using it for applications
A public repo with a clear README, real training results and a roadmap is a strong portfolio piece. Keep a short log of each experiment (settings, loss, sample text) and commit often, because a steady commit history shows sustained work.

# Run Greybrick on another computer

This page is for a person who helps with GPU time. You need a PC with an NVIDIA GPU (8 GB of GPU memory or more), Git and Python 3.12 or newer. The run downloads about 500 MB and writes about 2 GB.

You do not need Unity, Xcode, the ASTC encoder or NVIDIA's RTXNTC SDK.

## What the run does

1. **Parity** (about 15 minutes on an RTX 4080). It compresses one material (Tiles101) two times, and compares the result with the same runs on the PC of this repository. This shows if your GPU gives the same result, and how fast it is.
2. **Reproduction** (about 55 minutes). It compresses five materials of the published test and compares each with the published records.
3. **Screening: mip level 4** (about 65 minutes). Eight changes to the recipe that can make the small mip levels better, on two materials.
4. **Screening: speed** (about 30 minutes). Nine ways to make the compression shorter, on the same two materials.
5. **More seeds** (about 3 hours 20 minutes). Steps 3 and 4 again with two other random seeds, so that a small difference can be told from chance.

In all: 114 runs, about 6 hours on an RTX 4080. The steps run in this order, and every complete run is kept. If you have less time, stop when you want: steps 1 and 2 alone are already useful.

## Set up (one time, about 15 minutes)

Windows, in PowerShell:

```
git clone https://github.com/HenryBao912/greybrick.git
cd greybrick
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install numpy==2.5.4 pillow==13.0.0
python experiments/p27_friend.py check
```

Linux:

```
git clone https://github.com/HenryBao912/greybrick.git
cd greybrick
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install numpy==2.5.4 pillow==13.0.0
python experiments/p27_friend.py check
```

The last command must end with the word `ready`. If it says that torch does not see a CUDA GPU, the `pip install torch` line did not get the CUDA build. Use the install command that pytorch.org gives for your system, with the newest CUDA version it offers.

If PowerShell refuses to run `Activate.ps1`, use `cmd` and type `.venv\Scripts\activate.bat`.

## Run

```
python experiments/p27_friend.py
```

- Close games and other programs that use the GPU. They make the run slower.
- You can stop the run with Ctrl+C at any time. Start the same command again, and it continues with the first run that is not complete.
- On Windows the script asks the system not to sleep while it runs. On Linux, keep the computer awake yourself.
- To see where it is: `python experiments/p27_friend.py plan` in a second window.

At the end the script prints a comparison. Each run says `reproduced` or `NOT reproduced`. Both answers are useful. Do not run a step again to get a better answer.

## Send back

Two small text files:

- `results/runs_friend.jsonl`
- `results/logs/p27_friend.log`

They hold the numbers of the runs, the name of your GPU and the version of PyTorch. They hold no user name, no folder of your computer and no account.

## If you started with an earlier version of this page

The first version of the script had steps 1 and 2 only. To get the others: stop the script with Ctrl+C (the run in progress is lost, the complete ones are kept), then

```
git pull
python experiments/p27_friend.py
```

The script skips every run that has its record and goes on with the rest.

## If something fails

Send the last 30 lines of `results/logs/p27_friend.log`. A failed step does not stop the others: the script goes on with the next run and lists the failed ones at the end.

[Back to the README](../README.md)

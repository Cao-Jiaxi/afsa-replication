# Attention Factors for Statistical Arbitrage: a replication

Jiaxi (Jesse) Cao. AMS 520 *Machine Learning in Quantitative Finance*, Stony Brook University, Fall 2026 (Prof. Paweł Polak).

**Authorship.** All the material in this repository is the work of Jiaxi (Jesse) Cao: the code, the data pipeline, the analyses, the results, the notebook and the slides. Ander Ibarrondo, the original project partner, has dropped the class and did not contribute to this repository. Thanks to him for our discussions, and for a first version of the data, which the WRDS rebuild here reproduces and replaces.

We replicate Epstein, Wang, Choi and Pelger, *Attention Factors for Statistical Arbitrage* (ICAIF '25): attention-based factors learned from 39 firm characteristics, a LongConv network trading the residuals, and all of it trained jointly on the net Sharpe ratio. The target is the Attention + LongConv rows of the paper's Table 2 (out of sample 1998–2021), and the extension is 2022–2025.

- **Data and results:** this [Google Drive folder](https://drive.google.com/drive/folders/1ACrrd_qcRoTwAqAIdqOsisCD1Mk8zoPV?usp=sharing) holds everything needed to reproduce our results (about 16 GB; see *Reproducing our results* below).
- **Report:** [report.ipynb](report.ipynb), the interactive report. It explains the project and recomputes the headline results from the stored runs in about a minute on a CPU.

## Slides

- [Phase I presentation](slides/Phase1/main.pdf), with its [source](slides/Phase1/) (report, speech text and speaker notes as LaTeX).
- [Final report presentation](slides/FinalReport/main.pdf), with its [source](slides/FinalReport/). It is a work in progress.

## Where we stand

- **Data.** Everything is rebuilt from our own WRDS downloads (CRSP and Compustat).
    - The universe is the monthly 500 largest NYSE/AMEX/NASDAQ securities. It equals Ander's original build on every stock-month of 1990–2025.
    - 33 of the 35 monthly characteristics equal the Chen-Pelger-Zhu panel in 98.7–100% of stock-months. The other two (Resid_Var, Beta) agree in rank.
    - Missing characteristics are left at rank 0, not carried forward.
- **Model.** The paper's model as specified, with each choice the paper leaves open documented in [CLAUDE.md §7](CLAUDE.md).
- **Results** at K = 30, as net Sharpe ratios on 1998–2021 after the paper's costs (the paper: 2.28).
    - Before costs we are close to the paper (gross SR 3.7 against 3.97). After costs our model is well below it (1.31 on dataset D, defined in the table below), because it trades more.
    - Averaging the seeds' portfolio weights and adding a no-trade band lifts this to 2.09 when the training setting and the band width are chosen on 1996–1997, as the paper chooses its hyperparameters, and to 1.93 when they are re-chosen each January from the years before. It reaches the paper's 2.28 only with the setting and band that turn out best on 1998–2021 itself, which no one could have picked in advance ([SCAN_BUFFER_GRID.md](analysis/gap/SCAN_BUFFER_GRID.md)). These are deployment layers, not Table 2 rows.
    - Before costs, the gap to the paper is in 2001–2006. Rebuilt year by year from its Figure 2, the paper earned 14–19% a year at 1–2% volatility until about 2006, while our edge broke in spring 2001. After costs it depends on how the paper's cost was spread over the years, which the paper does not report: with the same cost every year the paper leads our best result in hindsight only in 1998–2005; with a cost proportional to each year's return, only in 2006–2013 ([PAPER_BY_YEAR.md](analysis/gap/PAPER_BY_YEAR.md)).
    - In 2022–2025 the model loses money after costs (−0.34). The ensemble with the band nets +0.13, but only thanks to the hedge's short positions in stocks too new to have a signal, three of which collapsed. With those positions set aside it nets −0.37, and none of the fixes we tried lifts it above zero ([EXTENSION.md](analysis/gap/EXTENSION.md)).
    - We tested designs from the course's reinforcement-learning lecture: a learned trading rule and two richer versions of it, attention across stocks, and pessimism where the seeds disagree. Each decision rule was written down before its test ran. All came out inconclusive or not kept except one: on fresh runs, the richest trading rule (SM) beat D's model with a band added after training on 1996–1997. SM is reported below as a deployment variant ([analysis/rl/](analysis/rl/)).
    - Our reference specification is dataset D (buffered list, rebuilt history) with the paper's training cost of 5 bp, λ_ridge = 1e-4 (the paper leaves it open), 30 epochs and λ_Var = 100 (Table 4). The scans report the other choices beside it.

K = 30, net Sharpe ratio, annualized, at the paper's costs (5 bp per unit of turnover, 1 bp per unit short). "Model" is the average over 3 seeds, which is what the paper's tables report. "Ensemble" averages the 3 seeds' portfolio weights. All runs use one setting: ridge 1e-4, trained at 5 bp, 30 epochs.

| Dataset | Model, 1998–2021 | Ensemble, 1998–2021 | Model, 2022–2025 | Ensemble, 2022–2025 |
| --- | --- | --- | --- | --- |
| A: top 500, 30-day wait for new members | 1.18 | 1.56 | −0.39 | −0.23 |
| B: top 500, rebuilt history for new members | 1.23 | 1.62 | −0.33 | −0.15 |
| C: buffered list (top 500 + incumbents to rank 600), 30-day wait | 1.22 | 1.61 | −0.42 | −0.28 |
| D: buffered list, rebuilt history | 1.31 | 1.70 | −0.34 | −0.18 |
| Paper, Table 2 | 2.28 | – | – | – |

Sources: [analysis/gap/DATASETS.md](analysis/gap/DATASETS.md) for this table; [analysis/gap/RESULTS.md](analysis/gap/RESULTS.md) for every run; [analysis/gap/REPORT.md](analysis/gap/REPORT.md) for why we differ from the paper; the scans in `analysis/gap/SCAN*.md`.

**A deployment variant, not a Table 2 row.** It is dataset D's model trained with a learned trading rule, from the course's reinforcement-learning material, traded as a seed ensemble. The rule sets each stock's no-trade band and trading speed every day from the stock's history, its position and the day's market. It trades 35–45% less than the plain ensemble with a fixed band added after training. Net Sharpe ratio, same costs, 1998–2021 unless the column says otherwise:

| K | Paper, Table 2 (model) | D model | D ensemble + band after | Learned rule (SM), ensemble, 1998–2021 | Learned rule (SM), ensemble, 2022–2025 |
| --- | --- | --- | --- | --- | --- |
| 8 | 1.94 | 1.52 | 2.13 | 1.95 | −0.67 |
| 30 (6 seeds) | 2.28 | 1.32 | 2.22 | 2.61 | −0.50 |
| 100 | 2.19 | 0.77 | 1.83 | 2.09 | −0.73 |

It beats the fixed band on 1998–2021 at K = 30 and 100, mostly in 1998–2005, and trails it in 2022–2025 at every K (D ensemble + band after: −0.50, +0.08, +0.36). An ensemble with a trading rule is not the paper's object, whose rows are seed-averaged models. See [analysis/rl/DEPLOYMENT.md](analysis/rl/DEPLOYMENT.md).

## Repository

| Path | What it holds |
| --- | --- |
| `report.ipynb` | The interactive report: the project explained, and the headline results recomputed from the stored runs |
| `afsa/` | The code. Each module opens with a docstring saying what it does |
| `tests/` | Unit tests (synthetic data; tests that need the data files are skipped without them). `tests/hardware/` has GPU timing tests |
| `analysis/gap/` | Scripts and reports on the gap to the paper, the hyperparameter scans and the dataset comparison |
| `analysis/characteristics/` | How each of the 39 characteristics is built from WRDS, and how it matches the Chen-Pelger-Zhu panel |
| `analysis/rl/` | The course's reinforcement-learning lecture condensed, how it applies to AFSA, and pre-registered tests of the designs built from it: a learned trading rule and its views of the book and the market, cross-stock attention, pessimism; the deployment variant |
| `slides/` | The Phase I and final presentations (Beamer, pdfLaTeX) |
| `CLAUDE.md` | The project guide: data, model, every open decision with its reason, status, all results and open questions. It also serves as instructions for the coding assistant |
| `NOTES.md` | Details behind the guide |

**No data is in this repository.** The data come from CRSP and Compustat under Stony Brook's WRDS licence. They are in the [Google Drive folder](https://drive.google.com/drive/folders/1ACrrd_qcRoTwAqAIdqOsisCD1Mk8zoPV?usp=sharing) above, with the training results; please keep the link within the course. No password or key is in the repository: the WRDS login stays in your own Postgres password file (step 6).

## Reproducing our results

There are four levels. The first three take minutes and need no WRDS access; only steps 5 and 6 need a GPU.

| Level | What it reproduces | Needs | Time |
| --- | --- | --- | --- |
| Steps 1–3 | The code runs: 253 unit tests | the repository | a few minutes |
| Step 4 | The notebook: every headline number and the figure | `results/` from the Drive | about a minute, CPU |
| Step 5 | Every report under `analysis/` and the slides' figures, from the stored models | `Data/` and `results/` from the Drive, an NVIDIA GPU | minutes for one report, a few hours for all |
| Step 6 | Everything from scratch: the WRDS downloads, the data, all training | a WRDS account, an NVIDIA GPU | many hours of GPU |

### 1. Environment

Python 3.13. Training and replaying models need an NVIDIA GPU (an RTX 50-series card needs a CUDA 12.8+ build of PyTorch, as below). The notebook and the reports run on a CPU.

Windows (PowerShell):

```
git clone https://github.com/Cao-Jiaxi/afsa-replication.git
cd afsa-replication
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux or macOS: the same with `python3.13 -m venv .venv` and `.venv/bin/python`. On a machine without an NVIDIA GPU (macOS), install PyTorch with `pip install torch==2.11.0`, without the index URL; that is enough for steps 2–4.

Below, `python` means the environment's interpreter (`.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere). Run every command from the repository root.

### 2. Data and results from the Google Drive folder

The [Drive folder](https://drive.google.com/drive/folders/1ACrrd_qcRoTwAqAIdqOsisCD1Mk8zoPV?usp=sharing) is a snapshot of the project on 2026-11-16 with the data and results that GitHub leaves out. Copy these three items into the repository, at the same paths:

| From the Drive folder | Holds | Size | Needed for |
| --- | --- | --- | --- |
| `results/` | Every training run: its `config.json`; per seed and test year the daily results (`.npz`) and the trained model (`.pt`); `scan_paths.parquet`, the daily paths of each seed and of the seed ensemble through 9 band widths | 4.3 GB | steps 4 and 5 |
| `analysis/gap/paper_fig2.csv` | Our digitization of the paper's Figure 2 (`analysis/gap/fig2_digitize.py` rebuilds it from the paper's PDF) | 0.5 MB | steps 4 and 5 |
| `Data/` | The WRDS downloads (`Data/WRDS/raw/`), the monthly lists and characteristics, and the model-ready arrays (`Data/TrainingData/`) | 11.9 GB | step 5 |

The Drive's copy of the code is older than GitHub's: use GitHub's.

### 3. Tests

```
python -m pytest tests -q
```

On a fresh clone without `Data/`, 217 pass and 36 that need the data files are skipped (about a minute). With `Data/` in place most of those run too; the few that need files the Drive leaves out (Ander's source files, the Chen-Pelger-Zhu CSV files) stay skipped.

### 4. The notebook

```
python -m jupyter lab report.ipynb                                                   # read and run it interactively, or
python -m jupyter nbconvert --to notebook --execute --inplace report.ipynb           # rerun it in place
```

It recomputes the headline results from `results/`: the model against the paper's Table 2, the four datasets, the seed ensemble with the no-trade band under each selection rule, the after-cost comparison with the paper's Figure 2, and 2022–2025 by year. Each table shows the documented value next to the recomputed one. Set `AFSA_RESULTS` to read `results/` from another folder.

### 5. The reports, from the stored models

The Drive leaves out the daily weight files (`<year>_w.npz`, 13 GB). Most reports need them. Replay them from the saved models (nothing is retrained; about 10 s a run on a GPU), then run the report's script on a CPU:

```
python analysis/gap/reeval_weights.py results/runs/<run> [results/runs/<run> ...]   # one or more run folders
python analysis/gap/scan.py weights <the same flags as the report's scan.py train>    # or all the runs of a scan at once
```

| Result | Report | Script (after the weights) |
| --- | --- | --- |
| The four datasets (table above) | [DATASETS.md](analysis/gap/DATASETS.md) | `analysis/gap/datasets.py --K 30` |
| Seed ensemble and band under each selection rule, K = 8 and 30 | [SCAN_BUFFER_GRID.md](analysis/gap/SCAN_BUFFER_GRID.md) | `analysis/gap/selection.py --K 8 30 --only <the 28 settings> --set universe=wrds_broad_buffer600 fill=none entry_rule=history --baseline 5/1e-4/30 --out analysis/gap/SCAN_BUFFER_GRID.md` |
| The scan on D at every K; the K = 100 block | [SCAN_BUFFER.md](analysis/gap/SCAN_BUFFER.md), [SCAN_BUFFER_BLOCK.md](analysis/gap/SCAN_BUFFER_BLOCK.md), [PILOT_BUFFER.md](analysis/gap/PILOT_BUFFER.md) | [REPORT.md §8](analysis/gap/REPORT.md) |
| The paper by year; Figure 2 after costs (the slides' figures) | [PAPER_BY_YEAR.md](analysis/gap/PAPER_BY_YEAR.md) | `analysis/gap/paper_by_year.py`; `analysis/gap/fig2_ours.py --deck` |
| 2022–2025: why it is worse, and the trials | [EXTENSION.md](analysis/gap/EXTENSION.md) | `analysis/gap/extension.py report <trial> --by-year --ex-nosignal` (`--list`: the trials) |
| λ_Var; look-back rules for walk-forward | [LAMBDA_VAR.md](analysis/gap/LAMBDA_VAR.md), [LOOKBACK.md](analysis/gap/LOOKBACK.md) | `analysis/gap/lambda_var.py`; `analysis/gap/lookback.py` |
| Every other run | [RESULTS.md](analysis/gap/RESULTS.md) | `analysis/gap/results.py` |

The 28 settings of the scan on D, as training cost in bp / ridge / epochs:

```
2.5/1e-5/30 2.5/3e-5/30 2.5/1e-4/30 2.5/3e-4/30 2.5/1e-3/30 5/1e-5/30 5/3e-5/30 5/1e-4/30 5/3e-4/30 5/1e-3/30
7.5/1e-5/30 7.5/3e-5/30 7.5/1e-4/30 7.5/3e-4/30 7.5/1e-3/30 10/1e-5/30 10/3e-5/30 10/1e-4/30 10/3e-4/30 10/1e-3/30
2.5/1e-4/20 5/1e-4/20 7.5/1e-4/20 10/1e-4/20 2.5/1e-4/50 5/1e-4/50 7.5/1e-4/50 10/1e-4/50
```

Two exceptions keep arrays that only training writes (`--save-weights`):
- the band trained inside the model ([BAND_TRAINED.md](analysis/gap/BAND_TRAINED.md));
- the designs from the reinforcement-learning lecture ([analysis/rl/](analysis/rl/)).

To rescore those, retrain with the commands in their documents (minutes to an hour of GPU each). [CLAUDE.md §3](CLAUDE.md) lists every script with its output and what it needs. The final slides compile with `pdflatex main.tex`, run twice in `slides/FinalReport/`.

### 6. From scratch

With a WRDS account (Stony Brook's subscription), rebuild the data. Each step's time is on an RTX 5080 and an i7-12700KF:

```
python -m afsa.wrds_db setup              # once: stores your WRDS login in your Postgres password file (never in the repo)
python -m afsa.wrds_universe download     # CRSP monthly file and delistings (~1 min)
python -m afsa.wrds_universe build        # the monthly top-500 lists
python -m afsa.wrds_data download         # daily CRSP, Compustat, links, Fama-French (~2 min)
python -m afsa.chars_market build         # 13 monthly market characteristics
python -m afsa.chars_accounting build     # 22 accounting characteristics
python -m afsa.build_wrds                 # model-ready arrays (dataset A; ~1 min)
python -m afsa.build_history              # month blocks for rebuilt history (dataset B; ~1 min)
python -m afsa.wrds_universe buffer       # the buffered list; then build_wrds and build_history with --universe wrds_broad_buffer600 (C, D)
```

Then train. One rolling run (8-year windows retrained every year, test years 1998–2025, 3 seeds) takes a few minutes:

```
python -m afsa.run --universe wrds_broad_buffer600 --fill none --entry_rule history --ridge 1e-4 --K 30 --first-year 1998 --last-year 2025 --save-weights
```

Every report's training commands, with their times, are in [REPORT.md §8](analysis/gap/REPORT.md) and the report's own document; then follow step 5. Run one training job at a time. `python -m afsa.run --help` lists every option. Results go to `results/runs/<configuration>/`, with the configuration saved next to them.

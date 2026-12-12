# CSE 258 Assignment 2

Group project for CSE 258 (Recommender Systems & Web Mining), Fall 2026.

**Tasks:** game recommendation on Steam, from implicit feedback (ownership + playtime) in the
Steam v1 Australian users data.

- **A (main, ranking):** given a user's library, rank 100 candidates so the held-out game they
  **played for at least 2 hours** comes first. The other 99 are popularity-weighted games they
  don't own. Hit@10, NDCG@10, MRR, with bootstrap confidence intervals.
- **B (engagement):** given that a user owns a game, predict how long they play it, as
  log(1 + minutes). MSE, MAE, and within-user Spearman.

## Results

Full data, test split, 95% intervals:

- **Task A:** BPR puts the played game in the top 10 for **65.8%** of users vs 49.8% for item
  kNN (+0.160 Hit@10 [+0.155, +0.165]).
- **Task B:** a latent factor model cuts MSE on log playtime from 5.062 to **4.680** vs a bias
  model, and orders each user's games better (within-user Spearman +0.032 [+0.029, +0.034]).

Reports: [`results/reports/`](results/reports/index.html), every notebook run on a fresh
kernel and exported with its outputs. Rebuild them with `make reports`. Headline numbers are
in [`results/metrics.json`](results/metrics.json), and the tables and figures behind them are
in [`results/tables/`](results/tables/) and [`results/figures/`](results/figures/).

Why these tasks, the protocol, and how we got here: [`docs/plan.md`](docs/plan.md). Metric
definitions: [`docs/formulas.md`](docs/formulas.md). Who did what:
[`docs/tasking.md`](docs/tasking.md).

Deliverables (the full spec is in [`docs/`](docs/)):

1. `workbook.html`: the notebook, exported with outputs. Graders read it without running it.
2. `video_url.txt`: a link to a ~20-minute presentation (Google Drive mp4 or YouTube).
3. Peer grading report, due about a week after submission.

The presentation and notebook are graded together on five sections: **predictive task,
exploratory analysis, modeling, evaluation, related work** (5 marks each, plus 4 for peer
grading). The notebook follows that order.

---

## Quick start

### GitHub Codespaces (recommended)

**Code → Codespaces → Create codespace on main.** On creation the devcontainer runs
`uv sync --locked && make setup`, which downloads the Steam data and builds the prepped
cache, so `load_prepped(get_config())` works as soon as it opens.

### Local devcontainer

Open the repo in VS Code and choose **Dev Containers: Reopen in Container**. The setup is
the same as Codespaces.

**GPU (optional, NVIDIA hosts only).** Pick **CSE 258 A2 (GPU)** when VS Code asks which
configuration to use. To switch from the default one, choose **Reopen Folder Locally**, then
**Reopen in Container**. It installs the `gpu` extra (`uv sync --locked --extra gpu`) and
sets `A2_MODELS__BPR__USE_GPU=true`, so BPR trains on the GPU (~12× faster on the 10%
sample). Everything else runs on CPU as usual. Check it with
`uv run python -c "import implicit.gpu; print(implicit.gpu.HAS_CUDA)"`, which should print
`True`. `rmm-cu13` is pinned to 26.04 because `implicit` 0.7.3's GPU build only loads with
26.02–26.04, so re-test before changing either pin. It requires an NVIDIA driver that
supports CUDA 13, and the NVIDIA Container Toolkit (or Docker Desktop's WSL2 GPU support).

The GPU container also sets `A2_SAMPLE__USER_FRAC=1.0`. It is the **full-data training
environment** (`make results`, `make final`), not for exploration. The tuning notebooks
expect the 10% sample, and `task_a_play`'s user kNN doesn't fit in memory on the full data.

### Without a container

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make setup
```

Select the `.venv` interpreter as the notebook kernel.

---

## Common commands

Everything goes through `make`. `prep` reruns only when code in `src/`, `config.toml`, or the
downloaded data changes.

| Command          | What it does                                                        |
| ---------------- | ------------------------------------------------------------------- |
| `make setup`     | `data` + `prep`: everything a fresh environment needs               |
| `make data`      | Download the dataset named in `config.toml` into `data/`            |
| `make prep`      | Sample users, split, build candidate tables → `artifacts/steam/<tag>/` |
| `make train`     | Fit each task's models (`TASK_MODELS`) → `artifacts/steam/<tag>/models/<task>/` |
| `make eval`      | Score them on validation → `results/metrics.json`, `results/tables/` |
| `make figures`   | Data summaries + results charts → `results/tables/`, `results/figures/` |
| `make results`   | `prep` + `train` + `eval` + `figures`                               |
| `make final`     | Also score the test split. Run once, when models are frozen (done)  |
| `make diff`      | Metrics now vs the latest snapshot in `artifacts/history/`          |
| `make reports`   | Run each notebook on a fresh kernel → `results/reports/<name>.html` + `index.html` |
| `make workbook`  | Execute the workbook from the committed `results/` → `submit/workbook.html` (no data needed) |
| `make check`     | Run the autograder's checks, including the video download           |
| `make submit`    | `workbook` + `check` (no retraining: `results/` is already final)   |
| `make lint`      | Ruff lint and format check                                          |
| `make fmt`       | Auto-fix lint and formatting                                        |
| `make test`      | Run tests                                                           |
| `make clean`     | Delete `artifacts/` (keeps `history/`) and generated HTML           |
| `make clean-all` | Also delete the committed results and snapshots                     |

Force a rerun with `make -B prep`.

The CLI can also be called directly:

```bash
uv run assignment-2 --help
uv run assignment-2 models                     # list registered models
uv run assignment-2 train                      # task A's models (bpr, item_knn_rank)
uv run assignment-2 train --task engagement    # task B's models (lfm, bias_eng)
uv run assignment-2 train --model bpr          # one model (repeatable)
uv run assignment-2 eval --split test          # score test (once!) -> results/
uv run assignment-2 prep --seed 1              # any setting can be overridden per run
```

---

## Repository layout

```
.
├── .devcontainer/            # Codespaces / devcontainer config (gpu/: optional CUDA variant)
├── config.toml               # the group's settings: dataset, sample, split, evaluation, models
├── data/                     # raw datasets (gitignored, fetched by scripts/get_data)
├── artifacts/                # regenerable (gitignored): prepped cache, models, row-level
│                             #   tables (tables/), metric snapshots (history/)
├── results/                  # committed outputs of the full-data run (see "Results data")
│   ├── reports/              #   notebooks exported to HTML, with index.html
│   ├── tables/               #   small aggregate CSVs
│   ├── figures/              #   PNGs used by the workbook and slides
│   └── metrics.json
├── docs/                     # assignment spec, plan.md, formulas.md, tasking.md, notes.md
├── notebooks/
│   ├── workbook.ipynb            # the submission: one section per rubric item; reads results/ only
│   ├── eda.ipynb                 # exploratory analysis feeding the EDA section
│   ├── explore_play.ipynb        # task A: threshold choice and baselines
│   ├── explore_engagement.ipynb  # task B: holdout checks, metric coverage, baselines
│   ├── task_a_play.ipynb         # task A models: kNN baselines, BPR tuning, positives ablation
│   ├── task_b_engagement.ipynb   # task B models: bias model, LFM tuning, error analysis
│   └── scratch/<name>/           # personal exploration; never imported from
├── scripts/
│   ├── get_data/             # dataset registry + downloader
│   └── check_submission/     # the spec's autograder checks
├── src/assignment_2/
│   ├── cli.py                # subcommands: prep, train, eval, figures, models
│   └── modules/
│       ├── results.py        # eval: score trained models -> metrics.json, tables/comparisons.csv
│       ├── summaries.py      # aggregate CSVs (results/tables/) of everything the workbook plots
│       ├── config/           # settings (pydantic-settings), loaded from config.toml
│       ├── data/             # loading, sampling, splitting, candidate tables, cache
│       │   ├── steam.py      # Steam loader: raw files -> tidy tables
│       │   ├── split.py      # per-user split (leave-n-out or fraction)
│       │   ├── candidates.py # fixed ranking candidates (positives + sampled negatives)
│       │   ├── prep.py       # prep stage (both tasks), meta.json, load_prepped
│       │   └── tasks.py      # train_tables(): a task's training tables, leaks removed
│       ├── core/
│       │   ├── metrics.py    # per-user ranking metrics (Hit, NDCG, MRR), MSE, MAE
│       │   ├── evaluate.py   # evaluate_ranking / evaluate_engagement, bootstrap CIs, compare
│       │   ├── grid.py       # run_grid / summarize: hyperparameter grids with a progress bar
│       │   ├── plots.py      # shared figure style, save(), log_hist()
│       │   └── similarity.py # Jaccard / cosine / overlap, vectorized; interaction_matrix
│       └── models/
│           ├── base.py           # ScoringModel: the interface every model implements
│           ├── surprise.py       # SurpriseModel + sample_negatives: Surprise plumbing
│           ├── registry.py       # MODELS (name -> class), TASK_MODELS (what make trains), build()
│           ├── ranking/          # task A models: bpr.py, knn.py (item / user kNN)
│           └── rating/           # task B models: bias.py, lfm.py (SVDModel)
├── tests/
├── Makefile
└── pyproject.toml
```

**Rule of thumb:** logic lives in `src/`, and notebooks only call it and display results.

---

## Data

Datasets are **not committed**. `config.toml` selects the dataset (`steam`), and
`make data` downloads it (about 80 MB):

- `australian_users_items`: ownership + playtime, one row per (user, game)
- `australian_user_reviews`: reviews with a recommend flag and post date
- `steam_games`: game metadata (genres, tags, price, release date)
- `bundle_data`: bundles and their games

```bash
uv run python scripts/get_data --list    # status of every dataset entry
```

### Prepped cache

`make prep` builds everything models and notebooks use, in `artifacts/steam/<tag>/`.
`<tag>` is `users_0.1` for the 10% dev sample and `full` for all users.

| Table                                  | Contents                                                     |
| -------------------------------------- | ------------------------------------------------------------ |
| `play_{train,valid,test}`              | task A: one played (≥ 120 min) game per user held out for valid and test; train also keeps owned games under 120 min |
| `play_{valid,test}_candidates`         | each held-out game + 99 sampled non-owned games (`label`)    |
| `own_{train,valid,test}`               | task B: 3 owned games per user held out for valid and test   |
| `owned`                                | every owned (user, game) with playtime, unsplit (for EDA)    |
| `reviews`, `items`, `bundles`          | supporting tables (reviews unsplit; filtered per task)       |
| `meta.json`                            | the settings that built the cache + dataset statistics       |

Read it with:

```python
from assignment_2.modules.config import get_config
from assignment_2.modules.data import load_prepped, read_meta, train_tables

cfg = get_config()
t = load_prepped(cfg)  # refuses a cache built with different settings
tables = train_tables(t, "play")  # or "engagement": training tables, held-out pairs removed
```

If `config.toml` changes (seed, `[sample]`, `[split.*]`, `[evaluation]`), `load_prepped` raises
"run `make prep`" rather than returning stale splits.

### Development sample

`[sample] user_frac = 0.1` keeps a fixed, hash-based 10% of users with their whole
libraries, so `prep` takes seconds. Figures and tables saved from a sample get the tag in
their file name (`games_per_user.users_0.1.png`) and are gitignored. The one exception is the
BPR positives ablation figure, which the workbook shows on purpose. Final results use all
users: the GPU container sets `A2_SAMPLE__USER_FRAC=1.0` (or put it in your `.env`;
`config.toml` stays at 0.1 for everyone).

### Results data (committed)

`make results` and `make final` on the full data write everything the workbook and slides
need to `results/`, so nobody else needs the full data:

| File                                   | Contents                                                     |
| -------------------------------------- | ------------------------------------------------------------ |
| `metrics.json`                         | every model's metrics on valid and test, with 95% bootstrap intervals |
| `tables/comparisons.csv`               | final model − baseline per task, paired bootstrap intervals, `real` flag |
| `tables/*.csv`                         | dataset stats, library-size / popularity / playtime / review histograms, popularity-vs-engagement bins, task A rank counts, task B error analysis |
| `figures/*.png`                        | results charts (`play_results`, `engagement_results`) and the ablation figure |
| `reports/*.html`                       | every notebook, run on a fresh kernel, with outputs (`make reports`) |

Only aggregates are committed. The row-level per-game and per-user tables go to
`artifacts/tables/`.

```python
import pandas as pd
bins = pd.read_csv("../results/tables/popularity_bins.csv")   # from notebooks/
```

---

## Evaluation protocol

Full details and the reasoning behind them: [`docs/plan.md`](docs/plan.md) §2.

**Task A (`[split.play]`)**
- **Split:** leave-one-out per user among games played ≥ 120 minutes (`min_minutes`): one for
  validation, one for test. Users need at least 3 played games. Owned games under 120 minutes
  stay in train and are never held out.
- **Candidates:** each held-out game is ranked against 99 games the user owns in no split.
  They're drawn from train games in proportion to popularity (`[evaluation]`) and sampled
  once in `prep`, so every model scores the same rows.
- **Metrics:** Hit@10, NDCG@10 and MRR per user, averaged. 95% bootstrap intervals over users,
  plus bootstrap intervals on the *difference* between a model and its baseline.

**Task B (`[split.engagement]`)**
- **Split:** 3 owned games per user held out for validation and 3 for test (users need at
  least 7 owned games), including never-played games (target 0).
- **Metrics:** MSE and MAE on log(1 + minutes). Within-user Spearman over each user's
  held-out games, averaged over users where it's defined (~94%).

**Both**
- Held-out games never seen in train are dropped (`drop_cold`).
- A review of a held-out game reveals the answer, so `train_tables` drops reviews of each
  task's held-out pairs. It also lists the pairs in `exclude`, so no model samples them as
  training negatives.
- Each model trains on its own task's split. Tune on `valid`, and score `test` once
  (`make final`).

---

## Working together

### Branches and PRs

- Branch from `main` as `<type>/<topic>` (e.g. `task/eda`, `chore/hot-fix`) and merge by PR.
- Run `make lint test` before opening a PR.
- If a PR changes `results/metrics.json`, include the `make diff` output in its description.

### Adding a model

1. Subclass `ScoringModel` (`modules/models/base.py`), or `SurpriseModel`
   (`modules/models/surprise.py`) for a Surprise algorithm:
   - `fit(self, data: TrainData) -> Self` receives one task's training tables from
     `train_tables` (train interactions, items, bundles, and reviews with held-out pairs
     removed). It also gets `exclude`, the task's held-out pairs, which must never be used as
     training negatives.
   - `predict(self, rows) -> np.ndarray` returns one score per row, in order. For task A only
     the order matters (higher = more likely to be played). For task B it's the predicted
     log(1 + minutes).
   - `assignment-2 models` shows the first line of the class docstring.
2. Register it in `MODELS` in `modules/models/registry.py`, and in `TASK_MODELS` if
   `make train` / `make eval` should run it.
3. Put hyperparameters in `config.toml` under `[models.<name>]`. They're passed to the
   constructor by name, plus `seed` if the constructor accepts one.
4. Run `uv run assignment-2 train --model <name>` (add `--task engagement` for task B).

Models never sample their own evaluation negatives or split the data. They read the prepped
cache, so every model is compared on identical rows.

### Notebooks

- **`workbook.ipynb` is shared.** Each section has an owner (`docs/tasking.md`). Edit only
  yours, on your own branch, and keep cells short: import, call, display. It reads only
  `results/`, so `make workbook` works on any machine without the data.
- Notebooks that `make reports` builds are committed with their outputs (`keep_output` in
  their metadata). nbstripout strips everything else on commit.
- `notebooks/scratch/<name>/` is yours. Experiment freely, and move anything worth keeping
  into `src/`.
- Start each notebook with `use_style()` from `core/plots.py`, and save figures with `save()`.
- `jupytext.toml` pairs notebooks with `py:percent` scripts. To build or rebuild a notebook
  from a `.py`: `uv run jupytext --to ipynb notebooks/<name>.py`.
- After editing `config.toml` while a kernel is running, call `get_config.cache_clear()`.
  After pulling changes to `src/` (especially `config/`), restart the kernel.

### Reproducibility

- Use `cfg.seed` for anything random.
- Add dependencies with `uv add <pkg>` (or `uv add --dev <pkg>`) and commit `uv.lock`.

---

## Submitting

1. In the GPU container (full data), run `make results` then `make final` (done: test is
   scored and `results/` is committed). Then `make workbook` builds `submit/workbook.html`
   from `results/`, on any machine.
2. Upload the mp4 to Google Drive, set sharing to **Anyone with the link**, and paste the
   link as the only line of `submit/video_url.txt`. That file is gitignored, so the link
   stays local.
3. Run `make check` again, then upload `workbook.html` and `video_url.txt` to Gradescope.

Late submissions aren't accepted, because submissions are redistributed for peer grading.
Check Gradescope for the exact deadline.

| Milestone            | Date                       |
| -------------------- | -------------------------- |
| Submission           | Week 10, Tue (Gradescope)  |
| Peer grading         | Week 11                    |

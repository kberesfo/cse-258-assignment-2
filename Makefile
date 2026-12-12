# CSE 258 Assignment 2
#   make setup      download + prep: everything a fresh container needs
#   make data       download the dataset named in config.toml -> data/
#   make prep       load + clean + split data          -> artifacts/
#   make train      fit baselines and models           -> artifacts/
#   make eval       score models on the validation split -> results/metrics.json
#   make figures    plots for the notebook and slides  -> results/figures/
#   make results    prep + train + eval + figures (each step reruns only if inputs changed)
#   make final      also score the test split; run this once models are frozen
#   make diff       metrics now vs the latest snapshot in artifacts/history/
#   make sync       pair/sync notebooks with jupytext
#   make reports    run each notebook on a fresh kernel -> results/reports/<name>.html + index.html
#   make workbook   execute notebooks/workbook.ipynb   -> submit/workbook.html
#   make check      verify the submission files the way the autograder does
#   make submit     workbook + check (results/ is already final: no retraining)
#   make lint / fmt / test
#   make clean      delete artifacts/ (keeps history/) and generated HTML
#   make clean-all  also delete the committed results and snapshots

RUN      ?= uv run
CLI      ?= $(RUN) assignment-2

NB       := notebooks/workbook.ipynb
DATA     := data
ART      := artifacts
RES      := results
HIST     := $(ART)/history
SUB      := submit
STAMP    := $(ART)/.stamps
SRC      := $(shell find src -name '*.py' 2>/dev/null) pyproject.toml uv.lock $(wildcard config.toml)

# Notebooks that get an HTML report. The exploration notebooks expect the 10% sample;
# list only the ones you want, e.g. REPORT_NBS := notebooks/workbook.ipynb notebooks/eda.ipynb
REPORT_NBS ?= $(wildcard notebooks/*.ipynb)
REPORTS    := $(patsubst notebooks/%.ipynb,$(RES)/reports/%.html,$(REPORT_NBS))

.PHONY: setup data prep train eval figures results final snapshot diff sync reports workbook \
        check submit lint fmt test clean clean-all

setup: data prep

data:
	$(RUN) python scripts/get_data

# ── pipeline ────────────────────────────────────────────────────────────────
# Stamp files make each stage rerun only when its inputs change, so `make workbook`
# doesn't retrain from scratch every time. Force a rerun with: make -B train
prep:    $(STAMP)/prep
train:   $(STAMP)/train
eval:    $(STAMP)/eval
figures: $(STAMP)/figures
results: figures

$(STAMP)/prep: $(SRC) $(wildcard $(DATA)/*/*.gz) | data
	$(CLI) prep
	@mkdir -p $(@D) && touch $@

$(STAMP)/train: $(STAMP)/prep
	$(CLI) train --task play
	$(CLI) train --task engagement
	@touch $@

$(STAMP)/eval: $(STAMP)/train
	@$(MAKE) --no-print-directory snapshot
	$(CLI) eval
	@touch $@

$(STAMP)/figures: $(STAMP)/eval
	$(CLI) figures
	@touch $@

# Test metrics are deliberately not part of `results`, so nobody tunes against them.
final: results
	$(CLI) eval --split test
	$(CLI) figures

# Copy current metrics to artifacts/history/<timestamp>/ before eval overwrites them.
snapshot:
	@if [ -f $(RES)/metrics.json ]; then \
		d=$(HIST)/$$(date +%Y%m%d-%H%M%S); mkdir -p $$d; \
		cp $(RES)/metrics.json $$d/; echo "snapshot -> $$d"; \
	fi

# Compare metrics against the most recent snapshot.
diff:
	@last=$$(ls -1d $(HIST)/*/ 2>/dev/null | sort | tail -1); \
	if [ -z "$$last" ]; then echo "no snapshot yet"; exit 0; fi; \
	echo "vs $$last"; \
	git --no-pager diff --no-index --word-diff=color $${last}metrics.json $(RES)/metrics.json || true

# ── notebooks ───────────────────────────────────────────────────────────────
sync:
	$(RUN) jupytext --sync notebooks/*.ipynb

# Each report: mark the notebook keep_output (so nbstripout leaves its outputs in the
# committed .ipynb), run it on a fresh kernel in place, then export it to HTML.
reports: $(REPORTS) $(RES)/reports/index.html

$(RES)/reports/%.html: notebooks/%.ipynb $(SRC)
	@mkdir -p $(@D)
	$(RUN) python -c "import json,sys; p=sys.argv[1]; nb=json.load(open(p)); \
	  nb['metadata']['keep_output']=True; json.dump(nb,open(p,'w'),indent=1); open(p,'a').write('\n')" $<
	$(RUN) jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $<
	$(RUN) jupyter nbconvert --to html $< --output-dir $(@D) --output $(notdir $(basename $@))

$(RES)/reports/index.html: $(REPORTS)
	@mkdir -p $(@D)
	@{ echo '<!doctype html><meta charset="utf-8"><title>Reports</title><h1>Reports</h1><ul>'; \
	  for r in $(notdir $(REPORTS)); do echo "<li><a href=\"$$r\">$${r%.html}</a></li>"; done; \
	  echo '</ul>'; } > $@

# Run with the project's env so imports from src/ resolve; outputs are saved
# into the html so graders don't need to execute anything. The workbook reads only the
# committed results/ (from `make results` + `make final`), so it needs no data or training.
workbook:
	@mkdir -p $(SUB)
	$(RUN) jupyter nbconvert --to html --execute $(NB) \
		--ExecutePreprocessor.kernel_name=python3 \
		--ExecutePreprocessor.timeout=1800 \
		--output-dir $(SUB) --output workbook

# ── submission ──────────────────────────────────────────────────────────────
# Runs the spec's autograder checks, including downloading the start of the video.
check:
	$(RUN) python scripts/check_submission $(SUB)

# The full-data results are committed (`make results` + `make final`, once, in the GPU
# container), so submitting only builds the workbook from them and checks the files.
submit: workbook check
	@echo "Upload from $(SUB)/:" && ls -1 $(SUB)/workbook.html $(SUB)/video_url.txt

# ── quality ─────────────────────────────────────────────────────────────────
lint:
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests scripts

fmt:
	$(RUN) ruff check --fix src tests scripts
	$(RUN) ruff format src tests scripts

test:
	$(RUN) pytest -q

# ── cleanup ─────────────────────────────────────────────────────────────────
# clean keeps results/, artifacts/history/ and submit/video_url.txt;
# clean-all also wipes the generated results and the snapshots.
clean:
	@[ ! -d $(ART) ] || find $(ART) -mindepth 1 -maxdepth 1 ! -name history -exec rm -rf {} +
	rm -rf $(SUB)/workbook.html $(RES)/reports

clean-all: clean
	rm -rf $(RES)/metrics.json $(RES)/tables $(RES)/figures $(HIST)

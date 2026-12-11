PYTHON  := .venv/bin/python
WORKERS ?= 9
CONFIGS := e0_tune_dqn e1_noise_tab e2_gaps_tab e4_multimodal_tab \
           e1_noise_dqn e2_gaps_dqn e3_actions_dqn e4_multimodal_dqn \
           e4_mountaincar_dqn
RUN     := PYTHONPATH=. $(PYTHON) -m

.PHONY: setup test experiments reference figures report

setup:        ## create .venv from the lock file
	uv sync

test:         ## test suite
	$(PYTHON) -m pytest

experiments:  ## every experiment of the report; finished runs are skipped
	for name in $(CONFIGS); do \
		$(RUN) experiments.sweep configs/$$name.yaml --workers $(WORKERS); \
	done

reference:    ## regret of the random and myopic policies in every setting
	$(RUN) experiments.reference

figures:      ## figures, tables and macros from the result files
	$(RUN) experiments.tables
	$(RUN) experiments.figures

report: figures ## build report/main.pdf (requires latexmk)
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

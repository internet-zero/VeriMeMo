PYTHONPATH := src

.PHONY: test eval artifacts eval-qwen27b eval-live lint paper paper-clean

paper:
	cd paper && tectonic main.tex

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -v

artifacts:
	PYTHONPATH=$(PYTHONPATH) python3 -m rtv.eval.run_suite --generate-publication-artifacts

eval-qwen27b:
	PYTHONPATH=$(PYTHONPATH) python3 -m rtv.eval.live_llm --model qwen3.8:27b

eval:
	PYTHONPATH=$(PYTHONPATH) python3 -m rtv.eval.run_suite --mode offline --output results/offline_ablation.json --latex-table paper/tables/main_results.tex

eval-musique:
	PYTHONPATH=$(PYTHONPATH) python3 -m rtv.eval.run_suite --dataset musique --limit 200 --mode live --output results/musique_ablation.json --latex-table paper/tables/main_results.tex

lint:
	ruff check src tests

paper-clean:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out

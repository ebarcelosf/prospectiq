.PHONY: install demo run run-llm verify-deterministic test clean

PY ?= python

install:
	$(PY) -m pip install -e .[test]

demo:
	$(PY) -m prospectiq generate --seed 42 --companies 2 --industries saas,healthcare --out output

run:
	$(PY) -m prospectiq generate --seed 42 --companies 15 --out output

run-llm:
	$(PY) -m prospectiq generate --seed 42 --companies 15 --llm --out output

verify-deterministic:
	$(PY) -m prospectiq generate --seed 42 --companies 4 --out output_a
	$(PY) -m prospectiq generate --seed 42 --companies 4 --out output_b
	$(PY) -c "import filecmp,sys,os; \
d=filecmp.dircmp('output_a','output_b'); \
diff=[f for f in d.common_files if f.endswith(('.csv','.json')) and f in d.diff_files]; \
print('DIFFERING FILES:', diff) if diff else print('OK: outputs identical'); \
sys.exit(0 if not diff else 1)"

test:
	$(PY) -m pytest -q tests/

clean:
	rm -rf output output_a output_b .cache .pytest_cache .hypothesis

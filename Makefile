.PHONY: check test-python test-perception figures

check:
	python3 scripts/check_release.py

test-python:
	cd experiments && python3 -m unittest discover -s irene-scripts -p 'test_*.py'
	cd experiments && python3 -m unittest discover -s analysis_tools/error_analysis -p 'test_*.py'
	python3 -m unittest discover -s evaluation -p 'test_*.py'

test-perception:
	cd collection/perception && npm test

figures:
	python3 reproduction/redraw_all.py

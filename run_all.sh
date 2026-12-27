#!/bin/sh
# Runs every study of the paper in order and rebuilds the figures.
set -e
cd "$(dirname "$0")/code"
python base_cases.py
python ext_cases.py
python analytic_check.py
python theory_checks.py
python exponent_check.py
python extra_figdata.py
python ext_study.py
python confirm_study.py
python despike_study.py
python ar1_time_study.py
python detectability.py
python identification_examples.py
python sens_study.py
python field_tests_binned.py
python field_test_drawdown.py
python field_tests.py
python sparse_analog.py
python make_figures.py

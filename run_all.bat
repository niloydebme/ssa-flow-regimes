@echo off
rem Runs every study of the paper in order and rebuilds the figures.
cd /d "%~dp0code"
python base_cases.py || exit /b 1
python ext_cases.py || exit /b 1
python analytic_check.py || exit /b 1
python theory_checks.py || exit /b 1
python exponent_check.py || exit /b 1
python extra_figdata.py || exit /b 1
python ext_study.py || exit /b 1
python confirm_study.py || exit /b 1
python despike_study.py || exit /b 1
python ar1_time_study.py || exit /b 1
python detectability.py || exit /b 1
python identification_examples.py || exit /b 1
python sens_study.py || exit /b 1
python field_tests_binned.py || exit /b 1
python field_test_drawdown.py || exit /b 1
python field_tests.py || exit /b 1
python sparse_analog.py || exit /b 1
python make_figures.py || exit /b 1

@echo off
REM Re-creates every result from the raw dataset and builds dashboard.html
cd /d %~dp0
python src\data_prep.py
python src\stats_tests.py
python src\train_models.py
python src\clustering.py
python src\simulation.py
python src\make_dashboard.py
echo.
echo Done. Now double-click dashboard.html to open the dashboard.
pause

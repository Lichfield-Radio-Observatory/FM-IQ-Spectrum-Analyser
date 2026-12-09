@echo off
rem FM IQ Spectrum Analyser V1.1 BETA (Standalone) 091226 - installs numpy and matplotlib.
rem Not needed if you already use radioconda / Miniforge for GNU Radio.
setlocal
set "PY="
where python >nul 2>&1 && set "PY=python"
if not defined PY (
  where py >nul 2>&1 && set "PY=py -3"
)
if not defined PY (
  echo Python 3 was not found.
  echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
  echo then run this file again.
  pause
  exit /b 1
)
echo Installing numpy and matplotlib with %PY% ...
%PY% -m pip install --upgrade pip
%PY% -m pip install --upgrade numpy matplotlib
if errorlevel 1 (
  echo.
  echo pip reported a problem - see the messages above.
  pause
  exit /b 1
)
echo.
echo Done. Start the program with Run_FM_IQ_Spectrum_Analyser.bat
pause

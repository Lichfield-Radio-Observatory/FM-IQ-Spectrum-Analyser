@echo off
rem FM IQ Spectrum Analyser V1.1 BETA (Standalone) 091226 - Andrew Thornett - astronomy.me.uk
rem Starts the program with the first Python found that has numpy, matplotlib and Tk.
rem You can drag an IQ file onto this .bat file to open it straight away.
setlocal
cd /d "%~dp0"
set "APP=%~dp0FM_IQ_Spectrum_Analyser_Standalone_091226.py"
for %%P in ("%USERPROFILE%\radioconda\python.exe" "%USERPROFILE%\miniforge3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%USERPROFILE%\anaconda3\python.exe" "%ProgramData%\radioconda\python.exe" "%ProgramData%\miniforge3\python.exe" "%ProgramData%\miniconda3\python.exe" "%LOCALAPPDATA%\radioconda\python.exe" "%LOCALAPPDATA%\miniforge3\python.exe") do (
  if exist %%P (
    %%P -c "import numpy, matplotlib, tkinter" >nul 2>&1
    if not errorlevel 1 (
      echo Using %%~P
      %%P "%APP%" %*
      goto :finished
    )
  )
)
where python >nul 2>&1
if not errorlevel 1 (
  python -c "import numpy, matplotlib, tkinter" >nul 2>&1
  if not errorlevel 1 (
    python "%APP%" %*
    goto :finished
  )
)
where py >nul 2>&1
if not errorlevel 1 (
  py -3 -c "import numpy, matplotlib, tkinter" >nul 2>&1
  if not errorlevel 1 (
    py -3 "%APP%" %*
    goto :finished
  )
)
echo.
echo No Python with numpy + matplotlib was found.
echo Run Install_FM_IQ_Spectrum_Analyser.bat first (needs Python 3 from python.org),
echo or install radioconda / Miniforge.
pause
exit /b 1
:finished
if errorlevel 1 pause
endlocal

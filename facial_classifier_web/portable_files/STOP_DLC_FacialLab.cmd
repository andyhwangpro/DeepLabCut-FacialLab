@echo off
setlocal
title DLC FacialLab Stop
set "APP_ROOT=%~dp0"
if exist "%APP_ROOT%runtime\python.exe" (
  "%APP_ROOT%runtime\python.exe" "%APP_ROOT%facial_classifier_web\portable_stop.py" --quiet
  if errorlevel 1 (
    echo DLC FacialLab could not be stopped cleanly.
    pause
    exit /b 1
  )
  echo DLC FacialLab has been stopped.
  exit /b 0
)
echo The bundled runtime is missing.
pause
exit /b 1

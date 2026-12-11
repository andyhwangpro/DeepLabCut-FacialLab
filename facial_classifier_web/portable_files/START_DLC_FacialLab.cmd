@echo off
setlocal
title DLC FacialLab Launcher
set "APP_ROOT=%~dp0"
if exist "%APP_ROOT%runtime\Scripts\conda-unpack.exe" if not exist "%APP_ROOT%runtime\.faciallab_unpacked" (
  echo Preparing the portable runtime. This is required only on the first start...
  "%APP_ROOT%runtime\Scripts\conda-unpack.exe"
  if errorlevel 1 (
    echo The portable runtime could not be initialized. Move the extracted folder to a writable local drive and try again.
    pause
    exit /b 1
  )
  >"%APP_ROOT%runtime\.faciallab_unpacked" echo ready
)
if exist "%APP_ROOT%runtime\python.exe" (
  echo Starting the analysis server. Please wait; the first start can take 1-2 minutes...
  set "FACIAL_APP_NO_DIALOG=1"
  "%APP_ROOT%runtime\python.exe" "%APP_ROOT%facial_classifier_web\portable_launcher.py"
  if errorlevel 1 (
    echo.
    echo DLC FacialLab could not start. Keep this window open and send the error above to the maintainer.
    echo Server logs are stored in Documents\DLC_FacialLab_Outputs\_server_logs.
    pause
    exit /b 1
  )
  echo DLC FacialLab is ready. The website has been opened in your browser.
  exit /b 0
)
echo The bundled runtime is missing. Please extract the complete DLC_FacialLab_Portable ZIP first.
pause
exit /b 1

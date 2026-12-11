@echo off
setlocal
set "APP_ROOT=%~dp0"
for /f "usebackq delims=" %%D in (`powershell.exe -NoProfile -Command "$s='%APP_ROOT%.faciallab\server.json'; if(Test-Path -LiteralPath $s){try{(Get-Content -LiteralPath $s -Raw|ConvertFrom-Json).output_dir}catch{}}"`) do set "OUTPUTS=%%D"
if not defined OUTPUTS for /f "usebackq delims=" %%D in (`powershell.exe -NoProfile -Command "[Environment]::GetFolderPath('MyDocuments')"`) do set "OUTPUTS=%%D\DLC_FacialLab_Outputs"
if not defined OUTPUTS set "OUTPUTS=%USERPROFILE%\Documents\DLC_FacialLab_Outputs"
if not exist "%OUTPUTS%" mkdir "%OUTPUTS%"
start "" "%OUTPUTS%"

param(
    [string]$Destination = (Join-Path $PSScriptRoot "portable_dist"),
    [switch]$ReuseEnvironment
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$buildRoot = Join-Path $Destination "_build"
$envPath = Join-Path $buildRoot "faciallab_env"
$stage = Join-Path $buildRoot "DLC_FacialLab_Portable"
$runtimeArchive = Join-Path $buildRoot "runtime.zip"
$finalArchive = Join-Path $Destination "DLC_FacialLab_Portable_1.0.0.zip"

New-Item -ItemType Directory -Path $Destination -Force | Out-Null
New-Item -ItemType Directory -Path $buildRoot -Force | Out-Null

$condaCandidates = @(@(
    $env:CONDA_EXE,
    (Join-Path $env:USERPROFILE "anaconda3\Scripts\conda.exe"),
    (Join-Path $env:USERPROFILE "miniconda3\Scripts\conda.exe")
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) })
if (-not $condaCandidates) {
    throw "Conda was not found. Install Miniconda or set CONDA_EXE before building."
}
$condaExe = $condaCandidates[0]
$basePython = Join-Path (Split-Path -Parent (Split-Path -Parent $condaExe)) "python.exe"
$baseRoot = Split-Path -Parent $basePython
$condaPackExe = Join-Path $baseRoot "Scripts\conda-pack.exe"

if (-not (Test-Path -LiteralPath $envPath) -or -not $ReuseEnvironment) {
    if (Test-Path -LiteralPath $envPath) {
        & $condaExe env remove -p $envPath -y
    }
    & $condaExe create -p $envPath python=3.12 pip -y
    if ($LASTEXITCODE -ne 0) { throw "Could not create the portable build environment." }
    & (Join-Path $envPath "python.exe") -m pip install --disable-pip-version-check -r (Join-Path $PSScriptRoot "requirements-portable.lock.txt")
    if ($LASTEXITCODE -ne 0) { throw "Could not install the portable dependencies." }
}

$previousPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $basePython -m pip install --disable-pip-version-check conda-pack
$condaPackInstallExit = $LASTEXITCODE
$ErrorActionPreference = $previousPreference
if ($condaPackInstallExit -ne 0) { throw "Could not install conda-pack." }
if (-not (Test-Path -LiteralPath $condaPackExe)) { throw "conda-pack.exe was not found after installation." }

if (Test-Path -LiteralPath $stage) {
    Remove-Item -LiteralPath $stage -Recurse -Force
}
New-Item -ItemType Directory -Path $stage | Out-Null
New-Item -ItemType Directory -Path (Join-Path $stage "facial_classifier_web") | Out-Null

Copy-Item -LiteralPath (Join-Path $repoRoot "facial_classifier_gui_app.py") -Destination $stage
Copy-Item -LiteralPath (Join-Path $repoRoot "stroking_baseline_pleasure_facial_ml.py") -Destination $stage
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "__init__.py") -Destination (Join-Path $stage "facial_classifier_web")
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "app.py") -Destination (Join-Path $stage "facial_classifier_web")
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "cross_stimulus_analysis.py") -Destination (Join-Path $stage "facial_classifier_web")
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "portable_launcher.py") -Destination (Join-Path $stage "facial_classifier_web")
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "portable_stop.py") -Destination (Join-Path $stage "facial_classifier_web")
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "static") -Destination (Join-Path $stage "facial_classifier_web") -Recurse
Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot "portable_files") -File |
    Copy-Item -Destination $stage
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "faciallab_config.json") -Destination $stage
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "PORTABLE_README_CN.md") -Destination $stage
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "VERSION") -Destination $stage

if (Test-Path -LiteralPath $runtimeArchive) {
    Remove-Item -LiteralPath $runtimeArchive -Force
}
$previousPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $condaPackExe -p $envPath -o $runtimeArchive --force
$condaPackExit = $LASTEXITCODE
$ErrorActionPreference = $previousPreference
if ($condaPackExit -ne 0) { throw "conda-pack failed." }
Expand-Archive -LiteralPath $runtimeArchive -DestinationPath (Join-Path $stage "runtime") -Force

& (Join-Path $stage "runtime\python.exe") -c "import fastapi, pandas, sklearn, umap; import facial_classifier_web.app; print('portable import smoke test passed')"
if ($LASTEXITCODE -ne 0) { throw "The packaged runtime failed its import smoke test." }

if (Test-Path -LiteralPath $finalArchive) {
    Remove-Item -LiteralPath $finalArchive -Force
}
& $basePython (Join-Path $PSScriptRoot "make_windows_zip.py") --source-directory $stage --output $finalArchive
if ($LASTEXITCODE -ne 0) { throw "Could not create the Windows-compatible final ZIP." }
$hash = Get-FileHash -LiteralPath $finalArchive -Algorithm SHA256
$hashLine = "$($hash.Hash)  $([IO.Path]::GetFileName($finalArchive))"
Set-Content -LiteralPath (Join-Path $Destination "DLC_FacialLab_Portable_1.0.0.sha256.txt") -Value $hashLine -Encoding ASCII

Write-Host "Portable folder: $stage"
Write-Host "Portable ZIP:    $finalArchive"
Write-Host "SHA256:          $($hash.Hash)"

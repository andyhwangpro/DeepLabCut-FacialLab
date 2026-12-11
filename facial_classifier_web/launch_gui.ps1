param([switch]$NoBrowser)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$launcher = Join-Path $PSScriptRoot "portable_launcher.py"
$candidates = @(@(
    (Join-Path $projectRoot "runtime\pythonw.exe"),
    $env:FACIAL_APP_PYTHON,
    (Join-Path $env:USERPROFILE "anaconda3\envs\DEEPLABCUT\pythonw.exe"),
    (Join-Path $env:USERPROFILE "miniconda3\envs\DEEPLABCUT\pythonw.exe")
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) })

if (-not $candidates) {
    $pythonCommand = Get-Command pythonw.exe -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
    }
    if ($pythonCommand) {
        $candidates = @($pythonCommand.Source)
    }
}

if (-not $candidates) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show(
        "A Python runtime was not found. Use the complete portable package or set FACIAL_APP_PYTHON.",
        "DLC FacialLab"
    ) | Out-Null
    exit 1
}

$arguments = @($launcher)
if ($NoBrowser) {
    $arguments += "--no-browser"
}
& $candidates[0] @arguments
exit $LASTEXITCODE

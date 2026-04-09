$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

python -m venv .venv
$venvPython = "$projectRoot\.venv\Scripts\python.exe"
$venvSitePackages = "$projectRoot\.venv\Lib\site-packages"
$localPackages = "$projectRoot\.python_packages"

try {
    & $venvPython -m pip install --upgrade pip
    & $venvPython -m pip install -r requirements.txt
    if ($env:USE_GPU_EXTRAS -eq "1") {
        & $venvPython -m pip install -r requirements-gpu.txt
    }
}
catch {
    Write-Host "Falling back to a project-local package folder because venv pip is unavailable on this Python build."
    python -m pip install --target $localPackages -r requirements.txt
    if ($env:USE_GPU_EXTRAS -eq "1") {
        python -m pip install --target $localPackages -r requirements-gpu.txt
    }
}

Write-Host ""
Write-Host "Environment is ready for the PEFT style-transfer lab."
Write-Host "Activate it with:"
Write-Host ".\.venv\Scripts\Activate.ps1"

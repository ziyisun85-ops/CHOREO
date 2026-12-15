$ErrorActionPreference = 'Stop'
$DeployRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $DeployRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { throw 'Run deploy/install.ps1 first' }
$CycloneHome = Join-Path $DeployRoot 'vendor\cyclonedds-install'
$env:CYCLONEDDS_HOME = $CycloneHome
$env:PATH = "$(Join-Path $CycloneHome 'bin');$env:PATH"
$env:PYTHONPATH = Split-Path -Parent $DeployRoot
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $Python @args
exit $LASTEXITCODE

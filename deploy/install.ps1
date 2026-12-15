# Native Windows x64 install. Run from PowerShell with Python 3.11 and VS C++ tools.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Run([string]$Command, [string[]]$Arguments) {
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Command exited with code $LASTEXITCODE" }
}

$DeployRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $DeployRoot
$Vendor = Join-Path $DeployRoot 'vendor'
$Venv = Join-Path $DeployRoot '.venv'
if ((Test-Path $Vendor) -or (Test-Path $Venv)) {
    throw 'Existing vendor/.venv detected; install in a fresh deployment package.'
}
foreach ($Tool in @('git', 'cmake')) {
    if (-not (Get-Command $Tool -ErrorAction SilentlyContinue)) { throw "$Tool is required" }
}
if (-not (Get-Command 'py' -ErrorAction SilentlyContinue)) {
    throw 'Python 3.11 launcher (py -3.11) is required'
}
Run 'py' @('-3.11', '-c', 'import platform,sys; assert sys.version_info[:2] == (3,11) and platform.machine().lower() in ("amd64", "x86_64"), "Python 3.11 x64 required"')
$Versions = (& py -3.11 (Join-Path $DeployRoot 'contracts.py')).Trim().Split(' ')
if ($LASTEXITCODE -ne 0 -or $Versions.Count -ne 3) { throw 'Cannot read pinned deployment versions' }
$SdkRevision, $CycloneVersion, $CycloneRevision = $Versions

Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $Vendor | Out-Null
$CycloneSource = Join-Path $Vendor 'cyclonedds'
$CycloneBuild = Join-Path $Vendor 'cyclonedds-build'
$CycloneHome = Join-Path $Vendor 'cyclonedds-install'
Run 'git' @('clone', '--depth', '1', '--branch', $CycloneVersion,
    'https://github.com/eclipse-cyclonedds/cyclonedds.git', $CycloneSource)
$ActualRevision = (& git -C $CycloneSource rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $ActualRevision -ne $CycloneRevision) {
    throw 'CycloneDDS source revision mismatch'
}
Run 'cmake' @('-S', $CycloneSource, '-B', $CycloneBuild, '-G', 'Visual Studio 17 2022', '-A', 'x64',
    "-DCMAKE_INSTALL_PREFIX=$CycloneHome", '-DBUILD_EXAMPLES=OFF', '-DBUILD_TESTING=OFF')
Run 'cmake' @('--build', $CycloneBuild, '--config', 'Release', '--parallel', '2')
Run 'cmake' @('--install', $CycloneBuild, '--config', 'Release')
$CrcBuild = Join-Path $Vendor 'choreo-crc-build'
$CrcHome = Join-Path $Vendor 'choreo-crc-install'
Run 'cmake' @('-S', (Join-Path $DeployRoot 'native_crc'), '-B', $CrcBuild,
    '-G', 'Visual Studio 17 2022', '-A', 'x64', "-DCMAKE_INSTALL_PREFIX=$CrcHome")
Run 'cmake' @('--build', $CrcBuild, '--config', 'Release', '--parallel', '2')
Run 'cmake' @('--install', $CrcBuild, '--config', 'Release')
$CrcDll = Join-Path $CrcHome 'bin\choreo_crc.dll'
if (-not (Test-Path $CrcDll)) {
    throw 'Native CRC DLL is missing after build'
}
(Get-FileHash $CrcDll -Algorithm SHA256).Hash |
    Set-Content (Join-Path $Vendor 'choreo-crc-sha256.txt')

Run 'py' @('-3.11', '-m', 'venv', $Venv)
$Python = Join-Path $Venv 'Scripts\python.exe'
$env:CYCLONEDDS_HOME = $CycloneHome
$env:PATH = "$(Join-Path $CycloneHome 'bin');$env:PATH"
$env:PYTHONPATH = $RepoRoot
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
Run $Python @('-m', 'pip', 'install', '--no-binary=cyclonedds', "cyclonedds==$CycloneVersion")
Run $Python @('-m', 'pip', 'install', '-r', (Join-Path $DeployRoot 'requirements.txt'))
Run $Python @('-m', 'pip', 'install', 'torch==2.8.0', '--index-url', 'https://download.pytorch.org/whl/cpu')
Run $Python @('-m', 'pip', 'install', '--no-deps', '-e',
    "git+https://github.com/unitreerobotics/unitree_sdk2_python.git@$SdkRevision#egg=unitree_sdk2py")
& $Python -m pip freeze | Set-Content (Join-Path $Vendor 'installed-requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'pip freeze failed' }
Run $Python @('-m', 'pip', 'check')
Run $Python @('-m', 'unittest', 'discover', '-s', (Join-Path $DeployRoot 'tests'), '-v')
Write-Host 'Windows software installation passed. Hardware is not qualified by this step.'

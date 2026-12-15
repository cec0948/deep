@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "RT=%LOCALAPPDATA%\ChoiHomePoker\cu128-v1"
set "UV_PYTHON_INSTALL_DIR=%RT%\python"
set "UV_CACHE_DIR=%RT%\cache"
set "UVBIN=%RT%\uv-0.9.26.data\scripts\uv.exe"
set "PY=%RT%\venv\Scripts\python.exe"
set "PYTHONPATH="
set "PYTHONHOME="
if not exist "%RT%\" mkdir "%RT%"
if not exist "%RT%\" goto fail
if exist "%UVBIN%" goto verify
echo Downloading pinned uv for Windows x64...
curl.exe --fail --location --proto "=https" --proto-redir "=https" --output "%RT%\uv.zip" "https://files.pythonhosted.org/packages/07/5d/eb80c6eff2a9f7d5cf35ec84fda323b74aa0054145db28baf72d35a7a301/uv-0.9.26-py3-none-win_amd64.whl"
if errorlevel 1 goto fail
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $zip=Join-Path $env:RT 'uv.zip'; if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne '0315fc321f5644b12118f9928086513363ed9b29d74d99f1539fda1b6b5478ab') {throw 'uv archive hash mismatch'}; Expand-Archive -LiteralPath $zip -DestinationPath $env:RT -Force"
if errorlevel 1 goto fail
:verify
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; if ((Get-FileHash -LiteralPath $env:UVBIN -Algorithm SHA256).Hash -ne 'adcd6ab39b136f2864c5ef2ed9d1665c27fdc3385694c48aa44b96d55f258c63') {throw 'uv binary hash mismatch'}"
if errorlevel 1 goto fail
if exist "%PY%" goto packages
"%UVBIN%" --no-config venv --python 3.12 --managed-python "%RT%\venv"
if errorlevel 1 goto fail
:packages
echo Preparing private Python 3.12 environment. First setup downloads several GB.
"%UVBIN%" --no-config pip install --python "%PY%" --index-url https://pypi.org/simple --only-binary :all: --require-hashes -r requirements.txt
if errorlevel 1 goto fail
"%PY%" -E -s home_play.py --check
if errorlevel 1 goto fail
popd
exit /b 0
:fail
echo Setup or model check failed. No training started.
popd
exit /b 1

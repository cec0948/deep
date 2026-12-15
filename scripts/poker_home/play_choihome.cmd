@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PY=%LOCALAPPDATA%\ChoiHomePoker\cu128-v1\venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Run setup_choihome.cmd first. 1>&2
  popd
  exit /b 1
)
"%PY%" -E -s home_play.py %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%

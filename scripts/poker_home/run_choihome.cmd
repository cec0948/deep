@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if errorlevel 1 goto fail
call setup_choihome.cmd
if errorlevel 1 goto fail
set "PY=%LOCALAPPDATA%\ChoiHomePoker\cu128-v1\venv\Scripts\python.exe"
if not "%~1"=="" goto custom
"%PY%" -E -s poker_gpu_train.py --device cuda --seed 342 --rounds 6 --compare --continue-latest
if errorlevel 1 goto fail
goto done
:custom
"%PY%" -E -s poker_gpu_train.py %*
if errorlevel 1 goto fail
:done
popd
if not defined POKER_NO_PAUSE pause
exit /b 0
:fail
echo Stopped. Review the error above. No CPU training was automatically substituted.
popd
if not defined POKER_NO_PAUSE pause
exit /b 1

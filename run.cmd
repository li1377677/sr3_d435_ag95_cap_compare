@echo off
setlocal
set "CODE_DIR=%~dp0..\"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "YOLO_CONFIG_DIR=%~dp0data\ultralytics"
set "PYTHONPATH=%CODE_DIR%repo\xcoresdk_python-v0.7.0\Release\windows;%~dp0"
set "SCRIPT=%~1"
if "%SCRIPT%"=="" set "SCRIPT=compare_cap_grasp"
if "%SCRIPT%"=="check" set "SCRIPT=check_environment"
if not exist "%SCRIPT%.py" (
    echo Unknown script: %SCRIPT%
    exit /b 2
)
"%CODE_DIR%.venv\Scripts\python.exe" "%SCRIPT%.py" %2 %3 %4
exit /b %errorlevel%


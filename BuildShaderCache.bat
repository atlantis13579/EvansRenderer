@echo off
setlocal
set "editor=%~dp0Binaries\Release\EvansEditor.exe"
if defined EVANS_EDITOR_EXE set "editor=%EVANS_EDITOR_EXE%"
if not exist "%editor%" (
    echo EvansEditor.exe was not found at "%editor%" 1>&2
    exit /b 1
)
"%editor%" --compile-shaders %*
exit /b %errorlevel%

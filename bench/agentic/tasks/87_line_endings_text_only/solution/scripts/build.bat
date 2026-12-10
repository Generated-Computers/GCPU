@echo off
setlocal
call "%~dp0env.Bat"
python -m compileall src
endlocal

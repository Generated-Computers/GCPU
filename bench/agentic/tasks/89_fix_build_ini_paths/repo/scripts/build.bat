@echo off
rem Build WinTool (Release)
call "%~dp0Clean.bat"
msbuild src\WinTool.sln /p:Configuration=Release

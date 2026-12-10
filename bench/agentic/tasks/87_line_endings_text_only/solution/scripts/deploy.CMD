@echo off
if "%1"=="" goto usage
echo Deploying to %1
xcopy /e /y dist \\fileserver\apps\%1\
:usage
echo usage: deploy.CMD ENV
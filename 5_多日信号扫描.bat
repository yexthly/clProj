@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 多日信号扫描
echo.
echo  ============================================
echo   缠论近N日信号扫描
echo  ============================================

set /p days="回看交易天数 [5]: "
if "%days%"=="" set days=5

echo.
echo   [1] 全部 [默认]
echo   [2] 仅买点
echo   [3] 仅卖点
set /p choice="选择 [1]: "
if "%choice%"=="" set choice=1

set ARGS=--days %days%
if "%choice%"=="2" set ARGS=%ARGS% --buy
if "%choice%"=="3" set ARGS=%ARGS% --sell

echo.
echo  正在扫描近%days%日信号...
echo  ============================================
echo.
python signal_scan.py %ARGS%
echo.
pause

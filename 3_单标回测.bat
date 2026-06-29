@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 缠论回测
echo.
echo  ============================================
echo   缠论回测 (全仓买卖)
echo   二买+三买买入 / 一卖(亏10%)+二卖+三卖出 / 破位强卖
echo  ============================================

set /p code="代码 [000001]: "
if "%code%"=="" set code=000001

set /p cap="资金(元) [10000]: "
if "%cap%"=="" set cap=10000

set /p start_d="起始 YYYYMMDD [1年前]: "
set /p end_d="结束 YYYYMMDD [今天]: "
if "%start_d%"=="" set start_d=
if "%end_d%"=="" set end_d=

set ARGS=%code% --capital %cap%
if not "%start_d%"=="" set ARGS=%ARGS% --start %start_d%
if not "%end_d%"=="" set ARGS=%ARGS% --end %end_d%

echo.
echo  正在回测 %code% ...
echo  ============================================
echo.
python single_backtest.py %ARGS%

:end
echo.
pause

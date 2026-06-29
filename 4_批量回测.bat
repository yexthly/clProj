@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 缠论批量回测
echo.
echo  ============================================
echo   缠论批量回测 (沪深300随机抽样, 全仓)
echo  ============================================

set /p samples="样本数 [5]: "
if "%samples%"=="" set samples=5

set /p cap="每只上限(元) [10000]: "
if "%cap%"=="" set cap=10000

set /p days="回看天数 [360]: "
if "%days%"=="" set days=360

set /p mincap="市值下限(亿) [100]: "
if "%mincap%"=="" set mincap=100

set /p start_d="起始 YYYYMMDD [空=用天数]: "
set /p end_d="结束 YYYYMMDD [空=今天]: "

set ARGS=--samples %samples% --capital %cap% --days %days% --min-cap %mincap%
if not "%start_d%"=="" set ARGS=%ARGS% --start %start_d%
if not "%end_d%"=="" set ARGS=%ARGS% --end %end_d%

echo.
echo  正在回测 %samples% 个标的...
echo  ============================================
echo.
python backtest.py %ARGS%
echo.
echo  报告已保存到 reports\backtest_report.txt
echo.
pause

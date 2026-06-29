@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 缠论信号报告
echo.
echo  ============================================
echo   缠论日线买卖点详细分析
echo  ============================================

set /p code="代码 [000001]: "
if "%code%"=="" set code=000001

set /p days="回看天数 [360]: "
if "%days%"=="" set days=360

echo.
echo  正在分析 %code% , 回看 %days% 天...
echo  ============================================
echo.
python single_signal_report.py %code% --days %days%

:end
echo.
pause

@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 缠论每日扫描
echo.
echo  ============================================
echo   缠论日线买卖点全市场扫描
echo   均线方案: 5, 13, 34, 144
echo  ============================================
echo.
echo   [1] 全部信号 [默认]
echo   [2] 仅买点
echo   [3] 仅卖点
echo   [4] 快速测试 (前200)
echo.
set /p choice="选择 [1]: "
if "%choice%"=="" set choice=1

set ARGS=
if "%choice%"=="1" set ARGS=
if "%choice%"=="2" set ARGS=--buy
if "%choice%"=="3" set ARGS=--sell
if "%choice%"=="4" set ARGS=--limit 200

echo.
echo  开始扫描... (全量约3-5分钟)
echo  ============================================
echo.
python chanlun_scan.py %ARGS%
echo.
echo  扫描完成! 报告已保存到 reports 目录
echo.
pause

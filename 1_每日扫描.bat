@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 缠论日线买卖点全市场扫描
echo 缠论日线买卖点全市场扫描

set /p scan_days="扫描近N天信号 [0=仅当日]: "
if "%scan_days%"=="" set scan_days=0

set /p level="信号级别默认2 [1=全部, 2=仅二三买卖]: "
if "%level%"=="" set level=2

set ARGS=
if not "%scan_days%"=="0" set ARGS=--scan-days %scan_days%
if not "%level%"=="1" set ARGS=%ARGS% --level %level%

echo.
echo  开始扫描... (全量约3-5分钟)
echo  ============================================
echo.
python chanlun_scan.py %ARGS%
echo.
echo  扫描完成! 报告已保存到 reports 目录
echo.
pause

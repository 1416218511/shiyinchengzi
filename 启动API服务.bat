@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 拾音成字 · 本地 API 服务
echo.
echo   正在启动 拾音成字 本地 API ...
echo   地址 http://127.0.0.1:8765   测试台 http://127.0.0.1:8765/
echo   关掉这个窗口服务就停了。
echo.
runtime\python\python.exe api_server.py %*
echo.
echo   服务已退出。按任意键关闭。
pause >nul
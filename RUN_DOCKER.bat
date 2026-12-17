@echo off
setlocal
cd /d "%~dp0"
echo ==========================================
echo       ForestIQ - Docker Launcher
echo ==========================================
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker Desktop is not running. Starting it...
  start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
  echo Waiting for Docker Engine...
  :waitdocker
  timeout /t 5 /nobreak >nul
  docker info >nul 2>&1
  if errorlevel 1 goto waitdocker
)
echo Building and starting ForestIQ...
docker compose up --build -d
if errorlevel 1 (
  echo Failed to start ForestIQ. Check Docker Desktop and try again.
  pause
  exit /b 1
)
echo.
echo ForestIQ is running at http://localhost:8501
start "" http://localhost:8501
echo.
echo To stop it: docker compose down
pause

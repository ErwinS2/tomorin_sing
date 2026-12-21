@echo off
title tomorin_sing - Setup
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
where ffmpeg.exe >nul 2>&1 || (echo Missing FFmpeg in PATH. & goto error)
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto error
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --timeout 120 --retries 5 --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128 torchaudio==2.9.1+cu128 --no-deps || goto error
"%PY%" -m pip install --timeout 90 --retries 5 -r requirements.txt || goto error
"%PY%" assets.py || goto error
"%PY%" voicepack.py --download || goto error
"%PY%" ddsp_pack.py --download || goto error
"%PY%" -m pip install --target ".cache\sep3pkgs" --upgrade --no-deps --only-binary=:all: audio-separator==0.47.0 pydub==0.25.1 ml_collections==1.1.0 absl-py==2.5.1 six==1.17.0 resampy==0.4.3 samplerate==0.1.0 onnx==1.23.2 onnx2torch==1.5.15 ml_dtypes==0.7.0 protobuf==7.37.0 || goto error
"%PY%" -m training.sep_fetch || goto error
"%PY%" -m training.sep_post --download || goto error
"%PY%" -m training.fetch_backing || echo Optional drum model unavailable. Spectral protection will be used.
"%PY%" -m pip check || goto error
echo Installation complete. Start tomorin_sing.bat to open the studio.
pause
exit /b 0
:error
echo Setup failed. See log above.
pause
exit /b 1

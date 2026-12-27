@echo off
setlocal
cd /d "%~dp0"
echo === NatureLens AI - instalasi ===
if exist ".venv\Scripts\python.exe" goto install

set "PY="
for %%V in (3.12 3.11 3.13 3.10) do (
    if not defined PY (
        py -%%V -c "import struct,sys; sys.exit(struct.calcsize('P')!=8)" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import struct,sys; sys.exit(not((3,10)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8))" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo Python 3.10 - 3.13 64-bit tidak ditemukan.
    echo Pasang Python 3.12 dari https://www.python.org/downloads/ lalu jalankan lagi.
    goto fail
)
echo Membuat virtual environment dengan %PY% ...
%PY% -m venv .venv || goto fail

:install
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" -c "import tensorflow, cv2, flask; print('TensorFlow', tensorflow.__version__, 'siap.')" || goto fail
echo.
echo Instalasi selesai. Lanjutkan dengan README.md bagian "Menyiapkan dataset".
pause
exit /b 0

:fail
echo.
echo Instalasi gagal. Lihat pesan di atas dan bagian "Masalah umum" di README.md.
pause
exit /b 1

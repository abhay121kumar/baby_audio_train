# L5 benchmark environment — E-drive ONLY (Rule 1). Creates a venv + redirects all caches to E:.
# Run from project root:  powershell -ExecutionPolicy Bypass -File scripts\bench\setup_env.ps1

$ErrorActionPreference = "Stop"
$Root  = "E:\personal_project_2.o\baby_ai"
$Venv  = "$Root\.venv"
$Cache = "$Venv\cache"

Write-Output "Creating E-drive venv at $Venv ..."
if (-not (Test-Path $Venv)) { python -m venv $Venv }

# Redirect EVERY cache off C: (Rule 1)
$env:PIP_CACHE_DIR          = "$Cache\pip"
$env:HF_HOME                = "$Cache\hf"
$env:HUGGINGFACE_HUB_CACHE  = "$Cache\hf\hub"
$env:TORCH_HOME             = "$Cache\torch"
$env:XDG_CACHE_HOME         = "$Cache"
New-Item -ItemType Directory -Force -Path $env:PIP_CACHE_DIR, $env:HF_HOME, $env:TORCH_HOME | Out-Null

& "$Venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip

Write-Output "Installing benchmark deps (audio I/O + metrics)..."
pip install sounddevice soundfile numpy psutil

Write-Output "Install candidate engines you want to benchmark (uncomment as needed):"
Write-Output "  pip install faster-whisper"
Write-Output "  pip install openai-whisper"
Write-Output "  pip install piper-tts"
Write-Output "  pip install pyttsx3"
Write-Output "  pip install librosa            # acoustic MFCC (L5C)"

Write-Output ""
Write-Output "Env ready. Caches under: $Cache  (nothing on C:)."
Write-Output "Verify: python -c `"import os;print(os.environ.get('HF_HOME'))`"

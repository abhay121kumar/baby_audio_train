# Launch Baby AI — sets all caches to E: (Rule 1), then runs from the E-drive venv.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File E:\personal_project_2.o\baby_ai\scripts\run_baby.ps1
$ErrorActionPreference = "Stop"
$Root  = "E:\personal_project_2.o\baby_ai"
$Cache = "$Root\.venv\cache"
$env:HF_HOME                = "$Cache\hf"
$env:HUGGINGFACE_HUB_CACHE  = "$Cache\hf\hub"
$env:TORCH_HOME             = "$Cache\torch"
$env:XDG_CACHE_HOME         = "$Cache"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TMP = "$Root\.tmp"; $env:TEMP = "$Root\.tmp"
New-Item -ItemType Directory -Force -Path "$Root\.tmp" | Out-Null
Set-Location $Root
# Real Nexa = the guided recognition flow (same format as the live test), the PRODUCTION consumer.
& "$Root\.venv\Scripts\python.exe" "$Root\scripts\run_baby.py" @args

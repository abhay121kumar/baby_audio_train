# Launch Nexa BENCHMARK mode (no DB writes, no recognition retries) in a visible console. E: only (Rule 1).
# powershell -ExecutionPolicy Bypass -File ...\scripts\run_benchmark.ps1  [letters...]
$ErrorActionPreference = "Stop"
$Root  = "E:\personal_project_2.o\baby_ai"
$Cache = "$Root\.venv\cache"
$env:HF_HOME = "$Cache\hf"; $env:XDG_CACHE_HOME = "$Cache"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TMP = "$Root\.tmp"; $env:TEMP = "$Root\.tmp"
New-Item -ItemType Directory -Force -Path "$Root\.tmp" | Out-Null
Set-Location $Root
& "$Root\.venv\Scripts\python.exe" "$Root\scripts\train_letters.py" --benchmark @args

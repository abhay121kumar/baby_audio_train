# Launch guided letter enrollment in a visible console. All temp/caches on E: (Rule 1).
# powershell -ExecutionPolicy Bypass -File ...\scripts\run_enroll.ps1 A B C
$ErrorActionPreference = "Stop"
$Root  = "E:\personal_project_2.o\baby_ai"
$Cache = "$Root\.venv\cache"
$env:HF_HOME = "$Cache\hf"; $env:XDG_CACHE_HOME = "$Cache"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TMP = "$Root\.tmp"; $env:TEMP = "$Root\.tmp"
New-Item -ItemType Directory -Force -Path "$Root\.tmp" | Out-Null
Set-Location $Root
& "$Root\.venv\Scripts\python.exe" "$Root\scripts\enroll_letters.py" @args

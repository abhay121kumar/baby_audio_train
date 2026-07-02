# Launch the ISOLATED consonant probe (Phase 1: M N S F) in a visible console. E: only (Rule 1).
#   enroll:    powershell -ExecutionPolicy Bypass -File ...\scripts\run_consonant_probe.ps1
#   benchmark: powershell -ExecutionPolicy Bypass -File ...\scripts\run_consonant_probe.ps1 --benchmark
# Separate DB (baby_state.db.consonant-probe-v1) + separate log; does NOT touch the locked vowel DB.
$ErrorActionPreference = "Stop"
$Root  = "E:\personal_project_2.o\baby_ai"
$Cache = "$Root\.venv\cache"
$env:HF_HOME = "$Cache\hf"; $env:XDG_CACHE_HOME = "$Cache"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TMP = "$Root\.tmp"; $env:TEMP = "$Root\.tmp"
New-Item -ItemType Directory -Force -Path "$Root\.tmp" | Out-Null
Set-Location $Root
& "$Root\.venv\Scripts\python.exe" "$Root\scripts\consonant_probe.py" @args

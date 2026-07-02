# Launch the ISOLATED label-collapse test in a visible console. E: only (Rule 1).
#   M: powershell -ExecutionPolicy Bypass -File ...\scripts\run_labelcollapse.ps1 --token m
#   N: powershell -ExecutionPolicy Bypass -File ...\scripts\run_labelcollapse.ps1 --token n
# Fully isolated: own eval/<token>_labelcollapse_v1 + own log; touches NOTHING production (Rule 11).
$ErrorActionPreference = "Stop"
$Root  = "E:\personal_project_2.o\baby_ai"
$Cache = "$Root\.venv\cache"
$env:HF_HOME = "$Cache\hf"; $env:XDG_CACHE_HOME = "$Cache"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TMP = "$Root\.tmp"; $env:TEMP = "$Root\.tmp"
New-Item -ItemType Directory -Force -Path "$Root\.tmp" | Out-Null
Set-Location $Root
& "$Root\.venv\Scripts\python.exe" "$Root\scripts\probe_m_labelcollapse.py" @args

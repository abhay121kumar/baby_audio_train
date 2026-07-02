# Run the interactive hearing calibration. All caches + temp on E: (Rule 1, never C:).
# powershell -ExecutionPolicy Bypass -File E:\personal_project_2.o\baby_ai\scripts\run_calibrate.ps1
$ErrorActionPreference = "Stop"
$Root  = "E:\personal_project_2.o\baby_ai"
$Cache = "$Root\.venv\cache"
$env:HF_HOME                = "$Cache\hf"
$env:HUGGINGFACE_HUB_CACHE  = "$Cache\hf\hub"
$env:TORCH_HOME             = "$Cache\torch"
$env:XDG_CACHE_HOME         = "$Cache"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TMP  = "$Root\.tmp"          # keep ALL temp on E:
$env:TEMP = "$Root\.tmp"
New-Item -ItemType Directory -Force -Path "$Root\.tmp" | Out-Null
Set-Location $Root
& "$Root\.venv\Scripts\python.exe" "$Root\scripts\calibrate_hearing.py"

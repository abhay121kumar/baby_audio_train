# Record Nexa's PERSONAL single-speaker voice CORPUS (letter-names, 7-style variety) into eval\v2_raw.
#
# THIN LAUNCHER around the ONE blessed capture path -- train_letters.py --benchmark --save-raw.
# Rule 15: this adds NO new capture UI/format/display. It ONLY presets the corpus directory and reuses the
# canonical BENCHMARK rendering (prompt -> speak -> type-to-confirm -> save raw). Same kind of wrapper as
# run_benchmark.ps1. All on E: (Rule 1). Recognition results shown for untrained letters are IRRELEVANT here
# -- the goal is the saved raw .npy clips (labelled by what you TYPE). Filenames are timestamped so multiple
# SITTINGS accumulate (cross-session corpus, F008-safe).
#
# Usage (pass the batch of letters to record this sitting):
#   powershell -ExecutionPolicy Bypass -File scripts\run_record_corpus.ps1  b c d e g p t v z
#   powershell -ExecutionPolicy Bypass -File scripts\run_record_corpus.ps1  a b c d e f g h i j k l m n o p q r s t u v w x y z
$ErrorActionPreference = "Stop"
$Root  = "E:\personal_project_2.o\baby_ai"
$Cache = "$Root\.venv\cache"
$env:HF_HOME = "$Cache\hf"; $env:XDG_CACHE_HOME = "$Cache"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TMP = "$Root\.tmp"; $env:TEMP = "$Root\.tmp"
New-Item -ItemType Directory -Force -Path "$Root\.tmp" | Out-Null
Set-Location $Root
if ($args.Count -eq 0) {
    Write-Host "Pass the letters to record, e.g.:  run_record_corpus.ps1 b c d e g p t v z" -ForegroundColor Yellow
    exit 1
}
& "$Root\.venv\Scripts\python.exe" "$Root\scripts\train_letters.py" --benchmark --save-raw "eval\v2_raw" @args

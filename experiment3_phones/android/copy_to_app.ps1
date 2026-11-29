# copy_to_app.ps1
# Copies the exported phone models, test sets and expected_f1.json from results\ into the
# Android app's assets folder, renamed to the names MainActivity.kt expects.
#
# Run from the experiment3_phones folder:
#   powershell -ExecutionPolicy Bypass -File android\copy_to_app.ps1
# If the Android project is somewhere else, add -AppDir "C:\path\to\SpamBench"

# Settings ---------------------------------------------------

param(
    [string] $AppDir = (Join-Path $env:USERPROFILE "AndroidStudioProjects\SpamBench"),
    [string] $ResultsDir = "..\experiment1_lightweight_models\results"
)

$Models = @("tinybert", "mobilebert", "distilbert", "bert")

# These only go on the phone as int8, their fp32 files are too big (about 270 MB and 440 MB)
$Int8Only = @("distilbert", "bert")

# Copy ---------------------------------------------------

$Assets = Join-Path $AppDir "app\src\main\assets"
New-Item -ItemType Directory -Force -Path $Assets | Out-Null

# Clear out any model files already in assets so only this run's files get installed
Get-ChildItem $Assets -Include *.onnx, test_tokens_*.json, expected_f1.json -Recurse | Remove-Item -Force

$copied = 0
foreach ($m in $Models) {
    $files = [ordered]@{}
    if ($Int8Only -notcontains $m) {
        $files[(Join-Path $ResultsDir "$m\model_fp32.onnx")] = "${m}_fp32.onnx"
    }
    $files[(Join-Path $ResultsDir "$m\model_int8.onnx")]  = "${m}_int8.onnx"
    $files[(Join-Path $ResultsDir "test_tokens_$m.json")] = "test_tokens_$m.json"

    foreach ($src in $files.Keys) {
        if (Test-Path $src) {
            Copy-Item $src (Join-Path $Assets $files[$src]) -Force
            Write-Host "Copied $src -> assets\$($files[$src])"
            $copied++
        } else {
            Write-Host "Missing $src (has run_model_comparison.py finished $m yet?)" -ForegroundColor Yellow
        }
    }
}

# Laptop F1 for every model, so the app can check the phone gets the same answer
$expected = Join-Path $ResultsDir "expected_f1.json"
if (Test-Path $expected) {
    Copy-Item $expected (Join-Path $Assets "expected_f1.json") -Force
    Write-Host "Copied $expected -> assets\expected_f1.json"
    $copied++
} else {
    Write-Host "Missing $expected, the app will skip its F1 check" -ForegroundColor Yellow
}

Write-Host "`nCopied $copied files (should be 11). In Android Studio, click Run to install on the connected phone."

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "python" }

foreach ($seed in @(42, 123, 2026)) {
    $env:RACFORMER_ABLATION_SEED = "$seed"
    & $Python -u ".\src\train_racformer_ablation.py"
    if ($LASTEXITCODE -ne 0) { throw "Ablation run failed for seed $seed" }
}
Remove-Item Env:RACFORMER_ABLATION_SEED -ErrorAction SilentlyContinue

& $Python -u ".\scripts\aggregate_ablation_results.py" --seeds 42 123 2026
if ($LASTEXITCODE -ne 0) { throw "Three-seed aggregation or manuscript comparison failed" }

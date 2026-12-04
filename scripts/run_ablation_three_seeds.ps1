$ErrorActionPreference = "Stop"
foreach ($seed in @(42, 123, 2026)) {
    $env:RACFORMER_ABLATION_SEED = "$seed"
    python .\src\train_racformer_ablation.py
    if ($LASTEXITCODE -ne 0) { throw "Ablation run failed for seed $seed" }
}
Remove-Item Env:RACFORMER_ABLATION_SEED -ErrorAction SilentlyContinue

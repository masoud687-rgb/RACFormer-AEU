param(
    [int[]]$Seeds = @(7, 21, 42, 77, 123),
    [int]$Epochs = 100,
    [int]$BatchSize = 64,
    [int]$Patience = 12,
    [string]$Data = ".\dataset\radioml_2016_prepared.npz",
    [string]$Out = ".\results\unseen_snr"
)
$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Benchmark = Join-Path $ProjectRoot "run_unseen_snr_benchmark.py"
$DataPath = Join-Path $ProjectRoot $Data
$OutPath = Join-Path $ProjectRoot $Out
$LogDir = Join-Path $OutPath "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
if (-not (Test-Path $Python)) { throw "Project virtual-environment Python not found: $Python" }
if (-not (Test-Path $Benchmark)) { throw "Benchmark script not found: $Benchmark" }
if (-not (Test-Path $DataPath)) { throw "Dataset not found: $DataPath" }

foreach ($seed in $Seeds) {
    foreach ($model in @("racformer", "cnn_lstm")) {
        $runDir = Join-Path (Join-Path (Join-Path $OutPath "interleaved") $model) ("seed_" + $seed)
        $summaryPath = Join-Path $runDir "test_summary.json"
        if (Test-Path $summaryPath) {
            try {
                $existing = Get-Content -Raw $summaryPath | ConvertFrom-Json
                $requiredFiles = @("best_model.pth", "training_history.csv", "test_predictions.npz", "per_snr_metrics.csv", "per_class_metrics.csv")
                $allArtifactsExist = $true
                foreach ($name in $requiredFiles) {
                    if (-not (Test-Path (Join-Path $runDir $name))) { $allArtifactsExist = $false }
                }
                if ($allArtifactsExist -and $existing.model -eq $model -and $existing.protocol -eq "interleaved" -and [int]$existing.seed -eq $seed -and [int]$existing.n_test -eq 110000) {
                    Write-Host "SKIP: valid saved result exists for $model / seed=$seed" -ForegroundColor Green
                    continue
                }
            } catch {
                Write-Host "Existing summary is unreadable/incomplete; rerunning $model / seed=$seed" -ForegroundColor Yellow
            }
        }

        $logPath = Join-Path $LogDir ("interleaved_{0}_seed{1}.log" -f $model, $seed)
        Write-Host ("START {0} | interleaved | seed={1}" -f $model, $seed) -ForegroundColor Cyan
        & $Python -u $Benchmark --data $DataPath --out $OutPath --model $model --protocol interleaved --seed $seed --split-seed 2026 --epochs $Epochs --batch-size $BatchSize --patience $Patience *> $logPath
        $processExitCode = $LASTEXITCODE

        $validSummary = $false
        if (Test-Path $summaryPath) {
            try {
                $summary = Get-Content -Raw $summaryPath | ConvertFrom-Json
                $requiredFiles = @("best_model.pth", "training_history.csv", "test_predictions.npz", "per_snr_metrics.csv", "per_class_metrics.csv")
                $allArtifactsExist = $true
                foreach ($name in $requiredFiles) {
                    if (-not (Test-Path (Join-Path $runDir $name))) { $allArtifactsExist = $false }
                }
                $validSummary = ($allArtifactsExist -and $summary.model -eq $model -and $summary.protocol -eq "interleaved" -and [int]$summary.seed -eq $seed -and [int]$summary.n_test -eq 110000 -and $null -ne $summary.accuracy -and $null -ne $summary.macro_f1)
            } catch { $validSummary = $false }
        }
        if (-not $validSummary) {
            Write-Host "Run did not produce a valid test_summary.json. Log: $logPath" -ForegroundColor Red
            if (Test-Path $logPath) { Get-Content $logPath -Tail 60 }
            throw "Incomplete run: $model / seed=$seed (process exit code=$processExitCode)"
        }
        if ($processExitCode -ne 0) {
            Write-Host "WARNING: Python returned exit code $processExitCode, but a complete result summary was saved and validated." -ForegroundColor Yellow
            Write-Host "Review log before publication: $logPath" -ForegroundColor Yellow
        } else {
            Write-Host "SUCCESS: $model / seed=$seed" -ForegroundColor Green
        }
        Write-Host ("Accuracy={0:P2}; Macro-F1={1:P2}; best epoch={2}" -f [double]$summary.accuracy, [double]$summary.macro_f1, [int]$summary.best_epoch)
        Write-Host "Log: $logPath"
    }
}
Write-Host ("Requested interleaved runs processed. Valid summaries are under: {0}\interleaved" -f $OutPath) -ForegroundColor Green

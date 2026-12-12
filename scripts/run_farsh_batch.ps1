<#
.SYNOPSIS
    Standalone batch generator for Qira'at Farsh tables across all unsupported Mushaf editions.
    Reads Qira'at rules from qeraat_data_simple.db + word coordinates from D:\editions\coordinates\,
    writes tables into D:\Qeraat\QuranData\farsh.db, and exports JSON into D:\books\farsh\.

.EXAMPLE
    # 1. Benchmark rule engine accuracy against existing madina farsh (read-only):
    .\run_farsh_batch.ps1 -BenchmarkMadina

    # 2. Generate Farsh for all 13 unsupported dedicated editions + visual QA samples:
    .\run_farsh_batch.ps1 -QaPages "3,4,50" -QaQarees "A,M,T"

    # 3. Generate specific editions only:
    .\run_farsh_batch.ps1 -Editions "hafs,oldMadina,shmrlyDoc"
#>
param(
    [string]$Editions = "",
    [string]$Qarees = "",
    [string]$QaPages = "",
    [string]$QaQarees = "A,M,T",
    [switch]$BenchmarkMadina,
    [switch]$NoSqlite,
    [switch]$NoJson
)

$ErrorActionPreference = "Stop"
Set-Location "D:\editions\scripts"

$pyArgs = @("-m", "word_align.generate_farsh")
if ($BenchmarkMadina) { $pyArgs += "--benchmark-madina" }
if ($Editions -ne "") { $pyArgs += @("--editions", $Editions) }
if ($Qarees -ne "") { $pyArgs += @("--qarees", $Qarees) }
if ($QaPages -ne "") { $pyArgs += @("--qa-pages", $QaPages, "--qa-qarees", $QaQarees) }
if ($NoSqlite) { $pyArgs += "--no-sqlite" }
if ($NoJson) { $pyArgs += "--no-json" }

Write-Host "Running: python $($pyArgs -join ' ')" -ForegroundColor Cyan
& python @pyArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host "Farsh batch exited with code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "Done! SQLite: D:\Qeraat\QuranData\farsh.db | JSON: D:\books\farsh\" -ForegroundColor Green

<#
.SYNOPSIS
    Standalone batch runner for building Quran edition word & ayah coordinates
    inside D:\editions\coordinates\ with smart similarity-based inheritance.

.EXAMPLE
    # 1. Bootstrap existing bases + scan all editions for similarity (fast ~30s):
    .\run_coordinates_batch.ps1 -ScanOnly

    # 2. Full unattended batch alignment for all distinct editions (resumable):
    .\run_coordinates_batch.ps1 -Workers 8

    # 3. Align specific editions only:
    .\run_coordinates_batch.ps1 -Editions "hafs,shmrly_nahas_hafs_qasr" -Workers 8
#>
param(
    [switch]$BootstrapOnly,
    [switch]$ScanOnly,
    [switch]$Force,
    [switch]$RandomSample,
    [string]$Editions = "",
    [string]$Pages = "",
    [int]$Workers = 8,
    [int]$QaSamples = 3
)

$ErrorActionPreference = "Stop"
Set-Location "D:\editions\scripts"

$pyArgs = @("-m", "word_align.batch_coordinates", "--workers", "$Workers", "--qa-samples", "$QaSamples")
if ($BootstrapOnly) { $pyArgs += @("--bootstrap", "--scan-only") }
elseif ($ScanOnly) { $pyArgs += @("--bootstrap", "--scan-only") }
else { $pyArgs += "--bootstrap" }

if ($Force) { $pyArgs += "--force" }
if ($RandomSample) { $pyArgs += "--random-sample" }
if ($Editions -ne "") { $pyArgs += @("--editions", $Editions) }
if ($Pages -ne "") { $pyArgs += @("--pages", $Pages) }

Write-Host "Running: python $($pyArgs -join ' ')" -ForegroundColor Cyan
& python @pyArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host "Batch exited with code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "Done! Manifest: D:\editions\coordinates\manifest.json" -ForegroundColor Green

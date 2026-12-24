param(
    [string]$JamShieldRaw = "..\JamShield-Dataset\data",
    [string]$PrivateRaw = "",
    [string]$Out = "runs",
    [switch]$Smoke
)

$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
$smokeFlag = if ($Smoke) { @("--smoke") } else { @() }

& $py -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check failed" }
& $py test_review.py
if ($LASTEXITCODE -ne 0) { throw "test_review failed" }

$protocols = if ($PrivateRaw -ne "") { @("A", "B1", "B2", "C1", "C2") } else { @("A", "B1", "B2") }
foreach ($p in $protocols) {
    $raw = if ($p -in @("C1", "C2")) { $PrivateRaw } else { $JamShieldRaw }
    & $py run.py prepare $p --raw $raw --out $Out
    if ($LASTEXITCODE -ne 0) { throw "prepare $p failed" }
    & $py run.py train $p --raw $raw --out $Out @smokeFlag
    if ($LASTEXITCODE -ne 0) { throw "train $p failed" }
    & $py run.py evaluate $p --raw $raw --out $Out @smokeFlag
    if ($LASTEXITCODE -ne 0) { throw "evaluate $p failed" }
    & $py run.py verify $p --out $Out @smokeFlag
    Write-Output "verify $p exit=$LASTEXITCODE"
}

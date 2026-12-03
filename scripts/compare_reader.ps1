# Run from the BinaryAlign checkout on the training PC.
param(
    [string]$Current = "runs/all_langs/training/checkpoints/model-pretrain-step50000.ckpt",
    [string]$Candidate = "runs/multilingual_expanded/training/checkpoints/model-pretrain-step50000.ckpt",
    [string]$Python,
    [switch]$NoOpen
)
$ErrorActionPreference = "Stop"
function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE." }
}

$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    foreach ($file in @($Current, $Candidate)) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Checkpoint missing: $file. Supply -Current and -Candidate to use different paths." }
    }
    if (!$Python) {
        $Python = "python"
        if ($env:CONDA_DEFAULT_ENV -ne "binaryalign" -and (Get-Command conda -ErrorAction SilentlyContinue)) {
            $envList = conda env list --json | ConvertFrom-Json
            $envDir = $envList.envs | Where-Object { (Split-Path -Leaf $_) -eq "binaryalign" } | Select-Object -First 1
            if ($envDir) { $Python = Join-Path $envDir "python.exe" }
        }
    }
    Invoke-Checked $Python @("-c", "import torch, transformers, spacy; print('CUDA available:', torch.cuda.is_available())")
    $revision = "436b15abe9e3e94118e4fa26dda7a32695611311"
    $cache = Join-Path $root "runs/reader-evaluation-tools"
    $checkout = Join-Path $cache $revision
    if (!(Test-Path -LiteralPath $checkout)) {
        New-Item -ItemType Directory -Force $cache | Out-Null
        $stage = Join-Path $cache ([guid]::NewGuid().ToString())
        try {
            Invoke-Checked git @("clone","--quiet","--depth","1","--branch","test/reader-checkpoint-comparison","https://github.com/loganbrenningmeyer/babeling.git",$stage)
            Invoke-Checked git @("-C",$stage,"fetch","--quiet","--depth","1","origin",$revision)
            Invoke-Checked git @("-C",$stage,"checkout","--quiet","--detach",$revision)
            Move-Item -LiteralPath $stage -Destination $checkout
        } finally {
            if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
        }
    }
    $head = git -C $checkout rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -ne $revision) { throw "Unexpected evaluation checkout at $checkout." }
    Invoke-Checked $Python @("-m","pip","install","matplotlib","modal","pydantic>=2")
    foreach ($model in @("en_core_web_sm","fr_core_news_sm","es_core_news_sm","it_core_news_sm","de_core_news_sm")) {
        & $Python -c "import importlib.metadata as m, sys; sys.exit(not any(d.metadata['Name'].replace('-','_') == '$model' and d.version == '3.8.0' for d in m.distributions() if d.metadata['Name']))"
        if ($LASTEXITCODE -ne 0) {
            Invoke-Checked $Python @("-m","pip","install","https://github.com/explosion/spacy-models/releases/download/$model-3.8.0/$model-3.8.0-py3-none-any.whl")
        }
    }
    $out = Join-Path $root "runs/reader-comparison-output"
    Invoke-Checked $Python @((Join-Path $checkout "testing/binaryalign/compare_reader_checkpoints.py"),"--current",$Current,"--candidate",$Candidate,"--output",$out)
    $report = Join-Path $out "report.md"
    Write-Host "Report: $report"
    if (!$NoOpen) { Invoke-Item -LiteralPath $report }
} finally {
    Pop-Location
}

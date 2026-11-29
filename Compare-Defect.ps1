param(
    [Parameter(Mandatory = $true)] [string] $Checkpoint,
    [ValidateRange(1, 10000)] [int] $Runs = 100,
    [ValidateRange(1, 64)] [int] $Envs = 8,
    [ValidateSet('cuda', 'cpu')] [string] $Device = 'cuda',
    [ValidateNotNullOrEmpty()] [string] $SeedPrefix = 'FIXEVAL',
    [string] $OutputDir
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'
$baseline = Join-Path $project 'weights\files_v1\student_e_v165018.pt'
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint not found: $Checkpoint" }
if (-not (Test-Path -LiteralPath $baseline -PathType Leaf)) { throw "Original checkpoint not found: $baseline" }
$candidate = (Get-Item -LiteralPath $Checkpoint).FullName
if (-not $OutputDir) {
    $name = 'comparison-{0}-{1}' -f (Get-Date -Format 'yyyyMMdd-HHmmss'), ([guid]::NewGuid().ToString('N').Substring(0, 6))
    $OutputDir = Join-Path $project (Join-Path 'out\comparisons' $name)
} elseif (-not [IO.Path]::IsPathRooted($OutputDir)) {
    $OutputDir = Join-Path (Get-Location).Path $OutputDir
}
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
if ((Test-Path -LiteralPath $OutputDir) -and @(Get-ChildItem -LiteralPath $OutputDir -Force).Count) {
    throw "Comparison directory is not empty: $OutputDir"
}
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$oldDir = Join-Path $OutputDir 'original'
$newDir = Join-Path $OutputDir 'candidate'

$variables = @('STS2_GAME_DIR', 'STS2_USER_DIR', 'DOTNET_ROOT', 'PYTHONIOENCODING')
$original = @{}
foreach ($name in $variables) { $original[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    $env:STS2_GAME_DIR = Join-Path $project '.local\game-v0.111.1'
    $env:STS2_USER_DIR = Join-Path $project '.local\game-user'
    $env:DOTNET_ROOT = Join-Path $project '.local\dotnet'
    $env:PYTHONIOENCODING = 'utf-8'
    Push-Location (Join-Path $project 'game-v0.111.0')
    try {
        foreach ($item in @(@('Original', $baseline, $oldDir), @('Candidate', $candidate, $newDir))) {
            Write-Host "Evaluating $($item[0]) on $Runs seeds..."
            & $python -X utf8 -I tools/ability_test.py --character DEFECT --ckpt $item[1] --asc 10-10 --runs $Runs --envs $Envs --device $Device --seed-prefix $SeedPrefix --out $item[2]
            if ($LASTEXITCODE -ne 0) { throw "$($item[0]) evaluation failed." }
        }
        $expectedSeeds = @(0..($Runs - 1) | ForEach-Object { '{0}{1:D4}' -f $SeedPrefix, $_ } | Sort-Object)
        foreach ($folder in @($oldDir, $newDir)) {
            $records = @(Get-Content -LiteralPath (Join-Path $folder 'runs_s0.jsonl') | ForEach-Object { $_ | ConvertFrom-Json })
            $actualSeeds = @($records | ForEach-Object { $_.seed } | Sort-Object)
            if ($records.Count -ne $Runs -or (Compare-Object -ReferenceObject $expectedSeeds -DifferenceObject $actualSeeds)) {
                throw "Evaluation results are incomplete or have mismatched seeds: $folder"
            }
        }
        $summary = Join-Path $OutputDir 'comparison.json'
        & $python -X utf8 -I tools/ability_compare.py $oldDir $newDir --asc 10 --json $summary
        if ($LASTEXITCODE -ne 0) { throw 'Could not summarize the comparison.' }
        Write-Host "Detailed comparison: $summary"
        Write-Host "Individual results and replays: $OutputDir"
    } finally {
        Pop-Location
    }
} finally {
    foreach ($name in $variables) { [Environment]::SetEnvironmentVariable($name, $original[$name], 'Process') }
}

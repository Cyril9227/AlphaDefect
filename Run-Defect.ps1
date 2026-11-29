param(
    [ValidateRange(1, 10000)] [int] $Runs = 2,
    [ValidateRange(1, 64)] [int] $Envs = 2,
    [ValidateSet('cuda', 'cpu')] [string] $Device = 'cuda',
    [string] $Checkpoint,
    [ValidateNotNullOrEmpty()] [string] $SeedPrefix = 'TEST',
    [string] $OutputDir
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$code = Join-Path $project 'game-v0.111.0'
$python = Join-Path $project '.venv\Scripts\python.exe'
if (-not $Checkpoint) {
    $Checkpoint = Join-Path $project 'weights\files_v1\student_e_v165018.pt'
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}
$checkpointPath = (Get-Item -LiteralPath $Checkpoint).FullName
if (-not $OutputDir) {
    $runName = 'run-{0}-{1}' -f (Get-Date -Format 'yyyyMMdd-HHmmss'), ([guid]::NewGuid().ToString('N').Substring(0, 6))
    $OutputDir = Join-Path $project (Join-Path 'out\runs' $runName)
} else {
    if (-not [IO.Path]::IsPathRooted($OutputDir)) {
        $OutputDir = Join-Path (Get-Location).Path $OutputDir
    }
    $OutputDir = [IO.Path]::GetFullPath($OutputDir)
}

$variables = @('STS2_GAME_DIR', 'STS2_USER_DIR', 'STS2_PCK', 'DOTNET_ROOT', 'PYTHONIOENCODING')
$original = @{}
foreach ($name in $variables) {
    $original[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

try {
    $env:STS2_GAME_DIR = Join-Path $project '.local\game-v0.111.1'
    $env:STS2_USER_DIR = Join-Path $project '.local\game-user'
    if (-not $env:STS2_PCK) {
        $env:STS2_PCK = 'C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\SlayTheSpire2.pck'
    }
    $env:DOTNET_ROOT = Join-Path $project '.local\dotnet'
    $env:PYTHONIOENCODING = 'utf-8'
    Push-Location $code
    try {
        & $python -X utf8 -I tools/ability_test.py --character DEFECT --ckpt $checkpointPath --asc 10-10 --runs $Runs --envs $Envs --device $Device --seed-prefix $SeedPrefix --out $OutputDir
        if ($LASTEXITCODE -ne 0) { throw 'The evaluation failed.' }
        $replays = Join-Path $OutputDir 'A10\replays'
        $viewer = Join-Path $OutputDir 'viewer'
        & $python -X utf8 -I tools/replay_viewer.py --no-pull --src $replays --out $viewer
        if ($LASTEXITCODE -ne 0) { throw 'The replay viewer could not be generated.' }
        Write-Host "Replay viewer: $(Join-Path $viewer 'index.html')"
        Write-Host "Results: $(Join-Path $OutputDir 'runs_s0.jsonl')"
    } finally {
        Pop-Location
    }
} finally {
    foreach ($name in $variables) {
        [Environment]::SetEnvironmentVariable($name, $original[$name], 'Process')
    }
}

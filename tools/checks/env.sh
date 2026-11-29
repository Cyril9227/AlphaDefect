# Environment for the local engine port (same as ironclad/experiment.py run_games: STS2_GAME_DIR, STS2_USER_DIR; dotnet from the repo's .local/dotnet)
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DOTNET_ROOT="$R/.local/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export STS2_GAME_DIR="$R/.local/game-v0.111.1" STS2_USER_DIR="$R/.local/game-user"
DOTNET="$R/.local/dotnet/dotnet.exe"
NEW_DLL="$R/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
OLD_DLL="$R/game-v0.111.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"

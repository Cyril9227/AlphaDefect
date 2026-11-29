#!/bin/bash
# Build the local engine (upstream v0.113.1 engine source ported to game v0.111.1).
# Uses the .NET SDK in .local/dotnet and the game files in .local/game-v0.111.1.
# Rebuild after moving the repository: the build records the absolute path of engine/catalog/vocab.txt.
set -e
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DOTNET_ROOT="$R/.local/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_CLI_HOME="$R/.local/dotnet-home"
GAME_DIR="$R/.local/game-v0.111.1"
command -v cygpath >/dev/null && GAME_DIR="$(cygpath -m "$GAME_DIR")"
cd "$R/engine/Sts2Headless"
"$R/.local/dotnet/dotnet.exe" build -c Release -p:Sts2GameVersion=v0.111.1 -p:Sts2GameDir="$GAME_DIR" "$@"

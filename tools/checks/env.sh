# 运行本地移植引擎的环境（与 ironclad/experiment.py run_games 相同：STS2_GAME_DIR、STS2_USER_DIR，dotnet 用仓库里的 .local/dotnet）
R=/c/Users/cyril/projets_perso/AlphaDefect
export DOTNET_ROOT="$R/.local/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export STS2_GAME_DIR="$R/.local/game-v0.111.1" STS2_USER_DIR="$R/.local/game-user"
DOTNET="$R/.local/dotnet/dotnet.exe"
NEW_DLL="$R/game-v0.111.1/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
OLD_DLL="$R/game-v0.111.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"

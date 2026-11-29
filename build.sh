#!/bin/bash
# 构建本地移植引擎（v0.113.1 引擎源码，针对游戏 v0.111.1）
R=/c/Users/cyril/projets_perso/AlphaDefect
export DOTNET_ROOT="$R/.local/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_CLI_HOME="$R/.local/dotnet-home"
cd "$R/game-v0.111.1/engine/Sts2Headless"
"$R/.local/dotnet/dotnet.exe" build -c Release -p:Sts2GameVersion=v0.111.1 -p:Sts2GameDir="C:/Users/cyril/projets_perso/AlphaDefect/.local/game-v0.111.1" "$@"

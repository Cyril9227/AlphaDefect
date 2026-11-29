namespace Sts2Headless;

/// <summary>
/// Godot 路径到本地磁盘的映射：res:// 指向从 pck 提取出的资源目录，user:// 指向训练专用的数据目录（不碰玩家存档）。
/// </summary>
public static class VirtualFs
{
    public static string ResDir => Path.Combine(GameAssemblies.Dir, "res");
    // 本地移植（game-v0.111.1）：与 game-v0.111.0 的本地补丁相同，STS2_USER_DIR 优先
    public static string UserDir { get; } = System.Environment.GetEnvironmentVariable("STS2_USER_DIR")
        ?? Path.Combine(System.Environment.GetFolderPath(System.Environment.SpecialFolder.UserProfile), ".local/share/sls2/user");

    public static string Map(string path)
    {
        if (path.StartsWith("res://")) return Path.Combine(ResDir, path["res://".Length..]);
        if (path.StartsWith("user://")) return Path.Combine(UserDir, path["user://".Length..]);
        return path;
    }
}

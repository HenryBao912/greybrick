using System;
using System.IO;
using UnityEngine;

// Appends one line per measurement to results/unity_runs.jsonl,
// in the same style as results/runs.jsonl. Ids are u0001, u0002, ...
public static class RunLog
{
    // In the editor: the repo's results/ folder (unity/Assets -> unity -> repo root -> results).
    // In a built player: the file named after "-runlog" on the command line.
    static string LogPath
    {
        get
        {
            string given = Argument("-runlog");
            if (given != null) return given;
            return Path.GetFullPath(Path.Combine(Application.dataPath, "../../results/unity_runs.jsonl"));
        }
    }

    // The value that follows `name` on the command line, or null.
    public static string Argument(string name)
    {
        string[] args = Environment.GetCommandLineArgs();
        for (int i = 0; i + 1 < args.Length; i++)
            if (args[i] == name) return args[i + 1];
        return null;
    }

    // True if `name` is on the command line.
    public static bool HasFlag(string name)
    {
        return Array.IndexOf(Environment.GetCommandLineArgs(), name) >= 0;
    }

    // fields: JSON members without the outer braces, for example "\"decode_ms\": 12.3".
    // Returns the run id (the line number in the file).
    public static string Append(string name, string fields)
    {
        int lines = File.Exists(LogPath) ? File.ReadAllLines(LogPath).Length : 0;
        string id = "u" + (lines + 1).ToString("D4");
        string time = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
        string line = "{\"run_id\": \"" + id + "\", \"time\": \"" + time + "\", \"method\": \"unity\", "
                    + "\"name\": \"" + name + "\", " + fields + "}\n";
        File.AppendAllText(LogPath, line);
        return id;
    }

    // A number for a JSON line: a dot as the decimal mark on every machine.
    public static string Num(double value, string format = "F4")
    {
        return value.ToString(format, System.Globalization.CultureInfo.InvariantCulture);
    }
}

"""The Unity many-materials scene on the iPhone, as a table: results/figures/unity_phone_table.md.

Usage: scripts/unity_phone_report.py
Reads results/phone/iphone17promax_unity.jsonl (scripts/unity_phone.py pull). It uses the last record of each of the
three parts (check, back to back, on screen) whose conditions_ok is true. The rules of each number are in the "how"
field of its record, written by unity/Assets/Scripts/ManyDemoPhone.cs.
"""
import json

SOURCE, OUT = "results/phone/iphone17promax_unity.jsonl", "results/figures/unity_phone_table.md"
ARRANGEMENTS = ["floor", "walls", "walk"]


def main():
    records = [json.loads(line) for line in open(SOURCE) if line.strip()]
    last = {}
    for r in records:
        if r["conditions_ok"]:
            last[r["name"]] = r
    check, back, screen = (last[n] for n in ("phone_many_cache_check", "phone_many_timing_back_to_back", "phone_many_timing_on_screen"))
    out = ["# The Unity scene with one to eight materials on an iPhone", "",
           "%s (%s), %s, Unity %s, screen %dx%d at %g Hz, quality level %s. Records %s, %s and %s of `%s`." % (
               back["device_model"], back["gpu"], back["os"], back["unity"], back["screen"][0], back["screen"][1], back["refresh_hz"],
               back["quality_level"], check["run_id"], back["run_id"], screen["run_id"], SOURCE),
           "State of the phone in the timing parts: thermal state %s at the start and %s at the worst, battery %s, low power mode %s, no call, %d interruptions." % (
               back["thermal_state_start"], max(back["thermal_state_worst"], screen["thermal_state_worst"], key=["nominal", "fair", "serious", "critical"].index),
               back["battery_status"].lower(), "on" if back["low_power_mode"] else "off", back["app_interruptions"] + screen["app_interruptions"]),
           "One round (%d). The Mac numbers of the same scene are in `results/figures/unity_many_table.md`; the two are not the same picture size." % back["rounds"], "",
           "## GPU time per frame, frames drawn back to back off screen at the screen's size", "",
           "ms per frame. \"cache\" is the texel cache of codec A (64,64 decoder) with 628 or 2,512 tiles, stored as RGBA8 or as ASTC 4x4. \"ASTC\" is the scene with ASTC textures at the same quality.",
           "floor and walls: still camera. walk: the camera goes along the walls and back, every cache starts empty.", "",
           "| view | materials | ASTC | cache 628, RGBA8 | cache 628, ASTC | cache 2,512, RGBA8 | cache 2,512, ASTC | cache / ASTC, smallest to largest | tiles dropped per frame (the four caches) |",
           "|" + "---|" * 9]
    ratios = {}
    for a in ARRANGEMENTS:
        for n in sorted({r["materials"] for r in back["rows"]}):
            rows = [r for r in back["rows"] if r["arrangement"] == a and r["materials"] == n]
            astc = next(r for r in rows if r["mode"] == "astc")["ms_per_frame_median"]
            cache = [next(r for r in rows if r["mode"] == "cache" and r["capacity_tiles"] == cap and r["cache_is_astc"] == comp)
                     for cap in (628, 2512) for comp in (False, True)]
            ms = [r["ms_per_frame_median"] for r in cache]
            ratios[(a, n)] = (min(ms) / astc, max(ms) / astc)
            out.append("| %s | %d | %.2f | %s | %.1fx to %.1fx | %s |" % (a, n, astc, " | ".join("%.2f" % v for v in ms), min(ms) / astc, max(ms) / astc,
                                                                    ", ".join("%.1f" % r["tiles_dropped_per_frame_rounds"][0] for r in cache)))
    out += ["", "A dropped tile is one that the view asked for and the cache had no slot for in that frame: the picture then shows a coarser level there.", "",
            "## On the screen at %g Hz" % screen["refresh_hz"], "",
            "The player's own frames, 600 per row after 200 that are not counted. A frame is late when its interval is more than 1.5 times %.2f ms." % screen["expected_interval_ms"], "",
            "| view | materials | mode | frame interval median, ms | 99th percentile, ms | late frames of 600 | CPU main thread median, ms |", "|" + "---|" * 7]
    for r in screen["rows"]:
        mode = "ASTC" if r["mode"] == "astc" else "cache %s, %s" % ("{:,}".format(r["capacity_tiles"]), "ASTC" if r.get("cache_is_astc") else "RGBA8")
        out.append("| %s | %d | %s | %.2f | %.2f | %d | %.2f |" % (r["arrangement"], r["materials"], mode, r["frame_interval_ms_median"],
                                                              r["frame_interval_ms_p99"], r["frames_late"], r["cpu_main_thread_ms_median"]))
    late = sum(r["frames_late"] for r in screen["rows"])
    out += ["", "Late frames in all %d rows: %d. The records also hold Unity's GPU frame time (`gpu_ms_*`). It is not in this table: for the cache rows it is "
            "near or above the frame interval while no frame is late, so it does not measure GPU work alone on this device." % (len(screen["rows"]), late), "",
            "## The picture", "",
            "| view | ASTC cache against RGBA8 cache, dB | RGBA8 cache against the ASTC textures, dB | cache complete (RGBA8, ASTC) | steps to fill |", "|" + "---|" * 5]
    for r in check["rows"]:
        out.append("| %s | %.2f | %.2f | %s | %s |" % (r["arrangement"], r["psnr_astc_cache_to_rgba8_cache_db"], r["psnr_rgba8_cache_to_astc_textures_db"],
                                                   ", ".join("yes" if c else "no" for c in r["cache_complete"]), ", ".join(str(s) for s in r["steps_to_fill"])))
    out += ["", "%s" % check["how"][0].upper() + check["how"][1:] + ".",
            "\"Not complete\" means that after the last step the view still asked for tiles that the cache of 2,512 tiles had no room for."]
    open(OUT, "w").write("\n".join(out) + "\n")
    lo = min(v[0] for v in ratios.values())
    hi = max(v[1] for v in ratios.values())
    still = [v for (a, n), v in ratios.items() if a != "walk"]
    walk = [v for (a, n), v in ratios.items() if a == "walk"]
    print("wrote %s: cache / ASTC %.1fx to %.1fx (still %.1fx to %.1fx, walk %.1fx to %.1fx), late frames %d" % (
        OUT, lo, hi, min(v[0] for v in still), max(v[1] for v in still), min(v[0] for v in walk), max(v[1] for v in walk), late))


if __name__ == "__main__":
    main()

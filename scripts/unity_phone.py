"""The Unity many-materials scene on an iPhone: build, sign, install, start the timing, fetch the records.

    python scripts/unity_phone.py build      Unity writes the Xcode project to unity/Build/ios (IosBuild.cs)
    python scripts/unity_phone.py xcode      xcodebuild, Release, signed for the connected phone
    python scripts/unity_phone.py install    the app goes to the phone
    python scripts/unity_phone.py run [-rounds N] [-width N]    starts the app with -autotime (the phone must be unlocked)
    python scripts/unity_phone.py pull       copies the records of the last `run` from the phone and adds the new
                                             lines to results/phone/iphone17promax_unity.jsonl
    python scripts/unity_phone.py pull --file unity_phone_runs.jsonl [--since "2026-12-03 12:00:00"]
                                             the same for runs started with the button on the phone
    python scripts/unity_phone.py log [--file NAME.jsonl]    prints the app's progress file of that run: what it did and
                                             when, and every error (works while the app runs)

For a run that counts: the phone unlocked, on the charger or not as you decide (the record says which), no call, low
power mode off, cool, and the app left alone on the screen until it shows the results (about ten minutes).
Each `run` writes its own file on the phone, so an earlier run that went wrong does not mix in. Every record
holds the state of the phone (thermal state, low power mode, calls, interruptions); `pull` adds a record whose
conditions_ok is false only with --keep-bad.

Needs macOS, Xcode, Unity with iOS Build Support, and a phone that is paired with this Mac and has Developer Mode on.
The data of the scene must be there: python scripts/unity_export.py materials.

The signing team is not in this repo. It is read from phone/GreybrickBench.swiftpm/Package.swift, where Xcode writes
it when a team is selected for the Swift benchmark (see phone/README.md), or from the variable DEVELOPMENT_TEAM.
The phone is the first connected iPhone that `xcrun devicectl list devices` shows, or the one named in DEVICE_ID.
The Unity build changes ProjectSettings.asset for the time of the build only; this script puts the folder back.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNITY_PROJECT = os.path.join(ROOT, "unity")
XCODE_PROJECT = os.path.join(UNITY_PROJECT, "Build", "ios")
DERIVED = os.path.join(UNITY_PROJECT, "Build", "ios_derived")
BUNDLE_ID = "bench.greybrick.unity"          # the same as IosBuild.BundleId
LAST_LOG = os.path.join(UNITY_PROJECT, "Build", "ios_last_log.txt")      # the file name of the last `run` (not in git)
RESULTS = os.path.join(ROOT, "results", "phone", "iphone17promax_unity.jsonl")

ENV = dict(os.environ)
if os.path.isdir("/Applications/Xcode.app/Contents/Developer"):
    ENV.setdefault("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")


def run(args, **kw):
    print("+ " + " ".join(a if " " not in a else '"%s"' % a for a in args[:6]) + (" ..." if len(args) > 6 else ""), flush=True)
    return subprocess.run(args, env=ENV, check=True, **kw)


def unity_binary():
    if os.environ.get("UNITY"):
        return os.environ["UNITY"]
    version = open(os.path.join(UNITY_PROJECT, "ProjectSettings", "ProjectVersion.txt")).read().split()[1]
    return "/Applications/Unity/Hub/Editor/%s/Unity.app/Contents/MacOS/Unity" % version


def team():
    if os.environ.get("DEVELOPMENT_TEAM"):
        return os.environ["DEVELOPMENT_TEAM"]
    text = open(os.path.join(ROOT, "phone", "GreybrickBench.swiftpm", "Package.swift")).read()
    found = re.search(r'teamIdentifier:\s*"([A-Z0-9]+)"', text)
    if not found:
        sys.exit("no signing team: select one in Xcode for phone/GreybrickBench.swiftpm, or set DEVELOPMENT_TEAM")
    return found.group(1)


def device():
    if os.environ.get("DEVICE_ID"):
        return os.environ["DEVICE_ID"]
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "devices.json")
        subprocess.run(["xcrun", "devicectl", "list", "devices", "--json-output", out], env=ENV, check=True,
                       stdout=subprocess.DEVNULL)
        devices = json.load(open(out))["result"]["devices"]
    for d in devices:
        hardware = d.get("hardwareProperties", {})
        if hardware.get("reality") == "physical" and hardware.get("deviceType") == "iPhone" \
                and d.get("connectionProperties", {}).get("pairingState") == "paired" and hardware.get("udid"):
            return hardware["udid"]
    sys.exit("no paired iPhone is connected")


def build():
    """Unity writes the Xcode project. The project settings and the editor's build target are put back afterwards."""
    settings = os.path.join(UNITY_PROJECT, "ProjectSettings")
    with tempfile.TemporaryDirectory() as tmp:
        keep = os.path.join(tmp, "ProjectSettings")
        shutil.copytree(settings, keep)
        try:
            run([unity_binary(), "-batchmode", "-buildTarget", "iOS", "-projectPath", UNITY_PROJECT,
                 "-executeMethod", "IosBuild.Run", "-quit", "-logFile", os.path.join(UNITY_PROJECT, "Logs", "ios_build.log")])
        finally:
            shutil.rmtree(settings)
            shutil.copytree(keep, settings)
            # Back to the Mac as the editor's build target, as the other checks and builds expect it.
            subprocess.run([unity_binary(), "-batchmode", "-buildTarget", "StandaloneOSX", "-projectPath", UNITY_PROJECT,
                            "-quit", "-logFile", os.path.join(UNITY_PROJECT, "Logs", "ios_build_back.log")], env=ENV)
            shutil.rmtree(settings)
            shutil.copytree(keep, settings)
    print("the Xcode project is in " + os.path.relpath(XCODE_PROJECT, ROOT))


def app_path():
    products = os.path.join(DERIVED, "Build", "Products", "Release-iphoneos")
    apps = [f for f in os.listdir(products) if f.endswith(".app")] if os.path.isdir(products) else []
    if not apps:
        sys.exit("no built app: run the xcode step first")
    return os.path.join(products, apps[0])


def xcode():
    run(["xcodebuild", "-project", os.path.join(XCODE_PROJECT, "Unity-iPhone.xcodeproj"), "-scheme", "Unity-iPhone",
         "-configuration", "Release", "-destination", "id=" + device(), "-derivedDataPath", DERIVED,
         "-allowProvisioningUpdates", "DEVELOPMENT_TEAM=" + team(), "CODE_SIGN_STYLE=Automatic", "build", "-quiet"])
    print("built " + os.path.relpath(app_path(), ROOT))


def install():
    run(["xcrun", "devicectl", "device", "install", "app", "--device", device(), app_path()], stdout=subprocess.DEVNULL)
    print("installed")


def unlocked(udid):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "lock.json")
        subprocess.run(["xcrun", "devicectl", "device", "info", "lockState", "--device", udid, "--json-output", out],
                       env=ENV, check=True, stdout=subprocess.DEVNULL)
        return json.load(open(out))["result"].get("passcodeRequired") is False


def start(arguments):
    if not unlocked(device()):
        sys.exit("the phone is locked: unlock it and leave it on the home screen, then run this again")
    # "--" ends devicectl's own arguments; what follows the bundle id goes to the app.
    name = "unity_phone_runs_%s.jsonl" % time.strftime("%Y%m%d_%H%M%S")
    words = ["-autotime", "-phonelog", name] + arguments
    # The same words three ways (arguments, and the variable GREYBRICK_ARGS): see PhoneArgs in ManyDemoPhone.cs.
    run(["xcrun", "devicectl", "device", "process", "launch", "--terminate-existing", "--device", device(),
         "--environment-variables", json.dumps({"GREYBRICK_ARGS": " ".join(words)}), "--", BUNDLE_ID] + words,
        stdout=subprocess.DEVNULL)
    with open(LAST_LOG, "w") as f:
        f.write(name + "\n")
    print("started; the timing takes several minutes. The phone shows the progress, and the results at the end.")


def copy_from_phone(udid, name, local):
    run(["xcrun", "devicectl", "device", "copy", "from", "--device", udid, "--domain-type", "appDataContainer",
         "--domain-identifier", BUNDLE_ID, "--source", "Documents/" + name, "--destination", local], stdout=subprocess.DEVNULL)


def last_name(arguments):
    if "--file" in arguments:
        return arguments[arguments.index("--file") + 1]
    if not os.path.exists(LAST_LOG):
        sys.exit("no run was started from this Mac: give --file NAME")
    return open(LAST_LOG).read().strip()


def log(arguments):
    name = os.path.splitext(last_name(arguments))[0] + ".log"
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, name)
        copy_from_phone(device(), name, local)
        print(open(local).read())


def pull(arguments):
    name = last_name(arguments)
    since = arguments[arguments.index("--since") + 1] if "--since" in arguments else ""
    keep_bad = "--keep-bad" in arguments
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, "unity_phone_runs.jsonl")
        udid = device()
        copy_from_phone(udid, name, local)
        lines = [l for l in open(local).read().splitlines() if l.strip()]
    have = [json.loads(l) for l in open(RESULTS)] if os.path.exists(RESULTS) else []
    seen = {(r["time"], r["name"]) for r in have}
    added = 0
    with open(RESULTS, "a") as f:
        for line in lines:
            if "/Users/" in line or udid in line:
                sys.exit("a record holds a private path or the device id; nothing more was added")
            record = json.loads(line)
            if (record["time"], record["name"]) in seen or record["time"] < since:
                continue
            if not record.get("conditions_ok", False) and not keep_bad:
                print("  left out, conditions_ok is false: %s  %s  (thermal %s, low power %s, calls %s, interruptions %s)" % (
                    record["time"], record["name"], record.get("thermal_state_worst"), record.get("low_power_mode"),
                    record.get("calls_active_most"), record.get("app_interruptions")))
                continue
            record["run_id"] = "ui%04d" % (len(have) + added + 1)        # numbered by its line in the results file
            f.write(json.dumps(record) + "\n")
            added += 1
            print("  %s  %s  %s" % (record["run_id"], record["time"], record["name"]))
    print("%d records on the phone, %d new -> %s" % (len(lines), added, os.path.relpath(RESULTS, ROOT)))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "build":
        build()
    elif step == "xcode":
        xcode()
    elif step == "install":
        install()
    elif step == "run":
        start(sys.argv[2:])
    elif step == "log":
        log(sys.argv[2:])
    elif step == "pull":
        pull(sys.argv[2:])
    else:
        sys.exit(__doc__)

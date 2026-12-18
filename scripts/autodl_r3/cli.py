"""Install or inspect the single user-approved R3 AutoDL queue."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import uuid

from .local import SOURCE
from .local import Client
from .wake import PROXY_KEYS

PROJECT = SOURCE.parents[1]
DEFAULT = PROJECT / "logs/autodl_r3_seed43_5k/continue_1217"
UNITS = ("autodl-r3-automation", "autodl-r3-codex-wake")


def private_json(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)


def unit(command, description):
    # All deployment paths are known local paths; systemd has no shell expansion here.
    encoded = " ".join('"' + str(x).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"' for x in command)
    return (
        "[Unit]\nDescription=" + description + "\nAfter=network-online.target\nWants=network-online.target\n\n"
        "[Service]\nType=simple\nWorkingDirectory=" + str(PROJECT) + "\nExecStart=" + encoded + "\n"
        "Restart=on-failure\nRestartSec=20\nKillMode=control-group\n\n"
        "[Install]\nWantedBy=default.target\n"
    )


def prepare(runtime, session):
    runtime.mkdir(parents=True, exist_ok=True)
    for name in ("approved.json", "local_hashes.json", "local_base.json"):
        if not (runtime / name).is_file():
            raise FileNotFoundError("missing audited runtime input " + name)
    session = str(uuid.UUID(session))
    env = {key: os.environ[key] for key in PROXY_KEYS if key in os.environ}
    if env:
        private_json(runtime / "network_env.json", env)
    private_json(
        runtime / "automation_settings.json", {"runtime": str(runtime), "project": str(PROJECT), "session": session}
    )
    commands = [
        ["/usr/bin/python3", "-u", str(SOURCE / "local.py"), "--runtime", str(runtime), "--project", str(PROJECT)],
        [
            "/usr/bin/python3",
            "-u",
            str(SOURCE / "wake.py"),
            "--runtime",
            str(runtime),
            "--project",
            str(PROJECT),
            "--session",
            session,
        ],
    ]
    descriptions = [
        "R3 AutoDL 10k/15k pipeline and verified result mirror",
        "Resume the approved Codex thread on R3 run events",
    ]
    for name, cmd, desc in zip(UNITS, commands, descriptions, strict=True):
        (runtime / (name + ".service")).write_text(unit(cmd, desc))
    return [runtime / (name + ".service") for name in UNITS]


def install(runtime, session):
    files = prepare(runtime, session)
    user_units = Path.home() / ".config/systemd/user"
    user_units.mkdir(parents=True, exist_ok=True)
    for file in files:
        (user_units / file.name).write_text(file.read_text())
    print(json.dumps(Client(runtime).upgrade_monitor()))
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    # Stop only the previous local pollers. The remote trainer is a detached process.
    for previous in ("autodl-r3-15k-1217.service", "autodl-wake-r3-1217.service"):
        loaded = subprocess.run(
            ["systemctl", "--user", "show", previous, "-p", "LoadState", "--value"],
            capture_output=True,
            text=True,
            check=False,
        )
        if loaded.stdout.strip() not in ("", "not-found"):
            subprocess.run(["systemctl", "--user", "stop", previous], check=False)
    subprocess.run(["systemctl", "--user", "enable", *[u + ".service" for u in UNITS]], check=True)
    subprocess.run(["systemctl", "--user", "restart", *[u + ".service" for u in UNITS]], check=True)
    print(json.dumps({"installed": list(UNITS), "runtime": str(runtime)}, ensure_ascii=False))


def status(runtime):
    data = {}
    for name in ("automation", "progress", "supervisor", "wake_events", "wake_status", "transfer_verified"):
        with contextlib.suppress(OSError, ValueError):
            data[name] = json.loads((runtime / (name + ".json")).read_text())
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "install", "status", "doctor"))
    parser.add_argument("--runtime", type=Path, default=DEFAULT)
    parser.add_argument("--session", default=os.environ.get("CODEX_THREAD_ID"))
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    if args.action == "status":
        status(runtime)
    elif args.action == "prepare":
        if args.session is None:
            raise ValueError("explicit current session UUID is required")
        print("\n".join(str(x) for x in prepare(runtime, args.session)))
    elif args.action == "install":
        if args.session is None:
            raise ValueError("explicit current session UUID is required")
        install(runtime, args.session)
    else:
        status(runtime)
        print(
            Client(runtime).python(
                "import sys,socket; print(socket.gethostname(),sys.executable,sys.version.split()[0])"
            )
        )
        subprocess.run(["/home/gml/.npm-global/bin/codex", "login", "status"], check=True)


if __name__ == "__main__":
    main()

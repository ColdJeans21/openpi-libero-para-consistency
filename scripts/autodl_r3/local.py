"""Persist the approved two-stage queue and mirror validated output over pinned SSH."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

try:
    from . import report
    from .result import FILES
    from .result import validate
except ImportError:
    import report
    from result import FILES
    from result import validate

HOST = "root@connect.bjb3.seetacloud.com"
HOSTNAME = "autodl-container-72mr0a9368-8f11967c"
REMOTE = "/root/autodl-tmp/artifacts/r3_continue_1217"
PYTHON = "/root/autodl-tmp/openpi/.venv/bin/python"
PROJECT = "/root/autodl-tmp/openpi"
ASSETS = (
    "run.py",
    "resume.py",
    "result.py",
    "probe.py",
    "audit.py",
    "egl.py",
    "server.py",
    "client.sh",
    "supervisor.py",
)
SOURCE = Path(__file__).resolve().parent
CHECK = 'test "$(hostname)" = ' + HOSTNAME + " || exit 45; "


class RemoteError(RuntimeError):
    pass


class RemoteCommandError(RemoteError):
    pass


class Client:
    def __init__(self, runtime):
        self.runtime = runtime
        self.ssh = [
            "/usr/bin/ssh",
            "-i",
            "/home/gml/.ssh/id_ed25519_autodl_openpi",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "HostKeyAlgorithms=ssh-ed25519",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=8",
            "-o",
            "ServerAliveCountMax=2",
            "-p",
            "22149",
        ]

    def request(self, cmd, payload=None):
        p = subprocess.run(
            [*self.ssh, HOST, CHECK + cmd], input=payload, text=True, capture_output=True, timeout=40, check=False
        )
        if p.returncode == 45:
            raise RemoteError("HOST_MISMATCH")
        if p.returncode:
            detail = (p.stderr or p.stdout or str(p.returncode))[-400:]
            if p.returncode != 255:
                raise RemoteCommandError(f"REMOTE_COMMAND_FAILED[{p.returncode}]: {detail}")
            raise RemoteError(detail)
        return p.stdout.strip()

    def python(self, code, payload=None):
        return self.request(
            "cd "
            + PROJECT
            + " && source /root/autodl-tmp/openpi_env.sh >/dev/null && "
            + PYTHON
            + " -c "
            + shlex.quote(code),
            payload,
        )

    def ensure(self):
        payload = {name: (SOURCE / name).read_text() for name in ASSETS}
        plan = json.loads((self.runtime / "approved.json").read_text())
        if plan["targets"] != [10000, 15000] or plan["train_seed"] != 43 or plan["eval_seed"] != 7:
            raise ValueError("plan must match the user-approved seed43 10k/15k run")
        payload["plan.json"] = json.dumps(plan)
        for name in ("local_hashes.json", "local_base.json"):
            payload[name] = (self.runtime / name).read_text()
        payload["source_sha256.json"] = json.dumps(
            {k: hashlib.sha256(v.encode()).hexdigest() for k, v in payload.items()}
        )
        return json.loads(self.python(DEPLOY, json.dumps(payload)))

    def snapshot(self):
        return json.loads(self.python(SNAPSHOT))

    def upgrade_monitor(self):
        result = json.loads(self.python(UPGRADE, (SOURCE / "supervisor.py").read_text()))
        if result["state"] in ("UPDATED", "NOT_RUNNING"):
            return self.ensure()
        return result

    def pull(self):
        dest = self.runtime / "cloud"
        dest.mkdir(exist_ok=True)
        subprocess.run(
            [
                "rsync",
                "-az",
                "--no-links",
                "--exclude=videos/",
                "--exclude=previous_evaluations/",
                "--exclude=__pycache__/",
                "--exclude=*.tmp",
                "--exclude=network_env.json",
                "-e",
                shlex.join(self.ssh),
                HOST + ":" + REMOTE + "/",
                str(dest) + "/",
            ],
            timeout=90,
            check=True,
        )

    def acknowledge(self, proof):
        code = (
            "from pathlib import Path; import sys; p=Path('"
            + REMOTE
            + "/mirrored.ok'); t=p.with_suffix('.tmp'); t.write_text(sys.stdin.read()); t.replace(p)"
        )
        self.python(code, json.dumps(proof))


DEPLOY = r"""
from pathlib import Path
import fcntl,json,os,subprocess as sp,sys,time
D=Path('/root/autodl-tmp/artifacts/r3_continue_1217')
items=json.load(sys.stdin)
def identity(pid):
 try:
  p=Path('/proc')/str(pid)
  stat=(p/'stat').read_text().rsplit(')',1)[1].split()
  if stat[0]=='Z':return None
  return {'pid':pid,'start':stat[19],'command':(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')}
 except OSError:return None
if D.exists():
 try: info=json.loads((D/'supervisor.pid').read_text())
 except (OSError,ValueError):info={}
 current=identity(info.get('pid',0))
 if current and current==info:
  print(json.dumps({'state':'ATTACHED','pid':current['pid']}));sys.exit()
else:
 g=sp.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
 jobs=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
 if '\n' in g or 'RTX PRO 6000' not in g or jobs:
  print(json.dumps({'state':'GPU_BUSY'}));sys.exit()
 _,mem,util=g.split(',')
 if int(mem)>=1000 or int(util)>=10:
  print(json.dumps({'state':'GPU_BUSY'}));sys.exit()
 D.mkdir(mode=0o700,parents=True)
 for key,value in items.items():(D/key).write_text(value)
lock=(D/'deploy.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
try: info=json.loads((D/'supervisor.pid').read_text())
except (OSError,ValueError):info={}
current=identity(info.get('pid',0))
if current and current==info:
 print(json.dumps({'state':'ATTACHED','pid':current['pid']}));sys.exit()
legacy=[]
for p in Path('/proc').iterdir():
 if p.name.isdigit():
  entry=identity(int(p.name))
  if entry and str(D/'run.py') in entry['command']:legacy.append(entry['pid'])
if len(legacy)>1:raise RuntimeError('multiple legacy drivers; refusing duplicate launch')
# The active driver's source and helpers remain frozen. Only the independent supervisor is installed.
tmp=D/'supervisor.tmp';tmp.write_text(items['supervisor.py']);tmp.replace(D/'supervisor.py')
cmd=[sys.executable,'-u',str(D/'supervisor.py')]
if legacy:cmd+=['--adopt-pid',str(legacy[0])]
with (D/'supervisor.log').open('a') as log:
 p=sp.Popen(cmd,cwd='/root/autodl-tmp/openpi',stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,start_new_session=True)
info=None
for _ in range(25):
 info=identity(p.pid)
 if info and str(D/'supervisor.py') in info['command']:break
 time.sleep(.04)
if info is None:raise RuntimeError('supervisor exited during startup')
(D/'supervisor.pid').write_text(json.dumps(info))
print(json.dumps({'state':'SUPERVISOR_STARTED','pid':p.pid,'legacy_pid':legacy[0] if legacy else None}))
"""

SNAPSHOT = r"""
from pathlib import Path
import json,os,time
D=Path('/root/autodl-tmp/artifacts/r3_continue_1217')
def read(path):
 try:return json.loads(path.read_text())
 except (OSError,ValueError):return {}
state=read(D/'state.json')
supervisor=read(D/'supervisor.json')
cp={}
for target in (10000,15000):
 p=Path('/root/autodl-tmp/checkpoints/pi0_libero_goal_verified_r3')/f'autodl_r3_s43_to_{target}_1217'/str(target-1)
 cp[str(target)]=all((p/x).is_file() for x in ('_CHECKPOINT_METADATA','params/_METADATA','train_state/_METADATA','assets/physical-intelligence/libero/norm_stats.json'))
print(json.dumps({'state':state,'supervisor':supervisor,'checkpoints':cp,'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'time':time.time()}))
"""


UPGRADE = r"""
from pathlib import Path
import hashlib,json,os,signal,sys,time
D=Path('/root/autodl-tmp/artifacts/r3_continue_1217')
source=sys.stdin.read()
compile(source,'supervisor.py','exec')
def read(path):
 try:return json.loads(path.read_text())
 except (OSError,ValueError):return {}
def identity(pid):
 try:
  p=Path('/proc')/str(pid)
  stat=(p/'stat').read_text().rsplit(')',1)[1].split()
  if stat[0]=='Z':return None
  return stat[19],(p/'cmdline').read_bytes().replace(bytes([0]),b' ').decode(errors='replace')
 except OSError:return None
info=read(D/'supervisor.pid');meta=read(D/'supervisor.json')
current=identity(info.get('pid',0))
if not current:print(json.dumps({'state':'NOT_RUNNING'}));sys.exit()
if current[0]!=info.get('start') or str(D/'supervisor.py') not in current[1]:raise RuntimeError('controller PID identity mismatch')
if meta.get('code_sha256')==hashlib.sha256(source.encode()).hexdigest():
 print(json.dumps({'state':'UNCHANGED'}));sys.exit()
native=identity(meta.get('adopted_pid',0))
if meta.get('state')!='ATTACHED' or not native or str(D/'run.py') not in native[1]:
 print(json.dumps({'state':'DEFERRED_UNTIL_IDLE_MONITOR'}));sys.exit()
t=D/'supervisor.update';t.write_text(source);t.replace(D/'supervisor.py')
os.kill(info['pid'],signal.SIGTERM)
for _ in range(25):
 if identity(info['pid'])!=current:break
 time.sleep(.2)
else:raise RuntimeError('old controller did not stop')
print(json.dumps({'state':'UPDATED'}))
"""


def record(runtime, name, obj):
    path = runtime / (name + ".json")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def verify(runtime, snapshot):
    state = snapshot["state"]
    if not state.get("complete"):
        raise ValueError("run has not completed")
    if set(state.get("completed", {})) != {"10000", "15000"}:
        raise ValueError("two stages are required")
    hashes = {}
    for target, entry in state["completed"].items():
        if not snapshot["checkpoints"].get(target):
            raise ValueError("checkpoint not committed")
        for name, (path, _n) in FILES.items():
            result = validate(runtime / "cloud" / target, name)
            if result != entry["results"][name]:
                raise ValueError("result hash or count mismatch")
            hashes[target + "/" + path] = result["sha256"]
    return {"verified": True, "boot_id": snapshot["boot_id"], "files": hashes, "time": time.time()}


def recovering(snapshot):
    s = snapshot.get("supervisor", {})
    return s.get("state") not in (None, "COMPLETE", "FAILED", "OTHER_JOB_HOLD") and time.time() - s.get("time", 0) < 60


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--project", type=Path, required=True)
    args = p.parse_args()
    runtime = args.runtime.resolve()
    lock = (runtime / "automation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    client = Client(runtime)
    last_pull = 0
    disconnected = 0
    submitted = False
    acked = (runtime / "transfer_verified.json").exists()
    error_archived = False
    if (runtime / "pipeline_finished.json").exists():
        return
    while True:
        try:
            if not submitted:
                init = client.ensure()
                if init["state"] == "GPU_BUSY":
                    record(runtime, "automation", {"state": "WAITING_FOR_GPU", "time": time.time()})
                    time.sleep(15)
                    continue
                record(runtime, "launched", init)
                submitted = True
            snapshot = client.snapshot()
            record(runtime, "remote_snapshot", snapshot)
            record(runtime, "progress", snapshot["state"])
            record(runtime, "supervisor", snapshot["supervisor"])
            stage = snapshot["state"].get("stage", "STARTING")
            needs_final = stage in ("SAVED", "ERROR_SAVED", "SHUTDOWN_REQUESTED", "SHUTDOWN_UNCONFIRMED")
            if needs_final or time.time() - last_pull >= 120:
                client.pull()
                last_pull = time.time()
            if snapshot["state"].get("complete") and stage in ("SAVED", "SHUTDOWN_REQUESTED"):
                proof = verify(runtime, snapshot)
                record(runtime, "transfer_verified", proof)
                client.acknowledge(proof)
                acked = True
            elif stage == "ERROR_SAVED" and not recovering(snapshot):
                client.pull()
                error_receipt = {"verified": False, "error_archive_saved": True, "time": time.time()}
                record(runtime, "terminal_error_received", error_receipt)
                client.acknowledge(error_receipt)
                error_archived = True
            if stage in ("HOLD", "BUSY_HOLD") and not recovering(snapshot):
                record(runtime, "automation", {"state": "HOLD", "time": time.time(), "reason": stage})
                break
            record(
                runtime,
                "automation",
                {"state": "RUNNING", "stage": stage, "time": time.time(), "transfer_verified": acked},
            )
            report.render(runtime, args.project)
            if stage == "SHUTDOWN_UNCONFIRMED" and not recovering(snapshot):
                break
            if not recovering(snapshot) and snapshot["supervisor"].get("state") == "OTHER_JOB_HOLD":
                break
            disconnected = 0
        except Exception as exc:
            disconnected += 1
            record(
                runtime,
                "automation",
                {
                    "state": "SSH_UNREACHABLE_AFTER_VERIFIED_TRANSFER" if acked else "RECONNECTING",
                    "time": time.time(),
                    "error": str(exc)[-400:],
                    "attempt": disconnected,
                },
            )
            if (acked or error_archived) and disconnected >= 3:
                record(
                    runtime,
                    "pipeline_finished",
                    {
                        "verified_transfer": acked,
                        "error_archive_saved": error_archived,
                        "ssh_unreachable": True,
                        "time": time.time(),
                    },
                )
                report.render(runtime, args.project)
                break
            if isinstance(exc, RemoteCommandError):
                record(runtime, "automation", {"state": "BLOCKED", "error": str(exc)[-400:], "time": time.time()})
                break
            if "HOST_MISMATCH" in str(exc) or "HOST IDENTIFICATION HAS CHANGED" in str(exc):
                break
            submitted = False
        time.sleep(10 if acked else 20)


if __name__ == "__main__":
    main()

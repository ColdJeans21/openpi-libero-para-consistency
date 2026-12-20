"""Install one approved R3+visual-query cloud experiment and mirror its results."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from scripts.autodl_r3 import cli
from scripts.autodl_r3 import continue30 as base
from scripts.autodl_r3 import local
from scripts.autodl_r3 import wake

PROJECT = local.SOURCE.parents[1]
RUNTIME = PROJECT / "logs/autodl_r3_visual_query_s43_1220"
REMOTE = "/root/autodl-tmp/artifacts/r3_visual_query_s43_1220"
CONFIG = "pi0_libero_goal_r3_visual_query"
UNIT = "autodl-r3-visual-query.service"

DEPLOY = r"""
import fcntl,hashlib,json,subprocess as sp,sys
from pathlib import Path
D=Path('/root/autodl-tmp/artifacts/r3_visual_query_s43_1220');D.mkdir(parents=True,exist_ok=True)
lock=(D/'deploy.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
payload=json.load(sys.stdin)
def read(n):
 try:return json.loads((D/n).read_text())
 except (OSError,ValueError):return {}
if read('state.json').get('complete'):print(json.dumps({'state':'COMPLETE'}));sys.exit()
info=read('pid.json')
try:
 p=Path('/proc')/str(info['pid']); stat=(p/'stat').read_text().rsplit(')',1)[1].split()
 alive=stat[0]!='Z' and stat[19]==info['start'] and b'visual_remote.py' in (p/'cmdline').read_bytes()
except (OSError,KeyError):alive=False
if alive:print(json.dumps({'state':'ATTACHED','pid':info['pid']}));sys.exit()
if read('state.json').get('error'):raise RuntimeError('previous visual-query job failed; inspect it before retry')
gpu=sp.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
jobs=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
if jobs or '\n' in gpu or 'RTX PRO 6000' not in gpu:print(json.dumps({'state':'GPU_BUSY'}));sys.exit()
_,m,u=gpu.split(',')
if int(m)>1000 or int(u)>10:print(json.dumps({'state':'GPU_BUSY'}));sys.exit()
expected=json.loads(payload['source_manifest.json'])
for name,h in expected.items():
 if hashlib.sha256((Path('/root/autodl-tmp/openpi')/name).read_bytes()).hexdigest()!=h:raise RuntimeError('source differs: '+name)
for name,content in payload.items():
 if '/' in name or name.startswith('.'):raise ValueError('invalid asset')
 dst=D/name
 if dst.exists() and dst.read_text()!=content:raise ValueError('frozen run assets changed: '+name)
 dst.write_text(content)
with (D/'driver.log').open('a') as out:
 p=sp.Popen([sys.executable,'-u',str(D/'visual_remote.py')],cwd='/root/autodl-tmp/openpi',
            stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
stat=(Path('/proc')/str(p.pid)/'stat').read_text().rsplit(')',1)[1].split()
(D/'pid.json').write_text(json.dumps({'pid':p.pid,'start':stat[19]}))
print(json.dumps({'state':'STARTED','pid':p.pid}))
"""


def prepare():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    worktree = PROJECT.parent / "openpi-visual-query"
    paths = (
        "src/openpi/models/pi0.py",
        "src/openpi/models/pi0_config.py",
        "src/openpi/models/visual_query.py",
        "src/openpi/training/config.py",
    )
    plan = {
        "config": CONFIG,
        "seed": 43,
        "steps": 30000,
        "smoke_steps": 20,
        "eval_seed": 7,
        "base": "pi0_base",
        "matched_baseline": "AutoDL R3 seed43 30k",
        "checkpoint": "/root/autodl-tmp/checkpoints/" + CONFIG + "/visual_query_r3_seed43_30k/29999",
    }
    manifest = {p: hashlib.sha256((worktree / p).read_bytes()).hexdigest() for p in paths}
    for name, item in (("plan.json", plan), ("source_manifest.json", manifest)):
        path = RUNTIME / name
        if path.exists() and json.loads(path.read_text()) != item:
            raise ValueError("existing visual experiment plan/source differs")
        wake.atomic(path, item)


def deploy(client, runtime):
    names = ("run.py", "resume.py", "result.py", "server.py", "client.sh", "visual_entry.py", "visual_remote.py")
    payload = {n: (local.SOURCE / n).read_text() for n in names}
    payload.update({n: (runtime / n).read_text() for n in ("plan.json", "source_manifest.json")})
    return json.loads(client.python(DEPLOY, json.dumps(payload)))


def snapshot(client):
    code = (
        """import json
from pathlib import Path
D=Path("""
        + repr(REMOTE)
        + """)
def read(n):
 try:return json.loads((D/n).read_text())
 except (OSError,ValueError):return {}
cp=Path('/root/autodl-tmp/checkpoints/pi0_libero_goal_r3_visual_query/visual_query_r3_seed43_30k/29999')
keys=('_CHECKPOINT_METADATA','params/_METADATA','params/manifest.ocdbt','train_state/_METADATA',
      'train_state/manifest.ocdbt','assets/physical-intelligence/libero/norm_stats.json')
print(json.dumps({'state':read('state.json'),'checkpoint_committed':all((cp/k).is_file() for k in keys)}))"""
    )
    return json.loads(client.python(code))


def render(runtime):
    state = wake.read(runtime / "progress.json")
    proof = wake.read(runtime / "transfer_verified.json")
    monitor = wake.read(runtime / "automation.json")
    text = "# R3 + instruction-conditioned visual-query, seed43\n\n"
    text += "Fresh pi0_base initialization; same R3 objective, mixed data, seed43, batch4, 30k schedule and original parameter-update scope, plus 4 visual queries (width256). No R3 final-checkpoint warm start.\n\n"
    text += "20 GPU training steps plus 10-Euler-step inference must pass before a separate fresh 30k training. Final Goal100, Para100, Plus Goal-language410; evaluation seed7. Results mirrored and checked before shutdown.\n\n"
    text += f"Monitor: `{monitor.get('state', 'PREPARED')}`. Remote: `{state.get('stage', 'NOT_STARTED')}`.\n\n"
    text += "| Evaluation | Verified final result |\n| --- | ---: |\n"
    for name in base.FILES:
        item = proof.get("results", {}).get(name)
        value = f"{item['successes']}/{item['episodes']} ({100 * item['rate']:.2f}%)" if item else "Pending"
        text += f"| {name} | {value} |\n"
    text += "\nBaseline R3 seed43: Goal86%, Para48%, Plus184/410. New architecture has no measured success yet. Only code is pushed; all results stay local.\n"
    (PROJECT / "reports/AUTODL_R3_VISUAL_QUERY_SEED43_20261220.md").write_text(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "install", "monitor", "status"))
    args = parser.parse_args()
    if args.action == "status":
        print(json.dumps(wake.read(RUNTIME / "automation.json")))
        return
    if args.action == "monitor":
        base.REMOTE = REMOTE
        base.deploy = deploy
        base.snapshot = snapshot
        base.render = render
        base.monitor(RUNTIME)
        return
    prepare()
    render(RUNTIME)
    if args.action == "install":
        units = Path.home() / ".config/systemd/user"
        units.mkdir(parents=True, exist_ok=True)
        command = [str(PROJECT / ".venv/bin/python"), "-u", "-m", "scripts.autodl_r3.visual", "monitor"]
        (units / UNIT).write_text(cli.unit(command, "R3 visual-query seed43 smoke, train, evaluate and shutdown"))
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", "--now", UNIT], check=True)


if __name__ == "__main__":
    main()

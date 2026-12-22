"""Two noDiff controls; mirror both final evaluations before a single shutdown."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from scripts.autodl_r3 import cli
from scripts.autodl_r3 import continue30 as base
from scripts.autodl_r3 import local
from scripts.autodl_r3 import visual
from scripts.autodl_r3 import wake
from scripts.autodl_r3.result import FILES
from scripts.autodl_r3.result import validate

PROJECT = local.SOURCE.parents[1]
RUNTIME = PROJECT / "logs/autodl_r3_nodiff_s43_1221"
REMOTE = "/root/autodl-tmp/artifacts/r3_nodiff_s43_1221"
VARIANTS = {
    "plain": ("pi0_libero_goal_verified_r3", "r3_nodiff_seed43"),
    "query": ("pi0_libero_goal_r3_visual_query", "r3_query_nodiff_seed43"),
}
DEPLOY = visual.DEPLOY.replace(visual.REMOTE, REMOTE).replace("visual_remote.py", "nodiff_remote.py")
DEPLOY = (
    DEPLOY.replace(
        "if read('state.json').get('error'):raise RuntimeError('previous visual-query job failed; inspect it before retry')",
        r"""repair=False
if read('state.json').get('error'):
 log=D/'plain/30000/main.log'
 expected="can't open file '"+str(D/'plain/server.py')+"': [Errno 2]"
 cp=Path('/root/autodl-tmp/checkpoints/pi0_libero_goal_verified_r3/r3_nodiff_seed43_30k/29999')
 if not log.is_file() or expected not in log.read_text() or not all((cp/k).is_file() for k in
  ('_CHECKPOINT_METADATA','params/_METADATA','params/manifest.ocdbt','train_state/_METADATA','train_state/manifest.ocdbt')):
  raise RuntimeError('unknown failure; inspect rather than restart paid training')
 repair=True""",
    )
    .replace(
        "for name,content in payload.items():",
        r"""if repair:
 import shutil,time
 archive=D/'repairs'/('missing_eval_helpers_'+str(time.time_ns()));archive.mkdir(parents=True)
 for name in ('state.json','mirrored.ok','nodiff_remote.py','plain/state.json','plain/30000/main.log','plain/30000/extra.log'):
  src=D/name
  if src.exists():
   dst=archive/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
   if name in ('state.json','mirrored.ok','plain/state.json'):src.unlink()
for name,content in payload.items():""",
    )
    .replace(
        "if dst.exists() and dst.read_text()!=content:raise ValueError('frozen run assets changed: '+name)",
        "if dst.exists() and dst.read_text()!=content and not (repair and name=='nodiff_remote.py'):raise ValueError('frozen run assets changed: '+name)",
    )
)
UNIT = "autodl-r3-nodiff.service"


def prepare():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    worktree = PROJECT.parent / "openpi-visual-query"
    names = (
        "src/openpi/models/pi0.py",
        "src/openpi/models/pi0_config.py",
        "src/openpi/models/visual_query.py",
        "src/openpi/training/config.py",
    )
    items = {
        "plan.json": {
            "variants": VARIANTS,
            "seed": 43,
            "batch": 4,
            "steps": 30000,
            "teacher_weight": 1,
            "differential_weight": 0,
            "smoke_steps": 20,
            "eval_seed": 7,
            "base": "pi0_base",
        },
        "source_manifest.json": {n: hashlib.sha256((worktree / n).read_bytes()).hexdigest() for n in names},
    }
    for name, item in items.items():
        path = RUNTIME / name
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(item)):
            raise ValueError("frozen noDiff plan changed")
        wake.atomic(path, item)


def deploy(client, runtime):
    names = (
        "run.py",
        "resume.py",
        "result.py",
        "server.py",
        "client.sh",
        "visual_entry.py",
        "visual_remote.py",
        "nodiff_remote.py",
    )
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
variants="""
        + repr(VARIANTS)
        + """
def read(path):
 try:return json.loads(path.read_text())
 except (OSError,ValueError):return {}
state=read(D/'state.json')
if not state:
 state={'complete':False,'completed':read(D/'completed_variants.json'),'stage':'STARTING'}
 for key in variants:
  entry=read(D/key/'state.json')
  if entry:state.update(stage=entry.get('stage'),details={**entry.get('details',{}),'variant':key})
keys=('_CHECKPOINT_METADATA','params/_METADATA','params/manifest.ocdbt','train_state/_METADATA',
      'train_state/manifest.ocdbt','assets/physical-intelligence/libero/norm_stats.json')
checks={}
for key,(cfg,prefix) in variants.items():
 cp=Path('/root/autodl-tmp/checkpoints')/cfg/(prefix+'_30k')/'29999'
 checks[key]=all((cp/name).is_file() for name in keys)
print(json.dumps({'state':state,'checkpoints':checks,'checkpoint_committed':all(checks.values())}))"""
    )
    return json.loads(client.python(code))


def verify(runtime, status):
    if not status["state"].get("complete") or not status["checkpoint_committed"]:
        raise ValueError("both noDiff runs and committed final checkpoints are required")
    if set(status["state"]["completed"]) != set(VARIANTS):
        raise ValueError("need exactly the two approved controls")
    results = {}
    for key in VARIANTS:
        results[key] = {name: validate(runtime / "cloud" / key / "30000", name) for name in FILES}
        if results[key] != status["state"]["completed"][key]["results"]:
            raise ValueError("noDiff mirrored result counts or hashes differ")
    return {"verified": True, "results": results}


def render(runtime):
    state = wake.read(runtime / "progress.json")
    monitor = wake.read(runtime / "automation.json")
    proof = wake.read(runtime / "transfer_verified.json")
    text = "# R3 noDiff controls, seed43\n\n"
    text += "Same R3 teacher and both FM terms, verified mixed data, seed43, batch4, original update scope and 30k schedule; only differential weight changes from 0.1 to 0. Two independent pi0_base initializations, without/with four instruction-conditioned visual queries.\n\n"
    text += f"Monitor `{monitor.get('state', 'PREPARED')}`, remote `{state.get('stage', 'NOT_STARTED')}`, details `{state.get('details', {})}`.\n\n"
    text += "| Control | Goal100 | Para100 | Plus language410 |\n| --- | ---: | ---: | ---: |\n"
    for key in VARIANTS:
        cells = []
        for name in FILES:
            item = proof.get("results", {}).get(key, {}).get(name)
            cells.append(f"{item['successes']}/{item['episodes']} ({item['rate'] * 100:.2f}%)" if item else "Pending")
        text += "| " + key + " | " + " | ".join(cells) + " |\n"
    text += "\nEach control passes 20 GPU training steps and restored 10-step Euler inference before fresh formal training. Sequential runs; one final result-mirror acknowledgement and shutdown. No results pushed. Removing the endpoint auxiliary also reduces training computation; equal update count is not equal FLOPs.\n"
    (PROJECT / "reports/AUTODL_R3_NODIFF_SEED43_20261221.md").write_text(text)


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
        base.verify = verify
        base.render = render
        base.monitor(RUNTIME)
        return
    prepare()
    render(RUNTIME)
    if args.action == "install":
        units = Path.home() / ".config/systemd/user"
        units.mkdir(parents=True, exist_ok=True)
        command = [str(PROJECT / ".venv/bin/python"), "-u", "-m", "scripts.autodl_r3.nodiff", "monitor"]
        (units / UNIT).write_text(cli.unit(command, "Approved two R3 noDiff controls and final shutdown"))
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", "--now", UNIT], check=True)


if __name__ == "__main__":
    main()

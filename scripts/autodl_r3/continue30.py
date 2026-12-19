# Chinese report text deliberately uses native punctuation.
# ruff: noqa: RUF001
"""Wait on pinned SSH; run and mirror the approved seed43 15k -> 30k job."""

import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import time

from scripts.autodl_r3 import cli
from scripts.autodl_r3 import local
from scripts.autodl_r3 import wake
from scripts.autodl_r3.result import FILES
from scripts.autodl_r3.result import validate

PROJECT = local.SOURCE.parents[1]
RUNTIME = PROJECT / "logs/autodl_r3_seed43_5k/to30k_1219"
REMOTE = "/root/autodl-tmp/artifacts/r3_to30k_1219"
UNIT = "autodl-r3-to30k.service"
ASSETS = (
    "run.py",
    "resume.py",
    "result.py",
    "server.py",
    "client.sh",
    "supervisor.py",
    "alignment.py",
    "continue30_remote.py",
)
PLAN = {"train_seed": 43, "target": 30000, "eval_seed": 7, "start": 15000}


def prepare(runtime):
    runtime.mkdir(parents=True, exist_ok=True)
    source = PROJECT / "logs/autodl_alignment_20261219/cloud/cloud_training.json"
    audit = json.loads(source.read_text())
    if not audit.get("samples") or not audit.get("verified_data"):
        raise ValueError("need the completed cloud training audit")
    wake.atomic(runtime / "plan.json", PLAN)
    wake.atomic(runtime / "expected_audit.json", audit)


DEPLOY = r"""
import fcntl,hashlib,json,os,socket,subprocess as sp,sys,time
from pathlib import Path
D=Path('/root/autodl-tmp/artifacts/r3_to30k_1219');D.mkdir(parents=True,exist_ok=True)
lock=(D/'deploy.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
payload=json.load(sys.stdin)
def read(name):
 try:return json.loads((D/name).read_text())
 except (OSError,ValueError):return {}
if read('state.json').get('complete'):
 print(json.dumps({'state':'COMPLETE'}));sys.exit()
info=read('pid.json')
try:
 p=Path('/proc')/str(info.get('pid',0));stat=(p/'stat').read_text().rsplit(')',1)[1].split()
 current={'pid':info['pid'],'start':stat[19]}
 alive=stat[0]!='Z' and b'continue30_remote.py' in (p/'cmdline').read_bytes() and current==info
except (OSError,KeyError):alive=False
if alive:print(json.dumps({'state':'ATTACHED','pid':info['pid']}));sys.exit()
if read('supervisor.json').get('state')=='FAILED':
 raise RuntimeError('previous continuation failed; inspect rather than restart an unchanged paid job')
jobs=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
gpu=sp.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
if jobs or '\n' in gpu or 'RTX PRO 6000' not in gpu:
 print(json.dumps({'state':'GPU_BUSY'}));sys.exit()
_,mem,util=gpu.split(',')
if int(mem)>1000 or int(util)>10:
 print(json.dumps({'state':'GPU_BUSY'}));sys.exit()
cp=Path('/root/autodl-tmp/checkpoints/pi0_libero_goal_verified_r3/autodl_r3_s43_to_15000_1217/14999')
for key in ('_CHECKPOINT_METADATA','params/_METADATA','params/manifest.ocdbt',
            'train_state/_METADATA','train_state/manifest.ocdbt','assets/physical-intelligence/libero/norm_stats.json'):
 if not (cp/key).is_file():raise RuntimeError('missing committed 15k source: '+key)
for name,content in payload.items():
 if '/' in name or name.startswith('.'):raise ValueError('unsafe asset name')
 dst=D/name
 if dst.exists() and dst.read_text()!=content:raise ValueError('runtime source changed: '+name)
 dst.write_text(content)
with (D/'driver.log').open('a') as out:
 p=sp.Popen([sys.executable,'-u',str(D/'continue30_remote.py')],cwd='/root/autodl-tmp/openpi',
            stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT,start_new_session=True)
stat=(Path('/proc')/str(p.pid)/'stat').read_text().rsplit(')',1)[1].split()
(D/'pid.json').write_text(json.dumps({'pid':p.pid,'start':stat[19]}))
print(json.dumps({'state':'STARTED','pid':p.pid}))
"""


def deploy(client, runtime):
    payload = {name: (local.SOURCE / name).read_text() for name in ASSETS}
    payload.update({name: (runtime / name).read_text() for name in ("plan.json", "expected_audit.json")})
    return json.loads(client.python(DEPLOY, json.dumps(payload)))


def snapshot(client):
    code = (
        """from pathlib import Path
import json
D=Path("""
        + repr(REMOTE)
        + """)
def read(name):
 try:return json.loads((D/name).read_text())
 except (OSError,ValueError):return {}
cp=Path('/root/autodl-tmp/checkpoints/pi0_libero_goal_verified_r3/autodl_r3_s43_to_30000_1217/29999')
keys=('_CHECKPOINT_METADATA','params/_METADATA','params/manifest.ocdbt','train_state/_METADATA',
      'train_state/manifest.ocdbt','assets/physical-intelligence/libero/norm_stats.json')
print(json.dumps({'state':read('state.json'),'supervisor':read('supervisor.json'),
                  'checkpoint_committed':all((cp/k).is_file() for k in keys)}))"""
    )
    return json.loads(client.python(code))


def verify(runtime, status):
    state = status["state"]
    if not state.get("complete") or not status["checkpoint_committed"]:
        raise ValueError("30k checkpoint not committed or run incomplete")
    recorded = state["completed"]["30000"]["results"]
    entries = {name: validate(runtime / "cloud/30000", name) for name in FILES}
    if entries != recorded:
        raise ValueError("mirrored 30k result hashes/counts differ")
    return {"verified": True, "results": entries, "time": time.time()}


def render(runtime):
    progress = wake.read(runtime / "progress.json")
    proof = wake.read(runtime / "transfer_verified.json")
    state = wake.read(runtime / "automation.json")
    text = "# AutoDL R3 seed43 续训至30k\n\n"
    text += "从已有14999检查点恢复模型、优化器及采样偏移，最终29999评测Goal100、Para100、Plus Goal-language410，评测seed7。保持原R3、batch4、学习率30k调度、冻结范围与数据。\n\n"
    text += "本机历史seed42另有双卡/单卡硬件及3001步恢复时重启采样差异。因此这是额外seed运行，不是严格只改seed的实验，不能证明与seed无关。\n\n"
    text += f"监控：`{state.get('state', 'PREPARED')}`；远程阶段：`{progress.get('stage', '尚未启动')}`。\n\n"
    step = progress.get("details", {}).get("step")
    if step is not None:
        text += f"最近实际训练步：{step}。\n\n"
    text += "| 评测 | 完整回传结果 |\n| --- | ---: |\n"
    for name in FILES:
        entry = proof.get("results", {}).get(name)
        value = f"{entry['successes']}/{entry['episodes']} ({100 * entry['rate']:.2f}%)" if entry else "待完成"
        text += f"| {name} | {value} |\n"
    text += "\n结果和报告仅保留本地；代码另行推送。原实例开机由用户现有等卡程序负责。本机监控不创建实例、不调用租机接口。完成保存与回传后请求云端关机，计费状态以平台为准。\n"
    (PROJECT / "reports/AUTODL_R3_SEED43_30K_20261219.md").write_text(text)


def monitor(runtime):
    lock = (runtime / "monitor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    client = local.Client(runtime)
    submitted = False
    mirrored = (runtime / "transfer_verified.json").exists()
    failures = 0
    last_pull = 0
    while not (runtime / "finished.json").exists():
        try:
            if not submitted:
                item = deploy(client, runtime)
                wake.atomic(runtime / "launched.json", item)
                if item["state"] == "GPU_BUSY":
                    wake.atomic(runtime / "automation.json", {"state": "WAITING_FOR_GPU"})
                    render(runtime)
                    time.sleep(20)
                    continue
                submitted = True
            status = snapshot(client)
            progress = status["state"]
            wake.atomic(runtime / "progress.json", progress)
            wake.atomic(runtime / "snapshot.json", status)
            terminal = progress.get("stage") in ("SAVED", "ERROR_SAVED", "SHUTDOWN_REQUESTED", "SHUTDOWN_UNCONFIRMED")
            if terminal or time.time() - last_pull > 120:
                (runtime / "cloud").mkdir(exist_ok=True)
                subprocess.run(
                    [
                        "rsync",
                        "-az",
                        "--no-links",
                        "--exclude=videos/",
                        "--exclude=__pycache__/",
                        "--exclude=*.tmp",
                        "-e",
                        shlex.join(client.ssh),
                        local.HOST + ":" + REMOTE + "/",
                        str(runtime / "cloud") + "/",
                    ],
                    timeout=120,
                    check=True,
                    capture_output=True,
                )
                last_pull = time.time()
            if terminal:
                proof = (
                    verify(runtime, status) if progress.get("complete") else {"verified": False, "error_saved": True}
                )
                if proof["verified"]:
                    wake.atomic(runtime / "transfer_verified.json", proof)
                client.python(
                    "from pathlib import Path; import sys; Path("
                    + repr(REMOTE + "/mirrored.ok")
                    + ").write_text(sys.stdin.read())",
                    json.dumps(proof),
                )
                mirrored = True
            wake.atomic(runtime / "automation.json", {"state": "RUNNING", "time": time.time()})
            render(runtime)
            failures = 0
            if progress.get("stage") in ("HOLD", "BUSY_HOLD", "SHUTDOWN_UNCONFIRMED"):
                wake.atomic(runtime / "finished.json", {"shutdown_confirmed": False, "stage": progress["stage"]})
        except (local.RemoteCommandError, ValueError, KeyError) as exc:
            wake.atomic(runtime / "automation.json", {"state": "BLOCKED", "error": str(exc), "time": time.time()})
            render(runtime)
            break
        except Exception as exc:
            failures += 1
            wake.atomic(
                runtime / "automation.json",
                {
                    "state": "SSH_UNREACHABLE_AFTER_MIRROR" if mirrored else "WAITING_FOR_SSH",
                    "error": str(exc)[-400:],
                    "time": time.time(),
                },
            )
            render(runtime)
            if mirrored and failures >= 3:
                wake.atomic(
                    runtime / "finished.json",
                    {
                        "terminal_artifacts_mirrored": True,
                        "results_verified": wake.read(runtime / "transfer_verified.json").get("verified", False),
                        "ssh_unreachable": True,
                        "billing_confirmed": False,
                    },
                )
                break
            if "HOST_MISMATCH" in str(exc) or "HOST IDENTIFICATION HAS CHANGED" in str(exc):
                break
            submitted = False
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "install", "monitor", "status"))
    args = parser.parse_args()
    if args.action == "status":
        print(json.dumps(wake.read(RUNTIME / "automation.json"), ensure_ascii=False))
    elif args.action == "monitor":
        monitor(RUNTIME)
    else:
        prepare(RUNTIME)
        render(RUNTIME)
        if args.action == "install":
            units = Path.home() / ".config/systemd/user"
            units.mkdir(parents=True, exist_ok=True)
            command = [str(PROJECT / ".venv/bin/python"), "-u", "-m", "scripts.autodl_r3.continue30", "monitor"]
            (units / UNIT).write_text(cli.unit(command, "Approved R3 seed43 continuation to 30k and final evaluation"))
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
            subprocess.run(["systemctl", "--user", "enable", "--now", UNIT], check=True)


if __name__ == "__main__":
    main()

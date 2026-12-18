# Chinese task instructions preserve native punctuation.
# ruff: noqa: RUF001
"""Wait for the original instance, run the diagnostic once and mirror its evidence."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from scripts.autodl_r3 import cli
from scripts.autodl_r3 import local
from scripts.autodl_r3 import wake
from scripts.autodl_r3.crossenv_probe import compare
from scripts.autodl_r3.crossenv_probe import digest
from scripts.autodl_r3.result import validate

PROJECT = local.SOURCE.parents[1]
LOCAL_PYTHON = PROJECT / ".venv/bin/python"
RUNTIME = PROJECT / "logs/autodl_r3_crossenv_1219"
REMOTE = "/root/autodl-tmp/artifacts/r3_crossenv_1219"
REFERENCE = Path("/data/openpi_checkpoints/pi0_libero_goal_verified_r3/verified_r3_30k/29999")
FILES = ("run.py", "result.py", "server.py", "client.sh", "crossenv_probe.py", "crossenv_remote.py")
REPOSITORY_FILES = (
    "src/openpi/models/pi0.py",
    "src/openpi/models/gemma.py",
    "src/openpi/models/pi0_config.py",
    "src/openpi/policies/policy.py",
    "src/openpi/policies/policy_config.py",
    "src/openpi/policies/libero_policy.py",
    "src/openpi/transforms.py",
    "src/openpi/training/config.py",
    "examples/libero/main.py",
    "examples/libero_para/eval_openpi.py",
    "examples/libero_para/validation_subset_v1_seed7.json",
    "examples/libero_plus/eval_language_openpi.py",
    "packages/openpi-client/src/openpi_client/image_tools.py",
)
BASELINES = {
    "goal": "reports/validation/verified_r3_30k/step_29999/libero_goal_seed7.json",
    "para": "reports/validation/verified_r3_30k/step_29999/libero_para_seed7/summary.json",
    "plus": "reports/libero_plus_language/verified_r3_30k/seed7/summary.json",
}


def render(runtime):
    plan, state = wake.read(runtime / "plan.json"), wake.read(runtime / "automation.json")
    baseline, proof = wake.read(runtime / "baseline_results.json"), wake.read(runtime / "transfer_verified.json")
    rows = []
    for name in ("goal", "para", "plus"):
        old, new = baseline.get(name), proof.get("results", {}).get(name)
        a = f"{old['successes']}/{old['episodes']} ({100 * old['rate']:.2f}%)" if old else "未读取"
        b = f"{new['successes']}/{new['episodes']} ({100 * new['rate']:.2f}%)" if new else "待评测"
        rows.append(f"| {name} | {a} | {b} |")
    report = PROJECT / "reports/AUTODL_R3_CROSS_ENV_PLAN_20261219.md"
    text = (
        "# R3 同检查点跨环境诊断\n\n"
        f"更新于 {time.strftime('%F %T %z')}。状态 `{state.get('state', 'PREPARING')}`。\n\n"
        "## 要解决的问题\n\n"
        "云端15k低于本机30k，同时存在步数、seed和环境差别。先将本机已评测的seed42 30k原架构R3权重"
        "完整校验后放到云端，保持检查点、模型配置和评测协议，检查云端是否也能获得接近的表现。"
        "本轮不训练、不改损失、不改语言头。\n\n"
        "## 自动执行顺序\n\n"
        "1. 浏览器现有等卡程序负责原实例开机，本机服务每20秒尝试固定SSH；未上线不会另租实例。\n"
        "2. 核对实例、GPU空闲和评测文件哈希；模型使用本机固定的独立源码快照，"
        "校验其全部文件并检查实际导入位置，保留云端原工作区。启动独立Codex只读核查。\n"
        "3. 云端现有seed43 15k模型先跑同一固定输入探针，传输seed42 30k参考模型的params/assets。\n"
        "4. 校验参考模型每个文件SHA-256，在两端用同一NPZ观测、指令和噪声比较动作。"
        "本机参考来自GPU；两个训练观测仅用于数值探针，不估计任务成功率。\n"
        "5. 云端重跑Goal100、Para100、Plus Goal-language410，seed7、10步动作块、5步重规划。\n"
        "6. 回传日志和结果，验证回合数和哈希，写确认回执，云端请求关机。\n\n"
        "## 已有参考与本轮结果\n\n| 评测 | 本机历史同权重参考 | 云端重评 |\n| --- | ---: | ---: |\n"
        + "\n".join(rows)
        + "\n\n## 解释边界与下一步\n\n"
        "若同权重云端结果接近历史本机结果，则训练步数和seed更值得继续排查，但不足以排除所有环境因素。"
        "若明显下降，优先检查数值精度、渲染和动作消费；固定输入动作差与闭环成功率分开报告。"
        "历史本机评测未留存全部逐帧输入，不能声称逐位或严格配对复现。"
        "只有在诊断完成后才决定是否将seed43续至30k；此队列不会自动续训。\n\n"
        "## 费用与状态保护\n\n"
        "参考权重只上传参数和归一化资产，不上传优化器；断线传输可续接。"
        "上传等待最多40分钟，任务阶段总预算6小时，异常先保存证据后请求关机。"
        "不结束其他GPU任务，保留KEEP_ON；旧10k/15k已完成监控停用。"
        "本机需保持开机联网，浏览器等卡页需保持运行。SSH不可达不作为平台停止计费的证明。\n\n"
        "## Codex核查与本地证据\n\n"
        f"后台核查使用账号目录中的可见模型 `{plan.get('notification_model', '待核对')}`。"
        "这是独立只读任务，不会往当前IDE会话注入消息；报告写在运行目录的notice_*.md，失败记录在notice_*.json。"
        "任务完成不依赖Codex调用成功。\n\n"
        f"运行目录 `{runtime}`，服务 `autodl-r3-crossenv.service`。"
        "原始结果、代理信息及本报告只保留本地，源代码另行同步。\n"
    )
    if proof.get("fixed_input"):
        text += "\n固定输入比较结果\n\n```json\n" + json.dumps(proof["fixed_input"], indent=2) + "\n```\n"
    temporary = report.with_suffix(".tmp")
    temporary.write_text(text)
    temporary.replace(report)


def record(runtime, **data):
    wake.atomic(runtime / "automation.json", {"time": time.time(), **data})
    render(runtime)


def notification_model():
    # Use the first user-visible entry of this account's cached Codex catalog.
    # Do not reuse the unsupported default from the user's unrelated CLI config.
    cache = wake.read(Path.home() / ".codex/models_cache.json")
    visible = [item["slug"] for item in cache.get("models", []) if item.get("visibility") == "list"]
    if not visible:
        raise ValueError("no user-visible Codex model in the account catalog")
    return visible[0]


def prepare(runtime):
    runtime.mkdir(parents=True, exist_ok=True)
    if wake.read(runtime / "finished.json").get("superseded"):
        raise ValueError("Full checkpoint replication was cancelled by the user; use the targeted alignment workflow")
    required = ("fixtures.npz", "local_probe.json", "reference_manifest.json")
    if any(not (runtime / name).is_file() for name in required):
        raise ValueError("local checkpoint manifest, fixtures and action probe must finish before arming")
    probe = json.loads((runtime / "local_probe.json").read_text())
    if probe["fixture_sha256"] != digest(runtime / "fixtures.npz"):
        raise ValueError("local action probe used a different fixture")
    compare(probe, probe)
    if "CudaDevice" not in probe.get("devices", ""):
        raise ValueError("the approved same-GPU diagnostic requires a local CUDA probe")
    baselines = {}
    for name, path in BASELINES.items():
        item = json.loads((PROJECT / path).read_text())
        n, k = item["total_episodes"], item["total_successes"]
        if n != {"goal": 100, "para": 100, "plus": 410}[name] or not 0 <= k <= n:
            raise ValueError("unexpected local reference evaluation scope")
        baselines[name] = {
            "episodes": n,
            "successes": k,
            "rate": k / n,
            "source": path,
            "sha256": digest(PROJECT / path),
        }
    wake.atomic(runtime / "baseline_results.json", baselines)
    # Rehash before arming rather than trusting a stale prepared upload.
    from scripts.autodl_r3.crossenv_probe import manifest

    reference_manifest = json.loads((runtime / "reference_manifest.json").read_text())
    if manifest(REFERENCE) != reference_manifest:
        raise ValueError("local reference checkpoint changed")
    # Pin the exact locally measured model without rewriting the cloud checkout.
    snapshot = runtime / "source_snapshot/src/openpi"
    if snapshot.exists():
        shutil.rmtree(snapshot)
    shutil.copytree(PROJECT / "src/openpi", snapshot, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    overlay = {str(p.relative_to(runtime / "source_snapshot")): digest(p) for p in snapshot.rglob("*") if p.is_file()}
    plan = {
        "purpose": "crossenv_reference_only",
        "allow_training": False,
        "reference_step": 29999,
        "reference_seed": 42,
        "eval_seed": 7,
        "eval": {"goal": 100, "para": 100, "plus": 410},
        "reference_manifest": reference_manifest,
        "fixture_sha256": digest(runtime / "fixtures.npz"),
        "repository_hashes": {name: digest(PROJECT / name) for name in REPOSITORY_FILES},
        "maximum_session_hours": 6,
        "reference_upload_timeout_seconds": 2400,
        "notification_model": notification_model(),
        "source_overlay": overlay,
    }
    repair = wake.read(runtime / "repair_source_mismatch.json")
    if repair:
        plan["retry_source_mismatch_started"] = repair["started"]
    wake.atomic(runtime / "plan.json", plan)
    env = {key: os.environ[key] for key in wake.PROXY_KEYS if key in os.environ}
    if env:
        cli.private_json(runtime / "network_env.json", env)
    record(runtime, state="ARMED_WAITING_FOR_GPU", allow_training=False)


DEPLOY = r"""
from pathlib import Path
import fcntl,json,os,subprocess,sys
D=Path('/root/autodl-tmp/artifacts/r3_crossenv_1219')
payload=json.load(sys.stdin)
def identity(pid):
 try:
  p=Path('/proc')/str(pid);fields=(p/'stat').read_text().rsplit(')',1)[1].split()
  if fields[0]=='Z': return None
  return {'pid':pid,'start':fields[19],'command':(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()}
 except OSError:return None
D.mkdir(parents=True,exist_ok=True)
lock=(D/'deploy.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
if (D/'state.json').exists():
 state=json.loads((D/'state.json').read_text())
 plan=json.loads(payload.get('plan.json','{}'))
 retry=(plan.get('retry_source_mismatch_started')==state.get('started')
        and plan.get('retry_source_mismatch_started') is not None
        and not state.get('complete')
        and 'repository differs; do not silently change evaluation code:' in state.get('error',''))
 if not retry:
  print(json.dumps({'state':'EXISTING'}));sys.exit()
 info=json.loads((D/'driver.pid').read_text()) if (D/'driver.pid').exists() else {}
 if info and identity(info['pid'])==info:
  print(json.dumps({'state':'EXISTING'}));sys.exit()
 try:
  jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL).strip()
 except (FileNotFoundError,subprocess.CalledProcessError):
  print(json.dumps({'state':'NO_GPU'}));sys.exit()
 if jobs:
  print(json.dumps({'state':'GPU_BUSY'}));sys.exit()
 archive=D.with_name(D.name+'_source_mismatch_'+str(int(__import__('time').time())))
 D.rename(archive)
 D.mkdir()
 # Copy just the prepared, audited source and observations into the fresh attempt.
 __import__('shutil').copytree(archive/'source',D/'source')
 __import__('shutil').copy2(archive/'fixtures.npz',D/'fixtures.npz')
 (D/'previous_attempt.json').write_text(json.dumps({'archive':str(archive),'started':state['started']}))
if (D/'driver.pid').exists():
 info=json.loads((D/'driver.pid').read_text())
 if identity(info['pid'])==info:
  print(json.dumps({'state':'ATTACHED'}));sys.exit()
try:
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL).strip()
 jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL).strip()
except (FileNotFoundError,subprocess.CalledProcessError):
 print(json.dumps({'state':'NO_GPU'}));sys.exit()
if '\n' in gpu or 'RTX PRO 6000' not in gpu or jobs:
 print(json.dumps({'state':'GPU_BUSY'}));sys.exit()
_,mem,util=gpu.split(',')
if int(mem)>=1000 or int(util)>=10:
 print(json.dumps({'state':'GPU_BUSY'}));sys.exit()
if (Path('/root/autodl-tmp/artifacts/r3_continue_1217/KEEP_ON')).exists() or (D/'KEEP_ON').exists():
 print(json.dumps({'state':'USER_HOLD'}));sys.exit()
if __import__('shutil').disk_usage(D).free<12*1024**3:
 print(json.dumps({'state':'LOW_DISK'}));sys.exit()
for name,content in payload.items():
 if Path(name).name!=name:raise ValueError('bad asset name')
 if name.endswith('.py'):compile(content,name,'exec')
 (D/name).write_text(content)
cmd=['/root/autodl-tmp/openpi/.venv/bin/python','-u',str(D/'crossenv_remote.py')]
with (D/'driver.log').open('a') as out:
 p=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 info=identity(p.pid)
 (D/'driver.pid').write_text(json.dumps(info))
print(json.dumps({'state':'LAUNCHED','pid':p.pid}))
"""


def copy_command(client, source, dest):
    return ["rsync", "-a", "--partial", "--timeout=90", "--no-links", "-e", shlex.join(client.ssh), source, dest]


def deploy(client, runtime):
    payload = {name: (local.SOURCE / name).read_text() for name in FILES}
    payload["plan.json"] = (runtime / "plan.json").read_text()
    # Fixtures are uploaded before the detached watchdog starts.
    client.python("from pathlib import Path; Path(" + repr(REMOTE) + ").mkdir(parents=True,exist_ok=True)")
    snapshot = runtime / "source_snapshot"
    command = copy_command(client, str(snapshot) + "/", local.HOST + ":" + REMOTE + "/source/")
    subprocess.run(command, timeout=120, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(
        copy_command(client, str(runtime / "fixtures.npz"), local.HOST + ":" + REMOTE + "/fixtures.npz"),
        timeout=120,
        check=True,
    )
    return json.loads(client.python(DEPLOY, json.dumps(payload)))


def upload(client, runtime):
    client.python(
        "from pathlib import Path; Path(" + repr(REMOTE + "/reference/29999") + ").mkdir(parents=True,exist_ok=True)"
    )
    command = copy_command(client, str(REFERENCE) + "/", local.HOST + ":" + REMOTE + "/reference/29999/")
    command[1:1] = ["--include=params/***", "--include=assets/***", "--exclude=*"]
    command.insert(4, "--info=progress2")
    # No optimizer states and no source/dataset payloads are transferred.
    with (runtime / "upload.log").open("a") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=2300, check=True)
    client.python("from pathlib import Path; Path(" + repr(REMOTE + "/reference.ready") + ").write_text('uploaded')")
    wake.atomic(runtime / "uploaded.json", {"time": time.time()})


def pull(client, runtime):
    dest = runtime / "cloud"
    dest.mkdir(exist_ok=True)
    command = copy_command(client, local.HOST + ":" + REMOTE + "/", str(dest) + "/")
    command[1:1] = ["--exclude=reference/", "--exclude=videos/", "--exclude=__pycache__/", "--exclude=*.tmp"]
    subprocess.run(command, timeout=120, check=True, stdout=subprocess.DEVNULL)


def verify(runtime):
    cloud = runtime / "cloud"
    if not json.loads((cloud / "reference_verified.json").read_text())["verified"]:
        raise ValueError("cloud reference checkpoint was not verified")
    expected = json.loads((runtime / "reference_manifest.json").read_text())
    if json.loads((cloud / "reference_verified.json").read_text())["files"] != expected:
        raise ValueError("cloud reference checksum mismatch")
    results = {name: validate(cloud / "30000", name) for name in ("goal", "para", "plus")}
    actions = compare(
        json.loads((runtime / "local_probe.json").read_text()), json.loads((cloud / "reference_probe.json").read_text())
    )
    proof = {"verified": True, "results": results, "fixed_input": actions, "time": time.time()}
    wake.atomic(runtime / "transfer_verified.json", proof)
    return proof


def notify(runtime, event):
    """A fresh, read-only Codex task avoids concurrent writes to the IDE thread."""
    status_file = runtime / ("notice_" + event + ".json")
    env = wake.environment(runtime / "network_env.json")
    command = [
        "/home/gml/.npm-global/bin/codex",
        "exec",
        "--cd",
        str(PROJECT),
        "--sandbox",
        "read-only",
        "--model",
        wake.read(runtime / "plan.json").get("notification_model") or notification_model(),
        "--ephemeral",
        "--skip-git-repo-check",
        "--json",
        "--output-last-message",
        str(runtime / ("notice_" + event + ".md")),
        "-",
    ]
    prompt = (
        "用户授权的AutoDL跨环境实验自动核查。事件 "
        + event
        + "。只读检查 "
        + str(runtime)
        + " 下automation.json、plan.json、cloud/state.json和transfer_verified.json，中文简短汇报实际状态。"
        "这是同一R3 seed42 30k检查点的两端GPU输出及云端Goal100/Para100/Plus语言410复评，不是新训练。"
        "缺失结果不要推测，不运行任何电源或训练命令，不访问其他目录或外部服务。"
    )
    try:
        process = subprocess.run(
            command, input=prompt, capture_output=True, text=True, cwd=PROJECT, env=env, timeout=120, check=False
        )
        output = process.stdout + "\n" + process.stderr
        state = "SUCCESS" if process.returncode == 0 else "FAILED"
        detail = {"returncode": process.returncode}
    except (OSError, subprocess.TimeoutExpired) as exc:
        output, state, detail = str(exc), "FAILED", {"error": type(exc).__name__}
    log = runtime / ("notice_" + event + ".log")
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(wake.redact(output, env))
    wake.atomic(
        status_file,
        {
            "state": state,
            "time": time.time(),
            **detail,
            "scope": "independent read-only task; not a message injected into the IDE thread",
        },
    )


def notice(runtime, event, *, wait=False):
    status_file = runtime / ("notice_" + event + ".json")
    if status_file.exists():
        return
    cli.private_json(status_file, {"state": "STARTING", "time": time.time()})
    with (runtime / ("notice_launcher_" + event + ".log")).open("w") as log:
        process = subprocess.Popen(
            [str(LOCAL_PYTHON), "-m", "scripts.autodl_r3.crossenv", "notify", "--event", event],
            cwd=PROJECT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    wake.atomic(status_file, {"state": "STARTED", "pid": process.pid, "time": time.time()})
    if wait:
        # Let the final notifier finish before systemd cleans up the service cgroup.
        try:
            process.wait(timeout=135)
        except subprocess.TimeoutExpired:
            process.terminate()
            wake.atomic(status_file, {"state": "FAILED", "error": "notice worker timeout", "time": time.time()})


def monitor(runtime):
    if (runtime / "finished.json").exists():
        return
    with (runtime / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (runtime / "finished.json").exists():
            _monitor(runtime)


def _monitor(runtime):
    client = local.Client(runtime)
    failures = 0
    while True:
        try:
            result = deploy(client, runtime)
            if result["state"] not in ("LAUNCHED", "ATTACHED", "EXISTING"):
                record(runtime, state=result["state"])
                time.sleep(20)
                continue
            record(runtime, state="ONLINE", remote=result)
            notice(runtime, "online")
            pull(client, runtime)
            state = wake.read(runtime / "cloud/state.json")
            if not state.get("complete") and not state.get("error") and not (runtime / "uploaded.json").exists():
                upload(client, runtime)
                pull(client, runtime)
                state = wake.read(runtime / "cloud/state.json")
            record(runtime, state="MONITORING", remote=state)
            failures = 0
            if state.get("complete"):
                proof = verify(runtime)
                client.python(
                    "from pathlib import Path; import sys; Path("
                    + repr(REMOTE + "/mirrored.ok")
                    + ").write_text(sys.stdin.read())",
                    json.dumps(proof),
                )
                record(runtime, state="RESULTS_VERIFIED_SHUTDOWN_PENDING")
                wake.atomic(
                    runtime / "finished.json",
                    {
                        "verified": True,
                        "time": time.time(),
                        "shutdown": "remote driver requests shutdown; platform billing not independently verified",
                    },
                )
                notice(runtime, "complete", wait=True)
                return
            if state.get("error"):
                client.python(
                    "from pathlib import Path; Path("
                    + repr(REMOTE + "/mirrored.ok")
                    + ").write_text('error evidence mirrored')"
                )
                record(runtime, state="ERROR_MIRRORED", remote=state)
                wake.atomic(runtime / "finished.json", {"verified": False, "error_saved": True, "time": time.time()})
                notice(runtime, "error", wait=True)
                return
        except local.RemoteCommandError as exc:
            record(runtime, state="BLOCKED", error=str(exc))
            notice(runtime, "error", wait=True)
            return
        except (OSError, ValueError, KeyError, subprocess.SubprocessError, local.RemoteError) as exc:
            failures += 1
            record(runtime, state="WAITING_OR_RECONNECTING", attempts=failures, error=str(exc)[-500:])
        time.sleep(20)


def install(runtime):
    prepare(runtime)
    service = "autodl-r3-crossenv.service"
    text = cli.unit(
        [str(LOCAL_PYTHON), "-u", "-m", "scripts.autodl_r3.crossenv", "monitor"],
        "Wait for AutoDL GPU and run one same-checkpoint environment diagnostic",
    )
    (runtime / service).write_text(text)
    destination = Path.home() / ".config/systemd/user"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / service).write_text(text)
    # The previous 10k/15k experiment is complete. Avoid stale monitors touching a new boot.
    previous = PROJECT / "logs/autodl_r3_seed43_5k/continue_1217/pipeline_finished.json"
    if previous.is_file():
        subprocess.run(["systemctl", "--user", "disable", "--now", *[n + ".service" for n in cli.UNITS]], check=True)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", service], check=True)
    subprocess.run(["systemctl", "--user", "restart", service], check=True)
    print(json.dumps({"service": service, "runtime": str(runtime), "purpose": "reference-only diagnosis"}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "monitor", "status", "notify", "install"))
    parser.add_argument("--event", choices=("online", "complete", "error", "smoke"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(RUNTIME)
    elif args.action == "install":
        install(RUNTIME)
    elif args.action == "monitor":
        if not (RUNTIME / "plan.json").is_file():
            raise ValueError("prepare audited inputs before starting")
        monitor(RUNTIME)
    elif args.action == "notify":
        if args.event is None:
            parser.error("--event required for notify")
        notify(RUNTIME, args.event)
    else:
        print(json.dumps(wake.read(RUNTIME / "automation.json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Render local, verified experiment data. No measured results are embedded in source."""

# Chinese report prose uses native punctuation intentionally.
# ruff: noqa: RUF001
import contextlib
import json
from pathlib import Path
import time

try:
    from .result import FILES
    from .result import validate
except ImportError:
    from result import FILES
    from result import validate


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def metric(entry):
    return f"{entry['rate'] * 100:.2f}%（{entry['successes']}/{entry['episodes']}）" if entry else "待评测"


def render(runtime=None, project=None):
    runtime = Path(runtime) if runtime is not None else Path(__file__).resolve().parent
    project = Path(project) if project is not None else runtime.parents[2]
    report = project / "reports/AUTODL_R3_SEED43_CONTINUATION_20261218.md"
    data = read(runtime / "progress.json")
    if not data:
        return
    rows = []
    previous = runtime.parent / "r3_seed43_5k_eval"
    old = {}
    for name in FILES:
        with contextlib.suppress(OSError, ValueError, KeyError):
            old[name] = validate(previous, name)
    rows.append(
        "| 5k（检查点4999） | " + " | ".join(metric(old.get(name)) for name in FILES) + " | 历史结果，逐文件校验 |"
    )
    for target in (10000, 15000):
        details = data.get("completed", {}).get(str(target), {})
        entries = {}
        for name in FILES:
            try:
                actual = validate(runtime / "cloud" / str(target), name)
                if actual == details.get("results", {}).get(name):
                    entries[name] = actual
            except (OSError, ValueError, KeyError):
                pass
        stage = "三套评测完成" if len(entries) == 3 else "训练已完成" if details else "待完成"
        rows.append(
            f"| {target // 1000}k（检查点{target - 1}） | "
            + " | ".join(metric(entries.get(name)) for name in FILES)
            + f" | {stage} |"
        )
    step = data.get("details", {}).get("step")
    if step is not None:
        progress_text = f"最近报告的训练步数为 `{step}`"
    elif data.get("complete"):
        progress_text = "两阶段训练与评测均已完成"
    elif data.get("stage") == "EVALUATING":
        progress_text = f"正在评测累计 {data.get('details', {}).get('target')} 步的检查点"
    else:
        progress_text = "等待该阶段的首个训练步"
    text = (
        "# AutoDL R3 seed43 训练长度对照\n\n"
        "本轮从4999号检查点恢复，依次训练到10k、15k，每阶段评测Goal100、Para100、Plus Goal-language410，评测seed为7。"
        "最终保存、回传并校验后关机。实验结果和本报告只保存在本地。\n\n"
        f"更新于 {time.strftime('%F %T %z')}。当前阶段为 `{data.get('stage')}`，{progress_text}。\n\n"
        "## 同协议结果\n\n| 训练长度 | Goal | Para | Plus Goal-language | 状态 |\n| --- | ---: | ---: | ---: | --- |\n"
        + "\n".join(rows)
        + "\n\n"
        "本轮15k结果单独列出，不替代E27原计划的seed43 30k复现实验。本机seed42与本轮seed43不同，跨两者比较不能单独归因于训练步数或硬件。\n\n"
        "## 核查与恢复\n\n"
        "- 恢复完整模型及优化器，按已消费batch数恢复抽样顺序。\n"
        "- 学习率预热1000步，cosine周期保持30000步。\n"
        "- 本机缺少R3 5k检查点，没有完成同seed同阶段权重交叉评测。\n"
        "- 启动器曾因找不到python3而重试，已改为虚拟环境Python绝对路径。原自动唤醒失败，不能将空等时间算作训练。\n"
    )
    if "hash_diffs" in data:
        text += f"- 基座文件、归一化、数据清单和评测代码的校验差异为 `{data['hash_diffs']}`。\n"
    if "base_mae" in data:
        text += f"- 固定输入、固定噪声的基座CPU/GPU动作平均绝对差为 {data['base_mae']:.8f}，最大绝对差为 {data['base_max']:.8f}。不能据此声称逐位数值一致。\n"
    curves = read(runtime.parent / "boot_check_1217/curves.json")
    window = "(4500, 5000)"
    if all(window in curves.get(name, {}) for name in ("local42", "cloud43")):
        a, b = [curves[name][window] for name in ("local42", "cloud43")]
        text += f"- 前5k最后500步平均loss，本机为 {a['loss']:.5f}，云端为 {b['loss']:.5f}。loss接近不能保证闭环成功率接近。\n"
    state = read(runtime / "automation.json")
    if state:
        text += f"\n本机监控状态为 `{state.get('state')}`。SSH不可达仅表示连接中断，不能单独证明平台已停止计费。\n"
    receipt = read(runtime / "transfer_verified.json")
    if receipt.get("verified"):
        text += (
            f"\n回传校验回执已记录 {len(receipt.get('files', {}))} 份结果文件的哈希，见 `transfer_verified.json`。\n"
        )
    wake_events = read(runtime / "wake_events.json")
    if wake_events:
        text += (
            "\nCodex唤醒记录为 "
            + "、".join(f"`{key}={value.get('state')}`" for key, value in wake_events.items())
            + "，原因见同目录的 `wake_*.log`。\n"
        )
    text += "\n## 本地证据\n\n- `logs/autodl_r3_seed43_5k/continue_1217/progress.json` 为远程状态镜像。\n- 同目录的 `cloud/` 保存训练日志、诊断数据与评测结果。\n- `transfer_verified.json` 记录两阶段六套评测文件的校验回执。\n- `wake_events.json` 与 `wake_online.log` 记录会话唤醒结果。\n"
    if data.get("error"):
        text += "\n当前异常记录如下。\n\n```text\n" + data["error"] + "\n```\n"
    appendix = runtime / "analysis_appendix.md"
    if appendix.is_file():
        text += "\n" + appendix.read_text()
    temp = report.with_suffix(".tmp")
    temp.write_text(text)
    temp.replace(report)

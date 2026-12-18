# R3 同检查点跨环境自动诊断

用户已将本轮改为先做定向对齐诊断，取消大权重上传与完整云端复评。原队列已停用，带有superseded标记的运行目录不能重新安装。定向工具为`alignment.py`（配置、包版本及真实变换样本）、`alignment_sim.py`（固定动作仿真）和`alignment_base.py`（复用已有基座的短GPU数值探针）。以下保留原队列设计及用法，不能将其计划阶段视为已完成的实验。

这套单次队列用同一个已训练的R3参考检查点检查云端评测链路，不执行训练，不申请新实例，也不自动延长到30k。上一轮10k/15k服务完成后停用，避免干扰下一次开机。

## 实验设计

参考权重为本机R3 seed42的29999号检查点。只传输`params/`和`assets/`，使用逐文件SHA-256确认云端参数和归一化资产相同。优化器不参与推理，也不上传。

本机先在GPU上对两条训练观测生成固定输入探针，包含双相机、机器人状态、canonical/同义指令和固定噪声。云端原seed43 15k模型也运行这组探针以留下诊断材料。参考模型上传完成后，云端用同一NPZ重新推理，记录动作的平均绝对差和最大差。两个训练观测不能替代闭环成功率，也不能证明全分布数值一致。

云端参考检查点分别跑Goal100、Para100、Plus Goal-language410，评测seed7。模型采用原R3配置，不增加语言分支或修改损失。模型源码来自本机固定的`src/openpi`快照，放在运行目录的`source/`，通过`PYTHONPATH`优先加载；逐文件校验，并检查探针和服务端实际导入路径。云端原工作区保留，以免影响其他可选架构实验。评测输入、初始状态和动作执行协议沿用前一轮代码；评测代码或源码快照的哈希不符时终止并记录差异，不静默放宽检查。

如果同权重重评接近历史本机结果，训练长度及seed更值得继续排查；如果明显偏低，先检查部署、渲染和数值精度。历史本机结果没有全部逐帧输入记录，因此此比较属于环境诊断，不能声称严格逐位复现。诊断后再决定续训，本程序不会根据一个成功率阈值自动增加收费训练。

## 准备和安装

所有命令在仓库根目录执行，使用项目虚拟环境，不能替换为缺少NumPy的系统Python。

```bash
.venv/bin/python -m scripts.autodl_r3.crossenv_probe fixtures \
  --output logs/autodl_r3_crossenv_1219/fixtures.npz
.venv/bin/python -m scripts.autodl_r3.crossenv_probe manifest \
  --checkpoint /data/openpi_checkpoints/pi0_libero_goal_verified_r3/verified_r3_30k/29999 \
  --output logs/autodl_r3_crossenv_1219/reference_manifest.json
JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python -m scripts.autodl_r3.crossenv_probe probe \
  --checkpoint /data/openpi_checkpoints/pi0_libero_goal_verified_r3/verified_r3_30k/29999 \
  --fixture logs/autodl_r3_crossenv_1219/fixtures.npz \
  --output logs/autodl_r3_crossenv_1219/local_probe.json
.venv/bin/python -m scripts.autodl_r3.crossenv install
```

安装器启用`autodl-r3-crossenv.service`，每20秒通过固定SSH等待原实例上线。浏览器原有等卡程序负责开机，需保持页面运行；本机也需保持开机和联网。无GPU模式会继续等待，有其他GPU任务时不启动、不结束对方任务。已完成的本地队列或云端记录不能被下一次开机意外重跑。

```bash
.venv/bin/python -m scripts.autodl_r3.crossenv status
systemctl --user status autodl-r3-crossenv.service
```

## 独立Codex核查

上线、完成、错误三个事件分别启动独立只读的`codex exec --ephemeral`任务，报告写到运行目录下`notice_*.md`。它不并发恢复IDE会话，不向IDE注入消息，不操作训练或电源。

后台核查显式使用账号模型目录中第一个可见模型，避免沿用无效的CLI默认模型名；模型选择记录在本地`plan.json`。不修改全局Codex配置。凭据和代理只从本机环境与权限600的运行文件读取，不推送仓库。每次调用超时120秒，成功与失败均写入`notice_*.json`，失败不影响确定性的评测队列。

可以在没有云端GPU时单独验证核查调用。

```bash
.venv/bin/python -m scripts.autodl_r3.crossenv notify --event smoke
```

## 收尾与保护

云端先独立运行探针，同时本机用可续传rsync上传参考权重。等待上传最多40分钟，任务循环设6小时诊断预算。异常保存堆栈、状态和日志，停止本队列的子进程后请求关机。`KEEP_ON`或其他GPU任务会阻止关机。

本机校验三套summary的回合数、Plus逐回合账目、模型哈希和固定输入哈希，写入回传确认。无本机连接时，云端等待窗口结束后仍会请求关机，原始结果留在数据盘；不能将这种情况标记为回传校验成功。平台关机和停止计费状态仍以AutoDL控制台为准。

发现并人工审阅过的首次源码差异失败可在保留完整记录后重排一次。重排必须匹配原失败的`started`标识、具体错误类型和已退出的驱动进程；有其他GPU任务时不重排。原云端运行目录整体归档，原始训练检查点不移动。本机对应记录也归档，不把失败尝试误记为成功实验。上传参考权重前显式创建完整父目录，避免rsync无法创建多级目标目录。

本地结果在`logs/autodl_r3_crossenv_1219/`，自动报告在`reports/AUTODL_R3_CROSS_ENV_PLAN_20261219.md`。这些结果、权重、日志、代理配置和报告不推送代码仓库。

## 验证

```bash
.venv/bin/pytest -q scripts/autodl_r3/automation_test.py scripts/autodl_r3/crossenv_test.py
.venv/bin/ruff check scripts/autodl_r3
```

流程测试模拟上线和断线、禁止重复部署、外部GPU任务保护、固定输入对齐、参数哈希不符以及回传确认顺序，不操作真实电源。真实云端评测只在实例上线后执行，未上线不能宣称已完成端到端验证。

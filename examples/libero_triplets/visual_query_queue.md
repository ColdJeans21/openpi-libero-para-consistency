# Visual-query 第一轮 GPU 队列（2026-12-11）

本轮只启动FM家族两个配置，R3组合配置保留但不自动开跑。
顺序：现有IJCNN工作 → 原R3 seed43/44训练与评测全部结束 → 两张GPU连续3次空闲
→ 获得主目录共享runner锁 → 两配置各20步GPU冒烟及保存后10步Euler采样
→ 条件版30k及评测 → 无条件对照30k及评测。
失败/OOM/非有限损失/代码变化时停止，不自动缩batch、删除权重或抢占别人的任务。

| 顺序 | 配置 | run前缀 |
|---|---|---|
| 1 | pi0_libero_goal_paired_fm_visual_query | visual_query_fm_seed42 |
| 2 | pi0_libero_goal_paired_fm_visual_query_unconditioned | visual_query_fm_unconditioned_seed42 |

均从pi0_base独立初始化，训练seed42、batch4、双卡FSDP、30k步。
原Goal428演示＋60训练改写，同义双分支Paired FM、lambda=0；复用E02数据及原冻结策略。
不加入Teacher或异义差分；无条件版仅关闭新增分支的语言输入，原π0语言仍保留。
每个正式run独立从预训练初始化，不从smoke继续，避免改变学习率日程/数据顺序。
评测最终29999：Goal100、固定Para100、Plus Goal-language410，均seed7。
每1000步保存可恢复检查点，保留启动step0及最新/最终，不额外保留每5000步档案。
所有新checkpoint在/data/openpi_checkpoints/<config>/<run>，旁边.provenance保存计划、代码hash和命令。
每轮训练前要求/data正确挂载且空闲至少100GiB。保留smoke最终权重，故障时便于检查。
中断后恢复需完成checkpoint；未完成目录不覆盖。恢复数据顺序不承诺逐位等价。

代码在/home/gml/xz/openpi-visual-query，复用主目录Python安装，但显式PYTHONPATH优先加载新worktree。
Docker仿真器显式只读挂载主目录LIBERO子模块，不复制/修改它。
W&B先离线保存，闭环结果保存在worktree reports；后续可同步W&B，但不git推送结果。
GPU内存和利用率每5秒落盘；CPU数据预检与checkpoint恢复采样分别存日志。
状态：logs/visual_query_queue/queue_status.json；每个run完成后有*_complete.json。
首次prepare冻结代码、配置、prompt、norm stats和LIBERO Python源码；后续修改会阻止启动。

启动方式（持久用户服务内执行同一命令）：
```
PYTHONPATH=/home/gml/xz/openpi-visual-query/src:/home/gml/xz/openpi-visual-query/packages/openpi-client/src:/home/gml/xz/openpi-visual-query \
/home/gml/xz/openpi/.venv/bin/python -m scripts.queue_visual_query
```

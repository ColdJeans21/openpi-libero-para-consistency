# R3 noDiff 两组消融

用户授权的第三项工作：补齐异义差分与视觉Query的2×2对照。已有两项为原R3与R3＋Query，差分权重均0.1；本队列只增加下面两项，不启动无条件Query或新seed。

| 顺序 | 模型配置 | 正式run | 损失 |
| --- | --- | --- | --- |
| 1 | 原R3，无视觉Query | r3_nodiff_seed43_30k | FM1＋m·FM3＋Teacher12 |
| 2 | R3＋4个指令条件视觉Query | r3_query_nodiff_seed43_30k | FM1＋m·FM3＋Teacher12 |

仅将`differential_loss_weight`从0.1改为0。同义Teacher系数1；两项FM系数1，保留异义目标的动作标签监督、三元组和原演示7:1混合。不是去掉所有异义数据，也不是旧R1配方。保持seed43、batch4、FSDP1、原参数更新范围、30k学习率调度和评测seed7。每项从pi0_base独立初始化，先20步GPU冒烟、保存后10步Euler采样，再独立初始化正式30k。

每项固定29999检查点评测Goal100／Para100／Plus Goal-language410。两组顺序运行，中间不关机；两份最终检查点和六套评测全部回传核验后再关机。各自smoke、正式训练、检查点和日志隔离。正式中断恢复保留采样偏移，不覆盖旧R3或Query结果。

移除差分也会移除端点辅助前向，因此这是同更新数／同数据预算的损失消融，不是等FLOPs控制。现有原R3历史中断恢复与新运行的实际恢复记录仍需保留；单seed结果不证明统计显著或跨seed稳定。

```bash
.venv/bin/python -m scripts.autodl_r3.nodiff install
.venv/bin/python -m scripts.autodl_r3.nodiff status
```

本机服务`autodl-r3-nodiff.service`，状态目录`logs/autodl_r3_nodiff_s43_1221/`；云端`/root/autodl-tmp/artifacts/r3_nodiff_s43_1221/`，其中plain和query为独立子目录。主配置名沿用已有架构，消融通过实际`Pi0Config.differential_loss_weight=0`指定；计划及保存的train_config.txt为损失来源，不能只凭原配置名或其静态描述标签判断实际训练损失。

模型代码依赖已部署的`feature/instruction-visual-query`分支，启动前校验其模型文件哈希。结果报告`reports/AUTODL_R3_NODIFF_SEED43_20261221.md`只保留本地。仅同步代码、测试与说明，绝不上传结果、日志或论文。

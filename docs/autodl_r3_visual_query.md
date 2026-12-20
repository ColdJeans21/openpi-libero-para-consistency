# R3 + 指令条件视觉 Query：AutoDL seed43

这是2026-12-20用户新授权的架构实验，与已完成的原架构R3 seed43比较。模型代码复用已推送的`feature/instruction-visual-query`分支；运行器位于`scripts/autodl_r3/visual*.py`。主目录的普通模型分支不一定包含此模块，运行前必须核对模型源文件哈希和配置存在，不能静默按原架构跑。

新配置为`pi0_libero_goal_r3_visual_query`。保持原R3数据、seed43、batch4、单卡FSDP、30k学习率调度、参数更新范围和`FM1+mFM3+Teacher12+0.1mDiff13`目标。模型配置仅把`visual_query_count`从0改为4；query宽度256，使用有序语言条件查询SigLIP图像patch，得到视觉记忆，再经零初始化出口补入动作专家。原π0通路保留；不是R4的语言KV读取头，也不是完整InstructBLIP模型。

## 顺序

1. 核对固定实例与空闲GPU、模型代码哈希及baseline/new配置一致项。
2. 从已有`pi0_base`做独立20步真实GPU冒烟，检查损失和梯度有限。
3. 保存19号smoke检查点，再加载它，对真实数据批量做10步Euler采样，要求输出形状`4×10×32`且数值有限。
4. 冒烟通过后**重新从pi0_base初始化**做正式30k，不从smoke或已训练的R3权重热启动。
5. 最终29999固定评测Goal100、Para100、Plus Goal-language410，评测seed7，保持原协议。
6. 结果回传并检查最终检查点提交标记、成功数和哈希；随后关机。不删除之前R3断点，不预先宣称新分支有效。

原实例与SSH保持不变；本机服务`autodl-r3-visual-query.service`，状态目录`logs/autodl_r3_visual_query_s43_1220/`，云端运行目录`/root/autodl-tmp/artifacts/r3_visual_query_s43_1220/`。checkpoint在`/root/autodl-tmp/checkpoints/pi0_libero_goal_r3_visual_query/`下按smoke/正式训练分别保存。正式恢复时保持已消费batch偏移；遇到明确错误保存证据后关机，不自动改batch或方法。

```bash
.venv/bin/python -m scripts.autodl_r3.visual install
.venv/bin/python -m scripts.autodl_r3.visual status
```

该实验尚无成功率结论。baseline为同云端R3 seed43的86/48/44.88%。这次先检验R3上增加分支的整体收益；是否依赖新分支的语言条件，还需相同模块屏蔽其文本输入的等容量对照。旧FM视觉query双配置队列保持原状，不借本次授权同时启动第二个实验。只推送代码与说明，结果不推送。

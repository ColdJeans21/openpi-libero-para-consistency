# 指令条件视觉query：代码准备，尚未启动实验

本分支借鉴InstructBLIP的instruction-aware visual querying思想，采用小型JAX/NNX实现；
不是原Q-Former实现，也没有加载InstructBLIP权重。参考：[正式论文](https://proceedings.neurips.cc/paper_files/paper/2023/file/9a6a435e75419a836fe47ab6793623e6-Paper-Conference.pdf)、[作者代码](https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip2_models/blip2_vicuna_instruct.py)。

## 要检验的区别

原R4重新读取语言位置的KV；本分支让指令改变query，再读取图像patch的值。
最终视觉记忆不直接拼入文本残差。原π0的视觉、语言、state与动作专家通路均保留，
不改原prefix长度、position、可见性mask或原Transformer层。训练仍需要验证这种选择
是否对正确目标有帮助；不能因为结构读取了图像就宣称获得了正确视觉落地。

## 输入、内部数据流与输出

```text
原SigLIP投影后的图像patch：B×相机数×patch数×2048
    → 256维投影＋相机ID＋二维patch位置 → 视觉keys/values
原Gemma词嵌入：B×文本长度×2048（不是多模态Transformer输出）
    → 256维投影＋文本位置＋小型self-attention → 有序文本表示
4个可学习query
    → 读取有效文本内容token → MLP → 根据指令查询视觉keys/values
    → 4个256维视觉记忆token（values来自视觉，不直接输出文本残差）
原action expert最终隐状态：B×H×1024
    → 小型cross-attention读取这4个视觉token
    → 零初始化输出投影 → 加到原action hidden
    → 原action_out_proj → B×H×32速度场
    → 原Euler积分及反归一化/切片 → LIBERO的H×7可执行动作
```

默认4 queries、width256、4 heads、1个query block；文本条件开关、层数、宽度和
推理残差scale可配置。指令侧使用当前Gemma词嵌入，不额外下载T5、不产生循环依赖。
二维位置编码与相机ID仅用于新分支，原prefix数值不变。
该默认配置新增2,895,104个参数（约2.90M，按完整π0配置的参数形状统计）。

为避免“直接输出文本”的捷径，query block的最终memory只返回对visual values的
加权读取结果；语言通过attention权重参与选择。这不意味着memory不含语言条件信息。

## 接入约束

- 新参数在所有原参数初始化之后创建，原参数的随机初始化序列不变。
- 默认`visual_query_count=0`完全关闭，不新增参数；启用后只有最终output projection
  为零，其他投影正常初始化，不采用gate和出口双零初始化。
- 初始输出与对应原模型相同；首步出口梯度非零，出口更新后上游视觉/文本投影获得梯度。
- `visual_query_scale=0`可在同一已训练权重上关闭分支。它只能移除当前分支贡献，
  不能撤销训练期间已经发生的主干更新，因此不等价于“未训练此分支的baseline”。
- 图像缺省mask和文本padding/格式token在支路中屏蔽；全缺图时支路返回零。
- 推理时图像/文本query memory每次观测计算一次，去噪每步只执行action-hidden读取。
  训练中的不同语言条件仍分别计算memory，不把三分支错误共享为同一个视觉记忆。
- 原prefix仍按各自语言进行正常多模态处理；不额外stop-gradient主干，冻结范围沿用对照。
- 本版仅支持JAX π0。PyTorch构造遇到启用配置明确报错；不静默忽略分支。
- 暂不与旧低秩semantic接口、R4语言头、attention bias或π0.5组合，避免混淆。

## 已准备的配置（不代表已经开跑）

| 配置 | 数据/损失 | 新分支读取指令 | 对照 |
| --- | --- | --- | --- |
| `pi0_libero_goal_paired_fm_visual_query` | E02同义配对数据、Paired FM | 是 | 原E02及下一行 |
| `pi0_libero_goal_paired_fm_visual_query_unconditioned` | 与上一行相同 | 否 | 参数树和初始参数与条件版相同 |
| `pi0_libero_goal_r3_visual_query` | 原R3两元组/三元组及相同损失 | 是 | 原R3及下一行 |
| `pi0_libero_goal_r3_visual_query_unconditioned` | 与上一行相同 | 否 | 参数树和初始参数与条件版相同 |

unconditioned只屏蔽新分支的文本输入；原π0的文本输入照常保留，不能称作无语言VLA。
此控制保留了文本模块的参数存储，但由于屏蔽文本，它们不会获得有效任务梯度；
因此是相同名义参数规模的“信息通路”消融，不保证有效可学习容量/有效FLOPs完全相同。

默认batch4、seed42、30k、pi0_base、原数据及norm stats、Full SigLIP＋Gemma/Expert
LoRA＋原投影层；新增visual_query全部可训练。预训练加载只额外放行`visual_query/.*`
初始化，保存后的模型必须完整加载新参数。架构对照用同数据、同损失、同训练预算。

建议先做FM家族对照，单独判断结构，再研究与R3损失组合；本次没有确定正式实验顺序，
没有提交GPU任务，不能把预备配置加入“已完成实验结果”。

## 隔离开发与验证

开发目录：`/home/gml/xz/openpi-visual-query`，分支`feature/instruction-visual-query`。
主目录`/home/gml/xz/openpi`供已冻结的R3 seed43/44队列使用，不能在该目录切换分支、
覆盖模型文件或更新其冻结manifest来绕过检查。

CPU验证命令（使用现有环境，不升级依赖）：

```bash
cd /home/gml/xz/openpi-visual-query
PYTHONPATH=src:packages/openpi-client/src:. JAX_PLATFORMS=cpu \
  /home/gml/xz/openpi/.venv/bin/python -m pytest \
  src/openpi/models/visual_query_test.py -q
```

测试涵盖原参数与prefix不变、初始FM/采样一致、真实反传与一次SGD更新、
Teacher/R3损失路由、已激活分支下缓存/非缓存采样一致、mask及缺图、词序变化、
无条件分支不泄露文本、按相机名称编码、预训练合并与训练后参数往返。
CPU小模型测试不能代替真实pi0_base双GPU峰值显存/吞吐测试，也不提供成功率证据。

之后如明确启动实验，需在独立目录完成真实数据、预训练权重加载、GPU冒烟及显存测量，
为新实验建立独立队列与checkpoint路径；不要复用写死主目录的R3 runner/evaluator。
本次只同步源代码、测试和说明，不上传实验结果。

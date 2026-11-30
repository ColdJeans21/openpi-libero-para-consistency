# R3/R4：同义 Teacher 与验证异义三元组（2026-11-30）

## 研究问题与对照

R3：原 π0 架构。R4：保留原通路，增加 E21 同款 token 级独立语言 cross-attention，固定门控=1，输出投影零初始化。两者均从官方 pi0_base 初始化，不从 R2/E07 继续训练。

R4 采用用户确认的固定门控，复用已有完整数据配置。历史固定/动态评测证据仅保存在本地 reports 中，不随源代码发布；本实验不假定固定门控普遍优于动态。

## 数据（用户选择“做法2”）

- 原始 LIBERO-Goal 10任务428条演示保留，不替换成 pilot 数据。
- 同义改写来自 `examples/libero_para/train_paraphrases_v1.json`（60条独立训练改写），不读评测语言。
- 每8个逻辑样本：7个原始同义对，1个验证三元组。
- 验证样本来自 `/data/openpi_triplets/verified_initial_pairs_v2`：39个初始状态、78个方向，两目标均从同状态闭环执行成功且未命中错误目标；动作标签为各成功执行的前10步。保留冻结 dev/test 状态划分、文件校验与失败分支拒收。
- 三元组：(o,s; L1,A1; L2,A1; L3,A3)。L2是L1的独立训练同义句；L3为合法不同目标。每个验证状态/方向按确定性索引选择一条现有训练改写，不生成新标签。
- 原始对没有异义标签：第三槽是静态形状占位，负分支损失严格掩掉。三元组不对齐不同长度的完整轨迹。
- 新增同义句时必须从原始动作副本开始变换，禁止复用被 DeltaActions 原地修改的数组；启动审计逐一核对全部78个方向与R2标签完全相等。
- 两种动作均经过同一历史动作变换（extra_delta_transform=True）与归一化，补到32维；差分不混用原始7维动作与归一化速度。

## 精确损失与梯度

令m=1表示验证三元组，m=0表示原始同义对；sg为停止梯度。

    L = FM1 + m FM3 + Teacher12 + 0.1 m Diff13
    FM1 = mean((v1-u1)^2)
    FM3 = mean((v3-u3)^2)
    Teacher12 = mean((v2-sg(v1))^2)
    Diff13 = mean((e3-sg(e1+A1-A3))^2)

FM1、FM3的系数均为1，没有1/2；L2不直接接受FM。Teacher作用于所有原始对和验证三元组。掩码后按完整逻辑batch、horizon、32维求均值，不按负样本个数重新归一。

FM在随机tau上：共享epsilon/tau，x1=x2=tau*epsilon+(1-tau)*A1，x3=tau*epsilon+(1-tau)*A3；u1=epsilon-A1，u3=epsilon-A3。

差分额外在tau=1上计算e1/e3，输入均为同一epsilon，因此u3-u1=A1-A3。只约束高噪端，不宣称覆盖全部flow时间。Teacher和差分均为当前同一模型的单向监督，不是另建冻结/EMA教师。

## 控制变量与执行

两组：seed42、30k更新、逻辑batch4、FSDP2、完整SigLIP+Gemma LoRA+Expert LoRA+投影层；仅R4额外训练语言分支。不是纯LoRA。保留原优化器与学习率。workers=0；额外前向采用rematerialization减显存，实际计算成本高于历史双分支。

R2到R3同时改变了FM分支权重与验证样本上的同义监督，不能把差异只归因于单个损失项；R3对R4才是同数据同损失的架构对照。

先真实数据审计、损失/梯度/路由测试，再双卡20步冒烟。两组冒烟都通过后依次：R3训练→Goal/Para/Plus评测→R4训练→同协议评测。最终评测seed7，Goal100、Para100、Plus Goal-language410；未做多seed，结果不用于声称统计显著。

检查点保存 `/data/openpi_checkpoints/pi0_libero_goal_verified_r{3,4}/verified_r{3,4}_30k`，每1000步保存、保留5000步及最终29999；附协议、数据哈希、代码提交和工作区差异。首次训练步也保存以验证恢复。沿用低并发检查点IO、同步等待、主机内存回收。

W&B根据启动环境选择online/offline；网络不可用时离线保留指标，不能声称已上传。仅源代码推送远程，实验结果/本地报告/论文不上传。

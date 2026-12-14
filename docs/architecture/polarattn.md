# PolarAttn 详细设计：先拆 Q/K 极性，再比较权重映射

> 设计 v0.1 的 PA0 参考算子及分类骨干已实现；稳定 API 和合成验收见[交接](../Handoff/Current.md)与[验收记录](../Results/PA0_E0_合成验收.md)。实验顺序见[阶段导航](../阶段实验方案.md)；[PA1/PA2](../Plans/PA0-2_注意力冻结实验方案.md)待冻结与实施。

## 1. 问题边界

[备忘录 §3.1、§5.2、§5.4](../../../备忘录.md#52-polarattnpolarattention空)提出两个尚未分开的问题：Q/K 的异号乘积有无贡献？在同一语言骨干上，行质量控制与最大差竞争哪种更合适？先固定嵌入／块后量化、V、残差、FFN、读出和时间结构；正交改变 **Q/K 码型**与**分数到权重的映射**。单独打开嵌入、Q/K 或块后量化的选址问题留给后续矩阵。

- [BSA 正式论文页](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9316cfcb0a81e53a1f35b4353f115571-Abstract-Conference.html)支持三值乘积与移位近似的研究动机；本次该页可读，出版社 PDF 路线超时、OpenReview PDF 返回 403，未核实原文的非负化、舍入与反传细节。这里的 `pow2_l1` 是项目自定的保号规则，**不叫 Shiftmax 复现**。
- [SpikingLM 原文 §3、式 (9)](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liang26ae/liang26ae.pdf)对二值共激活分数用 $\gamma_t 2^{A-\max(A)-1}$。指数里的减最大值固定峰值，并以指数差抑制其他项；不是直接拿 $\max(A)$ 除分数。`max_gap2` 固定 $\gamma_t=1$，不引入 DAS，另在有符号码上检验迁移；不声称复现整网、硬件或能效。
- [PolarEnc 的 PE2／PE3](../../../PolarEncoder/Docs/Results/PE2_PE3_SST2_正式结果.md)重训主对比均未定，码型重放改变预测；它的 `deep` 在注意力／FFN **之后**。[PE9 外评](../../../PolarEncoder/Docs/Results/PE9_ED_冻结解冻外部结果.md#4-活动率为何没有过预设门槛)也未确立同活动率补偿或等效。这些结果指导对照设计，不是 Q/K 符号收益的证据。

## 2. 张量、骨干与接口

主骨干是轻量分类器，不是生成式 LM：$X=\mathrm{tokenEmb}+\mathrm{posEmb}$，沿用无状态 PolarEnc 变为 `[T,B,L,d]`；每个编码槽独立执行**同一个** Pre-LN 残差块。设 $T=4,d=128,H=4,d_h=32,L\le64$，FFN 宽 256，GELU、dropout 0。嵌入和块后深层量化在 PA0–PA2 都固定 `binary`；块后共享仿射后硬量化，逐槽按有效 token 均值、槽序拼接，线性 `512 → 2`，无连续旁路绕过块后量化。$T$ 是同一句的编码槽，$L$ 是 token 轴；PA2 双向，后续可用因果掩码。V、输出投影、FFN、残差保持连续，分类 logits 的交叉熵不属于注意力里的 Softmax。分类参考实现在内部补齐到配置的 `max_len` 以稳定有限精度矩阵乘的形状，返回的逐位置特征和 trace 截回输入长度；统计不计额外 PAD。

```text
PolarAttention(width, heads, steps, *, qk_mode, mapping)
  forward(x, valid_mask, *, causal=False, diagnostics=False)
    -> (mixed, qk_rate_loss, stats_or_none)
  # x/mixed: [T,B,L,d]，x 为已 Pre-LN 的块输入；mixed 含 Wo，无残差
  project(x, valid_mask) -> (u_q, u_k, v)                   # [T,B,H,L,d_h] 三份
  mix(q, k, v, valid_mask, *, causal, diagnostics=False)  # 重放接缝：只混合，不重投影
    -> (context, stats_or_none)                            # [T,B,H,L,d_h]

PAClassifier.forward(ids, valid_mask, *, details=False)
  -> (logits, rate_loss) 或 (logits, rate_loss, details)
PAClassifier.calibrate(ids_cpu, mask_cpu, batch_size=64)
PAClassifier.optimizer_groups()
```

可用统一 `Linear(d,3d)`，依 `Q,K,V` 固定次序拆；Q/K 量化阈值各 $T\times H$，V 不量化，Q/K/V 与 $W_o$ 跨槽共享、均有偏置。`causal` 不增参数。掩码 `bool[B,L]`，`True` 有效，严查 shape、dtype、device 和有限值（包括输入的 PAD），输入样本无有效 token 时拒绝；数据端空文本映成一个有效 `<unk>`。位置编码只在 embedding 加一次。算子、骨干、校准、统计与训练／评估入口分离；分类器兼容 [PolarEnc 的训练契约](../../../PolarEncoder/Docs/Handoff/Current.md#稳定接口)，但不继承或修改私有 `_TransformerBlock`。可以只读复用公开 `PolarEncoder.encode`、`quantize`、`prepare()` 和经独立冒烟验证的训练机制；`encode(..., diagnostics=True)` 的统计已脱梯度，作为接口对齐或推理入口用。可训练适配器应按同结构持有槽投影，调用公开 `quantize(U, ...)` 取得独立可微的 `(S,F)`，不借 PE 私有量化器凑正则。分类训练器若复用 [PE 的单元 runner](../../../PolarEncoder/polarenc/runner.py#L239-L272)，本地 `Job` 提供 `model(vocab_size)`、`seed/batch_size/epochs/regularizer`，独立 PA 编排层补矩阵和授权；因果 LM 的逐 token 损失与账本不使用这个分类循环。PA 自有模型工厂、阶段门与输出，绑定实际复用文件哈希，不把 PE checkpoint 装进 PA 骨干冒充同起点。

## 3. 三种 Q/K 码与梯度

对每份投影 $U$ 定义 $P=\mathbf1[U>\theta]$、$N=\mathbf1[U<-\theta]$，等阈值静默，$\theta>0$，两尾不交叠。先在投影后量化，不能把连续旋转或缩放放到量化后再叫三值乘积。

| 码型 | Q/K 实际输入 | 事件指示 $F$ | 对照作用 |
|---|---|---|---|
| `B` / `binary` | $P$ | $P$ | 单侧二值基线 |
| `M` / `magnitude` | $P+N$ | $P+N$ | 双尾折叠，不区分极性 |
| `S` / `signed` | $P-N$ | $P+N$ | 双尾发放，保留极性 |
| `C` / `continuous` | $U$ | 无 | 实值 Softmax 锚点，不是等参主臂 |

同一 $U,\theta$ 上 M/S 发放位置逐元素一致。令 $A=QK^\top$，逐合法键对 $A_M=C_{\rm same}+C_{\rm opp}$、$A_S=C_{\rm same}-C_{\rm opp}$，其中两 $C$ 分别是同号和异号的活跃交集计数；**$A_M$ 不是 $|A_S|$**。负分数是已量化投影空间里的净异号项，不等于词义负相关；保号映射下能减去对该 $V_j$ 的线性贡献，不等于扣减每个输出坐标，更不是生物抑制。独立重训只控制参数、配置与实测率，不保证事件位置相同。

对两支分别用三角代理 $g_h(a)=\max(1-|a|/h,0)/h$；设 $g_+=g_h(U-\theta),g_-=g_h(-U-\theta)$，则对 $U$，B/M/S 代理导数分别为 $g_+,g_+-g_-,g_++g_-$；对 $\theta$ 分别为 $-g_+,-g_+-g_-,-g_++g_-$。正则走独立 $F$，不用 `abs(S)` 反传。无须跨槽状态。用 `polarenc.model.quantize` 时，把单份 `[T,B,H,L,d_h]` 排成 `[T*H,B,L,d_h]`，阈值和窗口按 `t*H+h` 展平，再逆排；单测防止 head/slot 串换。PAD 对码、事件和梯度均为零。

### 校准

- 用固定训练校准 ID；按嵌入 → Q/K → 块后次序。Q/K 整组按 `(投影,t,h)` 汇总有效 token × $d_h$，B 取 $U$ 的经验 0.8 分位；M/S 取 $|U|$ 的同分位。使用线性插值、初值下限 $0.002$，阈值以 $0.001+\mathrm{softplus}(\rho)$ 学习。双尾在同配对种子的 Q/K **初始**阈值完全相同。记录实际分位并列与活动率，不假设恰好等于 20%。
- 代理窗 $0.5\max(\mathrm{RMS}(U_{ref}),0.01)$ 固定为 buffer。PA2 的 Q/K 参考是一份配对初值及共同已校准二值嵌入的投影；块后参考固定为同初值 `B×pow2_l1` 的已校准前缀，阈值仍按各臂实际块后分布重算。嵌入窗按 PolarEnc 规则；位置实验另锁同一参考。校准之后不再看内部验证或外评重估阈值。
- 各站先在批内按有效 token 和通道聚合活动率。公共正则 $L_{fr}=L_E+(L_Q+L_K)/2+L_D$；每个 $L$ 为逐槽（Q/K 再逐头）的 $|\hat r-0.20|$ 均值；`C` 无 Q/K 项，其余不变。不借强制两尾平衡损失制造符号暴露。

## 4. 权重映射与数值约定

令 $J_i$ 为有效 query $i$ 的合法 key 集（双向为有效 key，因果另需 $j\le i$）；无效 query 的集合为空。$A_{ij}$ 为未缩放点积，在硬码 FP32 路径中取整数，`C` 除外。**先排除非法条目再归约**；非法权重是 0。若 $J_i=\varnothing$ 则直接返回 0 权重、0 context，最终也把注意力输出投影后的偏置抹掉（不依赖 `softmax(-inf,…)`）。有效行全零分数与空行分开：全零的 `pow2_l1` 行只保证 context 为零，仍保留有效位置的输出偏置与残差。

| 映射 | $j\in J_i$ 时的 $w_{ij}$ | 合法全零行与约束 |
|---|---|---|
| `pow2_l1`（主保号） | $A_{ij}/2^{\lceil\log_2(\max(1,\sum_{k\in J_i}\lvert A_{ik}\rvert))\rceil}$ | 权重全 0；非零整数行的绝对行质量在 $(1/2,1]$；不是概率，不宣称降低归一化后形状的熵 |
| `max_gap2`（主最大差） | $2^{A_{ij}-\max_{k\in J_i}A_{ik}-1}$ | 每合法键均 $1/2$；赢家（含并列）都是 $1/2$，绝对行质量在 $[1/2,\lvert J_i\rvert/2]$，不行归一，也不产生负聚合系数 |
| `softmax`（定温参照） | $\mathrm{softmax}_{J_i}(A_{ij}/\sqrt{d_h})$ | 每合法键均 $1/\lvert J_i\rvert$，行和为 1；`C` 只配此项 |

`pow2_l1` 训练/参考前向按精确非负整数行和求指数（整数参照 `max(1,s)` 的 `bit_length(max(1,s)-1)`，如 `s=4→2,5→3`）；分母完全停止梯度，分子照常反传，不把整数舍入当可微。PA2 的行和至多 $64\times32=2048$；对更大长度，明确选择整数宽度与累加精度后再启用。`max_gap2` 在 FP32 用 `exp2`，固定增益无新增参数；行最大用 `amax` 并在并列赢家间均分最大值的梯度，掩码键不取梯度。主尺寸指数最小 $-65$，无需截断；更宽头的下溢不能静默应用同一冻结协议。Softmax 在有效子集上稳定计算。三者在同一明确的稠密 FP32 后端对比，不混用 flash、稀疏库、AMP 或 TF32。

`pow2_l1` 与 `max_gap2` 同时改变了非线性、负系数和行质量，故正式结论是**整套权重映射的对比**，不是纯分母效应。`max_gap2` 单独做行 $L_1$ 归一后等于 $\mathrm{softmax}((\ln2)A)$；减最大值本身不改变归一后分布，不能归功于“减法带来新表达力”。PA0／内部重放可以固定分子 $R=A$ 比较精确 $L_1$ 与上取整二次幂缩放；也可固定 $R=2^{A-\max A-1}$ 比较不归一和除行和，分别诊断移位近似误差、最大差映射的行质量效应。这些不是新增正式重训臂。严禁除 $\sum A$、$|\sum A|$ 或带符号的行最大（如 `[1,-1]`、`[-2,-1]`）。

## 5. 审计与成本口径

- 原始整数计数：按 Q/K、槽、头报有效元素数 $d_h\sum m$、原始两尾、事件、阈值/代理覆盖；同 `(t,h)` 内分别按合法键对统计分数符号和空/零行，累加同号／异号共激活（与合法键对、以及与合法键对×$d_h$ 的分母区别开）；分母为零报 `NA`。按合法键数 `1、2–7、8–31、≥32` 报行质量、最大绝对权重、context RMS；保号映射的集中度仅对 $|w|/\sum|w|$ 非零行计算，不称概率熵。整体率不能掩盖死头。
- `pow2_l1` 的 $|\sum w|$ 与 $\sum|w|$ 不同；报告绝对行质量及符号抵消。分数质量探针可用相同 $U_Q,U_K$ 的连续内积作固定教师，比较偏差、秩相关和命中率；教师相同才有配对意义，退化或常数排行记 `NA`。重放不重训，不能以掉点代替重训收益。
- 主离散臂的新增 Q/K 参数均为 $2TH=32$ 阈值，另有同形固定窗口；映射无可学参数。QKV 与输出投影共 $4(d^2+d)$ 参数。注意力核心在等长 self-attention 上约 $2TBHL^2d_h$ MAC（$QK^\top$ 与乘 $V$），投影约 $4TBLd^2$ MAC，加偏置和逐行操作另计。单一分数/权重矩阵 FP32 各需 $4TBHL^2$ 字节；autograd、workspace、参数/优化器和潜在推理缓存另报。记录实际物化张量和峰值 allocated/reserved；三值表的 $\log_2 3$、非零率、数学移位都不能证明实际压缩、加速或节能。若后续做整数／打包 kernel，另冻结对称舍入（负数算术右移未必保镜像）、溢出、安全掩码与误差测试，再单独测吞吐和设备功耗。

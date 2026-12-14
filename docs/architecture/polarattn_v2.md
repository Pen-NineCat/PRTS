# PolarAttn v2 设计：数学自洽的带符号稀疏注意力算子

> **定位与边界**：本文针对 v1（[PolarAttn_详细设计.md](PolarAttn_详细设计.md)）在 [PA2](../Results/PA2_SST2_官方dev结果.md)、[PA-F 补充与主干泄露诊断](../Results/PA-F_补充分析与主干泄露诊断.md)、[D3-A](../Results/PA2_D3A_梯度审计结果.md) 与 [D3-B Pilot](../Results/PA2_D3B_单因素重训Pilot结果.md) 中暴露出的算子缺陷，从第一性原理给出 **PolarAttn v2** 的数学定义与验收门。本文全部性质推导均标明为**数学推演**，尚未进入代码实现或实验验证；不得修改任何 v1 已冻结源码或清单。

---

## 1. v1 暴露的五项结构性缺陷与 v2 对应约束

| 编号 | v1 实测暴露的缺陷（本仓库证据） | v2 硬性设计约束 |
|---|---|---|
| **F1** | `pow2_l1` 停梯度分母 $D_i = 2^{\lceil\log_2 \sum|A|\rceil}$ 在保号抵消时收缩 **1.49×**，反向 $\partial w/\partial A = 1/D_i$ 反而放大，令 `Q/K` 低信噪比噪声（`QK/Vres = 2.26×`）淹没嵌入主干（D3-A/D3-B） | **全路径可微、抵消自阻尼**：分母必须由非负对称项构成，绝不因正负抵消缩小；$A\to 0$ 时雅可比平滑衰减为 $\mathcal{O}(1/L)$ |
| **F2** | `pow2_l1` 为线性打分，无竞争尖锐度，且池化 RMS 随长度塌缩 **14.5×**（PA-F 补充审计 §2.2） | **指数级选择性竞争 + 有界行质量**：对任意长度 $L\ge 1$ 严格满足 $\sum_{j\in J_i}|w_{ij}| < 1$，消除长度标度漂移与辛普森悖论 |
| **F3** | `max_gap2` 无行归一，8–31 键行质量膨胀至 **3.4–3.8**、RMS 随长度反涨 2.3×，且严格非负无法做减法抑制、温度焊死在 $\ln 2$（PA2 & 主干泄露诊断） | **严格保号且锚定零点**：$w_{ij}>0 \iff s_{ij}>0$，$w_{ij}<0 \iff s_{ij}<0$，$w_{ij}=0 \iff s_{ij}=0$；温度按稀疏方差自适应头宽 $d_h$ |
| **F4** | `HardQuantizer` 代理窗口 $h$ 在 Step 0 锁死，训练中 $U_Q,U_K$ 尺度漂移导致代理窗失配 | **量化前无参数 RMSNorm（`QK-RMSNorm`）**：强制 $\operatorname{RMS}(\hat U_Q)\equiv 1$、$\operatorname{RMS}(\hat U_K)\equiv 1$，使无量纲阈值 $\theta$ 与窗口 $h$ 全程尺度对齐 |
| **F5** | v1 在 `softmax` 上仍用稠密尺度 $\sqrt{d_h}$（对 $r_0=0.2$ 稀疏码过大 5×），且把“极性价值”与“移位近似误差”混在同一矩阵里 | **先干净算子，后移位孪生**：统一采用稀疏方差匹配尺度 $\tau = r_0\sqrt{d_h}$，并把平滑基准 `sinh_cosh` 与移位孪生 `sinh_cosh_pow2` 拆成两阶段验证 |

---

## 2. 算子完整数学定义

设输入为已完成块前 Pre-LN 的张量 $X \in \mathbb{R}^{T\times B\times L\times d}$，有效 token 掩码 $m \in \{0,1\}^{B\times L}$，合法键集 $J_i \subseteq \{0,\dots,L-1\}$（双向为 $\{j:m_{b,j}=1\}$，因果另需 $j\le i$；无效 query 的 $J_i=\varnothing$）。

### 2.1 投影与无参数 `QK-RMSNorm`（0 新增参数）

沿用单次投影 `Linear(d, 3d)` 拆出 $U_Q, U_K, V \in \mathbb{R}^{T\times B\times H\times L\times d_h}$（非法位置严格置零）。仅在量化前对 $U_Q, U_K$ 沿头宽维 $d_h$ 做无参数 RMSNorm（$\epsilon = 10^{-6}$）：

$$\hat{U}_Q = \frac{U_Q}{\sqrt{\frac{1}{d_h}\sum_{c=1}^{d_h} U_{Q,c}^2 + \epsilon}}, \qquad \hat{U}_K = \frac{U_K}{\sqrt{\frac{1}{d_h}\sum_{c=1}^{d_h} U_{K,c}^2 + \epsilon}}$$

- **数学推演**：对任意有效 token，恒有 $\operatorname{RMS}(\hat U_Q) \approx 1$、$\operatorname{RMS}(\hat U_K) \approx 1$（全零输入保持 0 且梯度有限）。因此：
  1. 代理梯度固定窗口可直接取无量纲常数 $h = 0.5$，全程训练与跨域推理均不会发生尺度漂移；
  2. 可学习阈值 $\theta_{t,h} = 10^{-3} + \operatorname{softplus}(\rho_{t,h})$ 始终处于单位标准差量纲（目标活动率 $r_0=0.20$ 时，近似高斯下初始值自然落在 `binary` $\approx 0.84$、`magnitude`/`signed` $\approx 1.28$，仍按训练校准集 0.8 分位初始化）。
- 量化算子仍复用经过验收的 [polarenc.model.quantize](../../../PolarEncoder/polarenc/model.py#L134-L158)（双支三角代理、任务码 $S$ 与事件指示 $F$ 反传解耦，无新增参数），支持 `binary`（`B`）、`magnitude`（`M`）、`signed`（`S`）与连续参照 `continuous`（`C`，跳过量化，直接用 $\hat U_Q, \hat U_K$）。

### 2.2 稀疏方差匹配打分尺度

令硬码原始点积 $A_{ij} = \langle q_i, k_j \rangle$（$j\in J_i$）。

- **数学推演**：对于稠密单位方差向量，$\operatorname{Var}(q^\top k) = d_h$，故标准缩放为 $\tau = \sqrt{d_h}$。但在目标活动率 $r_0 = 0.20$ 的稀疏三值码下，每坐标方差为 $\operatorname{Var}(q_c) = r_0$，独立近似下：
  $$\operatorname{Var}(q^\top k) = r_0^2 d_h \implies \operatorname{std}(A_{ij}) = r_0 \sqrt{d_h}$$
  对稀疏二值/折叠码，$\operatorname{Var}(q_c k_c) = r_0^2(1-r_0^2)$，标准差同样为 $\sqrt{1-r_0^2}\,r_0\sqrt{d_h} \approx 0.98\,r_0\sqrt{d_h}$。
- 因此，v2 规定统一的无量纲缩放分数：
  $$s_{ij} = \frac{A_{ij}}{\tau}, \qquad \tau = \begin{cases} r_0\sqrt{d_h}, & \text{离散 } \text{B / M / S} \\ \sqrt{d_h}, & \text{连续 } \text{C} \end{cases}$$
  （例如 $r_0=0.20, d_h=32$ 时，$\tau = 0.20\sqrt{32} \approx 1.131$，$1/\tau \approx 0.884$，使三值与折叠分数自然落入 $\mathcal{O}(1)$ 竞争区，彻底消除 v1 中 `S×softmax` 除以 $\sqrt{32}=5.66$ 导致的过平坦问题。可选扩展：若需检验可学习温度，则所有对比臂共享同规格的逐头标量 $\log\beta_h$，首轮默认固定无参数。）

### 2.3 主保号权重映射：`sinh_cosh`（双曲保号归一化）

对非空合法行 $J_i \ne \varnothing$，定义主保号权重映射 **`sinh_cosh`**：

$$w_{ij} = \frac{\sinh(s_{ij})}{\sum_{k\in J_i}\cosh(s_{ik})} = \frac{e^{s_{ij}} - e^{-s_{ij}}}{\sum_{k\in J_i}\big(e^{s_{ik}} + e^{-s_{ik}}\big)}, \qquad j\in J_i$$

空行（$J_i=\varnothing$）与非法键 $j\notin J_i$ 严格置 $w_{ij}=0$、$c_i=0$。

**数值稳定实现（零溢出、零除零）**：令 $M_i = \max_{k\in J_i} |s_{ik}| \ge 0$，分子分母同乘 $e^{-M_i}$：

```python
# safe_s: illegal entries masked to 0; legal: bool mask
m = safe_s.abs().masked_fill(~legal, 0).amax(dim=-1, keepdim=True)
pos_e = torch.exp(safe_s - m).masked_fill(~legal, 0)
neg_e = torch.exp(-safe_s - m).masked_fill(~legal, 0)
denom = (pos_e + neg_e).sum(dim=-1, keepdim=True)  # in [1, 2*|J_i|] for non-empty rows
weights = torch.where(has_keys, (pos_e - neg_e) / denom.clamp_min(1.0), 0.0)
```

因为所有指数均 $\le 0$ 且至少有一个最大绝对值键贡献 $e^0 = 1$，故对任意有限分数、任意长度，分母恒落在 $[1, 2|J_i|]$，**绝不溢出、绝不产生 NaN**。

### 2.4 `sinh_cosh` 的六项核心数学性质（全部为精确解析推导）

1. **$C^\infty$ 全局光滑、零特判**：无 `abs` 尖点、无 `sign` 跳变、无全零行硬断崖（$s_{i\cdot}\equiv 0$ 时自然输出 $w_{i\cdot}\equiv 0$）。
2. **严格保号且锚定零点**：
   - $w_{ij} > 0 \iff s_{ij} > 0$；$w_{ij} < 0 \iff s_{ij} < 0$；$w_{ij} = 0 \iff s_{ij} = 0$。
   - 推论：在 `B` / `M`（$s_{ij}\ge 0$）上权重**严格非负**，不会像零和差分那样给无关 0 分键强加负权重；仅在 `S` 出现净异号冲突（$s_{ij} < 0$）时产生负聚合系数，使 `B / M / S` 对比高度公平。
3. **内建“零分静默吸收”（天然抑制 `mean(V)` 主干泄露）**：
   - 在标准 `softmax` 中，无关零分键（$s_{ij}=0$）仍获得权重 $e^0/Z_i > 0$，迫使大量无关 token 的 $V_j$ 混入输出，制造主干泄露。
   - 在 `sinh_cosh` 中，无关零分键向分母贡献 $\cosh(0)=1$（充当静默吸收槽/隐式 attention sink），但自身分配权重为 **$\sinh(0)/C_i = 0$**，既不把无关 $V_j$ 混进 context，也不会在全行无匹配时把噪声放大成概率分布。
4. **严格有界的行 $L_1$ 质量（与长度 $L$ 及并列数无关）**：
   $$\sum_{j\in J_i}|w_{ij}| = \frac{\sum_{j\in J_i}|\sinh(s_{ij})|}{\sum_{j\in J_i}\cosh(s_{ij})} < 1 \qquad (\forall L \ge 1,\ \forall s)$$
   特别地，在 $L=1$ 时 $w_{11} = \tanh(s_{11}) \in (-1, 1)$，无单字爆炸也无强行归零；在长句出现强正/强负匹配时（$|s|\gg 1$），$\tanh(|s|)\to 1$，自动聚焦到最高匹配与最高冲突键。
5. **精确雅可比与“抵消自阻尼”（彻底根治 D3-A 的 `Q/K` 反向爆炸）**：
   令 $C_i = \sum_{k\in J_i}\cosh(s_{ik})$、概率分布 $p^{\text{abs}}_{ij} = \cosh(s_{ij})/C_i$（$\sum_j p^{\text{abs}}_{ij} = 1$），直接求导得精确雅可比：
   $$\frac{\partial w_{ij}}{\partial s_{ik}} = p^{\text{abs}}_{ij}\,\delta_{jk} - w_{ij}w_{ik}$$
   - **全行总梯度范数一致有界**：$\sum_{j,k}\left|\frac{\partial w_{ij}}{\partial s_{ik}}\right| < \sum_j p^{\text{abs}}_{ij} + \left(\sum_j |w_{ij}|\right)^2 < 2$，对任意 $L$ 和任意分数均一致有界。
   - **异号抵消时自阻尼而非爆炸**：当 $s_{i\cdot}\to 0$（全行相消）时，$w_{ij}=0$、$p^{\text{abs}}_{ij}=1/|J_i|$，雅可比平滑退化为 $\frac{1}{|J_i|}\delta_{jk}$——随长度按 $1/L$ 衰减，彻底消除 v1 `pow2_l1` 在相消处反放大到 $1/1=1$ 的病根。
6. **对偶对照映射（同接口、零额外参数）**：
   - **`softmax`**（非负概率锚点）：$w_{ij} = \operatorname{softmax}_{J_i}(s_{ij})$，使用完全相同的 $\tau$，用于回答“在同方差尺度与同 `QK-RMSNorm` 下，带符号聚合相对非负 Softmax 有无差异”；
   - **`bipolar_softmax`**（纯零和对比可选对照）：$w_{ij} = \frac{1}{2}(\operatorname{softmax}_{J_i}(+s_{ij}) - \operatorname{softmax}_{J_i}(-s_{ij}))$，恒满足 $\sum_j w_{ij} = 0$ 与 $\sum_j |w_{ij}| = \operatorname{TV}(p^+, p^-) \le 1$，用于隔离“严格零和对比”与“零点锚定保号”的差异。

---

## 3. 第二阶段硬件/移位孪生：`sinh_cosh_pow2`（待平滑基准验证后启用）

当 `sinh_cosh` 在干净验证任务上确立行为基线后，移位友好近似可直接用完全同构的 2 次幂公式实现，无需再回到不自洽的 `pow2_l1` 或无归一 `max_gap2`：

$$w^{\text{pow2}}_{ij} = \frac{2^{s_{ij} - M_i} - 2^{-s_{ij} - M_i}}{D_i^{(2)}}, \qquad D_i^{(2)} = 2^{\left\lceil \log_2 \sum_{k\in J_i}\left(2^{s_{ik}-M_i} + 2^{-s_{ik}-M_i}\right) \right\rceil}$$

- **关键改进**：分母 $\sum_k(2^{s_{ik}-M_i} + 2^{-s_{ik}-M_i}) \in [1, 2|J_i|]$ 对正负分数对称求和，**绝不因正负抵消缩水**；$D_i^{(2)}$ 仅引入至多 $2\times$ 的上取整保守缩放（保证 $\sum_j |w^{\text{pow2}}_{ij}| < 1$）。
- **反向传播**：采用直通精确梯度——前向用 $w^{\text{pow2}}$，反向走未取整的平滑 `sinh_cosh_base2` 精确可微导数（仅绕过 $[1,2)$ 内的 2 次幂取整，而非绕过整个行归一化！），彻底避免 v1 的假性线性反向。

---

## 4. 最小化实验矩阵与 PA0-v2 验收门

### 4.1 算子级解析与合成验收门（PA0-v2，上真实数据前必须全过）

1. **代数与对称性门**：奇对称 $w(-s)=-w(s)$、严格保号、零分键权重精确为 0、全零行无 NaN 输出 0、空行输出 0、因果前缀不变性（改未来 token 对当前输出误差为 0）。
2. **有界性与长序列稳定门**：在 $L \in \{1, 4, 16, 64, 256\}$ 与极端分数 $|s| \le 50$ 上验证无溢出、行 $L_1 < 1$、逐长度 context RMS 不出现 v1 式 14.5× 塌缩或 2.3× 膨胀。
3. **反向梯度健康门（直接吸收 D3-A 教训）**：
   - 有限差分核对 `sinh_cosh` 精确雅可比（相对误差 $<10^{-5}$）；
   - 在随机初始化的 1-block 分类骨干上（同 PA2 维度），验证 `S×sinh_cosh` 在 Step 0 满足：
     - `Q/K` 梯度对嵌入层的噪信比 `EP_QK / EP_Vres` 显著低于 v1 `S×pow2_l1`（目标 $< 1.0$，不再出现 `1.50×` 淹没）；
     - 取消/全零分数行上 `Q/K` 梯度范数随 $L$ 平滑衰减而非反放大；
     - `B` 臂负支梯度严格为 0，`S`/`M` 臂正负支梯度覆盖对称。

### 4.2 最小对比矩阵（避免 v1 的 9 臂臃肿）

- **Phase 1（先验证 Q/K 极性与保号聚合本身）**：固定 `QK-RMSNorm` 与 $\tau=r_0\sqrt{d_h}$，只跑 **4 个核心臂 + 1 连续锚点**：
  `S×sinh_cosh`、`M×sinh_cosh`、`B×sinh_cosh`、`S×softmax`、`C×softmax`。
- **首选试金石任务**：先上 **[D4 结构化绑定压力测试](PA2_原因分析与诊断实验.md#3-按-d1-结果触发的补证)**（词袋与零注意力 `mean(emb)` 严格压在 50% 随机基线，杜绝主干泄露掩盖路由能力），通过后再上真实语言任务（新留出分类或 E1 下一 token 因果 LM）。
- **Phase 2（再单独验证移位近似）**：仅在 `S×sinh_cosh` 上对照 `S×sinh_cosh_pow2`，隔离移位取整误差，不与极性问题混为一谈。

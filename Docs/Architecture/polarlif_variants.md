# 特异化 LIF 神经元谱系

**一份按"改动 LIF 哪个部件"分类的变体清单**

> 收录 40+ 个脉冲神经元变体，截至 2026 年 11 月。
> 标注：✅ 深度 SNN 训练验证 ｜ ○ 仅单细胞/理论验证 ｜ ⚠ 预印本 ｜ ❓ 数字未核实
> 凡标 ❓ 的条目，引用前请回原文核对表格。

---

## 0. 阅读方式：LIF 只有六个部件可以改

标准离散 LIF 写成三段式：

$$
H_t=\beta V_{t-1}+X_t,\qquad
S_t=\Theta\!\left(H_t-\vartheta\right),\qquad
V_t=H_t\left(1-S_t\right)+V_{res}S_t
$$

于是"特异化 LIF"只可能改这六处：

| 部件 | 符号 | 改法 | 代表家族 |
|---|---|---|---|
| ① 衰减/泄漏 | $\beta$ | 可学习、输入依赖、多时间常数、分数阶 | PLIF、GLIF、DGN、fLIF |
| ② 阈值 | $\vartheta$ | 可学习、动态、多阈值、软阈值 | LTMD、ALIF、MAT、MSF、UltraLIF |
| ③ 复位 | $V_{res}$ | 软复位、互补电位、删除复位 | CLIF、PSN |
| ④ 输入求和 | $X_t$ | 电导型、双线性、STP、延迟 | DLIF、DGN、STP-LIF |
| ⑤ 状态数与耦合 | $V$ | +适应变量、+树突房室、+复状态 | AdLIF、TC-LIF、DH-LIF、RF |
| ⑥ 输出接口 | $S_t$ | 首脉冲、burst、整数、多阈值 | TTFS、IFB、I-LIF |

**一句话记忆**：所有变体都是这张表里的一格或几格，没有例外。

**一个有用的统一视角**：带名字的这些模型，绝大多数都能写成一个 $n$ 阶**线性状态空间** + 阈值/复位非线性：

$$
\mathbf{x}_t=A\mathbf{x}_{t-1}+B\mathbf{u}_t,\qquad V_t=c^\top\mathbf{x}_t,\qquad z_t=\Theta\!\left(V_t-\vartheta\right)
$$

| 模型 | 阶数 $n$ | $A$ 的结构 | 由此得到的性质 |
|---|---|---|---|
| LIF | 1 | $[\beta]$ | 单调衰减 |
| ALIF | 2（$V,b$） | 上三角 | 阈值随历史抬高，无振荡 |
| AdLIF | 2（$V,w$） | **非零非对角** | 复特征值 → 阈下谐振 |
| TC-LIF | 2（$V_s,V_d$） | 非对角**异号** | 双房室互耦，长记忆 |
| DH-LIF | $1{+}d$ | 块对角 | 多时间尺度并行，树突不复位 |
| DGN | 1 | $A$ **依赖输入** | 跳出 LTI，动态门控 |
| PSN | — | 删复位后变纯前馈 $V=WX$ | 时间维可并行 |

这件事的含义是：**"加一个房室"和"加一条适应电流"在数学上是同一件事——都在提高状态阶数**。区别只在 $A$ 的特征值结构（实/复、是否耦合）。这也解释了为什么 AdLIF 和 TC-LIF 的收益量级常常接近：它们的表达能力上界是同一类。

---

## 1. A 族：参数化（把常数换成可学习参数，动力学不变）

主线：**给 $\beta$ 加参数 → 给 $\beta$、输入、复位都加静态门 → 把门变成输入的动态函数 → 用软阈值取代硬阈值**。

| 模型 | 年/venue | 改什么 | 机制（一句话） | 新增参数 | 代表结果 | 代码 |
|---|---|---|---|---|---|---|
| **IF** | NeurIPS'21 (SEW) | — | 无泄漏、无参数，纯基线 | 0 | ImageNet 67.04%（SEW-ResNet-34, T=4） | [SEW](https://github.com/fangwei123456/Spike-Element-Wise-ResNet) ✅ |
| **PLIF** | ICCV'21 | ① | $\tau$ 可学习，**层内共享**：$H_t=V_{t-1}+k(a)\left(-(V_{t-1}-V_{res})+X_t\right)$，$k(a)=\sigma(a)$ | 1/层 | CIFAR-10 93.50%（T=8）；CIFAR10-DVS 74.80% | [PLIF](https://github.com/fangwei123456/Parametric-Leaky-Integrate-and-Fire-Spiking-Neuron) ✅ |
| **GLIF** | NeurIPS'22 | ①②③ | 三个 sigmoid 门分别门控**线性/指数衰减、输入编码、软/硬复位**；膜参数 channel-wise 共享 | 8/通道 | CIFAR-100 77.35%（ResNet-19, T=6）；CIFAR-10 95.03%（T=6，PSN 复跑） | [Gated-LIF](https://github.com/Ikarosy/Gated-LIF) ✅ |
| **LTMD / LT-SNN** | NeurIPS'22 / IJCNN'24 | ② | 阈值 $\vartheta^{(l)}$ 可学习（LTMD 逐神经元） | 1/层 | Gen1 mAP 0.298（YoloV2） | ❓ |
| **KLIF** | Neural Comput. 36(12)'24 | ② | 可学习 $k$ 动态调**代理梯度的斜率与宽度** + 膜电位整流 | ~1/层 ❓ | CIFAR10-DVS 70.90%（T=15） | 无官方 |
| **CLIF** | ICML'24 | ③⑤ | 引入"互补电位" $m_t$ 记录被衰减的信息，复位量自适应；**零超参零可学习参数** | 0（+1 状态） | CIFAR-10 96.69%、CIFAR-100 80.89%（ResNet-19, T=4） | [Complementary-LIF](https://github.com/HuuYuLong/Complementary-LIF) ✅ |
| **UltraLIF** | arXiv'26 ⚠ | ② | 用 log-sum-exp 软阈值替换 Heaviside，温度 $\varepsilon$ 可学习，$\varepsilon\to0$ 回到硬阈值，**不再需要 surrogate** | 1/层 | T=1 相对 SG 基线：SHD +11.22、DVS-Gesture +7.96 | ❓ |

**要点**：PLIF/GLIF 的门在训练后是**固定标量**，不随输入变化。把它们叫"动态门控"是常见误读——真正输入依赖的是 DGN（见 D 族）。CLIF 是这一族里唯一"零参数"的，适合当低成本增量。

---

## 2. B 族：历史（加状态变量）

主线：**给阈值加一条慢迹 → 再加亚阈适应电流（产生谐振）→ 改成可学习时间常数 → 多时间尺度/多阈值**。

| 模型 | 年/venue | 改什么 | 机制 | 新增状态 | 代表结果 | 代码 |
|---|---|---|---|---|---|---|
| **ALIF / LSNN** | NeurIPS'18 | ②⑤ | 适应阈值迹：$\theta_t=\vartheta+\beta b_t$，$b_t=\rho b_{t-1}+(1-\rho)S_{t-1}$，$\tau_a\gg\tau_m$ | $b$ | sMNIST 96.4%（2 层递归） | [LSNN](https://github.com/IGITUGraz/LSNN-official) ✅ |
| **AdLIF** | Front. Neurosci.'22 | ①⑤ | 亚阈**适应电流** $w$（而非阈值）：$u_t=\alpha u_{t-1}+(1-\alpha)(I_t-w_{t-1})$，$w_t=\beta w_{t-1}+(1-\beta)(au_{t-1}+bS_t)$；$a$ 决定谐振 | $w$ | SHD 87→90 量级（3×128 递归）❓ | ❓ |
| **SE-adLIF** | Nat Commun'25 | ①（仅离散化） | 用**辛欧拉**替代前向欧拉，$w_t$ 用复位后的 $u_t$；前向欧拉在 $\Delta t\ge1$ ms 会发散 | 0 | SHD 90.27±0.73（0.45M，单层）；SSC 显著提升 ❓ | ❓ |
| **ASRNN** | Nat Mach Intell'21 / '23 | ①② | $\tau_m,\tau_{adp},\vartheta$ 与权重**联合学习**；'23 版用 FPTT 做真在线训练 | 3 参数/神经元 | SHD 90.4、SSC 74.2、psMNIST 94.3 | [Efficient-spiking-networks](https://github.com/byin-cwi/Efficient-spiking-networks) ✅ |
| **MAT** | Front. Comput. Neurosci.'09 | ②③ | **多时间尺度自适应阈值** $\theta(t)=\omega+\sum_j\alpha_j\sum_ke^{-(t-t_k)/\tau_j}$，且**膜电位不复位** | 历史核 | ○ 单细胞预测 $\Gamma_A=0.89$（LIF 0.66） | 无 |
| **MSF** | Nat Commun'25 | ②⑤ | 多突触/多阈值通道并行积分，$D$ 个阈值 $h_1<\dots<h_D$ | ×D | SHD/SSC 优于 LIF/AdLIF ❓ | ❓ |
| **PSN** | NeurIPS'23 | ③⑤ | **删除复位**→迭代式变非迭代式，$H=WX$，$W\in\mathbb{R}^{T\times T}$，时间维可并行 | 0（$T^2+T$ 参数/层） | CIFAR-100 82.3%（T=4）；ImageNet 上换 IF 稳定 +3% | [PSN](https://github.com/fangwei123456/Parallel-Spiking-Neuron) ✅ |
| **RF / BRF** | Neural Networks'01 / ICML'24 | ⑤ | **复状态** $z_t=\gamma e^{i\omega\Delta t}z_{t-1}+(1-\gamma)I_t$，$\mathrm{Re}\,z\ge\vartheta$ 发放；BRF 加平滑复位 | $z_R,z_I$ | MNIST/N-MNIST 持平 CNN；噪声下 +25%/+70% | [brf-neurons](https://github.com/AdaptiveAILab/brf-neurons) ✅ |
| **fLIF** | Neural Networks'17 | ① | **分数阶导数** $\tau^\alpha{}^C\!D_t^\alpha V=-(V-V_{rest})+RI$，幂律记忆、非马尔可夫 | 全历史 | ○ 单细胞 ISI/首发放幂律 | 无 |
| **f-SNN** | ICLR'26 | ① | 与 fLIF 同源，但做成**可训练框架**：膜电位与脉冲序列都用分数阶动力学，$\alpha=1$ 严格退化为整数阶 SNN | $\alpha$ | 长程依赖与鲁棒性优于整数阶基线 ❓ | ❓ |
| **SiLIF / C-SiLIF** | arXiv'25 ⚠ | ①⑤ | 把 AdLIF 视为**状态空间模型**：加可学习离散步长 + 对数重参数化；C-SiLIF 再引入**复状态**（S4D 初始化）支持振荡 | 步长参数；C 版 +2 状态 | SHD/SSC 刷新脉冲神经元 SOTA ❓ | [SSM-inspired-LIF](https://github.com/Maxtimer97/SSM-inspired-LIF) |
| **Stochastic LIF** | PLoS CB'11 | ⑥ | escape noise：$P(S_t=1)=\rho_0e^{(u_t-\vartheta)/\Delta u}\Delta t$，随机释放 | 0 | ○ 采样机（MNIST 后验采样） | 无 |
| **Burstprop** | Nat Neurosci'21 | ②③⑤ | burst 判定（ISI<20 ms 的 ≥2 脉冲）作为可塑性门控，近似反传 | $V_d$/burst 标志 | ○ 层级网络监督学习 | [spikingburstprop](https://github.com/apayeur/spikingburstprop) |

**要点**：这一族里有三处"名不副实"要小心——
1. **ALIF 改的是阈值，AdLIF 改的是电流**。前者不产生阈下振荡，后者产生（这是 Baronig 2025 的核心论点）。
2. **SE-adLIF 的增益很大一部分来自离散化**（辛欧拉），作者自己在审稿回复里承认。任何"适应机制带来提升"的主张都要先排除这一项。
3. **PSN 是"减法"而不是"加法"**：它删掉复位换取并行度，代价是精度掉约 1.5 分（作者自陈"直接删复位的 LIF 精度低于带复位 LIF"）。

---

## 3. C 族：空间（加房室/树突）

主线：**双房室（固定耦合）→ 双房室（树突也发放）→ 一胞体多树突支（每支独立时间常数）→ 三房室（顶树突接收反馈/调制）**。

| 模型 | 年/venue | 房室 | 机制 | 新增 | 代表结果 | 代码 |
|---|---|---|---|---|---|---|
| **TC-LIF** | AAAI'24 | 2 | 胞体+树突，**取消衰减项**（$\alpha_1=\alpha_2=1$），$\beta_1<0<\beta_2$ 异号耦合，树突被反传脉冲部分复位 $\gamma$ | $U^D,c_1,c_2,\gamma$ | SHD 前馈 128-128 **83.08%**；SHD 循环 88.91%；**GSC 循环 94.84%**（196.5K） | [TC-LIF](https://github.com/ZhangShimin1/TC-LIF) ✅ |
| **TS-LIF** | ICLR'25 | 2 | 树突/胞体分别处理低/高频，**树突自身发放脉冲** $s_d$，另有胞体直注捷径 $(1-\alpha_2)c_t$；给出稳定性条件 | $s_d,\gamma_{1,2},\kappa$ | 四个时序预测基准，TS-Former 平均 $R^2$ 0.783 | [TS-LIF](https://github.com/kkking-kk/TS-LIF) ✅ |
| **DH-LIF / DH-SNN** | Nat Commun'24 | $1{+}d$ | 一胞体 + $d$ 条树突支，**每支独立时间常数**、**树突电流永不复位**（长记忆来源）；参数总量与原 LIF 持平 | $i_d^j,\alpha_d^j$ | SHD **82.2%**、SSC **63.62%**（单隐层，比 vanilla 高 4.65/5.16） | [DH-SNN](https://github.com/eva1801/DH-SNN) ✅ |
| **三房室 SNN** | 2026 会议 ❓ | 3 | 基底树突收快速前馈、**顶树突收慢速调制信号**、胞体整合，内在分离快慢通路 | 3 状态 | SHD **81.66%**（50.9K 参数；同参数 LIF 69.53%） | ❓ |
| **Segregated dendrites** | eLife'17 | 3 | 顶/基底/胞体，顶树突平台电位 $\sigma(\langle V^a\rangle)$ 作非线性，反馈权重 $Y$ 产生本地误差 | $V^a,V^b,g_a,g_b,Y$ | MNIST 784-500-10，两层优于单层 | ❓ |
| **Pinsky–Rinzel** | J Neurophysiol'94 | 2 | 电导耦合 $g_c$ + 面积分配 $p$ + Na/K/Ca 门控电导——**TC-LIF 的祖先** | $g_c,p$ | ○ 生物物理模型，无分类精度 | 无 |

**要点**：
- **TC-LIF 的 94.84% 是 GSC，不是 SHD**。这是本领域最高频的引用错误，README 和综述里到处能看到错配。SHD 上是 88.91%（循环）/ 83.08%（前馈）。
- **房室数 ≠ 表达能力**。DH-LIF 只有 1 个胞体 + 若干树突支，参数与 LIF 持平，却在 SHD 上追平双房室；三房室在 50.9K 参数下就超过同参数 LIF 12 分。**关键在"每个房室有自己的时间常数"，而不是房室数量**。
- 这一族的共同代价是**时间维并行度下降**（房室必须顺序更新），和 PSN 正好相反。

---

## 4. D 族：输入非线性（仍是点神经元）

主线：**把线性求和换成非线性求和**——这是最省的一类改动，因为不增加房室、不增加状态。

| 模型 | 年/venue | 改什么 | 机制 | 新增 | 代表结果 | 代码 |
|---|---|---|---|---|---|---|
| **DLIF** | ICLR'26 | ④ | 电流加**双线性项**：$I_t=\sum_jw_jx_j+\sum_{j,k}K_{jk}x_jx_k$（即 $s^\top Ks$），实现 AND 式输入交互 | 对称矩阵 $K$（90% 稀疏） | 多架构平均 **85.18%**（LIF 83.95%，+1.23）；能耗仅 +2.6~3.2%；$K=0$ 时 74.38 证明增益来自结构 | ❓ |
| **PSLIF** | CVPR'26 Findings | ⑥ | **主-辅双 LIF 串行两个 Heaviside**：$s_t=H(u_P-\vartheta)\cdot H(u_S-\vartheta)$，一个时步可输出 0/1/2 个脉冲；复用标准 LIF 原语 | 1 个补充膜电位（无新超参） | CIFAR-10 **96.89%**、CIFAR-100 **80.68%** | ❓ |
| **DGN** | ICLR'26 | ①④ | 电导型突触 + **动态电导门控衰减**：$\rho_t=\varphi\left(1-g_l\Delta t-\Delta t\sum_iC_iD_i^t\right)$，$\rho$ 逐时刻由输入决定 | 每突触 $C_i$、$D_i$ | TIDIGITS 99.10%（循环 100 隐）；SHD 87.78%（循环）/ 85.18%（前馈）；有 SDE 方差闭式解 | 未见 |
| **双阈值 LIF（带符号）** | [Front. Neurosci.'25](https://doi.org/10.3389/fnins.2025.1665778) | ②③ | 三值神经元**直接复用 Guo'24**；本文改动是每通道 $V_c^+$、$V_c^-$ **独立可学** + 把复位从"写进衰减项"重构为**无条件 $\tau U$ + 显式软复位**。软复位既是重构的必要项，也额外保留发放幅度（对正负共享电位的三值神经元尤其关键）。**单 $\tau$ 管正负两支** | 2/通道 | CIFAR-100 Table 7：VGG11 66.68→67.20（+0.52）、ResNet19 71.80→72.20（+0.40） | 未找到 |

**要点**：
- **DLIF 和 DGN 常被放在一起讨论，但它们改的不是同一处**：DGN 门控**衰减**（$\rho$，乘在 $V_{t-1}$ 上），DLIF 改**输入求和**（$X_t$，加二次项）。数学上一个在"遗忘"侧、一个在"写入"侧。
- **PSLIF 不是房室模型**，作者明确说 "fundamentally different from multi-compartment neurons"，房室数是 1。它靠"两个阈值串联"实现二值逻辑，所以能直接复用 LIF 硬件。
- 这一族目前只有 DLIF 给出了"关机制不关参数"的消融（$K=0$ 保留参数量、只关交互项），这是其他变体都缺的。
- **双阈值 LIF 的增益是耦合的，不可外推**。Table 7 有消融（VGG11/ResNet19 上 +0.52/+0.40），但三项改动**共享同一个电位变量**：可学阈值（何时发放）、软复位（发完剩多少）、衰减（剩下的怎么消）。注意 Guo 原版把复位写在衰减项里（$\tau u(1-|o|)$），本文改成"无条件衰减 + 显式软复位"是**重构**，软复位因此是必要项；它同时额外保留发放幅度，对正负共享电位的三值神经元尤其有用。换掉任一项，其它两项的梯度输入分布立刻改变，故原理上难拆干净。更关键的是增益在"第一层压到 2-bit"这个**已受损基线**上量的，原文自陈目的是 "mitigate the performance loss associated with quantizing the first layer to 2 bits"——是补丁，不可外推。
- **同一个 $\tau$ 管正负两支，是一个没被碰过的格子，拟议名 PTC-LIF**。该文给了 $V^+$、$V^-$ 两个阈值，却只有单个 $\tau$；而 GABA_A (~10 ms)、GABA_B (~100–200 ms)、AMPA 时间常数差异很大，抑制有自己的动力学。注意：**拆 $\tau$ 必须同时拆复位量**（$O=+1$ 减 $V_c^+$、$O=-1$ 减 $V_c^-$），否则负向残留消得更快、电位系统性偏正。更严格的写法需要**三个 $\tau$**（含静默态 $\tau^0$，因为"无突触事件"的基线漏电不同于"刚被抑制过"）。是 ①×② 交叉格，无先例（TC-LIF/DH-LIF 用多房室/多树突拿不同 $\tau$，非单房室按符号拆）。

**"双阈值"其实是三种不同的东西，检索时极易串台**：

| 含义 | 机制 | 输出 | 代表文献 |
|---|---|---|---|
| ① **正/负阈值**（带符号） | $V^+$ 与 $V^-$ 各自可学习 | $+1/0/-1$（ternary） | [Li et al., Front. Neurosci.'25](https://doi.org/10.3389/fnins.2025.1665778)；[Ternary Spike, AAAI'24](https://doi.org/10.1609/aaai.v38i11.29114) |
| ② **级联多阈值** | 一个时步依次越过 $D$ 个阈值 | $0..D$ 个脉冲 | PSLIF（双 Heaviside，本表上一行）；[MSF, Nat Commun'25](https://doi.org/10.1038/s41467-025-62251-6)（$D$ 个阈值，作者称首个多阈值发放模型） |
| ③ **滞回双阈值** | 上/下阈值不同（Schmitt 触发） | 二值，但抗噪 | 神经形态电路文献，非 SNN 训练主流 |

补充锚点：
- **负脉冲/带符号脉冲的专门工作**：[A Fast and Accurate ANN-SNN Conversion Algorithm with Negative Spikes](https://www.semanticscholar.org/paper/08ec7acafe300f070536eb38cf34d650fc640114)（Wang, Zhu & Li, IJCAI 2025）——明确"设计了支持负脉冲的新神经元模型"+ 阈值优化。
- **一个反向警告**：可学习阈值在训练中**漂到负值**是 ANN-SNN 转换里的著名故障（会导致神经元持续误发放），相关论文把"负阈值"当 bug 处理（如 [Neurocomputing'26](https://www.sciencedirect.com/science/article/abs/pii/S0925231226000019)）。别把它和 ① 的设计性负阈值混为一谈。

---

## 5. E 族：编码与读出（改接口而不是改动力学）

| 模型 | 年/venue | 机制 | 代表结果 | 代码 |
|---|---|---|---|---|
| **TTFS 神经元** | ICASSP'20 ⚠ | 非泄漏 IF + α 核，读出层"最先发放者"决定类；对首达时刻求局部精确导数 | MNIST 时序编码优于同类 SNN，自发出现快/慢双决策 | [ihmehimmeli](https://github.com/google/ihmehimmeli) |
| **Tempotron** | Nat Neurosci'06 | 不做发放率，按**全时段最大膜电位**判类：$y=\max_tV(t)$ | 单神经元即可学"何时出现何种输入" | 框架复现 |
| **S4NN** | Int. J. Neural Syst.'20 | 每个刺激只发一个脉冲，rank-order 编码，按潜伏期误差逐层反传 | MNIST 97.4%、Caltech Face 99.2% | [S4NN](https://github.com/SRKH/S4NN) |
| **SPNN（复值/相位）** | arXiv'22 ⚠ | 状态取复数 $z=|z|e^{i\theta}$，相位越阈触发；复权重实现相位旋转 | CIFAR-10 优于其他时序编码 SNN | ❓ |
| **IFB（burst）** | Phys Rev E'03 | LIF + 慢钙电流，产生**簇发**，复现丘脑皮层 relay 细胞响应 | ○ 生物物理 | 无 |
| **I-LIF（整数）** | ECCV'24 | 训练时输出整数 $s=\mathrm{clip}(\lfloor x\rfloor,0,D)/D$，推理用虚拟时步展开回二值 | COCO 66.2 AP₅₀，能效 5.7× | [SpikeYOLO](https://github.com/BICLab/SpikeYOLO) ✅ |
| **IB-LIF（整数-二值）** | arXiv'25 ⚠ | 整数/二值双通道 + 范围对齐，解决高整数激活不触发；虚拟时步指数扩展容量 | ImageNet 74.19%，COCO 66.2/49.1，能效 6.3× | ❓ |

---

## 6. F 族：经典电导模型（不是 LIF，但常被并列）

| 模型 | 年 | 机制 | 在 SNN 中的使用 |
|---|---|---|---|
| **AdEx** | 2005 | $C\dot V=-g_L(V-E_L)+g_L\Delta_Te^{(V-V_T)/\Delta_T}-w+I$，$\tau_w\dot w=a(V-E_L)-w$ | ✅ Cramer 等用 AdEx + 代理梯度在 **BrainScaleS-2** 上训练（PNAS'22） |
| **Izhikevich** | 2003 | $\dot v=0.04v^2+5v+140-u+I$，$\dot u=a(bv-u)$；$(a,b)$ 切换 RS/FS/IB/CH | 仅见小型会议工作，深度训练基本空白 |
| **SRM** | 1995 | 核函数叠加：$u_i(t)=\eta(t-\hat t_i)+\sum_jw_{ij}\sum_f\varepsilon(t-t_j^f)$ | ✅ BP-SRM（Neurocomputing'23）首次把 SG+BPTT 推广到 SRM；朴素 BPTT 会失败 |
| **HH-SNN** | 2018 ⚠ | 四维电导动力学 $C\dot V=I-g_{Na}m^3h(V-E_{Na})-\dots$ | 给出 HH/Morris-Lecar/LIF 的精确脉冲时刻梯度 |
| **Resonate-and-fire** | 2001 | 见 B 族 RF | — |
| **Fractional LIF** | 2017 | 见 B 族 fLIF | — |

**要点**：fLIF 的正确出处是 **Teka et al., Neural Networks 2017**，常被误引为 "Tekin 2018"。

---

## 7. G 族：实现与硬件

| 条目 | 年 | 机制 | 意义 |
|---|---|---|---|
| **QLIF / 无乘法 LIF** | FPGA 研究 / iScience'26 | 膜电位与权重定点量化；把乘累加换成移位-加法器树 | QLIF 资源最省；无乘法版通过系统级 FPGA 验证 |
| **Loihi 2 可编程神经元** | 2024 | 神经元不是固定电路，而是**每时步执行的微码状态机**，状态 0–4096 B/神经元可配 | 用户可自定义多变量动力学；已用微码实现 Izhikevich |
| **SpiNNaker 2** | 2024 | ARM 核**软件定义**神经元，原生提供 LIF 与 ALIF | 任意模型可换，便于验证新神经元 |
| **SEW-IF / MS-ResNet** | NeurIPS'21 / TNNLS'24 | 神经元仍是 IF，改的是**残差通路**（脉冲逐元素相加 / 膜电位捷径） | SEW 可稳定训练 100+ 层；MS-ResNet ImageNet 76.02% |

**注意**：Tianjic 的 "dendrite" 是**片上互连资源**，不是神经元模型，引用时别归错类。

---

## 8. 谱系图（文字版）

```
IF（无泄漏、无参数）
├─ ① 改衰减
│   ├─ PLIF ──── τ 可学习（层共享）
│   ├─ GLIF ──── 三处静态门（衰减/输入/复位，channel-wise）
│   ├─ DGN ───── 动态电导：ρ 逐时刻由输入决定  ← 唯一"输入依赖"
│   └─ fLIF ──── 分数阶：幂律记忆
├─ ② 改阈值
│   ├─ LTMD/LT-SNN ── θ 可学习
│   ├─ ALIF/LSNN ──── 适应阈值迹 b_t
│   ├─ MAT ────────── 多时间尺度阈值 + 不复位
│   ├─ MSF ────────── 多阈值通道
│   ├─ KLIF ───────── 调代理梯度宽度（阈值附近）
│   └─ UltraLIF ───── LSE 软阈值（无 surrogate）
├─ ③ 改复位
│   ├─ CLIF ───────── 互补电位，零参数
│   └─ PSN ────────── 删复位换并行
├─ ④ 改输入求和
│   ├─ DLIF ───────── 双线性 sᵀKs
│   ├─ PSLIF ──────── 双 Heaviside 串联
│   └─ 双阈值 LIF ─── 正/负阈值可学（+软复位）
├─ ⑤ 加状态/空间
│   ├─ AdLIF ──────── 适应电流（产生谐振）
│   ├─ TC-LIF ─────── 双房室，固定耦合
│   ├─ TS-LIF ─────── 双房室 + 树突脉冲
│   ├─ DH-LIF ─────── 一胞体 + d 树突支（每支独立 τ）
│   ├─ 三房室 ─────── 顶树突收调制信号
│   └─ RF/BRF ─────── 复状态（谐振）
└─ ⑥ 改输出接口
    ├─ TTFS / S4NN ── 首脉冲/排序编码
    ├─ IFB / Burstprop ─ burst
    └─ I-LIF / IB-LIF ─ 整数激活
```

---

## 9. 怎么选（按目标倒推）

| 你的目标 | 首选 | 理由 |
|---|---|---|
| **SHD/SSC 刷精度** | SE-adLIF、ASRNN、TC-LIF、DLIF | 这四个是 2024–2026 的实测强基线；SE-adLIF 最省状态 |
| **长序列/时序预测** | TS-LIF、DH-LIF、TC-LIF、fLIF | 树突不复位 + 独立 τ 是长记忆来源 |
| **ImageNet/CIFAR 静态** | PLIF、GLIF、PSN、CLIF、PSLIF | 静态任务上神经元差异小，结构（SEW/MS-ResNet）比神经元更重要 |
| **硬件部署** | QLIF、I-LIF、ALIF、Loihi 2 微码 | 每神经元状态要少；Loihi 2 允许 4096 B 但要自己写微码 |
| **最小改动、最大概率有效** | PLIF（+1 参数/层）、CLIF（+0 参数） | 两者都是零结构改动 |
| **想要"没人做过"的点** | 非单调树突单元、DGN 式电导门控 + 树突 | 前者零先例；后者只有一篇 |
| **神经形态传感器/事件相机** | I-LIF、IB-LIF、DI-LIF | 为高发放率/整数激活场景设计 |

---

## 10. 命名与引用陷阱（这一节能救你一命）

1. **"LIF" 一词被滥用**。SEW 论文里的 "IF" 其实就是无泄漏 LIF；很多论文写 "LIF" 但用的是 IF。比较前先看有没有 $\beta$。
2. **TC-LIF 的 94.84% 是 GSC**。SHD 是 88.91%（循环）/83.08%（前馈）。综述和 GitHub README 里错配极多。
3. **PSLIF ≠ PLIF**。前者是 CVPR 2026 的主-辅双神经元，后者是 ICCV 2021 的可学习 τ。两者只差一个字母。
4. **"GLIF" 有两种展开**：Gated LIF（Yao 2022）与 Generalized LIF。引用时说清是哪个。
5. **ASRNN 有两篇**：2021 NMI 是模型（Adaptive SRNN），2023 NMI 是在线训练算法（FPTT）。别合并成一条。
6. **fLIF 是 Teka 2017，不是 Tekin 2018**。
7. **"门控"不等于"动态"**。PLIF/GLIF 的门是训练后固定的标量；只有 DGN 这类才是逐时刻由输入决定。这是审稿人最常抓的偷换。
8. **预印本 vs 见刊**：UltraLIF、SPNN、IB-LIF、SiLIF 目前是预印本；DGN、DLIF、PSLIF、f-SNN、TS-LIF 均已见刊（ICLR/CVPR 2026、ICLR 2025）。
9. **数字不可比**：同一模型在不同宽度、T、参数量、前馈/循环下的差距可达 10 分以上（TC-LIF 前馈 83.08 vs 循环 88.91）。任何"某神经元比 LIF 高 X 分"的说法都必须带这四个条件。

---

## 11. 如果你只想记三句话

1. **改衰减**是最便宜的一条路（PLIF +1 参数，CLIF +0 参数），**改空间**是最贵但收益最稳的一条路（TC-LIF/DH-LIF）。
2. **"加状态"和"加参数"是两件事**：AdLIF 加 1 个状态、CLIF 加 1 个状态但 0 参数、DGN 加 1 组 per-synapse 参数但不加状态。选型时按"状态数 → 硬件"和"参数数 → 过拟合/存储"分别算账。
3. **所有"生物启发"的收益都要先排除离散化、参数量、架构三个混淆项**——SE-adLIF 的作者自己承认，它的 SOTA 有相当部分来自辛欧拉离散化，而不是适应机制本身。

---

## 附：按年份的速查

- **1994–2011**（生物物理奠基）：Pinsky–Rinzel、AdEx、Izhikevich、SRM、RF、IFB、MAT、Stochastic LIF
- **2017–2018**（可训练化）：fLIF、ALIF/LSNN、HH-SNN
- **2020–2022**（工程化）：TTFS、S4NN、PLIF、GLIF、LTMD、AdLIF、SPNN、SEW-IF
- **2023–2024**（结构创新）：PSN、TC-LIF、CLIF、KLIF、DH-LIF、BRF、I-LIF、LT-SNN、MS-ResNet
- **2025–2026**（多尺度与非线性）：TS-LIF、SE-adLIF、MSF、DLIF、DGN、PSLIF、f-SNN、SiLIF、UltraLIF、三房室 SNN、双阈值 LIF

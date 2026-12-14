# PolarRWKV-7 架构设计与脉冲化路线

> **文档定位**：本文件为独立新子项目 `PolarRWKV/` 的架构与数学设计文档。**不修改** `PolarEncoder/`、`PolarAttention/`、`PolarLIF/` 中任何冻结文件，仅只读复用 `PolarLIF/ptc_lif/neuron_v3.py` 的 v3 全支撑单位面积代理梯度算子与 `PolarAttention/polarattn/e1_lm.py` 的 17 作者字节流因果 LM 基准，以保证与当前全脉冲 Transformer 冠军（`L=4, T=1, 635,968` 参数，`v3:S4_mag_none_atan`，封存外评 `Test NLL = 1.7226 / 48.55%`）进行 100% 公平的同语料、同预算、近等参正面对决。

---

## 1. 架构动机：从实证结论到 PolarRWKV-7

前期在 SHD 与 17 作者字节流 LM 上已确立四条核心实证规律：
1. **1D 标量 LIF 深度单调退化律**：在 4 层全脉冲 Transformer 中，将标量 `PolarLIF` 放在最前端 `E` 站收益巨大（`-0.1060 nats`），但移入层间/末端后严格单调退化直至净损害（`B3_in: +0.0419`、`D: +0.16`）——根因在于 1D 膜电位容量仅 $D$ 维，无法在深层同时保持多组键值语义绑定。
2. **有符号主动否决（Active Veto）**：在 `L=4` 深层开放 `QK=S` 后，模型自发将 `77.5%–84.9%` 的无关历史键对打成负分压低，创下 `1.7378` 新高——但在非负权重注意力下，负号只能把权重压向 0，仍无法从记忆中“擦除/覆写”旧绑定。
3. **PolarLIF v3 黄金法则（SHD + LM 双任务镜像证实）**：单换全支撑长尾代理梯度而保留 `detached` 软复位必崩（SHD 掉 `-2.1 pp`，LM 掉 `+0.0210 nats`）；**必须将「全支撑单位面积光滑代理梯度」与「无复位连续软限幅态（`reset="none"`）」成对解耦**——在 `L=4 qk=SSSS` 主干上直接将封存外评推进至 **`Test 1.7226 / 48.55%`**（Val 首次突破 `50.10%`），同时 `mid_dNLL` 暴增 3.6 倍至 `+0.1042`。
4. **RWKV-7 (Goose) 的天然契合**：RWKV-7 将每层状态升维为 **2D 连续快速权重矩阵** $S_t \in \mathbb{R}^{H \times d_h \times d_h}$，通过在线最小化即时 $L_2$ 损失 $L_t(S) = \frac{1}{2}\lVert v_t - S\hat{\kappa}_t\rVert_2^2$ 的一步广义 Delta 梯度下降实现动态擦除与覆写——天然无 Softmax、天然无硬复位跳变、且 $S_t$ 正负双向演化与三值极性脉冲 $\{-1, 0, +1\}$ 严丝合缝。

---

## 2. 核心数学公式：脉冲友好的谱稳定广义 Delta Rule

对每个注意力头 $h \in \{1, \dots, H\}$（$d_h = D/H = 32$）与时间步 $t \in \{0, \dots, L-1\}$，维护连续无复位快速权重状态矩阵 $S_t \in \mathbb{R}^{d_h \times d_h}$（初值 $S_{-1} = 0$）：

### 2.1 状态递推（严格谱半径 $< 1$ + 负特征值支持）
先施加通道级遗忘门 $w_t = \sigma(w_{\text{base}} + \Delta w_t) \in (0, 1)^{d_h}$（零嵌套 `exp`），再施加归一化广义 Delta 擦除与有符号外积写入：

$$S_t^{\text{dec}} = S_{t-1}\operatorname{diag}(w_t)$$

$$S_t = S_t^{\text{dec}} - a_t \bigl(S_t^{\text{dec}} \hat{\kappa}_t\bigr)\hat{\kappa}_t^\top + \eta_t \, v_t \hat{k}_t^\top$$

其中：
- **动态学习率（ICLR）**：$a_t = a_{\max} \cdot \sigma(a_{\text{base}} + \Delta a_t) \in (0, a_{\max})$，默认 $a_{\max} = 2.0$（每头标量）。
  - 当 $a_t \in (1, 2)$ 时，Householder 算子 $I - a_t \hat{\kappa}_t \hat{\kappa}_t^\top$ 沿 $\hat{\kappa}_t$ 方向的特征值为 $1 - a_t \in (-1, 0)$，完整保留 RWKV-7 论文中的**负特征值状态翻转能力**；
  - 谱范数严格有界：
    $$\left\lVert \operatorname{diag}(w_t)\bigl(I - a_t \hat{\kappa}_t \hat{\kappa}_t^\top\bigr)\right\rVert_2 \le \max_j w_{t,j} \cdot \max\bigl(1, \lvert 1 - a_t\rvert\bigr) < 1$$
    在任意序列长度与任意脉冲稀疏度下 100% 绝对稳定、绝不发散。
- **三值脉冲精确单位归一化（消除 $\sqrt{m_t}$ 开方）**：
  - 当擦除键为稀疏三值脉冲 $s_t^\kappa \in \{-1, 0, +1\}^{d_h}$ 时，其平方范数精确等于活跃脉冲计数 $m_t = \lVert s_t^\kappa \rVert_0 = \sum_{i=1}^{d_h}\lvert s_{t,i}^\kappa\rvert$。
  - 若 $m_t = 0$ 则跳过擦除；否则 $\hat{\kappa}_t = s_t^\kappa / \sqrt{m_t}$，于是：
    $$a_t \bigl(S_t^{\text{dec}} \hat{\kappa}_t\bigr)\hat{\kappa}_t^\top = \frac{a_t}{m_t}\bigl(S_t^{\text{dec}} s_t^\kappa\bigr)(s_t^\kappa)^\top$$
  - 所有矩阵-向量乘 $S_t^{\text{dec}} s_t^\kappa$、外积 $(\cdot)(s_t^\kappa)^\top$ 与写入外积 $v_t (s_t^k)^\top$ 均为**纯稀疏三值加减法（AC-only）**，每头仅需一次标量缩放 $a_t / m_t$。
- **写入不动点对齐**：默认令写入强度 $\eta_t = a_t$（当 $\hat{k}_t = \hat{\kappa}_t$ 且 $S_t^{\text{dec}}\hat{k}_t = v_t$ 时擦除与写入精确抵消，达到精确联想记忆不动点 $S_t \hat{k}_t = v_t$）；亦支持解耦写入键 $\hat{k}_t \ne \hat{\kappa}_t$ 与关闭擦除的加法对照（`use_delta=False`）。

### 2.2 读出与直连 Bonus
$$y_t = S_t \hat{r}_t + \bigl((\rho_{\text{bonus}} \odot \hat{r}_t)^\top \hat{k}_t\bigr) v_t$$

随后经无参数逐头 `GroupRMSNorm` 稳定幅值，并送入输出投影（全脉冲模式下全部大线性层 `W_r, W_k, W_v, W_o, fc1, fc2, lm_head` 均接收稀疏三值脉冲输入，使用 `PolarLIF v3` 全支撑单位面积代理梯度与 $r_0 = 0.20$ 率正则）。

---

## 3. 预设单因素对照阶梯（`rwkv7_ladder`）

在完全相同的 17 作者字节流语料（`L=64, B=64, 5,000` 步）、`n_layers=4, d_model=128, heads=4, ff_width=256` 下设置 5 臂阶梯：

| 臂名 | Time-Mixing 状态规则 | 脉冲模式 (`r/k/v/κ` 与 FFN) | 前端站点 `E` | 验证问题 |
|---|---|---|---|---|
| `rwkv7:continuous` | WKV-7 Delta ($a_t \in (0,2)$) | 连续浮点 + `ReLU^2` FFN | 连续嵌入 | 标定同参数量级连续 RWKV-7 天花板 |
| `rwkv7:spike_add` | 无擦除衰减加法 (`use_delta=False`) | 真三值 `{-1,0,+1}` (v3 `atan`) | 无状态三值 | 传统脉冲线性注意力基线 |
| `rwkv7:spike_delta_B` | WKV-7 Delta ($a_t \in (0,2)$) | 无符号二值 `{0,+1}` | 无状态二值 | 检验无符号脉冲能否驱动 Delta 快速权重 |
| `rwkv7:spike_delta_S` | WKV-7 Delta ($a_t \in (0,2)$) | 真三值 `{-1,0,+1}` (v3 `atan`) | 无状态三值 | **核心检验**：三值极性脉冲 + Delta 擦除净增益 |
| `rwkv7:spike_delta_S_lifE` | WKV-7 Delta ($a_t \in (0,2)$) | 真三值 `{-1,0,+1}` (v3 `atan`) | `PolarLIFV3(mag_pwl, none)` | **终极融合**：前端 1D 软限幅词素 + 深层 2D 脉冲矩阵态 |

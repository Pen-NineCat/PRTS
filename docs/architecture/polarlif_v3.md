# PolarLIF v3 算子前置设计备忘：代理梯度修正、复位解耦与 RWKV 衔接

> **文档定位**：本文件记录在推进 PolarRWKV（无 `exp` 矩阵态线性递推 / 脉冲 RWKV 架构）之前，基于 `PolarLIF v1/v2` 在 SHD 与 PolarLM（`L=2`、`L=4`）上的实测暴露出的**代理梯度与软复位结构性缺陷**，整理为 PolarLIF v3 算子的前置设计清单。**本文为设计备忘，不是已冻结实验方案，不修改任何已冻结 v1/v2 代码。**

---

## 1. 现状诊断：v1/v2 算子在归一化 LM 尺度下的三项梯度与复位硬伤

已核对冻结源码 [neuron.py §_SignedSpike](../../ptc_lif/neuron.py#L18-L32) 与 [neuron_v2.py](../../ptc_lif/neuron_v2.py#L144-L165)：正负阈值处的导数符号方向本身数学正确（`positive + negative` 对单调三值阶梯函数 $s(U)=H(U-1)-H(-1-U)$ 成立，事件率正则 `_SignedEvent` 的 `pos - neg` 亦正确），但在语言模型强归一化（`stdnorm_4d`）与深层堆叠下存在三项比普通单极 LIF 更严重的结构问题：

1. **中间零梯度死区 $[-0.5, +0.5]$ 斩断跨零极性切换**：
   - 现有 `_SignedSpike` 采用半宽 `0.5` 的硬截断双三角窗，仅在 $(-1.5, -0.5) \cup (+0.5, +1.5)$ 上有非零梯度；
   - 在 LM 实测中膜电位均值仅 $\overline{\lvert V\rvert} \approx 0.43\text{–}0.46$，导致站点 `E` 超过 **53%**、站点 `D` 高达 **72.4%**（中间死区约 62% + 外侧过冲死区约 10%）的神经时间位置梯度严格为零；
   - 对三值极性神经元而言，$[-0.5, +0.5]$ 恰恰是决定跨零变号方向的分水岭，零梯度显著削弱极性切换与深层优化。
2. **归一化尺度下 `detached` 软复位产生 230% 级别的状态跳变盲区**：
   - 前向软复位为 $V_t = U_t - \operatorname{detach}(s_t)$（不 `detach` 会触发 Reset-Gradient Reversal：当单位面积代理导数在阈值处 $g(\pm 1) > 1$ 时，$\partial V_t/\partial U_t = 1 - g(U_t) < 0$ 导致梯度反号振荡）；
   - 在 SHD 上（`gain=4`，$\overline{\lvert V\rvert} \approx 13\text{–}22$），单次扣减 `±1.0` 仅占约 5%–7%，截断误差较小；但在 LM 单位方差归一化尺度下（$\overline{\lvert V\rvert} \approx 0.43$），单次 `±1.0` 扣减高达平均膜电位的 **230%**；
   - 对具备状态依赖衰减的 `PolarLIF v2`（`polarity` / `magnitude_pwl`），该跳变直接把下一拍状态跨分支甩回内区或翻转符号，而 `detached` 反向传播对此完全失明（假定 $\partial V_t / \partial U_t \equiv +1$），也是 `D` 站直连读出头时前层被迫反卷积且无法精确抵消复位误差的核心根源之一。
3. **`_SignedSpike` 单窗积分面积未归一化（`0.5` 而非 `1.0`）**：
   - `positive = (1 - |U - 1| / 0.5).clamp_min(0)` 面积为 $0.5$，而无状态 `UnitRMSQuantizer` 与 `_SignedEvent` 面积均已归一化为 `1.0`，造成混合主干中 LIF 站点发放路径梯度被系统性缩水 2 倍。

---

## 2. PolarLIF v3 算子的核心设计候选方向（面向 RWKV 之前的独立验证）

在正式设计 PolarRWKV 之前，先在独立 `neuron_v3.py`（零改动冻结 v1/v2）上对以下三项正交改动做干净的消融与梯度检验：

### 2.1 全支撑、单位面积光滑代理梯度（替换硬截断双三角窗）
- 目标：消除 $[-0.5, +0.5]$ 中间死区与 $\lvert U\rvert > 1.5$ 过冲死区，同时严格保证每个阈值处积分面积 $\int_{-\infty}^{+\infty} g_\pm(U)\,dU = 1$；
- 候选族（保持前向三值硬脉冲 $s \in \{-1, 0, +1\}$ 100% 不变）：
  - **双峰 ATan**（首选光滑长尾）：
    $$g(U) = \frac{\alpha}{\pi\left(1 + (\alpha(U - 1))^2\right)} + \frac{\alpha}{\pi\left(1 + (\alpha(U + 1))^2\right)}$$
  - **双峰 Fast Sigmoid**（更廉价、计算轻）：
    $$g(U) = \frac{\alpha}{2(1 + \alpha\lvert U - 1\rvert)^2} + \frac{\alpha}{2(1 + \alpha\lvert U + 1\rvert)^2}$$
- 需同步对齐率正则 `_SignedEvent` 的代理窗口支撑域与单位面积，避免发放路径与率正则路径窗口错位。

### 2.2 复位解耦（Reset-Free / Soft-Clamped Continuous State + Spiking Readout）
- **核心思路**：把“时间维连续阈下状态演化”与“跨层离散三值脉冲通信”彻底解耦——**这是直接通往无 `exp` 矩阵态 PolarRWKV 的关键桥梁**：
  - **状态主路径无硬跳变复位**：
    $$H_t = f_\beta(H_{t-1}) + I_t \quad (\text{如 } \text{magnitude\_pwl 奇对称连续软限幅或输入依赖衰减 } \beta(x_t))$$
  - **读出端按阈值离散发射三值脉冲**：
    $$s_t = \text{TernarySpike}(H_t / \theta) \in \{-1, 0, +1\}$$
- **数学收益**：
  1. 彻底消除 `±1.0` 硬复位跳变及其引起的 `230%` 截断梯度盲区与 Reset-Gradient Reversal；
  2. 状态主路径 $H_t$ 在时间维上 100% 连续可微（精确无偏 BPTT，类似 SSM / RWKV 隐状态），同时全部下游线性层与矩阵乘依然保持 **100% 稀疏真三值脉冲输入**；
  3. 呼应项目根目录[备忘录 §2.3](../../../备忘录.md#L83-L94) 的混合模拟-数字原理（阈下连续模拟状态 + 跨层离散脉冲）。
- **必做对照**：在 SHD 与 LM `E` 站上，将 **v3（光滑全支撑代理梯度 + 无复位软限幅连续态）** 与 **v2（双三角窗 + `detached` 软复位）** 做逐项单因素消融（先只换代理梯度，再拆复位），分清增益来源。

### 2.3 面向 PolarRWKV 的原生接口预留
- 若 v3 的“无硬复位连续软限幅态 + 单位面积光滑全支撑三值脉冲读出”在 SHD 与 LM 站点 `E` 上均通过验证，可直接无缝升格为 PolarRWKV 块的标准核心：
  - **Time-Mixing**：无 `exp`、无除法的矩阵态线性递推 / Delta 写入（状态矩阵 $S_t$ 连续演化，读写端口 $r_t, k_t, v_t$ 与输出投影全走 v3 真三值脉冲）；
  - **Channel-Mixing**：全三值脉冲 FFN；
  - 并在同套 17 作者字节语料、同参数量与同 5,000 步协议下，与当前全脉冲 Transformer 冠军（`L=4 E:mag_pwl`, `Test 1.7570 / PPL 5.79`）同台正面对决。

---

## 3. 验收红线（实施 v3 时须遵守）

1. **零改动冻结文件**：严禁修改 `ptc_lif/neuron.py`、`ptc_lif/neuron_v2.py`、`PolarAttention/polarattn/allspike_lm.py` 及全部已冻结结果清单。
2. **先合成单测再上真实任务**：有限差分梯度校验（验证无偏性与单位面积）、`d = 0` 精确退化为 `shared`、以及无复位状态下长时间步（`T = 140` / `L = 64`）膜电位有界性检验（确认软限幅 $\beta_{\text{hi}} < 1$ 下绝不发散）。
3. **单因素拆解**：代理梯度替换（Triangular $\to$ ATan/FastSigmoid）与复位解耦（Soft-Reset $\to$ Reset-Free Soft-Clamp）必须分两格做对照，不捆绑归因。

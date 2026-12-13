# 项目立项说明书

**项目名称**：基于函数空间粒子变分推断物理信息神经网络（fParVI-PINN）的生物组织“虚拟触诊”弹性成像与不确定性量化研究  
**项目类型**：前沿交叉学科研究（计算力学 × 科学机器学习 × 医学影像重建）  
**研发范式**：AI for Science + AI-Native 协同开发模式  
**计划周期**：10 天研发周期

---

## 一、 立项背景与研究意义

### 1. 行业痛点与现实需求
生物组织的力学特性（如杨氏模量/硬度）与病理状态密切相关——例如乳腺癌、肝纤维化及前列腺肿瘤的局部组织硬度通常显著高于周围正常组织。然而，传统影像学（常规 B 超、CT）主要反映组织声学阻抗或密度差异，对早期“等回声”硬质病灶敏感度不足。**弹性成像**（Elastography）通过外部施压并测量内部局部微位移，反演组织内部的杨氏模量空间分布，相当于赋予医生穿透表层的“虚拟触诊”能力。

### 2. 现有技术瓶颈
* **传统数值反演方法（如有限元迭代法 FEM）**：依赖高质量网格划分，对边界条件极为敏感，且在观测数据稀疏、含高噪声时极易出现病态发散，迭代求解耗时极长。
* **确定性物理信息神经网络（Deterministic PINN）**：虽摆脱了网格依赖，但仅能给出单点估计（Point Estimate），无法评估反演结果的可信度；在深层病灶或传感器盲区处容易产生“虚假病灶”且无任何风险提示。
* **传统权重空间贝叶斯 PINN（Weight-space B-PINN）**：在神经网络权重空间中定义先验缺乏直观物理意义；且受限于神经网络的频谱偏差（Spectral Bias）和参数对称性，往往导致反演的肿瘤边缘过度模糊，并低估不确定性。

### 3. 本项目核心价值
本项目引入最新的 **fParVI-PINN（Function-space Particle-based Variational Inference for PINNs）** 框架，结合随机傅里叶特征（RFF）与线弹性力学偏微分方程（Linear Elasticity PDE），直接在**函数空间**对未知杨氏模量场进行贝叶斯后验采样。项目不仅能高分辨率重建内部异质硬块的锐利轮廓，还能同步输出**空间不确定性分布图（置信区间）**，为临床诊断提供可解释的风险量化依据。同时，项目采用 **AI 辅助研发工作流**，大幅压缩复杂偏微分方程求解与并行计算的代码实现周期。

---

## 二、 研究目标与核心指标

### 1. 总体目标
构建一套端到端的 2D 生物组织“虚拟触诊”力学反演仿真与重建系统，实现在**稀疏、含噪位移观测**条件下，对内部隐藏多病灶的精准定位、模量定量反演及边界不确定性可视化。

### 2. 量化技术指标
1. **反演精度指标**：在 5% 高斯观测噪声及仅 100 个稀疏采样点条件下，杨氏模量场预测均值与真实值（Ground Truth）的相对 L₂ 误差 **< 8%**，病灶定位中心偏差 **< 2%**。
2. **边缘锐利度指标**：引入 RFF 编码后，病灶边界梯度还原度较传统 MLP 提升 **30% 以上**，有效消除过平滑现象。
3. **不确定性校准度（Uncertainty Calibration）**：模型预测的标准差分布 \(\sigma_E(x,y)\) 需与真实反演误差高度正相关（在传感器遮挡区或深层病灶区显著升高，形成可解释的“不确定性光环”）。
4. **工程计算效率**：借助 `vmap` 向量化重构，16 粒子并行训练单卡 GPU（≥8GB 显存）完整收敛耗时 **< 15 分钟**。

---

## 三、 技术路线与 AI 协同开发架构

本项目采用 **“人机协同（Human-in-the-Loop）的 AI-Native 科研开发模式”**，包含 **正演仿真 → 确定性基准与MMS校验 → 函数空间多粒子并行演化 → 消融实验与可视化大屏** 四个闭环阶段：

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 阶段一：物理正演与仿真数据集构建 (AI 辅助生成有限元/无网格基准真值)          │
│  ├── [人类定义] 2D 软组织几何尺寸、双病灶分布函数 E_true(x,y)、施压边界条件    │
│  └── [AI 协同]  利用 LLM 快速生成基于 SciPy/NumPy 的 2D 线弹性正演求解器，   │
│                 自动校验力平衡残差 (<1e-6) 并注入多梯度高斯噪声生成观测集      │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 阶段二：确定性 PINN 基准与自动微分校验 (AI 驱动的符号-代码一致性验证)        │
│  ├── [人类定义] 双分支网络架构（硬边界位移网 N_u + RFF 模量网 N_E）           │
│  └── [AI 协同]  生成无量纲化线弹性 PDE 残差算子；利用 AI 自动编写“制造解方法 │
│                 （MMS）”单元测试，100% 排除二阶混合偏导数符号笔误             │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 阶段三：fParVI-PINN 多粒子并行化重构 (AI 辅助 `vmap` 向量化算力加速)       │
│  ├── [人类定义] 函数空间 GP 先验核函数、SVGD 更新规则与损失退火策略           │
│  └── [AI 协同]  将单粒子串行代码重构为 JAX + Equinox（`jax.vmap` + `jax.jit`  │
│                 + `jax.vjp` + Optax）并行架构，实现 16 粒子单卡毫秒级迭代    │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 阶段四：全自动消融实验与交互式屏幕 (AI 辅助科研绘图与 UI 零代码搭建)         │
│  ├── [人类定义] 临床对比实验组（RFF消融、传感器遮挡盲区、传统 B-PINN 对比）    │
│  └── [AI 协同]  AI 自动生成批量实验调度脚本、发表级对比热力图，并快速构建      │
│                 Streamlit 交互式“虚拟触诊”前端界面                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### 核心技术创新与 AI 提效亮点
1. **双分支解耦与 RFF 高频嵌入**：位移场连续平滑，采用硬边界约束 MLP 建模；杨氏模量场存在突变界面，引入 **Random Fourier Features (RFF)** 映射输入坐标，克服频谱偏差，精准捕捉肿瘤锐利边界。
2. **函数空间高斯过程先验（GP Prior）**：在函数空间直接对对数模量 $\log E(x,y)$ 施加 Matérn-3/2 核先验，真实反映生物软组织的空间相关性，规避权重空间先验失真问题。
3. **基于 SVGD 的非参数化后验采样**：通过维护 $M$ 个粒子网络，利用函数空间核函数的排斥力防止后验坍缩，无需假设后验为高斯分布即可捕捉复杂多模态不确定性。
4. **AI 驱动的制造解方法（MMS）自动校验**：利用 SymPy 符号推演与 LLM 自动生成 `pytest` 单元测试，彻底解决变系数线弹性 PDE 自动微分极易出错的工程痛点。

---

## 四、 实施计划与里程碑

| 阶段 | 时间周期 | 核心任务内容 | 阶段性交付物 |
| :--- | :--- | :--- | :--- |
| **第一阶段：正演建模与数据集构建** | Day 1 - Day 2 | 搭建 2D 平面应力线弹性求解器；设计多组虚拟体模（浅层单病灶、深层双病灶、异形肿瘤）；注入高斯噪声并生成稀疏观测集。 | 1. 合成数据集（`.npz`）<br>2. 物理场正演验证脚本 |
| **第二阶段：确定性基准与 MMS 校验** | Day 3 - Day 4 | 实现双分支网络与线弹性 PDE 自动微分残差模块；运行 AI 生成的 MMS 单元测试；完成 RFF 消融对比实验。 | 1. 单粒子反演基准代码<br>2. MMS 单元测试报告与 RFF 对比图 |
| **第三阶段：fParVI-PINN 核心算法落地** | Day 5 - Day 7 | 基于 `vmap` 扩展至 16 粒子并行架构；实现函数空间 GP 先验梯度与 SVGD 核排斥力更新；完成 VJP 参数反传优化。 | 1. 完整 fParVI-PINN 训练框架<br>2. 后验均值与标准差评估脚本 |
| **第四阶段：亮点实验与交互式大屏** | Day 8 - Day 10 | 开展传感器局部遮挡盲区测试、深浅病灶灵敏度对比、与传统 B-PINN 定量对比；搭建 Streamlit 交互式演示系统。 | 1. 交互式“虚拟触诊”Web Demo<br>2. 完整技术报告与答辩 PPT |

---

## 五、 预期成果与风险预案

### 预期成果形式
1. **高可复现开源代码库**：结构清晰、含完整单元测试与注释的 JAX + Equinox + Optax 实现代码。
2. **交互式“虚拟触诊”演示系统**：支持自定义内部“肿瘤”形状与深度、调节传感器数量与噪声水平，实时展示硬度重建图像（$\mu_E$）与不确定性风险光环（$\sigma_E$）。
3. **学术技术报告/论文初稿**：包含完整数学推导、与传统权重空间 B-PINN 的定量对比表格及主动采样传感器优化分析。

### 风险评估与应对预案
* **多粒子显存占用高、速度慢**：采用 JAX（`jax.vmap` + `jax.jit`）与 Equinox 实现单卡向量化并行，配置点采用动态固定大小的小批量（Mini-batch）重采样以避免 XLA 重复编译。
* **PDE 残差与数据项量级失衡**：将空间坐标 $\mathbf{x} \in [0, 1]^2$ 映射至无量纲区间 $\tilde{\mathbf{x}} = 2\mathbf{x} - 1 \in [-1, 1]^2$，并对位移 $\tilde{\mathbf{u}} = \mathbf{u}/u_0$ 与模量（通过参考模量 $E_0$ 及对数映射 $z = \log(E/E_0)$）进行无量纲归一化处理，同时引入梯度范数监控钩子辅助动态调权。
* **SVGD 粒子后期坍缩**：采用自适应带宽的中位数启发式（Median Heuristic）动态调整 RBF 核宽度，并设置温度退火系数逐步释放排斥力。

---

## 附录 A：核心数学模型与公式推导

### 1. 2D 线弹性力学控制方程
考虑二维有界区域 $\Omega = [0, 1]^2$，在平面应力假设下，生物组织内部位移场 $\mathbf{u}(\mathbf{x}) = [u_x(x, y), u_y(x, y)]^T$ 与空间异质杨氏模量场 $E(\mathbf{x}) > 0$（泊松比 $\nu \in (0, 0.5)$ 为已知常数）满足静态力学平衡方程：

$$\nabla \cdot \boldsymbol{\sigma}(\mathbf{x}) + \mathbf{b}(\mathbf{x}) = \mathbf{0}, \quad \mathbf{x} = (x, y) \in \Omega$$

在无体力（$\mathbf{b} = \mathbf{0}$）假设下，柯西应力张量 $\boldsymbol{\sigma}$ 与应变张量 $\boldsymbol{\varepsilon} = \frac{1}{2}(\nabla \mathbf{u} + \nabla \mathbf{u}^T)$ 满足广义胡克定律：

$$\begin{bmatrix} \sigma_{xx} \\ \sigma_{yy} \\ \sigma_{xy} \end{bmatrix} = \frac{E(x,y)}{1 - \nu^2} \begin{bmatrix} 1 & \nu & 0 \\ \nu & 1 & 0 \\ 0 & 0 & \frac{1-\nu}{2} \end{bmatrix} \begin{bmatrix} \frac{\partial u_x}{\partial x} \\ \frac{\partial u_y}{\partial y} \\ \frac{\partial u_x}{\partial y} + \frac{\partial u_y}{\partial x} \end{bmatrix}$$

展开为两个耦合的变系数二阶偏微分方程残差 $\mathcal{R}_{\text{PDE}} = [\mathcal{R}_x, \mathcal{R}_y]^T$：

$$\begin{cases}
\mathcal{R}_x(\mathbf{u}, E) = \dfrac{\partial}{\partial x}\left[ \dfrac{E}{1-\nu^2}\left(\dfrac{\partial u_x}{\partial x} + \nu \dfrac{\partial u_y}{\partial y}\right) \right] + \dfrac{\partial}{\partial y}\left[ \dfrac{E}{2(1+\nu)}\left(\dfrac{\partial u_x}{\partial y} + \dfrac{\partial u_y}{\partial x}\right) \right] = 0 \\[10pt]
\mathcal{R}_y(\mathbf{u}, E) = \dfrac{\partial}{\partial x}\left[ \dfrac{E}{2(1+\nu)}\left(\dfrac{\partial u_x}{\partial y} + \dfrac{\partial u_y}{\partial x}\right) \right] + \dfrac{\partial}{\partial y}\left[ \dfrac{E}{1-\nu^2}\left(\nu \dfrac{\partial u_x}{\partial x} + \dfrac{\partial u_y}{\partial y}\right) \right] = 0
\end{cases}$$

**混合边界条件（虚拟触诊施压设定）**：
* **底部固定边界**（$\Gamma_D: y = 0$，即归一化坐标 $\tilde{y} = -1$）：$\mathbf{u}(x, 0) = \mathbf{0}$（在归一化输入 $\tilde{\mathbf{x}} = (\tilde{x}, \tilde{y}) = 2\mathbf{x} - 1 \in [-1, 1]^2$ 下，通过硬约束 $\mathbf{u}_{\theta}(\tilde{x}, \tilde{y}) = \frac{\tilde{y} + 1}{2} \cdot \hat{\mathbf{u}}_{\theta}(\tilde{x}, \tilde{y}) = y \cdot \hat{\mathbf{u}}_{\theta}(\tilde{x}, \tilde{y})$ 精确满足）。
* **顶部施压边界**（$\Gamma_N^{\text{top}}: y = 1$）：$\sigma_{xy}(x, 1) = 0, \quad \sigma_{yy}(x, 1) = -P_0$。
* **左右自由边界**（$\Gamma_N^{\text{side}}: x \in \{0, 1\}$）：$\sigma_{xx}(x, y) = 0, \quad \sigma_{xy}(x, y) = 0$。

---

### 2. 随机傅里叶特征（RFF）高频编码机制
模量网络 $\mathcal{N}_E$ 与位移网络 $\mathcal{N}_u$ 统一采用归一化坐标 $\tilde{\mathbf{x}} = 2\mathbf{x} - 1 \in [-1, 1]^2$ 作为输入，在 $\mathcal{N}_E$ 输入层引入随机傅里叶特征映射 $\gamma: \mathbb{R}^2 \to \mathbb{R}^{2m}$ 以克服频谱偏差（$\sigma_{\text{rff}}$ 按 $\tilde{\mathbf{x}} \in [-1, 1]^2$ 尺度统一标定，避免与原始 $\mathbf{x} \in [0, 1]^2$ 混用导致等效频率相差一倍）：

$$\gamma(\tilde{\mathbf{x}}) = \begin{bmatrix} \cos(2\pi \mathbf{B}\tilde{\mathbf{x}}) \\ \sin(2\pi \mathbf{B}\tilde{\mathbf{x}}) \end{bmatrix}, \quad \mathbf{B} \in \mathbb{R}^{m \times 2}, \quad B_{ij} \sim \mathcal{N}(0, \sigma_{\text{rff}}^2)$$

网络输出对数模量 $z(\tilde{\mathbf{x}}) = \log(E(\mathbf{x})/E_0)$，并通过指数变换还原严格正定的杨氏模量：$E(\mathbf{x}) = E_0 \exp(z(\tilde{\mathbf{x}}))$。

---

### 3. 函数空间贝叶斯后验与物理信息似然
设评估点集 $\mathbf{X}_{\text{eval}} = \mathbf{X}_{\text{obs}} \cup \mathbf{X}_{\text{col}}$ 包含 $N_d$ 个位移传感器观测点与 $N_r$ 个 PDE 配置点。定义第 $i$ 个粒子网络在评估点上的联合函数输出向量：

$$\mathbf{f}_i = \begin{bmatrix} \mathbf{u}^{(i)}(\mathbf{X}_{\text{eval}}) \\ z^{(i)}(\mathbf{X}_{\text{eval}}) \end{bmatrix} \in \mathbb{R}^{3N}$$

1. **函数空间高斯过程先验（Function-space GP Prior）**：
   对对数模量场 $z(\mathbf{x})$ 施加 Matérn-3/2 核先验 $p(z) = \mathcal{GP}(0, k_{\text{prior}}(\mathbf{x}, \mathbf{x}'))$：
   $$k_{\text{prior}}(\mathbf{x}, \mathbf{x}') = \alpha^2 \left(1 + \frac{\sqrt{3}\|\mathbf{x} - \mathbf{x}'\|_2}{\ell}\right) \exp\left(-\frac{\sqrt{3}\|\mathbf{x} - \mathbf{x}'\|_2}{\ell}\right)$$
   先验对数概率梯度为：$\nabla_{\mathbf{z}} \log p(\mathbf{z}) = -\mathbf{K}_{\text{prior}}^{-1} \mathbf{z}$。

2. **物理信息联合似然（Physics-Informed Likelihood）**：
   $$\log p(\mathcal{D} \mid \theta_i) = \underbrace{-\frac{1}{2\sigma_{\text{obs}}^2} \sum_{k=1}^{N_d} \left\| \mathbf{u}^{(i)}(\mathbf{x}_k^{\text{obs}}) - \tilde{\mathbf{u}}_k \right\|_2^2}_{\log p(\mathcal{D}_{\text{obs}} \mid \mathbf{f}_i)} \underbrace{-\frac{1}{2\sigma_{\text{pde}}^2} \sum_{k=1}^{N_r} \left\| \mathcal{R}_{\text{PDE}}\left(\mathbf{u}^{(i)}(\mathbf{x}_k^{\text{col}}), E^{(i)}(\mathbf{x}_k^{\text{col}})\right) \right\|_2^2 - \frac{1}{2\sigma_{\text{bc}}^2} \sum_{k=1}^{N_b} \left\| \mathcal{R}_{\text{BC}}(\mathbf{x}_k^{\text{bc}}) \right\|_2^2}_{\log p_{\text{phys}}(\mathcal{D}_{\text{PDE}}, \mathcal{D}_{\text{BC}} \mid \theta_i)}$$

---

### 4. 函数空间粒子变分推断（fParVI）更新法则
维护 $M$ 个粒子网络 $\{\theta_i\}_{i=1}^M$，在函数空间中最小化变分分布 $q(\mathbf{f})$ 与后验之间的 KL 散度。由于 PDE 与 Neumann 边界残差依赖网络关于空间坐标的一阶/二阶导数（而非离散评估向量 $\mathbf{f}_j$ 的显式代数函数），工程实现上采用 **函数空间 SVGD + 物理残差参数梯度解耦耦合** 策略：

1. **函数空间 SVGD 力（观测似然 + GP 先验 + 核排斥力）**：
   对显式依赖于 $\mathbf{f}_j = [\mathbf{u}^{(j)}(\mathbf{X}_{\text{eval}}), z^{(j)}(\mathbf{X}_{\text{eval}})]^T$ 的观测对数似然与 Matérn-3/2 GP 先验，计算第 $i$ 个粒子的函数空间更新方向 $\boldsymbol{\phi}_{\text{fn}}(\mathbf{f}_i)$：
   $$\boldsymbol{\phi}_{\text{fn}}(\mathbf{f}_i) = \frac{1}{M} \sum_{j=1}^M \Big[ \underbrace{k_{\text{svgd}}(\mathbf{f}_j, \mathbf{f}_i) \nabla_{\mathbf{f}_j} \big(\log p(\mathcal{D}_{\text{obs}} \mid \mathbf{f}_j) + \log p(\mathbf{z}_j)\big)}_{\text{函数空间观测与先验引力项}} + \underbrace{\nabla_{\mathbf{f}_j} k_{\text{svgd}}(\mathbf{f}_j, \mathbf{f}_i)}_{\text{排斥力项（维持粒子多样性防坍缩）}} \Big]$$
   其中核函数采用自适应带宽（Median Heuristic）的 RBF 核；计算中位数时**剔除对角线 $i = j$ 的零距离项**（仅取 $1 \le i < j \le M$ 上三角元素），并加入数值下界 $\epsilon_h$ 防止带宽坍缩：
   $$k_{\text{svgd}}(\mathbf{f}_j, \mathbf{f}_i) = \exp\left( -\frac{\|\mathbf{f}_j - \mathbf{f}_i\|_2^2}{h_t} \right), \quad h_t = \frac{\text{median}\left(\{\|\mathbf{f}_j - \mathbf{f}_i\|_2^2\}_{1 \le i < j \le M}\right)}{\log M} + \epsilon_h$$

2. **VJP 回传与物理信息梯度耦合更新**：
   通过向量-雅可比积（`jax.vjp`）将函数空间梯度 $\boldsymbol{\phi}_{\text{fn}}(\mathbf{f}_i)$ 映射回第 $i$ 个粒子参数空间，并叠加该粒子自身的物理残差对数似然梯度 $\nabla_{\theta_i} \log p_{\text{phys}}(\mathcal{D}_{\text{PDE}}, \mathcal{D}_{\text{BC}} \mid \theta_i)$（由 `jax.grad` 直接计算，避免跨粒子混合权重空间对称性），最终由 `optax` 执行参数更新：
   $$\mathbf{g}_i^{(t)} = \left( \frac{\partial \mathbf{f}_i}{\partial \theta_i^{(t)}} \right)^T \boldsymbol{\phi}_{\text{fn}}(\mathbf{f}_i) + \nabla_{\theta_i^{(t)}} \log p_{\text{phys}}(\mathcal{D}_{\text{PDE}}, \mathcal{D}_{\text{BC}} \mid \theta_i^{(t)}), \qquad \theta_i^{(t+1)} \leftarrow \text{OptaxUpdate}\left(\theta_i^{(t)}, -\mathbf{g}_i^{(t)}\right)$$
   > **工程调参注记**：上述解耦叠加中，前项经过了 $\frac{1}{M}\sum_j k_{\text{svgd}}(\mathbf{f}_j, \mathbf{f}_i)$ 加权平均，而后项系数为 $1$，编码与训练时需借助 $\sigma_{\text{pde}}$、$\sigma_{\text{bc}}$ 及梯度范数监控平衡两者量级。

---

### 5. 后验统计量与定量评价指标
训练收敛后，任意查询点 $\mathbf{x}^* \in \Omega$ 处的组织杨氏模量重建结果（后验均值）、诊断风险指标（后验标准差）及相对 $L_2$ 误差如下：

$$\mu_E(\mathbf{x}^*) = \frac{1}{M} \sum_{i=1}^M E^{(i)}(\mathbf{x}^*), \qquad \sigma_E(\mathbf{x}^*) = \sqrt{ \frac{1}{M - 1} \sum_{i=1}^M \left( E^{(i)}(\mathbf{x}^*) - \mu_E(\mathbf{x}^*) \right)^2 }, \qquad \mathcal{E}_{L_2} = \frac{\|\mu_E - E_{\text{true}}\|_2}{\|E_{\text{true}}\|_2} \times 100\%$$

---

## 附录 B：AI 辅助开发 Prompt 工程模板

### Prompt 1：生成 MMS 物理残差与单元测试
> “请使用 Python 的 `SymPy` 和 `JAX`（`jax.grad` / `jax.jacrev` + `jax.vmap`）编写一个 2D 平面应力线弹性力学 PDE 残差模块。要求：1) 杨氏模量 $E(x,y)$ 为空间变系数，泊松比 $\nu=0.45$；2) 基于坐标无量纲缩放规则计算物理空间二阶偏导数；3) 自动生成一个基于制造解方法（MMS）的 `pytest` 单元测试（开启 `jax_enable_x64=True`）：设定解析解 $u_x = \sin(\pi x)\sin(\pi y)$, $u_y = \cos(\pi x)\sin(\pi y)$, $E(x,y) = 10 + 5\sin(2\pi x)$，验证 JAX 自动微分计算出的 PDE 残差与 SymPy 符号推导的源项误差小于 `1e-5`。”

### Prompt 2：重构为多粒子 `vmap` 并行训练
> “请将我当前的单模型 `ElasticityPINN`（基于 Equinox）重构为使用 `eqx.filter_vmap` 与 `eqx.filter_jit` 的 16 粒子并行前向传播架构，并实现函数空间 RBF 核矩阵计算（Median Heuristic 剔除对角线零元素）与 `jax.vjp` + `optax` 解耦耦合的 SVGD 更新梯度反传，确保单卡 GPU 工作显存占用低于 4GB。”

# StarCraft II RL (`sc-rl`) · 全种族纯 Transformer + 轻量 MoE (`SC-MoE-Former`) 技术方案（正式版 v4）

> **目标集群**：**8 × NVIDIA H100 80GB** + **188 CPU 核** + **1600 GB RAM**（Linux x86_64）  
> **技术路线**：**全种族 100% 纯 Transformer + 轻量双层 MoE (`SC-MoE-Former`)** + **现代版 DI-star 协议/三族掩码规范** + **全三族 SL → 统一 PFSP League 自博弈 → 按族裁剪蒸馏上线**  
> **覆盖种族**：**全三族（Zerg / Terran / Protoss）**，天然支持全部 6 大对阵（ZvZ / ZvT / ZvP / TvT / TvP / PvP）与 Random 模式  
> **验收目标**：AI Arena 全球公开天梯 **稳进前 15%~25%、冲击 Top 10%**（纯 RL 赛道第一梯队，支持 Z / T / P / Random 多马甲参赛）；对标人类实测 **大师~低宗师（5200~5800+ MMR）**

---

## 1. 集群容量与全种族吞吐核算

| 硬件资源 | 实机配置 | 推荐资源编排 | 全种族实测预期吞吐 / 能力 |
| :--- | :--- | :--- | :--- |
| **CPU** | **188 核** | **160 核** 专职跑无头 `SC2.4.10` Worker；**28 核** 留给 OS、IPC、DataLoader 与 Eval Arena | **全种族自博弈双视角红利**：ZvT/ZvP/TvP 等非镜像对局两边均为自有 `SC-MoE-Former`，**100% 双视角产数据**，整机总吞吐 **~7.0 ~ 8.8 游戏年/天**（均摊每族 ~2.3~2.9 游戏年/天，且共享主干吃满全部 7~8.8 游戏年/天！） |
| **RAM** | **1600 GB** | 160 个 SC2 实例占 ~290 GB；**剩余 ~1.3 TB** 可承载全三族压缩 SL 数据（~800 GB~1 TB）或热区缓存 + 全内存轨迹 Ring Buffer | **近零磁盘 I/O 瓶颈**，全三族大数据集可高速驻留内存 |
| **GPU** | **8 × H100 (640 GB)** | **SL 阶段**：全 8 卡 DDP（BF16 + SDPA）；<br>**RL 阶段**：**GPU 0~1 Batched Inference** + **GPU 2~7 DDP Learner**（4 卡 Main + 2 卡 Exploiter） | 单步激活参数仅 ~28M~35M（与单族持平），单机即可完成 **全三族 SL（3~5 天）→ 全三族大师级 League（10~15 天，或单族倾斜 5~7 天抢先冲榜）** |

---

## 2. 核心架构设计：`SC-MoE-Former`（纯 Transformer + 轻量双层 MoE）

彻底淘汰 2019 年 AlphaStar 的异构缝合结构（`ResNet + Scatter/Unscatter + LSTM`），并在纯 Transformer 策略与动作解码层引入 **DeepSeek-MoE 风格的轻量双层 MoE**：**底层感知全三族共享（3× 数据迁移），顶层策略与动作按“种族 + 战术局势”精准分流（消灭梯度冲突，同时保持激活计算量极低）**。

```mermaid
flowchart TB
    subgraph IN["多模态统一 Tokenization (单帧总长度 L ≈ 520, 全三族共享输入格式)"]
        T1["Scalar & Matchup Tokens (N=4)<br/>self_race / opp_race / 资源/人口/科技<br/>累计已侦察敌方建筑清单 / 上步动作"]
        T2["ViT Spatial Patches (N=256)<br/>64x64 小地图 -> 4x4 Patchify<br/>+ 2D 连续坐标编码"]
        T3["Entity Tokens (N<=256)<br/>单位/建筑/矿点属性向量<br/>+ 同源 2D 连续坐标编码"]
        T4["Register Tokens (N=4)<br/>可学习帧级全局汇聚 Token"]
    end

    subgraph ENC["Stage A · 全三族共享感知主干 (Spatial-Entity Transformer Encoder)"]
        E1["6L Dense Pre-LN Transformer (RMSNorm + SwiGLU + SDPA)<br/>D=384, Heads=6, H100 BF16<br/>学习跨种族通用空间、地形、视野与微操几何"]
    end

    subgraph TEMP["Stage B · 全三族共享瓶颈时序主干 (Bottleneck Causal Temporal Transformer)"]
        M1["4L Causal Transformer (仅对 4 个 Register 跨帧做 Attention)<br/>滑动窗口 W=64~128 步 (256~512 Tokens)<br/>训练 100% 并行 / 推理维护极小 KV-Cache"]
    end

    subgraph MOE["Stage C · 轻量双层 MoE 策略与自回归动作解码器"]
        R2["L2 · 策略/局势软路由 MoE (Step-Level 门控)<br/>1 Shared Expert (常驻托底通用微操/经济)<br/>+ 8 Routed Experts (Top-2 激活: 开局/暴兵/防快攻/骚扰/决战)"]
        R1["L1 · 显式种族条件专家 (Race-Conditioned Experts, 零抖动)<br/>按 self_race 确定性路由 -> Zerg / Terran / Protoss 专属策略适配器与动作子头"]
        H1["2L Autoregressive Action Decoder (FP32 Logits + 三族合法动作掩码)<br/>Type -> Delay -> Queued -> SelectedUnits(Pointer) -> TargetUnit(Pointer) / TargetXY(粗细两级头)"]
        H2["Asymmetric Privileged Value Head (Critic)<br/>含 self_race x opp_race 条件 + 训练期特权全局状态 + PopArt/Symlog"]
    end

    T1 & T2 & T3 & T4 --> E1
    E1 -- "Register (B, 4, D)" --> M1
    M1 -- "Temporal Context + Matchup Emb" --> R2
    R2 --> R1
    R1 --> H1
    E1 -- "Entity Emb (Pointer)" --> H1
    E1 -- "Spatial Patch Emb (TargetXY)" --> H1
    M1 & R2 --> H2
```

### 2.1 四大核心设计亮点

1. **视觉与实体同源 2D 坐标对齐（无 ResNet / 无 Scatter）**：
   - `64×64` 空间特征图按 `4×4` 切为 `16×16 = 256` 个 ViT Spatial Tokens；场上可见实体（≤ 256 个）映射为 Entity Tokens。
   - ViT Patch 中心坐标 `(px, py)` 与 Entity 坐标 `(x, y)` 共享**同一套 2D Fourier / 2D RoPE 连续位置编码**，拼成单序列进 6 层 Dense Encoder，单位与地形/迷雾/菌毯/力场通过 Self-Attention 原生全交互。
2. **瓶颈因果时序（无 LSTM / 训练全并行 / 推理极快）**：
   - 仅对每帧末尾 `4` 个 Register Tokens 做 4 层 Causal Transformer（滑动窗口 $W = 64 \sim 128$ 步，仅 256~512 Tokens），训练 100% 并行、推理仅维护极小 KV-Cache。
   - Scalar Token 显式维护“本局累计已侦察敌方科技与建筑清单”，弥补滑动窗口外的长时侦察记忆。
3. **轻量双层 MoE（解决全种族梯度冲突 + 杜绝 RL 路由崩盘）**：
   - **L1 · 显式种族路由（Race-Conditioned Experts）**：按 `self_race ∈ {Z, T, P}` **100% 确定性硬路由**（无学习抖动），彻底隔离 Zerg（虫卵/注卵/菌毯）、Terran（附件/补给站/架坦克）、Protoss（折跃门/星空加速/力场）的特有动作空间与分布。
   - **L2 · 策略/局势软路由 MoE（1 Shared Expert + 8 Routed Experts, Top-2 激活）**：
     - 采用 **Step-level（整步）路由**（由 `[Temporal Summary + Race/Matchup Emb]` 计算门控权重），杜绝 Token-level 乱跳导致策略梯度震荡；
     - **`1` 个常驻 Shared Expert** 托底跨种族基础能力；**`8` 个轻量 Routed Experts** 自然分化为开局运营、中期扩张、防快攻救火、多线骚扰、后期决战等专家。
   - **在线 RL-MoE 稳定四件套**：
     1. Shared Expert 常驻托底（即使路由权重轻微波动，主输出依然平滑）；
     2. **RL 初期冻结 Router Warmup**（前 20k~50k updates 冻结 Router 沿用 SL 分工），解冻后 **Router 学习率设为骨干的 `0.1×`**；
     3. 加入 **Router Z-Loss**（防门控 logits 爆炸）+ 极轻量 **负载均衡辅助损失**（`aux_loss = 0.01`，防专家塌缩）；
     4. **KL-to-SL 锚定** 直接约束最终输出动作分布，平滑限制每步策略偏移。
4. **自回归动作解码器与非对称价值头**：
   - 严格沿用 6 步因子化联合策略分布 + 三族全量合法动作掩码：
     $$\pi(a_t \mid s_t) = \pi(a_{\text{type}}) \cdot \pi(a_{\text{delay}} \mid \cdot) \cdot \pi(a_{\text{queued}} \mid \cdot) \cdot \pi(a_{\text{selected\_units}} \mid \cdot) \cdot \pi(a_{\text{target\_unit}} \mid \cdot) \cdot \pi(a_{\text{target\_xy}} \mid \cdot)$$
   - `Selected Units` & `Target Unit`：Scaled Dot-Product Pointer Attention；
   - `Target XY (64×64)`：`16×16` 粗网格 + `4×4` 细偏移两级无卷积纯线性头；
   - `Asymmetric Privileged Critic`：训练期向 Critic 注入全局无迷雾双方真实经济/科技/隐藏兵力信息，Actor 严格遵守战争迷雾。

### 2.2 双档模型规格（H100 全族训练版 vs AI Arena 静态裁剪蒸馏版）

| 配置项 | **`SC-MoE-Former-Base`（H100 训练主模型）** | **`SC-MoE-Former-Tiny`（AI Arena 蒸馏部署版）** |
| :--- | :--- | :--- |
| **ViT Patch 尺寸 / Token 数** | `4×4`（256 Spatial Tokens） | `8×8`（64 Spatial Tokens） |
| **Entity 上限** | 256（高人口可扩至 384） | 192 |
| **共享感知 Encoder** | 6 层 Dense，`D=384`，6 Heads | 4 层 Dense，`D=192`，4 Heads |
| **共享时序 Transformer** | 4 层 Causal，`W=64`（256 KV Tokens） | 2 层 Causal，`W=32`（128 KV Tokens） |
| **双层轻量 MoE** | 3 Race Experts + (1 Shared + 8 Routed, Top-2) | 部署单族时**静态裁剪另两族 Race Expert** + (1 Shared + 4 Routed, Top-2) |
| **总参数量 / 单步激活参数** | **~68M 总参 / ~30M 激活** | 全族 ~15M / **单族裁剪后 ~8M 总参、~5.5M 激活** |
| **运行平台与延迟** | H100 BF16 Batched (B=64)：**< 2 ms / batch** | AI Arena CPU (ONNX FP16/INT8)：**< 10 ~ 15 ms / step** |

---

## 3. 协议层与全三族数据管线

### 3.1 协议与三族合法动作掩码
- 移植 `DI-star` / `PySC2` 已经过验证的 **Raw 实体特征表、564 维全三族动作表与合法动作掩码规范**（需分别对 Zerg / Terran / Protoss 跑完整动作合法性单测，杜绝科技树/附件/折跃门/虫卵掩码漏项）。
- 底层分布式训练、推理批处理与模型主干全部用 **PyTorch 2.5+ / CUDA 12.4 / BF16 / SDPA / `torch.compile`** 现代化重写。

### 3.2 全三族人类录像数据管线（吃满 1600 GB RAM）

| 阶段数据集 | 筛选口径（全三族 Z / T / P） | 原始 `.SC2Replay` 大小 | 解码压缩分片（LZ4） | 160 核并行解码耗时 |
| :--- | :--- | :--- | :--- | :--- |
| **快速验证集** | 三族均衡（每族 2 万局），MMR ≥ 4000，**6 万局** | ~7 GB | ~150 GB（全驻内存） | ~4 小时 |
| **完整全三族集** | 全 6 大对阵，MMR ≥ 4200，**30 万 ~ 45 万局** | ~40 ~ 55 GB | ~750 GB ~ 1 TB（热区/全量驻留 1.6 TB RAM） | ~18 ~ 24 小时 |
| **大师/宗师精调集** | 全三族，MMR ≥ 5600+，**3 万 ~ 5 万局** | ~4 ~ 7 GB | ~100 ~ 150 GB | ~2 ~ 3 小时 |

---

## 4. 8×H100 + 188 CPU + 1600 GB RAM 分布式系统架构

```mermaid
flowchart TB
    subgraph CPU["Host CPU Pool (160 并行无头 SC2.4.10 Workers + 28 核系统/评测)"]
        W1["SC2 Rollout Workers 1..160<br/>全 6 大对阵 (ZvZ/ZvT/ZvP/TvT/TvP/PvP) 双视角采样<br/>step_mul=8, 每 200 局自动守护重启"]
        W2["Eval Arena Workers<br/>Built-in AI / DI-star 标尺 / 开源三族 AI Arena Bot"]
    end

    subgraph INF["GPU 0~1 (2xH100): Batched BF16 Inference Server"]
        I1["torch.compile Dynamic Batching<br/>按 Race 分组批推理 (Batch=64~128), KV-Cache 常驻<br/>单批延迟 < 2ms"]
    end

    subgraph RAM["Host 1.3 TB Free RAM (Shared Memory / /dev/shm)"]
        Q1["Trajectory Ring Buffer (Unroll=64)<br/>含 Register KV 快照 + 特权全局状态 + Race 标签"]
        S1["全三族 SL 内存特征缓存 (~800 GB)"]
    end

    subgraph LEARN["GPU 2~7 (6xH100): DDP Learner Pool (NVLink + BF16)"]
        L1["Unified All-Race Main Agent (GPU 2~5, 4卡 DDP)<br/>V-trace + UPGO + TD(lambda) + KL-to-SL + MoE Aux/Z-Loss"]
        L2["Multi-Race Exploiter (GPU 6~7, 2卡 DDP)<br/>低 KL 约束，轮换三族专攻 Main 漏洞"]
    end

    subgraph LEAGUE["League Manager & Replay Pipeline"]
        M1["全三族 PFSP 匹配器 + 3x3 种族胜率矩阵 + Elo 追踪<br/>外部开源 AI Arena 三族强 Bot 混编池 (25%)<br/>.SC2Replay 导出 -> Web 看板"]
    end

    W1 -- "观测批 (Obs + Race)" --> I1
    I1 -- "动作 + LogProb" --> W1
    W1 -- "双视角轨迹段 (T=64)" --> Q1
    Q1 -- "零磁盘开销预取" --> L1 & L2
    L1 & L2 -- "权重热同步 (每 10~30 updates)" --> I1
    L1 & L2 -- "周期快照" --> M1
    M1 -- "PFSP 分配对手与种族对阵" --> W1
    M1 -- "定期触发全三族评测" --> W2
```

### 关键训练与数值稳定策略
1. **混合精度边界**：`SC-MoE-Former` 感知与时序主干及 Expert FFN 开 `torch.bfloat16` + `SDPA` + `torch.compile`；**Router Gate Softmax、Action Masking、动作 Logits/Softmax、LogProb、KL、V-trace、UPGO、Value Loss 严格保持 `float32`**。
2. **RL 综合损失（含 MoE 正则）**：
   $$\mathcal{L} = \mathcal{L}_{\text{V-trace}} + \lambda_{\text{upgo}}\mathcal{L}_{\text{UPGO}} + \lambda_v \mathcal{L}_{\text{TD}(\lambda)} + \lambda_{\text{kl}} D_{\text{KL}}(\pi_\theta \| \pi_{\text{SL}}) - \beta \mathcal{H}(\pi_\theta) + \lambda_{\text{bal}}\mathcal{L}_{\text{MoE-Bal}} + \lambda_{z}\mathcal{L}_{\text{Router-Z}}$$
   - `Policy Lag` 严格限制在 $\Delta v \le 3$；RL 初期冻结 Router Warmup，解冻后 Router LR 降为 `0.1×`。
3. **灵活的算力倾斜机制（兼顾“全三族均衡”与“单族抢先冲榜”）**：
   - 默认均衡分配 6 大对阵推进全三族共同进化；
   - 若某阶段希望先拿一个王牌种族（例如 Zerg）最快冲击 AI Arena 高分，只需在 PFSP 采样配置中将 **70% 对局权重倾斜给该种族**（5~7 天即可先出大师级王牌马甲），随后恢复均衡补齐另两族！

---

## 5. 四阶段里程碑、周期与天梯预期

| 阶段 | 核心任务 | 预计单机耗时 | 阶段验收标准 |
| :--- | :--- | :--- | :--- |
| **Phase 0：基建与模型验真** | Linux `SC2.4.10` 容器化、160 核压测与守护、`SC-MoE-Former` 代码与 Z/T/P 三族动作掩码单测、标尺评测闭环 | **1 ~ 2 天** | 160 核稳态 ≥ 4,500 steps/s 无泄漏；三族动作掩码 100% 单测通过；`SC-MoE-Former` 前向/反向/MoE 负载均衡单测通过 |
| **Phase 1：全三族监督学习（SL）** | 160 核解码 30~45 万局全三族录像 → 8×H100 DDP 全卡训练 `SC-MoE-Former-Base` | **3 ~ 5 天** | 三族纯 SL 均击败 `Built-in AI Elite` 胜率 > **85%**；全三族达人类钻石级（4000~4500 MMR）/ AI Arena 前 40%~50% |
| **Phase 2：全三族 PFSP League + 强敌混编 RL** | 160 Workers 双视角自博弈 + 2 卡推理 + 6 卡 DDP Learner（Main + Exploiter + 25% 开源三族强 Bot） | **10 ~ 15 天**（全三族大师）<br>*或单族倾斜 5~7 天先拿王牌* | 三族均达 `CheatInsane` > 80%、对开源强 Bot 胜率 > 65%；**对标人类大师~低宗师（5200~5800+ MMR）** |
| **Phase 3：按族裁剪蒸馏与 AI Arena 上线** | Policy Distillation 至 `SC-MoE-Former-Tiny` + 按参赛族静态裁剪无关 Race Expert + ONNX 量化 → 上线 AI Arena（支持 Z / T / P / Random） | **2 ~ 3 天** | 单族裁剪后 CPU 推理 **< 15 ms**；**AI Arena 稳进前 15%~25%，冲击 Top 10%**，持续回流败局微调 |

---

## 6. 已拍板确认的 7 项核心实现规格（Phase 0 基准配置）

以下 7 项细节已全部按默认推荐规格锁定并落地到 [configs/base.yaml](../configs/base.yaml) 与代码骨架中：

1. **多选单位头（`Selected Units`）**：固定最大步数 `K_max = 16` 的自回归 Pointer Loop + `EOF` 结束符（支持 SL/RL 并行 Teacher-Forcing 与在线自回归采样）。
2. **空间坐标头（`Target XY, 64×64`）**：`16×16` 粗网格 + `4×4` 细偏移两级无卷积纯线性头（与 ViT `4×4` Patch 精确对齐，兼顾精度与 CPU 推理速度）。
3. **MoE 专家粒度与位置**：感知与时序主干全三族共享 Dense；Temporal 之后与 Action Decoder FFN 部署 **L1（3 Race Experts 确定性路由，支持按族静态裁剪）+ L2（1 Shared + 8 Routed, Top-2 Step-level 路由）**。
4. **Asymmetric Privileged Critic**：**启用**（训练期 Critic 额外接入无迷雾特权全局状态，Actor 严格遵守战争迷雾）。
5. **Z-stat 条件化**：Phase 1 SL 先关闭跑通最小闭环，Phase 2 League 按需开启（已在模型 Scalar 入口预留接口）。
6. **地图池起步策略**：先以 `Simple64` + `CyberForest` / `Acropolis` 验证全链路，达大师级后扩至 AI Arena 当季完整地图池。
7. **协同部署工作流**：本地 Mac 负责开发、单元测试与可视化分析，通过 Git + `docker/Dockerfile` + `scripts/setup_cluster.sh` 一键同步部署到 8×H100 节点运行。

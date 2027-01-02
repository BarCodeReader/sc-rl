# SC-RL 全版本演进与迭代总日志（v1 → v7 闭环定案 · v8+RL 优化方案）

> **最后更新**: `2027-01-02 20:55 CST`  
> **单一数据源**: `results/version_iteration_log.json`（修改该 JSON 后运行 `python3 scripts/build_report.py`，自动同步本文件与 `web/index.html`！）

## 一览总表（v1 → v7 · 下一步路线）

| 版本 | 阶段 | 状态 | 数据规模 | 关键指标 / 盲测 / 真机实测 | 核心突破 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v1** | Phase 0 / Phase 1 起步 | 已完成 · 底座奠基 | 2019 职业赛录像 | Tiny 5.99M 单核 CPU FP32 实测 18.42 ms（INT8 目标 ~9.5 ms < 45 ms 红线） | 纯 Transformer + 双层 MoE 底座 & 暴雪官方录像破冰 |
| **v2** | Phase 1 · SL 首训 | 已迭代 · 暴露过拟合与 OOM | 378 轨 | 未实测（过拟合模型无实战泛化价值） | sl_allrace_v2 · 378 轨首次全三族实训 |
| **v3** | Phase 1 · SL 扩容 | 已迭代 · 确立盲测基线 | 3,000 盘 → 5,992 双视角轨 | —（未直接用于 RL） | sl_allrace_v3_blizz316 · 3,000 盘官方大包 + 90/10 留出验证 |
| **v4** | Phase 1 · SL 盲测冠军（后查出 Sim2Real 泄露） | 已迭代 · 抓出 Sim2Real 根本缺陷 | 12,000 盘 → ~24,000 双视角轨 | ❌ 真机 SC2 4.10 cmd_rate = 0.0%（因双重因果泄露触发 100% NO-OP 陷阱） | sl_allrace_v4_12k_reg · 12,000 盘 ×4 扩容 + 正则化 |
| **RL-v1** | Phase 2 · RL 工程破冰 | 已完成 · 84 进程闭环打通（待 v5 接棒） | 零离线数据 · 48 路在线实时 SC2 4.10 Rollout | 84 进程一次性握手成功，KL 稳锁 0.6359~0.7510；暴露 v4 挂机后主动止损，整套 RL 引擎已就绪等 v... | rl_smoke_sc2 & rl_selfplay_v1_from_v4 · 48 路真机 Self-Play 闭环排雷 |
| **v5** | Phase 1 · Sim2Real 破冰基线 | 已完成 · 30k 收官（已被 v6 超越） | 现成 12,000 盘 | 20k best.pt：虫族 3基地/3女王/血池/6狗 (accept=89%, build=12/35)，人族 2兵营... | sl_allrace_v5_causal · 严格因果对齐零泄露 SL（Sim2Real 破冰基线 ✅） |
| **v5.1** | 观测与运维加固 · 已推送 | 已推送 main · 纯端到端无补丁 | 无需重训 · 100% 透传 v5_causal 原生模型决策 | 节点 `sync` 后可零篡改实测模型真实原生 `accept%` 与 `build=ok/att` | 纯端到端零补丁原则 · 真实拒单观测与原子续训加固 |
| **v6** | Phase 1 · 128² 空间基座（已被 v7 超越） | 已迭代 · 48k 收官 (BT Elo 595.0) | Blizzard 3.16.1 重解 12,000 盘 → 23,990 轨 / 3,324.8 万步 | 修复 Simple64+建筑技能查询+KV重置后（v6_best_t10_fixed, Easy d=2 18局）：建造落... | sl_allrace_v6_spatial128 · 全栈 A+B+C+D1+E（Val -41.8% · 真机首现神族折跃门） |
| **v7** | Phase 1 · 现役 SL 冠军 🏆 | 🏆 48k 收官 · BT Elo 949.2 ★ | Blizzard 3.16.1 严筛 MMR≥4200 重解 11,386 盘 → 22,768 轨 / 3,156.8 万步 | v7_best_a08：Easy 2W/9L/7T (11.1% W / 50% 不败, EPM=54.2, bld=56... | sl_allrace_v7 · 全栈 Sim2Real 对齐 + 原生动态掩码 + <NO_UNIT>（BT Elo 949.2 ★ · 三族首破 Easy/Medium 🏆） |
| **v8 → RL** | 终局优化总方案 · 已定案待动工 🚀 | 📌 已定案 · 零猜想精准分工 | Gate 1 先用 1,000 盘单族快跑 | Stage 2（v8→Phase 2 RL）靶标：压降 `Smart` 占比、根治双星轨浮空/CyberCore OOD ... | 📌 置顶终局优化方案 · Gate 0–3（30m 闭环）→ v8（根治 #1/#4/#5）→ Phase 2 RL（根治 #2/#3） |

---

## v1 · 纯 Transformer + 双层 MoE 底座 & 暴雪官方录像破冰

- **阶段 / 状态**: `Phase 0 / Phase 1 起步` · **已完成 · 底座奠基** · 日期 `2026-12-13 ~ 12-18` · Commit `v1.0–v2.0`
- **数据规模**: 2019 职业赛录像（排坑）→ 暴雪官方 3.16.1 零 Mod 大包（~60,000 盘天梯）
- **核心配置**: `Base 35.50M (Active 29.75M) / Tiny 5.99M 静态裁剪 | 6L Spatial-Entity + 4L 4-Register KV-Cache + L2 8-Expert MoE + L1 Race MoE + 6步 GRU Pointer`
- **一句话总结**: 从零搭起 100% Pure Transformer 端到端全三族星际架构，打通 8×H100 分布式训练、飞书遥测与 99.87% 解码率的暴雪 .s2ma 数据管线。

### 🔴 发现的问题
- 【解码崩盘 · LaunchError: 7】早期 2019 职业比赛录像内嵌第三方观战 OBS Mod，无头 Linux SC2 客户端无法加载导致大面积解码失败。
- 【容器磁盘丢失】云端容器重启后 `/opt` 临时目录清空，SC2 二进制、地图与分片反复重下。
- 【3.16.1 缺失依赖句柄】官方 3.16.1 录像虽然零 Mod，但地图与平衡补丁句柄（`s2ma + region + sha256`）藏在 MPQ 的 `.backup` 区块内，裸解码报 missing map。

### 🔧 落地的解法
- 统一持久化 ByteNAS 存储根 `SC_RL_STORAGE`（默认 `<repo>/data`），彻底告别 `/opt` 丢失。
- 切换数据源为暴雪官方零 Mod 大包 `3.16.1-Pack_1-fix.zip`，并在 `scripts/prepare_dataset.py` 实现 32 核 MPQ 扫描 + `.s2ma` Classic Depot CDN 并发自动缓存器，软链到所有隔离 SC2 版本的 `Battle.net/Cache`。
- 完成全架构 10 项核心单测（KV-Cache 步进等价、种族 Mask 防跨族泄露、单族无损裁剪、8×H100 DDP + 飞书卡片闭环）。

### 📊 训练与实测效果
- **Train Loss**: Smoke 验证跑通
- **Val Loss**: —（架构与数据管线阶段）
- **独立盲测**: —
- **真机 SC2 实测**: Tiny 5.99M 单核 CPU FP32 实测 18.42 ms（INT8 目标 ~9.5 ms < 45 ms 红线）
- **吞吐 / MoE 健康度**: 8×H100 DDP 峰值 13,931 steps/s | 解码成功率跃升至 99.87%（0 missing_map） ｜ `H = 0.99`

> 💡 **核心沉淀**: 星际 RL 的第一道门槛不是模型，而是干净、可复现、高成功率的录像解码与持久化数据基座。

---

## v2 · sl_allrace_v2 · 378 轨首次全三族实训

- **阶段 / 状态**: `Phase 1 · SL 首训` · **已迭代 · 暴露过拟合与 OOM** · 日期 `2026-12-18 ~ 12-20` · Commit `v2.0`
- **数据规模**: 378 轨（537,362 步 / 3.19 GB，Z=153 / T=100 / P=125）
- **核心配置**: `8×H100 DDP | global_batch=128 | lr=4e-4 | dropout=0.0 | wd=0.01 | val_ratio=0.0 (无验证集)`
- **一句话总结**: 跑通首次全三族真实录像 SL 训练，但也迅速暴露了「小样本背题过拟合」和「扩量至 3,000 盘时 1.25 TB 内存 OOM」两大瓶颈。

### 🔴 发现的问题
- 【严重背题过拟合】仅 378 轨且无留出验证集，Train Loss 在 step 8,450 即被背到 `0.2172`（`acc_action_type=97.73%`），无法区分泛化与死记硬背。
- 【扩量即 OOM SIGKILL (-9)】尝试扩容至 3,000 盘（56.47 GB LZ4 分片）时，全量解压为 NumPy 膨胀 22× 达 **1.25 TB**，直接打爆主机内存导致 Rank 0 被 OOM Kill。
- 【10 分钟 NCCL 超时】Rank 0 串行加载并重复遍历数据，导致 Ranks 1–7 在 barrier 等待超 10 分钟触发 NCCL watchdog 报错。

### 🔧 落地的解法
- 改造 `data/shard_dataset.py` 的 `InRAMShardDataset`：引入 **T=64 Chunk 级 LZ4 内存常驻压缩**，将 1.25 TB 压至 ~60 GB（仅 ~7.5 GB/卡），DataLoader 6 线程在线解压单块仅 ~2.5 ms。
- 实现 **8 线程并行读取 + Rank 0 单次遍历同产 90% Train / 10% Held-out Val**，消除 10 分钟 NCCL 等待。
- 强制接入 Episode 级 90/10 零泄露留出验证集与 `best.pt`（Val 最优自动保存）。

### 📊 训练与实测效果
- **Train Loss**: 0.2172 (@step 8,450，严重背题)
- **Val Loss**: 未开启（成为 v3 必改项）
- **独立盲测**: —
- **真机 SC2 实测**: 未实测（过拟合模型无实战泛化价值）
- **吞吐 / MoE 健康度**: 12,941 steps/s（8×H100） ｜ `H = 0.99`

> 💡 **核心沉淀**: 绝不能在没有 Episode 级留出验证集的情况下看 Train Loss 自我陶醉；大规模星际录像必须在 RAM 中保持 Chunk 级 LZ4 压缩态。

---

## v3 · sl_allrace_v3_blizz316 · 3,000 盘官方大包 + 90/10 留出验证

- **阶段 / 状态**: `Phase 1 · SL 扩容` · **已迭代 · 确立盲测基线** · 日期 `2026-12-20 ~ 12-21` · Commit `v3.0`
- **数据规模**: 3,000 盘 → 5,992 双视角轨（8,324,922 步 / 56.47 GB，Z=2,138 / T=2,361 / P=1,493）
- **核心配置**: `8×H100 DDP | global_batch=128 | max_steps=30,000 | lr=4e-4 | dropout=0.0 | wd=0.01 | val_ratio=0.1`
- **一句话总结**: 首次在 3,000 盘暴雪 3.16.1 官方大包上跑满 30k 步并拿到留出验证曲线，确立了首个可量化盲测基线，同时精准暴露出「零正则 6k 步后剧烈过拟合」。

### 🔴 发现的问题
- 【6k 步后 Val Loss 断崖式过拟合】由于 `dropout=0.0`、`wd=0.01` 且 3,000 盘反复刷多 Epoch，Val Loss 在 step 6,250 触底 `5.7195` 后一路反弹暴涨至 `22.6344`（@step 29,750）。
- 【训练收尾卡死不退出】跑满 30k 步打印 `Exiting...` 后卡死在 `_MultiProcessingDataLoaderIter.__del__()` / `pin_memory_thread.join()` / NCCL 清理死锁。
- 【缺乏绝对公平同卷盲测】不同版本各自验证集切分不一致，亟需一套独立于训练集之外的“统一零泄露闭卷考试”。

### 🔧 落地的解法
- 数据量直接 **4× 扩容至 12,000 盘（~24,000 轨 / 3,300 万步 / 225 GB `/dev/shm`）**，并在 v4 全面引入 `dropout=0.1` + `weight_decay=0.05` + `lr=3e-4` 强正则化。
- 在 `algos/sl_train.py` 结束前执行 `dist.barrier()` + `SIGKILL` 清理 DataLoader 子进程 + `os._exit(0)` 彻底解决退出挂死。
- 新建 `scripts/blind_test_sl.py`：跳开前 12,000 盘，抽取全新未见 **584 场录像（806,216 步）**，在 `model.eval()`（Dropout=OFF）下跑 204,800 帧绝对公平同卷盲测 + 提取 6 段 24 帧可播放战场案例。

### 📊 训练与实测效果
- **Train Loss**: 持续下降至过拟合区
- **Val Loss**: Best = 5.7195 (@step 6,250) → 末期恶化至 22.6344
- **独立盲测**: v3_best (@6k): Masked BC = 4.3546 | Top-1 = 81.14% | Non-NOOP Top-1 = 60.02% | PPL = 1.65
- **真机 SC2 实测**: —（未直接用于 RL）
- **吞吐 / MoE 健康度**: ~6,200 steps/s（8×H100） ｜ `H = 0.99`

> 💡 **核心沉淀**: 35.5M Transformer 在 3,000 盘无 Dropout 下 6k 步就会背完训练集；必须同步靠「4× 数据扩容 + Dropout/WD 正则 + 独立同卷盲测」把关。

---

## v4 · sl_allrace_v4_12k_reg · 12,000 盘 ×4 扩容 + 正则化

- **阶段 / 状态**: `Phase 1 · SL 盲测冠军（后查出 Sim2Real 泄露）` · **已迭代 · 抓出 Sim2Real 根本缺陷** · 日期 `2026-12-21 ~ 12-22` · Commit `v3.0–v4.0`
- **数据规模**: 12,000 盘 → ~24,000 双视角轨（~3,300 万步 / 225 GB `/dev/shm`）
- **核心配置**: `8×H100 DDP | global_batch=128 | max_steps=30,000 | lr=3e-4 | dropout=0.1 | wd=0.05 | val_ratio=0.1`
- **一句话总结**: 离线盲测全面碾压 v3（Non-NOOP 准确率暴涨 +11.24% 达 71.26%），但在推上真机 SC2 4.10 时暴露出全项目最具价值的核心发现——「双重因果泄露导致真机 0.0% 挂机」！

### 🔴 发现的问题
- 【离线 71.3% → 真机 0.0% 挂机（双重因果泄露）】上真机 SC2 4.10 后，模型在 `legal=21` 时仍输出 `P(NO-OP)=1.000`，整局原地挂机 12 农民、0 兵、余矿 2,071。6 行消融一锤定音：① 回放独有的鼠标选中标志 `entities[...,12]=u.is_selected` 在真机 Raw API 永远为 0（仅清零此项 `cmd_top1` 从 `65.9% → 18.1%`）；② 回放解码 `step(8)→observe()` 把动作执行后的状态 `obs_{t+1}` 与动作 `act_t` 绑在同一帧（清零 `len(u.orders)` `cmd_top1` 跌至 `26.1%`，三项全清跌至 `8.0%`！）。
- 【NO-OP 帧污染未掩码 Val Loss】~62% 的 NO-OP 帧仍在计算 `selected_units / target_unit / target_xy` 损失，导致 Unmasked Val Loss 在 9.75k 后微翘（`6.1655 → 6.8135`），误判了 `v4_best` 与 `v4_latest`（实际 Masked BC 在 30k 才最优）。

### 🔧 落地的解法
- 零重解 12,000 盘录像！在 `data/shard_dataset.py` 实现 `align_episode_causal()` 在线 **1 帧严格因果对齐（`obs[t] → act[t+1]` + 精确重写 `scalar[:,11] = act[t]/564.0`）**。
- 源头 + 加载端双重永久清零 `entities[...,12]`（`is_selected=0`），并引入 `last_action_dropout=0.5` 破除因果混淆。
- 在 `common/models/action_heads.py` 内置 NO-OP（`action_type==0`）参数头自动门控，统一 SL 训练、Val 验证与 RL 的损失口径。
- 新增 `scripts/eval_sl_live.py` 真机裸测 + `--parity-shard-dir` 逐通道 Sim2Real 分布审计工具。

### 📊 训练与实测效果
- **Train Loss**: 稳定收敛，零过拟合暴涨
- **Val Loss**: Unmasked Best = 6.1655 (@9.95k) → 6.8135 (@30k)（受 NO-OP 污染）
- **独立盲测**: v4_latest (@30k) 全面胜出: Masked BC = 4.0672 | Top-1 = 85.68% | Non-NOOP Top-1 = 71.26% (+11.24% vs v3!) | PPL = 1.45
- **真机 SC2 实测**: ❌ 真机 SC2 4.10 cmd_rate = 0.0%（因双重因果泄露触发 100% NO-OP 陷阱）
- **吞吐 / MoE 健康度**: 6,095 steps/s（8×H100） ｜ `H = 1.00（8 专家完美均衡）`

> 💡 **核心沉淀**: 离线盲测分数高不等于真机能打！任何行为克隆（BC）模型在进入 RL 前，必须通过「严格因果对齐 + 真机特征分布逐通道审计 + 实时引擎裸测」三道铁律。

---

## RL-v1 · rl_smoke_sc2 & rl_selfplay_v1_from_v4 · 48 路真机 Self-Play 闭环排雷

- **阶段 / 状态**: `Phase 2 · RL 工程破冰` · **已完成 · 84 进程闭环打通（待 v5 接棒）** · 日期 `2026-12-22` · Commit `ec9a2f1 → 29b8196`
- **数据规模**: 零离线数据 · 48 路在线实时 SC2 4.10 Rollout（36 路真 1v1 LAN Self-Play + 12 路 Built-in AI = 84 个 SC2_x64 进程）
- **核心配置**: `V-Trace + UPGO + KL-to-SL (kl_coef=0.08, log_ratio∈[-4,4]) | AlphaStar 3 阶段热启动 (Critic 80u → Actor 2e-5 → Router 300u) | GPU0∥GPU1 并发推理`
- **一句话总结**: 把 84 个真无头 SC2 4.10 进程并发 Self-Play 闭环彻底跑通，连排 5 个致命并发/稳定性/性能坑，并借助早期监控及时止损抓出了 v4 的 Sim2Real 泄露。

### 🔴 发现的问题
- 【spawn 子进程 `pysc2` 报错】`UnparsedFlagAccessError: --sc2_run_config` + 无效 `port=` 参数。
- 【烟测 3 步 KL 核爆（0.55 → 6.92 → 20.58）】随机初始化 Critic 梯度直冲共享主干 + `lr=1e-4` 过猛 + 6 头联合 log_ratio 截断过宽（[-20, 20]）。
- 【48 路并发 LAN 端口踩踏】36 路 Self-Play 调用 `portpicker` 撞进 Linux 临时端口段，引发 `Client unable to join a hosted game.` 与握手超时。
- 【C++ 可用技能查询 & 同步采样慢】每步查 100–256 个单位阻塞引擎；float32 IPC + 2 核亲和力死绑 + GPU0/GPU1 串行推理拖慢至 ~40 sps。
- 【及时止损】Update 10 时通过 `episodes.jsonl` 发现 `v4_latest` 真机 0.0% 挂机，立即停跑避免白烧算力。

### 🔧 落地的解法
- 注入 `_ensure_absl_flags_parsed()`，分配严格互不重叠的非临时端口块（`16000 + wid*10`）+ Host 50ms 先行建房 + `_safe_reset()` 4 次自动换端口自愈。
- 实现 AlphaStar 三阶段热启动（Phase A u1–80 冻 Actor 仅训 Critic `3e-4`；Phase B u81–280 线性热身 `0→2e-5`；Phase C u301+ `0.1×` 解冻 Router）+ KL 截断 `[-4, 4]`。
- 代表单位按 `(unit_type, completed)` 分组查询技能并广播，SC2 C++ 查询提速 **5×–15×**。
- 落地 3 项零精度损失提速：`float16` IPC 减半传输、解除 2 核亲和力释放 188 核自由调度、`ThreadPoolExecutor` 实现 GPU0（主将）∥ GPU1（PFSP 对手池）并发推理。

### 📊 训练与实测效果
- **Train Loss**: Phase A loss = val_loss = 0.0012（Actor 纹丝不动）
- **Val Loss**: Critic EV: 0.70 (u1) → 0.89 (u10)
- **独立盲测**: —（在线对抗）
- **真机 SC2 实测**: 84 进程一次性握手成功，KL 稳锁 0.6359~0.7510；暴露 v4 挂机后主动止损，整套 RL 引擎已就绪等 v5 权重接入！
- **吞吐 / MoE 健康度**: 优化前 ~37–43 sps（含 3 项零损提速待 v5 接棒实测） ｜ `H = 0.86（Phase A 冻结 Router）`

> 💡 **核心沉淀**: Phase 2 RL 必须在 Phase A 先冻住 Actor 训准 Critic，并用早期实时战报（`episodes.jsonl`）验证 SL 起点真能打架再放量长训。

---

## v5 · sl_allrace_v5_causal · 严格因果对齐零泄露 SL（Sim2Real 破冰基线 ✅）

- **阶段 / 状态**: `Phase 1 · Sim2Real 破冰基线` · **已完成 · 30k 收官（已被 v6 超越）** · 日期 `2026-12-22 ~ 12-23 03:02` · Commit `b94d6f7 → af2e134`
- **数据规模**: 现成 12,000 盘（~24,000 轨 / 3,300 万步，零重解，在线 1 帧严格因果对齐）
- **核心配置**: `8×H100 DDP | global_batch=128 | 30,000 步全完赛 | lr=3e-4→3e-5 | dropout=0.1 | wd=0.05 | causal_align=True | zero_is_selected=True | last_action_dropout=0.5 | 零规则补丁纯端到端`
- **一句话总结**: 彻底根治 v4 双重因果泄露！全量跑满 30,000 步于 03:02 干净收官（Val=6.8128 @20k 锁存最优），零规则补丁纯端到端真机打出「人族 4 基地 4 星轨下矿骡 37 农杀 525」与「虫族 3 基地 3 女王」的完整运营循环！

### 🔴 发现的问题
- 【1-bpp 地形通道全黑 + Y 轴倒置】`raw_extractor.py` 仅解包 `bits_per_pixel==8`，导致 `buildable/pathable/creep/alerts` 全 0 且未做垂直翻转对齐，神族缺乏 Pylon 供电圈与建筑占地观测，纯端到端建造落地率仅 `30%–70%`（Z `12/35`、T `12/36`、P `6/16`，神族 0 折跃门）。
- 【64×64 空间量化过粗 + Fine 头无高频直连】1 像素 = `3.125×3.125` 格（大于兵营），且 4×4 Fine 头仅从 6 层全局注意后的粗 token 解码，缺乏原始像素 Skip Connection。
- 【假目标标签污染导致 `target_unit` 唯一过拟合】非目标单位指令（如 `TrainSCV` / `AttackMove`）把 `target_unit` 填默认 `0`、`target_xy` 填左上角 `(0,0)` 且用宽泛的 `has_cmd` 强行监督，导致 `target_unit` 成为 10k→30k 唯一反弹的头（`0.636 → 0.751`）。
- 【`ability_id % 166` 与 `unit_type % 32` 哈希碰撞】200+ 单位挤进 32 桶（每桶撞 6–7 种不同单位，含累计侦察记忆 `seen_enemy_types`），不同技能撞桶污染 `action_type` 预测与真机翻译。
- 【`selected_units` 独占 60% 总 Loss（`4.080 / 6.813`）】实体按随机 `u.tag` 排序、标签按无序 `unit_tags` 填入，16 步自回归指针被迫猜测无意义的 $K!$ 排列顺序。
- 【纯绝对坐标泛化受限 + 20k 步确认 12k 盘纯 SL 饱和】`Fourier2DPosEncoder` 对出生点位置强绑定；Val Loss 在 20k 触底 `6.8128` 后微翘至 `6.8937`（@30k），决定先升级 v6 再进 Phase 2 RL。

### 🔧 落地的解法
- 上线严格 1 帧因果对齐 + `is_selected=0` + `last_action_dropout=0.5` + NO-OP 参数头自动门控，零重解直接复用 225 GB 分片跑满 30,000 步。
- 全程启用 `cuda:7` 旁路录影机 `scrl_rec`（归档 6k / 11.5k / 16.5k / 20k / 30k 原生 `.SC2Replay` + 2D JSON），并在 30k 完赛后对 `best.pt (@20k)` 与 `latest.pt (@30k)` 完成纯端到端（零规则吸附补丁）三族真机对照验收。
- 确认 Phase 2 RL 双检查点启动方案：Main Actor 热启动自 `latest.pt (@30k)`（人族 4 矿 MULE + 神族水晶气矿 + 更高 EPM），冻结 KL 锚点锁死 `best.pt (@20k)`（最低 Val `6.8128` + 虫族 3 矿 3 女王），AI 自动升阶梯子从 Easy (`d=2`) 起步。

### 📊 训练与实测效果
- **Train Loss**: 末段 3.39–4.39（step 30k = 4.3859），ActionTop1 55.0%–58.8%，PPL 2.4–2.5
- **Val Loss**: 9.0142 (0.5k) → 8.2913 (1k) → 6.9528 (11.5k) → 6.8488 (16.5k) → 6.8128 ★ (20k best.pt) → 6.8937 (30k latest.pt)
- **独立盲测**: Sim2Real 特征审计 100% 对齐（is_selected 0.0000 vs 0.0000，orders 0.0110 vs 0.0103）
- **真机 SC2 实测**: 20k best.pt：虫族 3基地/3女王/血池/6狗 (accept=89%, build=12/35)，人族 2兵营/6枪兵/杀200 (accept=98%, build=7/10)；30k latest.pt：人族 4基地/4星轨/矿骡MULE/37农/11枪兵/杀525/EPM 73 (accept=93%, build=12/36)，神族 18农/2水晶/气矿 (accept=95%, build=6/16)
- **吞吐 / MoE 健康度**: 6,156–6,238 steps/s（8×H100 满载，VRAM 54.69 GB ×8，零故障完赛） ｜ `H = 0.99（8 专家全程均衡激活）`

> 💡 **核心沉淀**: 从 v4 的真机 0% 挂机到 v5 纯端到端打出 4 星轨矿骡与 3 基地 3 女王，证明了「严格因果对齐 + 零规则补丁真实观测」的巨大价值——SL 已经把“造农民、开多矿、升科技、出兵防守”全部打牢，接下来交给 Phase 2 Self-Play 学会“进攻与赢下比赛”！

### 💬 持续讨论与待更新项
- 【下一阶段】正式启动 Phase 2 48 路真机 Self-Play RL（`rl_selfplay_v2_from_v5`），观察 `Easy → Medium → Hard` 通关速度、神族是否能在 RL 胜负信号下自主突破折跃门落地率。
- 【长期基准】保留本次 `accept=89–98% / build=30–70%` 作为 v5 `64×64` 坐标头的真实基线，待后续 v6（`128×128 + 1-bpp 地形 + 2D RoPE`）上线后做同口径对照。

---

## v5.1 · 纯端到端零补丁原则 · 真实拒单观测与原子续训加固

- **阶段 / 状态**: `观测与运维加固 · 已推送` · **已推送 main · 纯端到端无补丁** · 日期 `2026-12-22 ~ 12-23` · Commit `v5.1`
- **数据规模**: 无需重训 · 100% 透传 v5_causal 原生模型决策
- **核心配置**: `零规则吸附补丁 + 零额外 RPC ActionResult 接受率/建造落地率审计 + 原子落盘 + 500 步续训平滑 LR 重热身 + SL_RESUME=auto 防误覆盖`
- **一句话总结**: 明确拒绝建筑/气矿吸附等功能性规则补丁，坚守 100% 纯端到端学习原则；只保留零额外开销的 SC2 引擎拒单观测、原子写盘、续训平滑保护与脚本 Bug 修复。

### 🔴 发现的问题
- 【拒绝规则补丁】曾短暂尝试 ±4 格建筑吸附与气矿吸附，但团队明确共识：功能性启发式补丁会掩盖模型真实能力短板，违背纯端到端 RL 初心，立即彻底移除！
- 【盲人摸象不知真实拒单率】`ctrl.act()` 返回的 `ResponseAction.result` 被直接丢弃，日志只统计了“发出数”而不知引擎“接受数”。
- 【非原子写盘 + 续训 LR 阶跃 + 重复读盘 + 双 0】直接写 `best.pt` 存在旁路读半写风险；续训存在 AdamW 学习率跳变；`eval_sl_live` 每 2 分钟重复加载 420 MB；`launch_8xh100.sh status` 打印双 `0`。

### 🔧 落地的解法
- 彻底移除建筑坐标吸附、气矿目标吸附与单农民覆盖补丁，100% 原样透传神经网络输出的选兵、目标与 `(wx, wy)` 坐标。
- 零额外 RPC 读取 `ResponseAction.result` 统计真实 `cmd_accept_rate` 与 `build_accepted/build_attempts`；`eval_sl_live.py` 新增 `--race` 单族快测与 `st_mtime_ns` 缓存。
- `sl_train.py` 改用 `.tmp → os.replace()` 原子保存 + 新增 500 步续训平滑 LR 重热身；`launch_8xh100.sh v5.1` 修复双 `0` 并支持 `SL_RESUME=auto` 缺文件强保护。

### 📊 训练与实测效果
- **Train Loss**: 零重训热更新（不打断在训 `scrl_sl_v5`）
- **Val Loss**: 完整保留 `v5_causal` 权重与 `best_val_loss`
- **独立盲测**: 本地全量 12/12 单元测试通过（验证原生动作零篡改透传 + ActionResult 统计 + 续训 LR 平滑）
- **真机 SC2 实测**: 节点 `sync` 后可零篡改实测模型真实原生 `accept%` 与 `build=ok/att`
- **吞吐 / MoE 健康度**: 零额外 RPC 开销 ｜ `不变`

> 💡 **核心沉淀**: 宁可坦诚暴露模型在 `64×64` 网格下的真实建造拒单率、留给 RL 和 v6 架构从根源学会，也绝不用规则脚本给模型打补丁自欺欺人！

---

## v6 · sl_allrace_v6_spatial128 · 全栈 A+B+C+D1+E（Val -41.8% · 真机首现神族折跃门）

- **阶段 / 状态**: `Phase 1 · 128² 空间基座（已被 v7 超越）` · **已迭代 · 48k 收官 (BT Elo 595.0)** · 日期 `2026-12-24 ~ 12-30` · Commit `49dbf29`
- **数据规模**: Blizzard 3.16.1 重解 12,000 盘 → 23,990 轨 / 3,324.8 万步（750 分片，334.08 GB，99.96% 解码，Z:8551 T:9325 P:6114）
- **核心配置**: `configs/v6.yaml | 4×A100-80GB B=16×4=64 LR=2.1e-4→2.1e-5 48,000 步 | 128×128×16ch (patch=8) + 8×8 Fine Skip + 1-bpp 地形/供电圈/建筑占地/空余气矿 + 640/320 零碰撞词表 + D1 单调指针 + Hybrid 4H 2D-RoPE / 2H NoPE（纯精确 NLL）`
- **一句话总结**: 4×A100 历时 32.2 小时零故障跑满 48,000 步！Held-out Val 狂降 41.8%（6.8128 → 3.9669 ★ @45.5k），Train-Val 差值收窄至 0.29 几乎零过拟合；纯端到端零规则补丁真机首次打出神族折跃门（9/10=90%）与人族 7 兵营 39 枪兵/重工/科技实验室！

### 🔴 发现的问题
- 【训练期工程排雷】4×A100 节点被宿主残留进程占 7.23 GB/卡且容器总内存 900 GB：降每卡 Batch 20→16（显存稳在 61.67 GB×4）并直读 ByteNAS 334 GB 分片后连续 32.2 小时零告警收官。
- 【P0 空间核弹 #1 · 非正方形地图 `minimap_renders` 错位 ~20 像素 / 29 格！】15 秒+5 秒真机探针实锤：SC2 渲染 `minimap_renders` 按 `max(W,H)` 等比缩放并补黑边（`Acolyte LE 168×200` 有效区仅 `x∈[0,108]`），而 `raw_extractor.py` 对单位/占地/供电圈/target_xy 按 `(x/W, y/H)` 拉伸，导致主基地在 `x=106` 而菌毯/视野/高地画在 `x=88`（错位 18.5 像素！），直接引发建造拒单与虫/神 15 人口冻死！
- 【P0 空间核弹 #2 · `pathable (ch01)` 3.16.1 vs 4.10 黑白 100% 颠倒！】3.16.1 无 `mr.pathable` 回退至 `start_raw.pathing_grid`（`0=可通行, 1=障碍`，基地均值 `0.14`），而 4.10 `mr.pathable` 为 `1=可通行`（基地均值 `0.77`），模型上真机整张通行图 0/1 反转！
- 【P0 核弹 #3 · `TARGET_POINT_OR_UNIT` 矿脉劫持】`v6_best_t10_fixed` 18 局实锤 **1,925 次中立劫持（35.1%）**、**83 次 `Attack/Move` 劫持打矿**、**17 次 `CantTargetInvulnerableUnits`**，直接导致人族 19 枪兵活 20 分钟却终结不了 Easy AI。
- 【P1 其余 4 处根因】① 静态 vs 动态掩码致 `masked_prob_mass = 4.86%`；② `sel_summary / 16.0` 稀释 16× + Fine Head 1×1 视野致 `161` 次 `CantFindPlacementLocation`；③ `break` 丢宏指令 + 跨版本星空加速 `261↔3755` 断层 + `pc.larva_count=0`；④ `Simple64` 畸变 + 建筑查询漏飞行建筑 + `T=0.8` 误压 `action_type` 致 `cmd_rate` 暴跌 5×。

### 🔧 落地的解法
- 【A. 空间视觉 2.0】`np.unpackbits` 全解 1-bpp（`buildable/pathable/creep/alerts` + Y 轴翻转对齐 + `start_raw` 兜底），新增 `building_footprint` / `pylon_power_field` / `open_geyser` 纯观测通道；升级 `128×128`（`patch=8` 仍锁定 256 Token）+ `8×8` Fine Head 局部高频 Skip Connection，并用 `8×1-bit + 8×uint8` 打包至 `144 KB/帧`。
- 【B. 零污染精准门控】新增 `act_has_target_unit` / `act_has_target_xy` 真实 bool 门控，彻底清零假 `0` / `(0,0)` 污染，`target_unit` Val Loss 暴降 85.3%（`0.656→0.0965`）且零过拟合！
- 【C. 零碰撞词表与科技树】`envs/sc2_vocab.py` 320 维无碰撞单位嵌入 + 32 语义类 + 640 槽零碰撞技能分区 + `scalar[112:128]` 16 项关键科技升级标志。
- 【D1. 规范排序 + 单调递增指针】确定性排序 + `idx > prev_idx` 单调掩码将 $K!$ 排列熵归 1，`selected_units` Val Loss 暴降 60.5%（`4.080→1.6107`）！
- 【E. Hybrid 4H 2D RoPE + 2H NoPE】4 头连续 2D RoPE + 2 头 NoPE + 低频边界坐标（15% Dropout）；全头坚持纯无权重精确 NLL。

### 📊 训练与实测效果
- **Train Loss**: 末段 46k–48k 均值 3.6805（step 48k = 3.3910），ActionTop1 54.54%，PPL 2.51（Train-Val 差值仅 0.29！）
- **Val Loss**: 5.9081 (0.5k) → 4.4885 (5k) → 4.2717 (10k) → 4.1417 (16.5k) → 4.0564 (24.5k) → 4.0184 (30k) → 3.9777 (40k) → 3.9669 ★ (45.5k best.pt) → 3.9703 (48k)｜分头: act=0.944, sel=1.611 (-60.5%), tgt_u=0.097 (-85.3%), xy=1.285 (128²)｜分族: Z=4.743, T=3.127, P=3.798
- **独立盲测**: Built-in AI 18并发满局 CT 实测完成：v5_best vs v6_best vs v6_best_t08_fixed vs v6_best_t10_fixed（4组共 144 场 25m 全长对局）
- **真机 SC2 实测**: 修复 Simple64+建筑技能查询+KV重置后（v6_best_t10_fixed, Easy d=2 18局）：建造落地率从 v5 41.0% → v6旧环境 53.0% → 60.4% (282/467)；均农 18.1→25.1（神族 30.8 农 / 人族 29.5 农 19 兵 1.83 矿，均局 19.9m 并首现 25m 平局 1T）；但实锤 83 次 atk_hijack（中性矿劫持占全指令 35.1% + CantTargetInvulnerableUnits=17）与 Z/P cmd_rate 偏低（6.2% / 9.2%）导致 0 胜
- **吞吐 / MoE 健康度**: 1,780 steps/s（4×A100-80GB 满载 32.2h，VRAM 61.67 GB ×4，零中断完赛） ｜ `H = 0.9946（moe_balance_loss = 1.0037，8 专家全程近乎完美均匀）`

> 💡 **核心沉淀**: v6 用 144 场满局离线天梯硬数据证明：① 128²+1-bpp 把建造落地率从 41.0% 推到 60.4%（神族供电报错由 15→2~7，近矿报错由 47→10）；② 对 action_type 降 T=0.8 把 cmd_rate 压垮 5×（11.8%→2.3%），但对坐标头降温让神族建造飙至 80%——实锤必须拆分 --temperature / --arg-temperature；③ 83 次 atk_hijack + 17 次攻击无敌晶体矿 100% 实锤 P0 矿脉劫持！

### 💬 持续讨论与待更新项
- 【全部根因已 100% 破案并合入 v7 ✅】已通过 15 秒+5 秒探针彻底实锤「非方图黑边错位 ~20px」「3.16.1 pathable 0/1 反相」「3.16.1 原生 RequestQuery 25/25 支持 (0.38s)」「larva=0」与「83 次矿脉劫持」，全部修复已合入统一 v7 代码底座！

---

## v7 · sl_allrace_v7 · 全栈 Sim2Real 对齐 + 原生动态掩码 + <NO_UNIT>（BT Elo 949.2 ★ · 三族首破 Easy/Medium 🏆）

- **阶段 / 状态**: `Phase 1 · 现役 SL 冠军 🏆` · **🏆 48k 收官 · BT Elo 949.2 ★** · 日期 `2026-12-30 ~ 2027-01-02` · Commit `f8c99de → 306cf1f`
- **数据规模**: Blizzard 3.16.1 严筛 MMR≥4200 重解 11,386 盘 → 22,768 轨 / 3,156.8 万步（712 分片，316.65 GB，99.98% 解码，Z:8192 T:8875 P:5701，CMD_RATE=36.9%，80B/帧原生动态掩码）
- **核心配置**: `configs/v7.yaml (35.75M / 30.00M active) | 4×A100-80GB B=16×4=64 LR=2.1e-4→2.1e-5 48,000 步 WINNER_WEIGHT=1.2 | 非方图裁边 128² + pathable 自动极性 + 暴雪原生 RequestQuery 掩码 + <NO_UNIT> + sel_summary/n_picked + GRU sel_hidden + 10×10 Fine Conv + 306cf1f 双向溢出零重训修复`
- **一句话总结**: 4×A100 历时 35.3 小时零故障跑满 48,000 步（40.5k best.pt Val=3.9129 ★，48k 仅 3.9239 零过拟合）；通过 306cf1f 零重训根治 Protoss idx=627 双向溢出，在 72 场纯端到端零补丁 25 分钟满局天梯赛中实现历史性破冰：BT Elo 从 v6 的 595.0 暴涨 +354 分至 949.2 ★，三族全破 0 胜，Easy 达 50% 不败（2W/9L/7T）、首破 Medium（1W/15L/2T），并归档 6 盘真机胜局（含 9.2m 46 枪兵速推、20.4m 72 狗转 16 飞龙、17.0m 死神坦克破 Medium）！

### 🔴 发现的问题
- 【训练中实机惊魂 · Protoss 4/4 局刷屏 `move=1,149~1,192`（`fb=33~42%`, `cmd=99.5%`, `masked_p=55~69%`）】真机探针与 5 秒 CPU 前向审计一锤定音：动态掩码下稀有溢出槽 `idx=627`（神族 `[624..639]`）正漂移至原始 logit **`+11.01`**（远超 `NO-OP = +4.57`；而 4.10 独占技能 `895/3751/3765/3739` 仅 `-0.76~+0.66`，劫持率 `<1.61%`）；SC2 4.10 又把显式 `16/17/18` (`Move/Patrol/Hold`) 的 `remaps_to` 指向 `3794/3795/3793`，直接哈希进神族溢出槽 `625/626/627`，开局第 0 帧即把 `mask[627]` 点亮锁死 99.8% Softmax！同时发现全局 **637(Z) / 636(T) / 659(P)** 条反向 `overflow → explicit` 泄漏。
- 【5 盘三族实机按精确 `ability_id` 法医闭环 · 证伪 3 个误判，100% 锁定 5 大真实死因】补跑 3 盘全长法医局 + 2 盘神族精确 `ability_id` 探针（`PvP FractureLE` / `PvT MechDepotLE`）彻底证伪 3 个误判：① 气矿 256 截断（实测 `0.0%–0.2%`）；② 4.10 动态 `buildable/pathable` 漂移（重合 `98.1%–98.7%`）；③ **神族不会变折跃门/不会折跃**（实测 `MechDepotLE` 6m 变出 6 折跃门，`TrainWarp Stalker=16/19(84.2%)`, `Zealot=14/16(87.5%)`, `Adept=7/7(100%)`, `Pylon=18/19(94.7%)`, `Gateway=10/14(71.4%)`, `ChronoBoost=8/8(100%)`, 双棱镜空投！）。同时 100% 锁定 5 大真死因：**① [头号杀手] 5×5 主基地选址/降落断崖崩盘**：普通建筑已达 `71%–95%`，唯独 5×5 基地全崩——神族 `Build Nexus(880)=4/47 (8.5%!)`（25 次贴矿+18 次无位）、虫族 `ZergBuild=14/76 (18.4%!)`（57/62 次贴矿）、人族 `OrbitalCommandLand=2/17 (11.8%!)`，精确数学证明系 `xy_fine_conv` 半径仅 `2px (~2.8格)` 看不到 `4.3px (6格)` 外矿线；**② [纯 SL 曝光偏差单点雪崩]**：人族把两座星轨全飞上天降不下来（`SCVHarvest CantFindDropOff=12` 水晶归零白给）；神族 `FractureLE` 4 座兵营但 `Build CyberCore(894)=0/2` 进 100% OOD 死局（握 2,950 矿只造 1 狂热者）；**③ [`Smart` 刷屏挤占产能]**：`MechDepotLE` 6 折跃门握 1,980 矿 22.6m 仅折跃 37 兵（1.6 兵/分），同期 `Smart(1)` 狂按 960 次；**④ [陌生图盲人导航+22.8s 短记忆]**：见过的 3.16.1 图 `MechDepotLE` 表现远强于陌生 4.10 图，缺 `start_locations` + 丢 `explored` 迷雾 + 22.8s 短窗直接制造 38.9% 25m 平局；**⑤ [2 处真实微噪]**：4.10 独占槽 `ShieldBattery(895)=7/12` + `Effect Restore(3765)=0/9`（浪费 700 矿），`NotSupported=61` 破案为 `Build Assimilator(882)`/`Harvest Return Probe(299)` 偶发错指实体。

### 🔧 落地的解法
- 【全栈 v7 底座落地 (`f8c99de`)】① 非方图 `arr[:h_px, :w_px]` 裁边 + `start_raw.pathing_grid` 自动极性自检 + `larva=max(pc,raw)`；② `target_unit` 可学习 `<NO_UNIT/USE_POINT>` 全非空指令统一监督，实战将 `atk_hijack` 从 v6 的 **83 次暴降 97.6% 至 2 次**；③ `sel_summary/n_picked` + GRU `sel_hidden` + `10×10 Fine Depthwise Conv`；④ `prepare_dataset.py --query-abilities` 80B/帧原生动态掩码 + 优先级主指令 + 跨版本技能别名 + 严筛 `MMR≥4200` + `WINNER_WEIGHT=1.2`。
- 【零重训起死回生 · 双向溢出根治 (`306cf1f`)】在 `envs/sc2_vocab.py` 新增 `is_overflow_action_id_v6()` 与 SC2 4.10 Move 别名（`3793:18, 3794:16, 3795:17`）；在 `envs/raw_extractor.py` 实现 `_resolve_mapped_action_ids()` 同时拦断 `explicit→overflow` 与 `overflow→explicit` 双向泄漏（训练+实机统一门控）；新增全三族单测 `test_v7_overflow_leak_elimination_all_races`（17/17 PASS）。零重训实机立竿见影：Protoss `move 1,192→1`、`fb 42%→0%`、`atk_hijack=0`，7 分钟双基地 21 农 6 水晶 + BG + BF + 光炮（建造 `31/50=62%`）！
- 【72 场离线满局天梯 + 5 盘按精确 `ability_id` 法医完全闭环】全部猜想已 100% 证伪或实锤，正式确立「v8 纯端到端架构根治死因 #1/#4/#5 + Phase 2 RL 胜负闭环根治死因 #2/#3 + Gate 0–3 30 分钟死门禁」的终局优化总方案！

### 📊 训练与实测效果
- **Train Loss**: 末段 46k–48k 均值 3.6551（40.5k 附近均值 3.7885，Train-Val Gap 仅 0.12），ActionTop1 53.68%，PPL 2.56
- **Val Loss**: 5.8142 (0.5k) → 4.3848 (5k) → 4.1729 (10k) → 4.0453 (17k) → 3.9696 (25.5k) → 3.9238 (37k) → 3.9129 ★ (40.5k best.pt) → 3.9239 (48k 零过拟合!)｜分头: act=0.9873, sel=1.4888 ★ (-7.6% vs v6!), tgt_u=0.1918 (100% <NO_UNIT>), xy=1.2143 ★ (-5.5% vs v6!)｜64-batch 分族: Z=4.5787, T=3.8758, P=3.1486（注：eval_batches=64 且 cmd_rate=36.9% 比 v6 29.1% 高 +27%，口径不可粗暴直减）
- **独立盲测**: 72 场满局天梯：v7_best BT Elo=934.0 | v7_best_a08 BT Elo=949.2 ★（+354 vs v6）｜5 盘精确 ability_id 法医闭环：Pylon 94.7% / TrainWarp 84–100% / Gateway 71.4%，唯独 5×5 主基地崩盘（Nexus 8.5% / Hatchery 18.4% / OrbitalLand 11.8%）
- **真机 SC2 实测**: v7_best_a08：Easy 2W/9L/7T (11.1% W / 50% 不败, EPM=54.2, bld=56.8%, wk=49.5, army=34.6, kill=5,732, atk_hij=2)；Medium 1W/15L/2T (5.6% W)；三族全获首胜，5 大实锤死因 100% 闭环，零未解猜想
- **吞吐 / MoE 健康度**: 1,787.5 steps/s 中位（4×A100-80GB 满载 35.29h，VRAM 62.32 GB ×4，零 OOM 零中断） ｜ `H = 0.9761（moe_balance_loss = 1.034，8 专家全程稳定，100% 纯端到端零规则补丁）`

> 💡 **核心沉淀**: 5 盘精确 ability_id 法医闭环堪称神来之笔：彻底推翻「神族不会折跃」误判（实测折跃 84%–100%、Pylon 94.7%！），用铁证把 v7 全盘输赢归结为 5 条零猜想死因，并精确划清了「v8 架构解决 #1/#4/#5，Phase 2 RL 解决 #2/#3」的终极分工！

### 💬 持续讨论与待更新项
- 【已 100% 闭环 · 立即启动终局优化方案】所有猜想均已实证完毕，按下方 v8 + Gate 0–3 + Phase 2 RL 置顶总方案直接推进 Stage 0（Gate 0–3 工具链）→ Stage 1（v8 代码 + 30 分钟 Gate 1 单族消融把 5×5 基地落地率从 8.5%–18% 拉到 70%+）→ Stage 2（全量 v8 + 无缝切 Phase 2 RL）！

---

## v8 → RL · 📌 置顶终局优化方案 · Gate 0–3（30m 闭环）→ v8（根治 #1/#4/#5）→ Phase 2 RL（根治 #2/#3）

- **阶段 / 状态**: `终局优化总方案 · 已定案待动工 🚀` · **📌 已定案 · 零猜想精准分工** · 日期 `2027-01-02 ~` · Commit `v8.0-plan`
- **数据规模**: Gate 1 先用 1,000 盘单族快跑（~8m 解包 / 15m 训 4k 步 / 5m 4.10 真机）验明正身；全量阶段采用 20ch 位打包（160 KB/帧，仅增 +11% 体积）+ 连续 Episode Chunk T-BPTT
- **核心配置**: `Stage 0: Gate 0 (30s 双引擎契约) + Gate 1 (30m 单族快跑台) + Gate 2 (watch-record 自动熔断) + Gate 3 (精确 ability_id + 胜负平各存盘) | Stage 1 (v8 根治 #1/#4/#5): spatial 20ch (mineral_footprint / explored_fog / start_locations / enemy_snapshot) + 20x20 空洞 Fine Conv (RF 半径 6px > 4.3px) + Entity-to-Spatial Scatter + 跨窗 2L 持久 GRU + K=64 + abs_pos_dropout=0.40 + action_type logit z-loss (1e-4) | Stage 2 (Phase 2 RL 根治 #2/#3): v8 底座无缝进 4.10 Easy->Med->Hard->Self-Play 消除 Smart 刷屏/起飞自杀/CyberCore OOD 死局`
- **一句话总结**: 5 盘精确 ability_id 法医闭环后，我们彻底告别盲猜：精准划定「v8 纯端到端架构只打穿 3 块硬骨头（5×5 基地 2px 盲区、陌生图盲搜与 22.8s 短记忆、词表溢出与 4.10 槽微噪），Phase 2 RL 专治 2 块 SL 天生顽疾（曝光偏差单点雪崩、Smart 刷屏挤占暴兵产能）」，全程由 30 分钟 Gate 0–3 死门禁护航！

### 🔴 发现的问题
- 【明确属于 v8 架构/观测必改的 3 块硬骨头（不修它们进 RL 事倍功半）】① **死因 #1**：5×5 主基地选址/降落全崩（`Nexus 8.5%` / `Hatchery 18.4%` / `OrbitalLand 11.8%`），源于 `xy_fine_conv` 半径仅 `2px` 看不到 `4.3px` 外矿线；② **死因 #4**：陌生图无 `start_locations` + 丢 `explored` 迷雾 + `22.8s` 金鱼记忆致 38.9% 平局与跨图退化；③ **死因 #5**：4.10 独占槽 `ShieldBattery/Restore` 微噪与稀有槽漂移风险。
- 【明确属于 Phase 2 RL 专治的 2 块 SL 顽疾（绝不硬逼纯 SL 干 RL 的活）】④ **死因 #2**：纯 BC 曝光偏差单点雪崩（双星轨浮空降不下致经济归零、`CyberCore 0/2` 后 4 兵营握 2,950 矿只造 1 狂热者）；⑤ **死因 #3**：`Smart` 点击刷屏（960 次 vs 37 折跃兵）挤占产能，纯 BC 无「花钱暴兵+终结比赛」奖励信号。

### 🔧 落地的解法
- 【Stage 0 · 30 分钟 4 道死门禁先行（1 天内写死，永远消灭 3 天试错）】① **Gate 0（`scripts/gate0_engine_contract.py` · 30s）**：真跑 3.16.1 + 4.10，断言 `W<H/W>H` 空间误差 `<1px`、20 通道分布/极性 100% 对齐、0 溢出泄漏；② **Gate 1（`scripts/launch_8xh100.sh gate1` · 30m）**：1,000 盘单族快解+4k 步快训+6 盘 4.10 实测，**第一硬指标：`Build_Nexus/Hatchery/OrbitalLand` 落地率从 `8.5%–18%` 跃升至 `≥ 70%`**；③ **Gate 2（`eval_sl_live.py` 熔断）**：单族异常自动飞书 `ALERT`；④ **Gate 3（升级 `eval_ai_ladder.py` + `sc2_worker_pool.py`）**：按精确 `ability_id/friendly_name` 拆成功/拒单率、拆 `0–10m/10–25m`、胜/负/平各必存 1 盘录像。
- 【Stage 1 · v8 纯端到端 3 大硬核升级（100% 零规则补丁）】① **根治死因 #1（5×5 主基地）**：`spatial_channels: 16→20` 新增纯引擎 `mineral_footprint`（`MINERAL_UNIT_IDS or mineral_contents>0` 真实几何，20ch 仅增 16KB/帧）；`embeddings.py` 展开 `20×20` 局部窗 + `action_heads.py` 升级 3 层空洞深度卷积（`dilation=1,2,3`，感受野半径 **`6.0px ≈ 8.5–9.4 格 > 6.0 格`**）+ 轻量 **Entity-to-Spatial Scatter**；② **根治死因 #4（陌生图+长记忆）**：`ch17=explored_fog` + `ch18=start_locations` + `ch19=enemy_snapshot` + `abs_pos_dropout: 0.15→0.40`；`BottleneckTemporalTransformer` 叠加跨 Chunk **2 层持久 GRU 残差流**（存入 `TemporalKVCache`，配连续 Episode Truncated BPTT）+ `selected_units_max_k: 16→64`；③ **根治死因 #5（漂移与微噪）**：第 0 帧内置 `306cf1f` 零泄漏映射 + `action_type` 轻量 **logit z-loss (`1e-4 * logits[legal]^2`)**。
- 【Stage 2 · Gate 1 验效后全量 v8 → 无缝移交 Phase 2 RL】Gate 1 单族 30 分钟实测确认 5×5 基地落地率 ≥70% 且陌生图主动找家后，再放量训完干净的 `v8` 底座（不再盲目死磕纯 SL `Easy≥80%`），随即对 `algos/rl_league_train.py` 完成 v8 适配并切入 **4.10 真机 RL（Easy→Medium→Hard→Self-Play + 轻量 KL 锚定 `v8`）**，用 `+1/-1` 胜负奖励把 `Smart` 刷屏压下去、彻底消灭起飞自杀与 OOD 死局！

### 📊 训练与实测效果
- **Train Loss**: Stage 0 (Gate 0–3) + Stage 1 (v8) 已全部核对代码落点，确认即开工
- **Val Loss**: Gate 1 第一验收靶标：`Build_Nexus / Hatchery / OrbitalLand` 从 `8.5%–18.4%` → `≥ 70%`
- **独立盲测**: Gate 1 第二验收靶标：陌生 4.10 新图 6–10m 主动直扑敌方出生点，消除 10m `ENE(0,0)` 盲搜
- **真机 SC2 实测**: Stage 2（v8→Phase 2 RL）靶标：压降 `Smart` 占比、根治双星轨浮空/CyberCore OOD 死局，冲刺 Easy ≥ 85% / Medium ≥ 65% / Hard → Elite
- **吞吐 / MoE 健康度**: 20ch 位打包仅 160 KB/帧（+11% 体积）；4×A100 124 核就绪待命 ｜ `100% 纯端到端零规则补丁 · 严守 Gate 0–3 死门禁`

> 💡 **核心沉淀**: 把「v8 纯端到端架构」和「Phase 2 真机 RL」的边界切分得清清楚楚，每一行改动都直击 5 条实锤死因之一，并用 30 分钟 Gate 0 + Gate 1 试验台验证后才放量——这是整个项目从排雷期进入冲刺期的真正分水岭！

### 💬 持续讨论与待更新项
- 【拍板动工】确认后立刻按顺序落地：① Stage 0（`gate0_engine_contract.py` + `eval_ai_ladder.py` 精确 `ability_id`/全结局录盘 + `watch-record` 熔断）；② Stage 1（`v8` 20ch + `20×20` 空洞 Fine + Entity Scatter + 持久 GRU + `K=64` + logit z-loss + 单测）；③ 节点跑 30 分钟 Gate 0 + Gate 1 单族（先选虫族或神族）验证 5×5 主基地落地率飙破 70%！

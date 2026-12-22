# SC-RL 全版本演进与迭代总日志（v1 → v5.1 → v6）

> **最后更新**: `2026-12-22 21:58 CST`  
> **单一数据源**: `results/version_iteration_log.json`（修改该 JSON 后运行 `python3 scripts/build_report.py`，自动同步本文件与 `web/index.html`！）

## 一览总表（v1 → v5.1 → v6）

| 版本 | 阶段 | 状态 | 数据规模 | 关键指标 / 盲测 / 真机实测 | 核心突破 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v1** | Phase 0 / Phase 1 起步 | 已完成 · 底座奠基 | 2019 职业赛录像 | Tiny 5.99M 单核 CPU FP32 实测 18.42 ms（INT8 目标 ~9.5 ms < 45 ms 红线） | 纯 Transformer + 双层 MoE 底座 & 暴雪官方录像破冰 |
| **v2** | Phase 1 · SL 首训 | 已迭代 · 暴露过拟合与 OOM | 378 轨 | 未实测（过拟合模型无实战泛化价值） | sl_allrace_v2 · 378 轨首次全三族实训 |
| **v3** | Phase 1 · SL 扩容 | 已迭代 · 确立盲测基线 | 3,000 盘 → 5,992 双视角轨 | —（未直接用于 RL） | sl_allrace_v3_blizz316 · 3,000 盘官方大包 + 90/10 留出验证 |
| **v4** | Phase 1 · SL 盲测冠军（后查出 Sim2Real 泄露） | 已迭代 · 抓出 Sim2Real 根本缺陷 | 12,000 盘 → ~24,000 双视角轨 | ❌ 真机 SC2 4.10 cmd_rate = 0.0%（因双重因果泄露触发 100% NO-OP 陷阱） | sl_allrace_v4_12k_reg · 12,000 盘 ×4 扩容 + 正则化 |
| **RL-v1** | Phase 2 · RL 工程破冰 | 已完成 · 84 进程闭环打通（待 v5 接棒） | 零离线数据 · 48 路在线实时 SC2 4.10 Rollout | 84 进程一次性握手成功，KL 稳锁 0.6359~0.7510；暴露 v4 挂机后主动止损，整套 RL 引擎已就绪等 v... | rl_smoke_sc2 & rl_selfplay_v1_from_v4 · 48 路真机 Self-Play 闭环排雷 |
| **v5** | Phase 1 · 正在训练 🔥 | 在训中 · 持续讨论更新 | 现成 12,000 盘 | 11.5k 真机 vs Easy AI：人族 2矿/星轨/2兵营/2BE/13~25枪兵/杀525/矿136 ✅；虫族 2... | sl_allrace_v5_causal · 严格因果对齐零泄露 SL（30k → 拟续训 50k–60k） |
| **v5.1** | 执行层热修复 · 已推送 | 已推送 main · 待节点 sync 验收 | 无需重训 · 直接赋能 v5_causal 实机评测与后续 Phase 2 Self-Play | 待节点执行 `sync 593ae85` 后单测 1 局神族验收折跃门落地与 `build accept%` | 零重训实战执行层 & 续训运维加固（100% 兼容 v5 权重） |
| **v6** | 下一代架构规划 · 排期中 | 规划中 · 待 v5+RL 验收后启动 | 重解 12,000+ 盘 | 纯 CPU 部署精算：Tiny INT8 总延迟 ~10.0 ms（仅 +0.40 ms），全三族跨图建筑学大幅跃迁 | Spatial Head 2.0 + 2D RoPE + 180° 视角规范化（下一代架构大版本） |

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

## v5 · sl_allrace_v5_causal · 严格因果对齐零泄露 SL（30k → 拟续训 50k–60k）

- **阶段 / 状态**: `Phase 1 · 正在训练 🔥` · **在训中 · 持续讨论更新** · 日期 `2026-12-22（进行中）` · Commit `b94d6f7 → d86f9e0`
- **数据规模**: 现成 12,000 盘（~24,000 轨 / 3,300 万步，零重解，加载期在线严格 1 帧因果对齐）
- **核心配置**: `8×H100 DDP | global_batch=128 | 30k→拟续训 50k/60k | lr=3e-4 | dropout=0.1 | wd=0.05 | causal_align=True | zero_is_selected=True | last_action_dropout=0.5 | NO-OP 自动门控`
- **一句话总结**: 彻底根治 Sim2Real 双重因果泄露！仅训 1,000 步就从 0% 挂机翻转为标准人族开局；11.5k 步时人族双矿 25 枪兵杀敌 525、虫族双矿防空爆狗，Val 稳破 7.0 且零过拟合！

### 🔴 发现的问题
- 【神族折跃门落地难（13 次 ProtossBuild 仅 3 建筑落地、0 兵营）】实测暴露 `64×64` 坐标头在 200×200 地图上每像素宽 `3.125` 格（±1.56 格量化误差），极易把 3×3 折跃门挤出水晶塔 6.5 格能量场的窄合法环；叠加神族录像仅占全量 24.9%。
- 【隐藏 1-bpp 小地图地形盲区】`raw_extractor.py:236` 只解包 `bits_per_pixel==8`，静默跳过了 SC2 的 1-bpp `buildable / pathable / creep / alerts` 通道（`spatial[9..14]` 回放与真机均为 `0.0`）——**v5 期间必须保持关闭以防特征漂移**，留到 v6 统一解包重训。
- 【30k 步尚未收敛见底】因果对齐去掉“作弊线索”后任务变真、变难，到 step 12.5k 时 Val Loss 仍在单调下降（`6.9139`），30k 步大概率还在斜坡上，需续训至 50k–60k 步榨干潜能。
- 【全图绝对网格跨图/跨出生点泛化弱】当前绝对 2D Fourier 编码在镜像出生点与 4.10 新图上存在位置记忆偏置（已讨论 v6 用 `2D RoPE + 180° 视角规范化` 彻底解决）。

### 🔧 落地的解法
- 上线严格 1 帧因果对齐 + `is_selected=0` + `last_action_dropout=0.5` + NO-OP 参数头自动门控，零重解直接复用 225 GB 分片开训。
- 上线后台旁路录影机 `scrl_rec`（`cuda:7` 每 +5k 步自动实测三族并归档原生 `.SC2Replay` + 2D 交互回放 JSON），实现训练过程肉眼可见的能力跃迁追踪。
- 统一所有运维命令至 `scripts/launch_8xh100.sh`（自动 `results/launch_history.jsonl` 审计），并支持 `SL_RESUME` 保留 `best_val_loss` 无缝续训 50k–60k。
- 不改模型权重的前提下，把立即可修的建筑吸附/气矿吸附/单农民派单/原子续训全部先打入 **v5.1** 热更新。

### 📊 训练与实测效果
- **Train Loss**: step 12.7k 稳定下降，MoE Bal = 1.005
- **Val Loss**: 单调下降零过拟合：9.0142 (0.5k) → 8.2913 (1k) → 7.3488 (4.5k) → 6.9528 (11.5k) → 6.9139 (12.5k)
- **独立盲测**: 待 30k / 60k 完赛后与 v3 / v4 同卷重测（按因果口径）
- **真机 SC2 实测**: 11.5k 真机 vs Easy AI：人族 2矿/星轨/2兵营/2BE/13~25枪兵/杀525/矿136 ✅；虫族 2矿/血池/防空地堡/8狗/矿90 ✅；神族 21农/2水晶/气矿/0兵营（待 v5.1 吸附实测）
- **吞吐 / MoE 健康度**: 6,193 steps/s（8×H100 100% 满载，VRAM 54.7 GB） ｜ `H = 1.00（8 专家完美激活）`

> 💡 **核心沉淀**: 去掉泄露后 Val Loss 数字更高但**每一分都是真本事**——仅 11.5k 纯 SL 就在从未见过的 SC2 4.10 真机上打出了开二矿、升科技、控余钱、造兵交战的完整循环！

### 💬 持续讨论与待更新项
- 【待讨论 #1】v5.1 建筑 ±4 格吸附上线后，神族折跃门/追猎/狂热者落地率与 `build accept%` 实测提升多少？
- 【待讨论 #2】30k 步收官后，根据 15k→30k 的 Val 斜率决定续训到 **50k 还是 60k** 步，以及续训后是否立刻切入 Phase 2 48 路 Self-Play？
- 【待讨论 #3】30k/60k 纯 SL 在不借助 RL 时，能打赢到内置 AI 哪个难度（Easy / Medium / MediumHard）？哪些弱点交给 Phase 2 RL 补、哪些必须留给 v6 架构解决？

---

## v5.1 · 零重训实战执行层 & 续训运维加固（100% 兼容 v5 权重）

- **阶段 / 状态**: `执行层热修复 · 已推送` · **已推送 main · 待节点 sync 验收** · 日期 `2026-12-22` · Commit `593ae85`
- **数据规模**: 无需重训 · 直接赋能 v5_causal 实机评测与后续 Phase 2 Self-Play
- **核心配置**: `±4 格 25 点单次批量放置吸附 (<0.3ms) + 瓦斯泉吸附 + 单农民建造派单 + 零额外 RPC ActionResult 审计 + 原子落盘 + 500 步续训平滑 LR 重热身`
- **一句话总结**: 在不改动任何模型权重与输入分布的前提下，将 v5 暴露的执行层拒单、气矿点错、16 农民抢建、非原子写盘、续训 LR 跳变与脚本双 0 Bug 一次性清零。

### 🔴 发现的问题
- 【点选建筑量化拒单】`64×64` 量化误差导致神族折跃门、人族建筑贴墙时频繁触发 `CantBuildLocationInvalid`。
- 【气矿建筑目标错指】`TARGET_UNIT` 在 `target_unit` 默认 idx 0 时指向己方农民，触发 `MustTargetVespeneGeyser` 拒单。
- 【建造一次拉走 16 个农民】fallback 选 `sorted(capable_tags)[:16]` 派全矿线农民造一座建筑，引发采矿停摆与队列冲突。
- 【盲人摸象不知真实拒单率】`ctrl.act()` 返回的 `ResponseAction.result` 被直接丢弃，日志只统计了“发出数”而不知引擎“接受数”。
- 【非原子写盘 + 续训 LR 阶跃 + 双 0】直接写 `best.pt` 存在旁路读半写风险；30k 退火到 `min_lr` 后直接续训到 60k 存在 AdamW 学习率跳变；`launch_8xh100.sh status` 打印双 `0`。

### 🔧 落地的解法
- 新增 `_snap_building_placement()`：仅建筑帧发 1 次 25 点螺旋批量 `RequestQueryBuildingPlacement`（`<0.3ms`），自动落最近合法格。
- 气矿建筑自动检测并吸附最近中立瓦斯泉；点/气矿建筑统一收敛为**仅派距目标最近的 1 名农民**；能力桶平局时轻微降权 `Cancel/LiftOff/Halt`。
- 零额外 RPC 读取 `ResponseAction.result` 统计真实 `cmd_accept_rate` 与 `build_accepted/build_attempts(snap)`；`eval_sl_live.py` 新增 `--race` 单族快测与 `st_mtime_ns` 缓存。
- `sl_train.py` 改用 `.tmp → os.replace()` 原子保存 + 新增 500 步续训平滑 LR 重热身；`launch_8xh100.sh v5.1` 修复双 `0` 并支持 `SL_RESUME=auto` 缺文件强保护。

### 📊 训练与实测效果
- **Train Loss**: 零重训热更新（不打断在训 `scrl_sl_v5`）
- **Val Loss**: 完整保留 `v5_causal` 权重与 `best_val_loss`
- **独立盲测**: 本地全量 12/12 单元测试通过（含气矿吸附、单农民、±4 格螺旋吸附与 30k→60k LR 平滑单测）
- **真机 SC2 实测**: 待节点执行 `sync 593ae85` 后单测 1 局神族验收折跃门落地与 `build accept%`
- **吞吐 / MoE 健康度**: 每建筑帧 <0.3 ms（占总步数 ~1–2%，吞吐零感知） ｜ `不变`

> 💡 **核心沉淀**: 把「模型该学的宏观决策」和「网格离散化带来的执行层噪声」彻底解耦，往往能用 0 GPU 小时换来立竿见影的实战跃升。

---

## v6 · Spatial Head 2.0 + 2D RoPE + 180° 视角规范化（下一代架构大版本）

- **阶段 / 状态**: `下一代架构规划 · 排期中` · **规划中 · 待 v5+RL 验收后启动** · 日期 `待排期（v5 60k + Phase 2 RL 之后）` · Commit `Planned`
- **数据规模**: 重解 12,000+ 盘（解锁 1-bpp 地形 + 128×128 + 180° 规范化 + 神族采样均衡）
- **核心配置**: `128×128（16×16 Coarse × 8×8 Fine，锁定 Token 数 256/64）+ 局部 8×8 高频 Skip + Hybrid 4H-2D-RoPE / 2H-NoPE + 4维低频全局/边界坐标 + D4 8倍增强 / 可学习等变局部坐标系 + 2D 高斯软标签 (σ=0.8)`
- **一句话总结**: 从网络与特征根源彻底消灭 v5 审计出的全部 5 大空间缺陷、出生点对称与 360° 局部团战方向泛化瓶颈，且纯 CPU INT8 部署仅增加 ~+0.5 ms（总耗时 ~10.0 ms 仍不到 AI Arena 45 ms 红线 1/4）！

### 🔴 发现的问题
- 目标根治 v5 遗留的 5 大空间架构瓶颈：① `64×64` 粗量化（±1.56 格）；② 1-bpp 地形通道全 0 盲区；③ Fine 头缺局部高频视觉细节；④ `target_unit` 未回注坐标头 & 纯 one-hot 缺空间拓扑梯度；⑤ 全图绝对坐标在镜像出生点、4.10 新图以及 360° 局部团战来敌方向上泛化弱 + 神族仅占 24.9%。

### 🔧 落地的解法
- 【Spatial Head 2.0】`np.unpackbits` 解锁全部 1-bpp `buildable/pathable/creep/alerts` + 动态 `buildable` 掩码；空间升至 `128×128` 同时将 `patch_size` 4→8（Base 锁定 256 Token，Tiny 锁定 64 Token，ViT/Temporal 算力 0% 增负）；按 Coarse 索引裁剪 1 个局部 `8×8` 高频特征切片做 Fine Cross-Attention。
- 【Hybrid 绝对 + 2D RoPE 通道解耦】移除重型 384 维高频绝对傅里叶相加，改为「4 维低频全局/边界坐标 `(x, y, min(x,1-x), min(y,1-y))` + 30–50% Abs-Pos Dropout」服务战争迷雾探路，同时在 6-Head Attention 内做 **4 Head 2D RoPE（精确相对位移）+ 2 Head NoPE（全局语义/欧氏距离 RBF 偏置）** + 时序 1D RoPE，代码 <40 行、零额外参数、CPU <0.15 ms。
- 【360° 团战方向与镜像泛化（备选/叠加方案）】① 训练期 **$D_4$ 8 倍旋转/镜像数据增强**（0 推理开销，12k 盘等效 96k 盘；注意处理人族兵营/重工/星港挂件永远在右下方的物理破缺对称性）；② **可学习等变归一化坐标系层**（用只看非空间属性的标量权重加权实体位移合成等变方向向量 `u_hat`，编码端可用无损 `[±1, ±1]` 对齐出生点，解码端可在选完 `selected_units` 后构造第一人称局部指南针 `(r_∥, r_⊥)` 解决双线作战与亚格级微操）。
- 【2D 高斯软标签 + 种族均衡】SL 对 `target_xy` 施加 `σ=0.8` 2D 高斯软标签加速空间收敛，并对神族录像适度上采样补齐 24.9% 短板。

### 📊 训练与实测效果
- **Train Loss**: 待开训
- **Val Loss**: 预期空间头 NLL 显著下探（误差减半至 ±0.78 格 + 看见真实可建区）
- **独立盲测**: 待与 v5_causal (60k) 同卷对比
- **真机 SC2 实测**: 纯 CPU 部署精算：Tiny INT8 总延迟 ~10.0 ms（仅 +0.40 ms），全三族跨图建筑学大幅跃迁
- **吞吐 / MoE 健康度**: 锁定 Token 数，8×H100 训练速度基本与 v5 持平 ｜ `预期保持 H ≈ 1.00`

> 💡 **核心沉淀**: 好架构不是盲目堆计算量，而是用「180° 对称先验 + 2D RoPE 平移不变 + 锁定 Token 数的局部高频裁剪」把每一毫秒 CPU 算力都花在刀刃上。

### 💬 持续讨论与待更新项
- 【待讨论】v6 是否同时扩充至 20k–30k 盘 3.16.1 录像（当前大包共 ~60k 盘，现仅用了 12k），并进一步平衡三族比例？

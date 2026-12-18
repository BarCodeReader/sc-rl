# StarCraft II RL (`sc-rl`)

面向 **8×NVIDIA H100 + 188 CPU + 1600 GB RAM** 节点的**全种族（Zerg / Terran / Protoss）端到端强化学习**项目，采用 **100% 纯 Transformer + 轻量双层 MoE（`SC-MoE-Former`）** 架构，目标直指 **AI Arena 全球公开天梯前列** 与 **大师~低宗师级实战水准**。

> 🌐 **交互式指挥中心与训练观测页（GitHub Pages）**：https://barcodereader.github.io/sc-rl/web/index.html  
> 本地刷新实训数据并预览：`python scripts/build_report.py && python -m http.server 8766` → 打开 `http://127.0.0.1:8766/web/index.html`

## 正式技术方案

- [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md)

## 目录结构

```text
sc-rl/
├── configs/base.yaml                 # 8xH100 + 188 CPU 全种族 SC-MoE-Former 配置
├── docker/Dockerfile                 # CUDA 12.x + PyTorch 2.5 + SC2.4.10 镜像
├── common/
│   ├── models/                       # SC-MoE-Former (ViT + Entity + KV-Cache + 双层 MoE + 自回归指针头)
│   └── telemetry.py                  # GPU 指标日志 + 飞书实时卡片播报与异常告警
├── envs/
│   ├── protocol.py                   # 全三族 564 维 Raw 动作分区与合法掩码校验
│   └── sc2_worker_pool.py            # 160 核无头 SC2 进程池 + CPU 亲和性 + 防泄漏 Watchdog
├── data/
│   └── shard_dataset.py              # LZ4 压缩轨迹分片 + 1.6TB RAM /dev/shm DDP Dataset
├── algos/
│   ├── sl_train.py                   # Phase 1: 8xH100 DDP 全三族监督学习（BF16 + SDPA）
│   ├── rl_losses.py                  # FP32 V-trace / UPGO / TD(λ) / KL-to-SL / PFSP Matchmaker
│   └── rl_league_train.py            # Phase 2: 全三族 PFSP League 自博弈训练
├── scripts/
│   ├── setup_cluster.sh              # 安装隔离多版本 SC2 + 2018-2019 天梯图包 + 环境验收
│   ├── prepare_all_data.sh           # ★ 统一一键数据准备脚本（依赖+地图+多版本SC2+下载+解码+ByteNAS备份/秒恢复）
│   ├── download_replays.py           # 2019 职业录像包下载（SC2ReSet）与 MPQ manifest 生成
│   ├── prepare_dataset.py            # 多版本自动路由 + map_data 强注入并行解码 -> LZ4 内存分片
│   ├── launch_8xh100.sh              # Lumios 8xH100 统一启动脚本 (smoke/data/download/inspect/prepare/sl/rl)
│   ├── lark_watch.py                 # 飞书 Webhook 测试与独立日志播报守护进程
│   ├── bench_model_throughput.py     # Base/Tiny 参数量、H100 吞吐与 AI Arena CPU 延迟压测
│   └── bench_sc2_workers.py          # 160 核 SC2 并发 FPS 拐点压测
└── tests/                            # 本地可跑的完整模型与端到端管线单测
```

---

## Lumios 8×H100 机器一键开跑流程

### 1. 拉取代码并配置飞书实时感知（推荐）
在飞书建一个训练监控群 → 添加「自定义机器人」→ 复制 Webhook URL（可选加签 Secret）：

```bash
git clone <your-repo-url> sc-rl && cd sc-rl

# 配置飞书监控（训练进度、Loss、MoE 负载、GPU 显存与 NaN/OOM 告警实时推送到群）
export LARK_WEBHOOK_URL="https://open.feishu.cn/open-apis/bot/v2/hook/xxxx"
# 可选：export LARK_WEBHOOK_SECRET="xxxx"

# 测试飞书卡片连通性（收到卡片后，本机 Agent 即可通过 lark-cli 读取群消息实时感知 GPU 训练！）
python scripts/lark_watch.py test-webhook
```

### 2. 初始化集群环境 & 2 分钟全链路冒烟测试

```bash
# 安装 SC2.4.10 + 地图 + 跑单测与模型吞吐压测
bash scripts/setup_cluster.sh

# 跑 2 分钟 8xH100 DDP + 飞书播报端到端冒烟验证
bash scripts/launch_8xh100.sh smoke
```

### 3. 一键数据准备（地图 + 6 版本隔离 SC2 + 录像 + 解码 + ByteNAS 备份）→ 8×H100 SL → PFSP League RL

```bash
# Step A: 统一一键数据准备（幂等跳过已装项；容器重启自动从 data/shards_backup 秒级恢复到 /dev/shm）
DECODE_WORKERS=64 bash scripts/prepare_all_data.sh
# 或等价：DECODE_WORKERS=64 bash scripts/launch_8xh100.sh data

# Step B: Phase 1 · 8xH100 DDP 全三族监督学习
BATCH_SIZE=16 MAX_STEPS=20000 bash scripts/launch_8xh100.sh sl sl_allrace_v1

# Step C: Phase 2 · 全三族 PFSP League 自博弈（从最佳 SL 权重热启动并做 KL 锚定）
bash scripts/launch_8xh100.sh rl rl_league_v1 checkpoints/sl/best.pt
```

## 本地验证（Mac / 无 GPU 亦可运行）

```bash
python -m unittest discover -s tests -v
```

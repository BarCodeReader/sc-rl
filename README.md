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
│   └── shard_dataset.py              # LZ4 压缩轨迹分片 + Episode 级 90/10 Train/Val 零泄露切分 + /dev/shm DDP Dataset
├── algos/
│   ├── sl_train.py                   # Phase 1: 8xH100 DDP 全三族监督学习（BF16 + Fused AdamW + Val Loss 早停）
│   ├── rl_losses.py                  # FP32 V-trace / UPGO / TD(λ) / KL-to-SL / PFSP Matchmaker
│   └── rl_league_train.py            # Phase 2: 全三族 PFSP League 自博弈训练
├── scripts/
│   ├── setup_cluster.sh              # 安装隔离多版本 SC2 (3.16.1 + 4.8~4.10) + 2017~2019 天梯图包 + 环境验收
│   ├── prepare_all_data.sh           # ★ 统一一键数据准备脚本（默认暴雪官方 3.16.1 无 Mod 大包 + .s2ma CDN 自动缓存 + ByteNAS 备份）
│   ├── download_replays.py           # 暴雪官方 3.16.1-Pack_1 (~60k 盘) & SC2ReSet 2019 下载 + 32 核 MPQ manifest 扫描
│   ├── prepare_dataset.py            # 7 版本自动路由 + Classic Depot .s2ma 自动缓存并行解码 -> LZ4 内存分片
│   ├── launch_8xh100.sh              # Lumios 8xH100 统一启动脚本 (smoke/data/download/inspect/prepare/sl/rl)
│   ├── lark_watch.py                 # 飞书 Webhook 测试与独立日志播报守护进程
│   ├── bench_model_throughput.py     # Base/Tiny 参数量、H100 吞吐与 AI Arena CPU 延迟压测
│   └── bench_sc2_workers.py          # 160 核 SC2 并发 FPS 拐点压测
└── tests/                            # 本地可跑的完整模型与端到端管线单测
```

---

## Lumios 8×H100 机器一键开跑流程（统一入口：`scripts/launch_8xh100.sh`）

所有大文件（SC2 客户端、Maps、`.s2ma` 缓存、原始录像、解码分片备份）默认统一持久化在 **`SC_RL_STORAGE=<repo>/data`**（即你的 ByteNAS 目录，**零 `/opt` 依赖**，换机器重启不丢数据）。

### 1. 首次一次性配置 `.env.local`（持久化在 NAS，换容器免重配）

```bash
git clone https://github.com/BarCodeReader/sc-rl.git && cd sc-rl

cat > .env.local <<'EOF'
export LARK_WEBHOOK_URL="https://open.larkoffice.com/open-apis/bot/v2/hook/xxxx"
# 可选：自定义独立 NAS 持久化目录（默认 <repo>/data）
# export SC_RL_STORAGE="/mnt/bn/bytenas-yunyike/sc_rl_storage"
EOF

# 测试飞书卡片连通性
source .env.local && python3 scripts/lark_watch.py test-webhook
```

### 2. 一条命令后台无人值守跑完「数据准备 → 8×H100 SL 训练」（推荐）

```bash
# 自动在 tmux 会话 "scrl" 中执行：NAS 数据准备/秒恢复 -> 8×H100 全三族 SL 完整跑满（持续保留 Val 最优 best.pt + 飞书播报）
bash scripts/launch_8xh100.sh tmux auto sl_allrace_v3_blizz316
```

### 3. 常用运维与分步命令（全收口在 `launch_8xh100.sh`）

```bash
# 查看实时进度（分片数、SC2 进程、训练进程、8 卡 GPU 显存与利用率）
bash scripts/launch_8xh100.sh status

# 进入 / 退出 tmux 实时日志
tmux attach -t scrl   # 断开不中断：Ctrl+B 然后按 D

# 单独重解数据 / 单独跑 Phase 1 SL / 单独跑 Phase 2 PFSP League RL
FORCE_REDECODE=1 MAX_REPLAYS=3000 bash scripts/launch_8xh100.sh data
bash scripts/launch_8xh100.sh sl sl_allrace_v3_blizz316
bash scripts/launch_8xh100.sh rl rl_league_v1 checkpoints/sl/best.pt

# 2 分钟冒烟测试 / 一键停止全部任务 / 刷新网页实训数据
bash scripts/launch_8xh100.sh smoke
bash scripts/launch_8xh100.sh stop
bash scripts/launch_8xh100.sh report
```

## 本地验证（Mac / 无 GPU 亦可运行）

```bash
python -m unittest discover -s tests -v
```

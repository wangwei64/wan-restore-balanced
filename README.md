# Wan2.1-T2V-1.3B 显存均衡版

用于在新机器上跑 81 帧、全提示词、三个固定种子的 VBench 配对实验。加速版固定 `--stream-planes 2`。快速交接可使用 [PROMPT.txt](PROMPT.txt)。

| 方法 | 参数名 | β | 视频数 |
|---|---|---:|---:|
| 原生 50 步 | native | — | 2,832 |
| Low | low | 0.1 | 2,832 |
| Mid | mid | 1.0 | 2,832 |
| High | high | 2.0 | 2,832 |

VBench 的 946 条元数据保留全部维度。完全相同的文本只生成一组，合计 944 条唯一提示词 × 3 个实际种子（0、42、114514）× 4 版，**11,328 个视频**。每组在同一 GPU 上执行，轮换顺序。三档共用相同的视觉、主体、恢复权重和校准，只改变 β。

## 1. 取得代码和恢复权重

[下载代码](https://github.com/wangwei64/wan-restore-balanced/releases/download/wan-balanced-independent-v1-20261219/wan-balanced.zip) · [下载恢复权重](https://github.com/wangwei64/wan-restore-balanced/releases/download/wan-balanced-independent-v1-20261219/wan-independent-weights.zip) · [查看全部附件](https://github.com/wangwei64/wan-restore-balanced/releases/tag/wan-balanced-independent-v1-20261219)

无需登录 GitHub。在 Linux 新空目录执行以下命令即可下载并校验发布文件。若已克隆此仓库，可将权重 ZIP 直接解压到仓库根目录，再从创建 Python 环境的命令开始。

```bash
base='https://github.com/wangwei64/wan-restore-balanced/releases/download/wan-balanced-independent-v1-20261219'
for name in wan-balanced.zip wan-independent-weights.zip PROMPT.txt SHA256SUMS; do
  curl -fL --retry 3 "$base/$name" -o "$name" || exit 1
done
sha256sum -c SHA256SUMS || exit 1
unzip wan-balanced.zip
unzip wan-independent-weights.zip -d wan-balanced
cd wan-balanced
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m unittest -v test_protocol
python verify_weights.py
python benchmark.py plan
```

目标平台为 Linux x86_64、Python 3.12、CUDA 12.4、支持 BF16 的 NVIDIA GPU。完整依赖版本见 [环境记录](tests/environment.json)。源码编译 FlashAttention 还需要匹配的 CUDA toolkit、编译器和 Ninja。独占计时使用 nvidia-smi，进程需要能看到和它一致的 GPU UUID 和 PID。原 A800 四例 Mid 验收的最高分配约 26.29 GiB，原生加载时约 28.41 GiB。主机还需容纳模型加载、每卡约 5.62 GiB 的 K/V 有效缓存及锁页分配开销。请以新机器的四版实测决定卡数。

## 2. 准备基础模型

```bash
git clone https://github.com/Wan-Video/Wan2.1.git ../Wan2.1
git -C ../Wan2.1 checkout 9737cba9c1c3c4d04b33fcad41c111989865d315
python download_external_models.py
CUDA_VISIBLE_DEVICES=0 python run.py --doctor
CUDA_VISIBLE_DEVICES=0 python verify_weights.py --device cuda
```

默认模型目录为 `../models/Wan2.1-T2V-1.3B`。已有相同文件可跳过下载，设置 `WAN_REPO` 和 `WAN_CHECKPOINT` 指向对应目录。使用原版模型格式。程序校验 8 个基础模型及分词器文件、上游核心源码、恢复模块和模型哈希。GPU 权重检查只执行三个学习模块的全尺寸前向，完整去噪还需下一步骤。

## 3. 试跑和正式生成

```bash
CUDA_VISIBLE_DEVICES=0 python -u benchmark.py smoke --stream-planes 2
```

查看 `outputs/smoke/smoke_summary.json` 及四段 final.mp4。核对主体、运动、画质、显存、真实刷新量与预计耗时、磁盘。预计空间只含生成输出，不含评分模型、额外日志、配对指标和缓存。试跑与正式任务使用不同目录。通过后选下面一种方式。

单卡可直接运行。

```bash
CUDA_VISIBLE_DEVICES=0 python -u benchmark.py run --stream-planes 2
```

四卡示例使用同一支持 flock 和硬链接的共享输出目录，每个进程只暴露一张卡。

```bash
mkdir -p outputs/logs
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$i" python -u benchmark.py run --stream-planes 2 --shards 4 --shard "$i" \
    >"outputs/logs/gpu-$i.log" 2>&1 &
done
wait
```

中断后沿用原命令、分片数、GPU 映射和输出目录。程序校验已完成请求、记录及视频的 SHA-256，遇到未完成任务则保留原文件后重跑。GPU 竞争会触发等待和重试。正式输出默认写入 `outputs/full`，各阶段可统一使用 `--output` 改路径。不要把试跑写入正式目录。

单条调试可用 `CUDA_VISIBLE_DEVICES=0 python run.py "A person is riding a bike" --method mid --seed 0 --stream-planes 2 --out outputs/demo --keep-latents`。全量模式在核验各张量、最终融合和视频后释放本条临时张量文件，保留视频、逐步记录和关键张量哈希。

## 4. 评测与汇总

```bash
python benchmark.py summarize
python benchmark.py export
python score_pairs.py
```

只有齐全的 11,328 条输出可以完成导出。硬链接生成 `videos/方法/提示词-序号.mp4`，序号 0、1、2 分别代表三个真实种子。配对脚本按历史验收口径在 CPU 上处理全部 81 帧，PSNR 和 SSIM 用 832×480 的 RGB，LPIPS-Alex 用 416×240。首次使用 LPIPS 需要 AlexNet 权重。逐帧结果写入各条 pair.json，按视频等权平均，支持重启。

按[固定版本的 VBench](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490)说明，另建评分环境并准备评分权重，保持跟踪文件不变。下方将 VB_PY 改成评分环境 Python 的绝对路径，包装脚本仍用生成环境启动。

```bash
git clone https://github.com/Vchitect/VBench.git ../VBench
git -C ../VBench checkout fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490
# 在另一环境完成上游依赖和评分模型配置后
VB_PY=/path/to/vbench-env/bin/python
python evaluate_vbench.py --vbench-repo ../VBench --python "$VB_PY" --dry-run
CUDA_VISIBLE_DEVICES=0 python evaluate_vbench.py --vbench-repo ../VBench --python "$VB_PY"
python report.py
```

**本轮采用全提示词三种子协议**。上游文件查找器会提示序号 3、4 不存在，包装脚本逐条检查 0、1、2 三个真实视频。闪烁维度直接评估三条，未生成 25 个候选再筛出静态视频。不得把结果标作官方 5/25 采样榜单分数。颜色维度沿用上游检测规则，未检出目标时保留排除清单。全部 16 维和四个方法齐全后，用上游聚合函数计算 Quality、Semantic、Total。

最终查看 `outputs/full/comparison.csv` 和 `comparison.json`。另存逐视频的总耗时、分阶段耗时、逐步刷新、直接使用恢复结果的比例和平均刷新次数。混用卡型需分开报告。

## 5. 复现实验的关键约定

- 固定 832×480、81 帧、16 fps、50 步、CFG 5、shift 2。原生采用原始适配器的 50 步求解，不加载恢复网络。三档采用前 10 步稠密计算、恢复和第 11–50 步稀疏刷新，τ=0.01。均衡模式将两个 K/V 锚点的部分数据放在锁页主存，最后一次刷新后解码。每组核对随机噪声、正负文本嵌入和设备，三档再核对第 10 步和恢复输出。
- 在线时间覆盖文本编码至 H.264 导出。加速比为原生与对应档位的平均在线耗时之比。加载耗时、含加载和写盘的耗时、额外检查耗时分开记录。显存峰值取加载与生成阶段 PyTorch 最高分配量的较大值。
- 独立语料使用 500 条训练、50 条验证、50 条留出，测试集未用于选权重。视觉、主体和恢复分别训练 6、16、24 轮，按验证集选第 6、14、18 轮。12 条验证样本用于校准。发布的 safetensors 保持原始哈希，校准文件只将检查点路径改为相对路径。参见[训练与核验记录](configs/verification.json)及[文件清单](weights/manifest.json)。
- 数据筛查未发现与 VBench 完整文本或连续四词相同的条目。VBench 文本参与了负向筛查，不能据此排除语义相似或基础模型预训练重叠。历史抽查仅用于核对流程，不计入本轮全量成绩。
- [第三方来源](THIRD_PARTY.md)与 [VBench 许可证](docs/licenses/VBench_APACHE_2_0.txt)随包提供。基础模型和官方评分模型需另行下载。

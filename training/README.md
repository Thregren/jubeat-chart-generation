# jubeat 第一版训练

本页记录 v1 的训练流程。使用最新生成器请查看 **[v1.2 安装与复现](v12/README.md)** 和[手法参数](v11/USAGE.md)。

[v1.2.8 生成器](v12/README.md)沿用 v1.1 权重，按等级和歌曲风格控制同押，结合音高延续调整长押数量和收尾，在复现的乐句中保留长押交替和直线，并优先给后续起音预留按键。自动编排后，对 10.0～10.4 级 EXT 复核松手前后的快速接键。对于已有的独立四押，按套型和档位调整部分图形，保留起音、同押大小、长押和受保护的手法。[查看内部对照结果](v12/RESULTS.md)。

该目录包含普通套、长押套各自的定级、排键、音频建模、生成与内部验证代码。输入一首本地歌曲，产生 BSC、ADV、EXT 三张可复核的研究事件谱。每张长押谱必须含长押。普通谱完全禁用长押。尚未进行玩家验收。

**[训练报告](results/v1/REPORT.md)** · [汇总指标](results/v1/metrics.json) · [200 条手法逐档复核](results/v1/techniques.csv) · [生成器参数](USAGE.md)

**[下载并安装 v1 权重](WEIGHTS.md)** 后可直接输入自己的音频生成谱面，无需训练或访问原曲库。推理包覆盖普通和长押两套。另可下载五个早期阶段的模型，用于研究分阶段训练。原始音频、官方事件谱和第三方二进制依赖不随包分发。

下列两项检查可以脱离原曲运行。第一条只需 Python 3.13 标准库，第二条需安装下文的 Python 依赖，使用合成数据和随机初始化的网络。

```bash
python3 -B training/verify_public.py
.venv-training/bin/python -B training/test_training.py -v
```

已有推理副本时，直接查看[使用说明](USAGE.md)。本次实验的训练报告、试听文件、模型与本地依赖存入忽略目录 `local/` 和专用训练盘。脚本不会向统一曲库写入生成结果。

## 分工

| 任务 | 入口 | 数据边界 |
|---|---|---|
| 切分与定级 | `init_run.py`、`difficulty.py` | 只在暂定 train 内按曲族哈希留一折。用其余四折内部交叉验证整套选档规则 |
| 频谱与音符 | `features.py`、`transcribe.py`、`alignment.py` | 按录音内容哈希去重，核对文件、时长、与谱面的对齐和相似录音。前端只读音频 |
| 排键 | `symbolic.py`、`networks.py`、`train_route.py` | 仅给定节奏与数量，保留此前格位和占用状态。普通与长押分别学习 |
| 音频与三档 | `music_data.py`、`rhythm.py`、`train_music.py` | 同一套共享音乐编码，预测各档的起音、重音、长押、格位条件和手法。联合微调时引入音频上下文 |
| 实际生成 | `arrange.py`、`phrase_control.py`、`routing.py`、`generate.py` | 音乐和用户指定条件。跨段复用本曲生成的走位。求解时始终检查冷却、长押、同押无放回和容量 |
| 对照与复核 | `evaluate_route.py`、`evaluate_music.py`、`evaluate_controls.py` | 分开给定节奏、给定等级、自动生成。另对照错曲、延迟、指定手法和整套强弱 |
| 本地交付 | `package_v1.py`、`make_review.py`、`report_v1.py` | 检查各阶段和模型哈希，复制推理所需文件，制作试听样例，汇总实际指标 |

## 复现环境

使用 Apple Silicon、Python 3.13、支持 MPS 的 PyTorch，以及可从命令行运行的 `ffmpeg`。CPU 支持单曲生成和音频验证。本轮完整训练按 MPS 配置。下列命令从项目根目录执行，已准备好的环境可以跳过安装。

```bash
python3.13 -m venv .venv-training
.venv-training/bin/python -m pip install -r training/requirements.txt
.venv-training/bin/python -B training/get_transcriber.py
.venv-training/bin/python -m pip install --no-deps --no-index \
  --target training/local/vendor --find-links training/local/wheels \
  onnxruntime==1.23.2 flatbuffers==25.9.23 protobuf==6.33.2 \
  coloredlogs==15.0.1 humanfriendly==10.0
```

`get_transcriber.py` 只从 PyPI 获取适配平台的发行包并按 SHA-256 复核。音符特征使用 [Spotify Basic Pitch](https://github.com/spotify/basic-pitch) 0.4.0 内的冻结 ONNX 权重，应保留下载的 wheel。无须在系统环境安装 Basic Pitch。

## 输入清单和执行次序

- 实验固定使用该次研究的授权本地快照。项目根目录 `local_paths.json` 要包含 `JUBEAT_MANIFEST` 与 `JUBEAT_LIBRARY`。前置研究需提供 `research_20261214/acoustic_features.jsonl` 和 `techniques/local/` 下的 `charts.jsonl.gz`、`source.json`、`library.sqlite`。规则及格位编码沿用手法库 v0.2。公开代码不含这些曲目及原谱缓存。参照[手法库复现说明](../techniques/METHODS.md)运行 `techniques/prepare.py` 和 `techniques/build.py` 生成缓存。
- 原始划分中的 calibration、selection、最终测试数据均保留。只在训练区内对照。以下脚本有与本数据快照对应的行数和身份断言，换库时需要重新核验，不应直接沿用旧缓存或旧权重。
- `training/local/run.json` 保存当前实验的绝对输出目录 `out`、折号 `fold` 与种子 `seed`，默认是第 0 折和 1412。另开实验时设置 `JUBEAT_V1_RUN` 为全新的绝对路径，父目录应当存在。不要把输出指向统一曲库。

```bash
export JUBEAT_V1_RUN="/absolute/path/to/new-run"
PY=.venv-training/bin/python
"$PY" -B training/init_run.py
"$PY" -B training/features.py
"$PY" -B training/alignment.py
"$PY" -B training/transcribe.py
"$PY" -B training/symbolic.py
"$PY" -B training/profiles.py
"$PY" -B training/difficulty.py
"$PY" -B training/train_route.py
"$PY" -B training/evaluate_route.py
"$PY" -B training/music_data.py
"$PY" -B training/train_music.py
"$PY" -B training/evaluate_music.py
"$PY" -B training/evaluate_controls.py
"$PY" -B training/audit_techniques.py
```

每个神经网络阶段有 `run_manifest.json`、启动时源码、逐轮 `metrics.jsonl`、最优 `best.pt`、按轮恢复的 `resume.pt`、完成凭据 `finished.json`。中断后使用同一配置重启对应的训练脚本，将跳过已完成阶段。进度写入 `progress.jsonl`。若报错，应先看 `exceptions.log`。数据或代码变化时使用新的实验目录，以免跳过已缓存结果。

普通谱先独立排键 30 轮，再加入手法监督 20 轮。长押谱独立排键 30 轮。两条路线各训练音频模型 20 轮、联合微调 10 轮。每一阶段按内部验证条件保存表现最好的权重。局部手法按固定规则标注，当前只监督八项，不覆盖整个手法库。不同硬件、库版本和浮点顺序可能引起生成差别。

## 验证与离线使用

```bash
.venv-training/bin/python -B training/test_training.py -v
(cd techniques && ../.venv-training/bin/python -B -m unittest discover)
.venv-training/bin/python -B training/package_v1.py
.venv-training/bin/python -B training/package_v1.py --verify
.venv-training/bin/python -B training/make_review.py
.venv-training/bin/python -B training/check_bundle.py
.venv-training/bin/python -B training/report_v1.py
```

打包默认写入 `training/local/v1-inference/`，目标目录已存在时会停止。试听页直接引用本地曲库的音频路径，页面中只内嵌生成谱面和必要的试听信息。换电脑后可手动选择对应音频。复核报告从实际输出生成，包含曲名和本地路径。请将这些本地文件与公开代码分开保存。

## 辅助实验

运行完整训练、评估和打包后，可以用 `training/probe_hold.py` 复算报告中 169 套拟合曲的松键评分对照。它只使用拟合曲，结果写入本地 `hold_probe.json`，随后再运行 `report_v1.py` 即可汇入本地报告。`check_bundle.py` 会在临时目录内合成一段测试音乐，分别生成普通与长押套，再检查两套内部验证样例。它需要已组装好的本地推理副本和对应的训练目录。

汇总验证脚本只检查报告、表格和指标之间的关系。重新测量音频、事件和模型需要自备数据。公开表格中的三档共同命中率是整套指标，单独的起音 F1 以每张谱为单位取均值。

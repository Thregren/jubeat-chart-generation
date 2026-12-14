# 用公开权重生成 v1 谱面

有自备音频就可以生成普通、长押两套各三档。无需原始曲库、训练缓存或重新训练。使用 [v1.0.0 Release](https://github.com/Thregren/jubeat-chart-generation/releases/tag/v1.0.0) 的以下附件。权重是发布后补充的，原标签、算法压缩包和报告保持原样，其中关于权重尚未发布的说明仅适用于当时。

| 文件 | 下载大小 | 用途 |
|---|---:|---|
| [Jubeat-Algorithms-v1.0.0.zip](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0/Jubeat-Algorithms-v1.0.0.zip) | 3.34 MB | 算法、训练与生成脚本、手法库、研究数据和报告。已有相应源码可跳过 |
| [Jubeat-Weights-v1.0.0.zip](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0/Jubeat-Weights-v1.0.0.zip) | 19.91 MB | 生成所需的两个联合模型和两套定级文件，合计 12 个文件 |
| [Jubeat-Checkpoints-v1.0.0.zip](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0/Jubeat-Checkpoints-v1.0.0.zip) | 18.34 MB | 可选。普通排键、普通手法、普通音乐、长押排键、长押音乐五个阶段各自的最佳模型 |

按 1 MB 等于 1,000,000 字节计算。前两个包共 **23.25 MB**，解压后 **31.03 MB**。三个包共 **41.58 MB**，解压后 **51.15 MB**。总数按原始字节计算后再取两位小数。运行环境、第三方音频模型和用户音乐另计。

## 1. 安装推理权重

在一个空目录中执行。先校验，再解压。已有干净的 v1 源码时，可直接进入项目根目录并跳到第二段命令。已有训练目录的用户建议另开目录，避免混合不同实验的文件。

```bash
base=https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0
curl -fL -O "$base/Jubeat-Algorithms-v1.0.0.zip"
echo 'fad900131659fb66e91cf4174edb033982816edb97d2ca78e3ddaec84d343288  Jubeat-Algorithms-v1.0.0.zip' | shasum -a 256 -c - &&
  unzip -n Jubeat-Algorithms-v1.0.0.zip &&
  cd Jubeat-v1.0.0
```

确认当前目录可见 `training/generate.py`。只从可信来源获取模型，尤其是 joblib 文件。以下命令将文件放到默认的 `training/local/result/`，保留已存在的文件。

```bash
base=https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0
curl -fL -O "$base/Jubeat-Weights-v1.0.0.zip"
echo 'ef9f796855c2911f19379a75443706fb62f8c3574327067a39df315fcfe5a653  Jubeat-Weights-v1.0.0.zip' | shasum -a 256 -c - &&
  unzip -n Jubeat-Weights-v1.0.0.zip
```

## 2. 准备环境

已在 Apple Silicon Mac、Python 3.13 上用 CPU 验证。确保系统能运行 `ffmpeg`。在项目根目录中执行以下命令。安装需要联网，装好后即可离线推理。

```bash
python3.13 -m venv .venv-training
.venv-training/bin/python -m pip install -r training/requirements.txt
.venv-training/bin/python -B training/get_transcriber.py
.venv-training/bin/python -m pip install --no-deps --no-index \
  --target training/local/vendor --find-links training/local/wheels \
  onnxruntime==1.23.2 flatbuffers==25.9.23 protobuf==6.33.2 \
  coloredlogs==15.0.1 humanfriendly==10.0
```

音符特征使用 Spotify Basic Pitch 0.4.0。安装脚本从 PyPI 取得并校验其 wheel 和运行依赖。保留 `training/local/wheels` 和 `training/local/vendor`。

## 3. 生成新谱

将音频路径换成自己有权使用的文件，两个输出目录应尚未存在。为避免旧配置指向其他目录，下列命令明确指定了刚解压的位置。

```bash
export JUBEAT_V1_RUN="$PWD/training/local/result"
.venv-training/bin/python -B training/generate.py "/path/to/song.wav" "new-tap" --track tap --device cpu
.venv-training/bin/python -B training/generate.py "/path/to/song.wav" "new-hold" --track hold --device cpu
unset JUBEAT_V1_RUN
```

每个输出目录应含 `set.json` 和 `BSC.events.json`、`ADV.events.json`、`EXT.events.json`。检查各档 `longs`，普通三档均应为 0，长押三档均应大于 0。文件使用每秒 300 刻的研究格式。详见[生成参数与文件解读](USAGE.md)。

## 可选的五个阶段模型

仅在想查看联合微调前的模型时下载。它们与推理包中的两份 `joint/best.pt` 合起来覆盖七个训练阶段，均为该阶段选中的最佳权重。包中没有逐轮训练日志、优化器快照、原始音频或官方事件谱。

```bash
base=https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0
curl -fL -O "$base/Jubeat-Checkpoints-v1.0.0.zip"
echo 'bda7b36d129eace2d33c8f4d749dce9f48089c367b318226af6fa344b37abbe3  Jubeat-Checkpoints-v1.0.0.zip' | shasum -a 256 -c - &&
  unzip -n Jubeat-Checkpoints-v1.0.0.zip
```

[权重压缩包校验清单](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0/WEIGHTS-SHA256SUMS.txt)与[源码及报告校验清单](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0/SHA256SUMS.txt)分别提供 SHA-256。七个 `best.pt` 的逐文件摘要可与 [metrics.json](results/v1/metrics.json) 的 `checkpoints` 字段交叉复核。

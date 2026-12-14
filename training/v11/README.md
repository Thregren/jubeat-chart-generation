# jubeat v1.1 安装与复现

[下载 v1.1.0](https://github.com/Thregren/jubeat-chart-generation/releases/tag/v1.1.0) · [优化报告](REPORT.md) · [生成与手法参数](USAGE.md) · [分项结果](../results/v11/) · [v1 训练说明](../README.md)

生成一首新歌只需要算法包和推理权重。普通与长押可分别生成，也可一起导出。每套三档共享音乐分析，可按难度指定手法。推理时只读取自备音频和本机模型，不修改曲库，也不上传文件。GitHub 标签为 `v1.1.0`，谱面记录的模型版本为 `v1.1`。

## 1. 下载源码和权重

在空目录中运行第一段。已经克隆仓库并检出 `v1.1.0` 的用户，直接在项目根目录运行第二段。请使用干净目录，避免混入旧版模型或训练配置。仅使用来源可信、校验通过的权重，尤其是 joblib 文件。

```bash
base=https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.1.0
curl -fLO "$base/Jubeat-Algorithms-v1.1.0.zip" &&
  curl -fLO "$base/SHA256SUMS.txt" &&
  grep '  Jubeat-Algorithms-v1.1.0.zip$' SHA256SUMS.txt | shasum -a 256 -c - &&
  unzip -n Jubeat-Algorithms-v1.1.0.zip &&
  cd Jubeat-v1.1.0
```

确认当前目录有 `training/v11/generate.py`。解压[推理权重](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.1.0/Jubeat-Weights-v1.1.0.zip)到当前目录，保留已有文件，并核对全部 18 个文件的 SHA-256。无需再下载 v1 权重。

```bash
base=https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.1.0
curl -fLO "$base/Jubeat-Weights-v1.1.0.zip" &&
  echo '3e9745a88eeb2f75fdd6bdeabda766d385b8f60abb58398238217fe328291603  Jubeat-Weights-v1.1.0.zip' | shasum -a 256 -c - &&
  unzip -n Jubeat-Weights-v1.1.0.zip &&
  shasum -a 256 -c training/results/v11/weights.sha256
```

| 位置 | 内容 |
|---|---|
| `training/local/result/{tap,hold}/` | v1 的两套音乐与排键联合权重、定级和谱面检查文件，共 12 个。v1.1 继续用 v1 为长押套推荐等级 |
| `training/local/v11/weights/` | `sustain.pt` 包含五折长押网络，`levels.joblib` 用于普通套定级，`character.joblib` 估计整套难度倾向，另有两个模型说明文件和手法统计 `phrases.json` |

## 2. 安装运行环境

以下命令在项目根目录执行。已在 Apple Silicon Mac、Python 3.13 和 CPU 推理下验证。系统需可直接调用 `ffmpeg`。首次安装需要联网。`get_transcriber.py` 从 PyPI 下载并核对 Spotify Basic Pitch 0.4.0 和 ONNX Runtime 所需的 wheel。装好后保留 `training/local/wheels` 和 `training/local/vendor`，即可离线生成。

```bash
python3.13 -m venv .venv-training
.venv-training/bin/python -m pip install -r training/requirements.txt
.venv-training/bin/python -B training/get_transcriber.py
.venv-training/bin/python -m pip install --no-deps --no-index \
  --target training/local/vendor --find-links training/local/wheels \
  onnxruntime==1.23.2 flatbuffers==25.9.23 protobuf==6.33.2 \
  coloredlogs==15.0.1 humanfriendly==10.0
```

## 3. 生成两套三档

替换音频路径。输出目录须尚未存在。下面的命令在子目录中启动生成，完成后回到项目根目录。

```bash
(
  cd training || exit 1
  unset JUBEAT_V1_RUN
  ../.venv-training/bin/python -B -m v11.generate "/path/to/song.wav" "../my-first-set" --track both
)
```

`my-first-set/suites.json` 指向 `tap/` 和 `hold/` 两套输出。每套有三张 `*.events.json` 与 `set.json`。检查 `charts` 的 `longs` 字段，普通三档均为 0，长押三档均大于 0。`motion_details` 中的手法位置以每秒 300 刻表示。详见[指定难度、手法及生成方向](USAGE.md)。

## 研究用检查点（可选）

[研究权重](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.1.0/Jubeat-Checkpoints-v1.1.0.zip)含 v1 联合微调前五个阶段的最佳权重、v1.1 长押五折各自选中的检查点，以及用 306 维特征估计难度倾向的对照模型和说明文件。推理包已整合五折长押网络。仅在做分阶段比较时才需要额外下载。检查点不含原始训练数据或优化器状态。

```bash
base=https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.1.0
curl -fLO "$base/Jubeat-Checkpoints-v1.1.0.zip" &&
  echo 'abc15e3f9464105d0453005f33119924203b44f2e633952e1f0b48830556154a  Jubeat-Checkpoints-v1.1.0.zip' | shasum -a 256 -c - &&
  unzip -n Jubeat-Checkpoints-v1.1.0.zip &&
  shasum -a 256 -c training/results/v11/checkpoints.sha256
```

## 检查结果

在源码根目录运行。前两条只用标准库。v1.1 汇总检查从 `training/results/v11/` 读取聚合数据，在开发目录中也可直接读取 `training/local/v11/`。单元测试需要上述 Python 依赖，不读取用户音乐。

```bash
python3 -B training/verify_public.py
python3 -B training/v11/verify_report.py
(cd training && ../.venv-training/bin/python -B -m unittest discover -s v11 -t .)
.venv-training/bin/python -B training/test_training.py
python3 -B -m unittest discover -s techniques
```

复核脚本检查配对样本范围、候选数量、八类频率差距、模型套型、三档顺序、静态冲突、手法覆盖和指定手法测试表。报告中的 `controlled` 顶层值含全部 74 种可请求动作。每套 `metrics.techniques.controlled` 限于 31 种基础动作，`metrics.techniques.library` 为 200 条检测规则。不要把自动生成与显式指定的分母混用。

## 从 v1 训练结果复现实验

以下命令面向拥有匹配 v1 数据快照、曲族划分、音频特征和全部本地评估归档的研究者。公开推理权重不含这些训练数据。应在独立工作目录中运行，避免替换已有的本地结果。指定 `JUBEAT_V1_RUN` 指向完成训练的 v1 目录，另需按 [v1 训练说明](../README.md)准备手法库缓存和本地配置。

```bash
cd training
PY=../.venv-training/bin/python
"$PY" -B -m v11.cache --track hold
"$PY" -B -m v11.measure_meter
"$PY" -B -m v11.learn_data
"$PY" -B -m v11.train_hold --epochs 20
"$PY" -B -m v11.tune_hold
"$PY" -B -m v11.style
"$PY" -B -m v11.tune_cadence
"$PY" -B -m v11.extract_style --section fit
"$PY" -B -m v11.train_character
"$PY" -B -m v11.train_levels
"$PY" -B -m v11.extract_style --section dev
"$PY" -B -m v11.train_character --evaluate
"$PY" -B -m v11.train_levels --evaluate
```

拟合区的功能检查与开发折配对比较分开运行。拟合区的指定手法抽样可读取 `training/local/v11/待试听曲目.json` 中 `tracks` 各项的 `sha256` 以跳过计划试听的录音。未提供此文件时，拟合抽样可能不同。开发折不按试听名单筛选。默认选级的保留策略已固定在 `levels.py`，长押套继续用原模型。

```bash
"$PY" -B -m v11.prepare_eval --where fit
"$PY" -B -m v11.measure_motifs
"$PY" -B -m v11.measure_motifs --extra
"$PY" -B -m v11.measure_controls
"$PY" -B -m v11.measure_intent
"$PY" -B -m v11.prepare_eval --where dev
"$PY" -B -m v11.route_eval --where dev --count 3 --name trial
"$PY" -B -m v11.pick trial
"$PY" -B -m v11.benchmark trial
"$PY" -B -m v11.report_data trial
"$PY" -B -m v11.probe_data
```

`pick` 把候选选择和摘要写到 `local/v11/tests/trial/`。在 `benchmark` 读取参考谱前，先固定选出的结果。复查两个版本时比较解压后每张谱的完整记录。gzip 文件本身可能因时间戳产生不同校验值。附带的 `defaults_recheck.json` 对应此次 v11c 和 v11d 复核，重新训练无法靠沿用该文件证明复现。

如需制作 Apple Silicon 本机推理副本，先用 `package_v1.py` 准备冻结的 `local/v1-inference` 和对应依赖。再运行 `"$PY" -B -m v11.package` 及 `"$PY" -B -m v11.smoke`。打包会拒绝覆盖既有推理目录或压缩包。合成回归会检查文件校验、两套三档回读、指定动作、同种子复现、方向选择、拒绝覆盖和错误输入。

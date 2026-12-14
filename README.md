# Jubeat 谱面生成研究

从一首音乐生成普通、长押两套谱面，每套包含 BSC、ADV、EXT 三档。**v1.2.8** 沿用 v1.1 权重，按标称等级和曲风安排同押，补全普通谱中的节奏短句，并用 507 张官方长押谱的统计校准长押负担。根据音高延续和乐句收尾安排长押，支持交替、直线和呼应，也可按难度指定 74 种手法。生成时只需自备音频和预训练权重，无需访问原曲库或重新训练。

**[下载 v1.2.8](https://github.com/Thregren/jubeat-chart-generation/releases/tag/v1.2.8)** · [安装与复现](training/v12/README.md) · [生成参数与 74 种手法](training/v11/USAGE.md) · [优化报告](training/results/v12/v1.2.8/report.md) · [汇总数据](training/results/v12/v1.2.8/)

## 使用 v1.2 生成新谱

| 下载 | 用途 |
|---|---|
| [算法包](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.2.8/Jubeat-Algorithms-v1.2.8.zip) | 完整训练、生成、手法识别与评估代码，含测试和研究报告。已检出 `v1.2.8` 的用户可跳过 |
| [推理权重 · 24.38 MB](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.2.8/Jubeat-Weights-v1.2.8.zip) | 一次取得普通和长押所需的全部 18 个模型及配套文件，内含沿用的 v1 主干 |
| [可选研究权重 · 19.83 MB](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.2.8/Jubeat-Checkpoints-v1.2.8.zip) | 长押五折独立检查点、难度倾向基线，以及 v1 的五个早期阶段模型 |

先解压算法包，再把推理权重解压到含 `training/` 的项目根目录。[按安装说明](training/v12/README.md)核对摘要，准备 Python 3.13、FFmpeg 和音频依赖。随后从项目根目录运行以下命令。请替换音频路径，输出目录应尚不存在。

```bash
cd training
unset JUBEAT_V1_RUN
../.venv-training/bin/python -B -m v12.generate "/path/to/song.wav" "../my-first-set" --track both
```

输出位于 `my-first-set/tap/` 和 `my-first-set/hold/`。普通套三档均无长押，长押套三档均有长押。每套包含三个 300 Hz 事件谱和一份记录定级、手法与时间位置的 `set.json`。模型版本字段为 `v1.2.8`。

## v1.2 的验证范围

[查看同级对照和局限](training/v12/RESULTS.md) · [逐级 CSV](training/results/v12/v1.2.8/grades.csv) · [汇总核验脚本](training/v12/verify_report.py)

同曲同档的 144 张长押谱用于内部回归。按住侧和实际分配到按住手的新动作分开统计，每次生成还检查能否让同一只手完成整根长押。在 EXT 10.0 附近收紧密集长押，10.4 以上给持续演奏留出更多空间。v1.2.7 在自动编排的 EXT 10.0～10.4 中复核快速接键。如果模型也支持另一处收尾，允许少数长押提前松手，同时保留键位、扫键和长押交替。每个等级同时报告分布差和逐曲误差，方便判断歌曲之间的差别。分手路径是模型推算，尚未完成真人试打。

v1.2.8 只在已有四押中整理部分重音的形状。它分开控制矩形、小方块和整横排的首次出现与重复频率，保留节拍、同押大小、长押起止和全部箭头。[普通与长押的分级对照](training/results/v12/v1.2.8/forms.json)和[手法位置复核](training/results/v12/v1.2.8/techniques.csv)覆盖三次相同曲目的不同采样。

## v1.1 内部开发验证

[历史版本 v1.1.0](https://github.com/Thregren/jubeat-chart-generation/releases/tag/v1.1.0) · [安装与旧版复现](training/v11/README.md)

| 套型 | 套数 | 起音 F1 ±10 ms（v1 → v1.1） | 八类核心手法频率差距降幅 | 三档推荐均在参考等级 ±1 内 |
|---|---:|---:|---:|---:|
| 普通 | 177 | 0.6250 → 0.6753 | 39.0% | 66.1% |
| 长押 | 48 | 0.5748 → 0.6201 | 30.8% | 66.7% |

这 675 张谱来自按曲族划分的内部开发折。八类手法分别按三档统计，降幅衡量生成谱与参考谱在出现频率上的差距。长押完整起止配对 F1 从 0.0434 升至 0.0606，仍需人工试听。尚未完成独立终测或玩家评审。[指标定义和局限](training/v11/REPORT.md) · [逐项对照](training/results/v11/手法对照.csv)

## v1.0.0 历史版本

[完整发布](https://github.com/Thregren/jubeat-chart-generation/releases/tag/v1.0.0) · [权重安装](training/WEIGHTS.md) · [训练入口](training/README.md) · [训练报告](training/results/v1/REPORT.md) · [生成参数](training/USAGE.md)

[v1](training/README.md) 先按音频特征估计整套等级，再共享一条音乐时间轴，逐档预测起音、同押数量和长押。因果 Transformer 负责走位，解码器处理长押占用、面板冷却和同曲乐句复用。

| 训练区内部验证 | 套数 | 起音 F1 ±50 ms | 起音 F1 ±20 ms | 三档等级均在 ±1 内 |
|---|---:|---:|---:|---:|
| 普通 | 177 | 0.747 | 0.720 | 64.4% |
| 长押 | 48 | 0.706 | 0.668 | 66.7% |

每张长押谱都包含长押。完整长押起止的 F1 仅 0.043，同曲走位的重复率也偏低。结果用于模型开发，未做独立终测或玩家评审。[分项指标](training/results/v1/metrics.json) · [手法复核](training/results/v1/techniques.csv)

**[特色手法研究](techniques/README.md)** · [下载离线图鉴](https://github.com/Thregren/jubeat-chart-generation/releases/download/v0.2.0/Jubeat-Atlas-v0.2.0.html) · [下载手法库与报告](https://github.com/Thregren/jubeat-chart-generation/releases/download/v0.2.0/Jubeat-Techniques-v0.2.0.zip) · [初版算法选型](research_20261214/README.md)

## 特色手法库

[v0.2.0](https://github.com/Thregren/jubeat-chart-generation/releases/tag/v0.2.0) 以 1,143 套、3,429 张官方街机谱为分析样本，整理了 [200 条规则](techniques/results/catalog.csv)，其中 189 条有命中。另收录 [1,455 种跨曲复现的八起音句式](techniques/results/phrases.csv)和 [52 条换手复核记录](techniques/results/handoff_review.csv)。本轮未训练模型。

下载公开版 HTML 后，在浏览器中打开即可搜索手法、对比三档覆盖和查找面板图形。若要识别自备的事件谱或重建逐谱图鉴，请参阅[复现方法](techniques/METHODS.md)。

## 初版研究产物

| 主题 | 数据与结果 |
|---|---|
| 定级实验设计 | [实验假设、分组和对照](research_20261214/design.md) |
| 曲库与三档定级 | [曲库统计](research_20261214/inventory.json) · [按套分布](research_20261214/sets.json) · [事件分析](research_20261214/training_stats.json) |
| 连续手法 | [重排对照](research_20261214/motifs.json) · [按键历史实验](research_20261214/continuation.json) · [规则与频次模型](research_20261214/pattern_results.json) |
| 音频与难度 | [声学特征表](research_20261214/acoustic_features.jsonl) · [分组交叉验证](research_20261214/style_results.json) |

特征表包含 1,143 条记录，每条包含曲名、曲族编号、套型、三档等级、主 BPM、音频摘要与 306 维特征。定级实验只使用音频摘要匹配的 1,142 条记录。仓库不含歌曲音频、原始谱面或本地曲库清单。

## 复查结果

在仓库根目录运行以下命令，用 Python 标准库检查已发布结果之间的对应关系，无需曲库。

```sh
python3 research_20261214/verify.py
python3 -B training/verify_public.py
python3 -B training/v11/verify_report.py
python3 -B techniques/verify.py
python3 -B -m unittest discover -s techniques
```

如需用随附的特征表复算定级对照，可在 Python 3.13 虚拟环境中执行以下命令。复算会更新 style_results.json。

```sh
python3 -m pip install -r requirements.txt
python3 research_20261214/compare.py
python3 research_20261214/verify.py
```

## 从本地曲库复查

完整盘点及手法实验需要自备相同结构的曲库和带有本地绝对路径、曲族分组与文件摘要的 refined_candidates.jsonl。将环境变量 `JUBEAT_LIBRARY` 和 `JUBEAT_MANIFEST` 分别指向曲库根目录和清单文件。也可在根目录的 local_paths.json 中以这两个变量名为键填写路径。

按顺序运行 research_20261214 下的 inspect_library.py、continuation.py、pattern_compare.py 可以复算统计与手法实验。audio_probe.py 需要 FFmpeg，会在已有特征表基础上断点续算。如需重新提取，请先备份并移走已有特征表。脚本针对本次研究快照，使用不同数据时需重新核对预期样本量。

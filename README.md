# Jubeat 谱面生成研究

研究如何从一首音乐生成一套 BSC、ADV、EXT 谱面，兼顾整套定级、特色手法与长押可玩性。v1.0.0 已公开训练与生成算法、模型权重、测试、报告和汇总数据。原曲、官方谱面和私人配置保留在本地。

**[v1.0.0 完整发布](https://github.com/Thregren/jubeat-chart-generation/releases/tag/v1.0.0)** · [权重安装](training/WEIGHTS.md) · [训练入口](training/README.md) · [训练报告](training/results/v1/REPORT.md) · [生成参数](training/USAGE.md)

生成新谱只需下载[算法包](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0/Jubeat-Algorithms-v1.0.0.zip)和[推理权重](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0/Jubeat-Weights-v1.0.0.zip)，合计 **23.25 MB**，另需安装运行依赖。已克隆仓库可只下载权重。研究分阶段训练时可另下[其余五阶段权重](https://github.com/Thregren/jubeat-chart-generation/releases/download/v1.0.0/Jubeat-Checkpoints-v1.0.0.zip)，三个压缩包合计 **41.58 MB**。

## 从音乐生成三档谱面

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

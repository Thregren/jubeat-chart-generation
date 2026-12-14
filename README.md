# Jubeat 谱面生成研究

研究如何从一首音乐生成一套 BSC、ADV、EXT 谱面，兼顾整套定级、特色手法与长押可玩性。目前处于算法选型阶段，尚未发布生成器或模型权重。

**[阅读完整研究报告](research_20261214/README.md)** · [定级实验设计](research_20261214/design.md)

## 研究产物

| 主题 | 数据与结果 |
|---|---|
| 曲库与三档定级 | [曲库统计](research_20261214/inventory.json) · [按套分布](research_20261214/sets.json) · [事件分析](research_20261214/training_stats.json) |
| 连续手法 | [重排对照](research_20261214/motifs.json) · [按键历史实验](research_20261214/continuation.json) · [规则与频次模型](research_20261214/pattern_results.json) |
| 音频与难度 | [声学特征表](research_20261214/acoustic_features.jsonl) · [分组交叉验证](research_20261214/style_results.json) |

特征表包含 1,143 条记录，每条包含曲名、曲族编号、套型、三档等级、主 BPM、音频摘要与 306 维特征。定级实验只使用音频摘要匹配的 1,142 条记录。仓库不含歌曲音频、原始谱面或本地曲库清单。

## 复查结果

在仓库根目录运行以下命令，用 Python 标准库检查已发布结果之间的对应关系，无需曲库。

```sh
python3 research_20261214/verify.py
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

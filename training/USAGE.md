# jubeat 第一版生成器

本地实验版。输入一段音频，输出 BSC、ADV、EXT 三张 300 Hz 事件谱和一份整套摘要。普通套与长押套使用各自的权重。暂未经过真人试玩。

公开源码需要按[训练说明](https://github.com/Thregren/jubeat-chart-generation/blob/v1.0.0/training/README.md)生成权重和本地推理副本。以下示例假定已经完成打包。

## 在 Apple Silicon Mac 上运行

从项目根目录运行下面的命令。把引号中的音频路径换成自己的文件，目标文件夹须尚未存在。保留项目的 Python 环境与系统 `ffmpeg` 即可离线运行。请使用你有权处理的音频。

```bash
.venv-training/bin/python -B training/local/v1-inference/training/generate.py \
  "/path/to/song.wav" "training/local/my-tap" --track tap

.venv-training/bin/python -B training/local/v1-inference/training/generate.py \
  "/path/to/song.wav" "training/local/my-hold" --track hold --levels 3 6 9.3
```

在独立副本根目录运行时，使用装有依赖的 Python 和相对路径 `training/generate.py`。如果设置了 `JUBEAT_V1_RUN`，它会优先选择外部训练目录。独立副本请取消该环境变量。

| 参数 | 作用 |
|---|---|
| `--track tap` | 三张谱都只含短按 |
| `--track hold` | 每一张都必须至少有一个长押，无法安排时会停止导出 |
| `--direction auto` | 根据音频和训练中见过的等级组合推荐三档 |
| `--direction casual` 或 `challenge` | 在推荐结果上整体偏轻松或偏挑战。它们是用户偏好，训练素材没有人工曲风标签 |
| `--levels 3 6 9.3` | 按 BSC、ADV、EXT 的顺序指定非递减等级，优先于自动推荐 |
| `--technique ring8` | 优先考虑一种手法。受节奏、冷却和长押限制，可能无法出现 |
| `--candidates 3` | 每档生成 3 个排键候选，按整套难度与顺序组合。可选 1 到 8 |
| `--seed 1412` | 固定随机种子。不同设备或批次的浮点偏差仍可能影响自回归排键 |
| `--device cpu` 或 `mps` | 默认自动选设备。未开放 Metal 的环境可用 CPU |

可选手法包括 `knight` 桂马押、`four_h` 横扫、`four_v` 纵扫、`lr_alt` 左右交互、`double_four` 同步双线、`weave4` 交织双线、`ring8` 八格回转、`ring12` 外圈回转。手法按面板几何检测，无法从谱面断定玩家实际使用的手指。

## 怎样检查结果

- 先看 `set.json`。其中 `chosen_levels` 是目标，`estimated` 是根据生成谱面估算的难度，`longs` 记录长押头数。手法计划在 `planned`，实际检测结果在 `techniques`。候选编号从 0 开始。
- `BSC.events.json`、`ADV.events.json`、`EXT.events.json` 使用每秒 300 刻的研究事件格式。每个事件包含 `tick`、`command`、`value`。生成器会把谱面重新解码，核对键位、占用、时间边界和套型。导出文件仍需相应转换器才能导入具体编辑器。
- 建议使用接近街机曲长、节拍清楚、前后静音较短的剪辑。程序接受 6～720 秒音频。极短、无有效音乐或长时间变速的曲目可能无法生成理想节奏。全局拍速与四拍小节只是估计。仍需试听长押尾、转场与跨手位置。
- 该副本只含本地推理所需的模型、训练区统计、源码和部分运行依赖。当前 `vendor` 面向 macOS Apple Silicon 和 Python 3.13。其他平台需要按 `requirements.txt` 准备环境，换用匹配平台的 ONNX Runtime 1.23.2，安装 `ffmpeg`，保留转录模型。不要加载来自未知来源的 joblib 权重。

旋律前端使用 [Spotify Basic Pitch](https://github.com/spotify/basic-pitch) 0.4.0 官方包中的冻结 ONNX 模型，原始发行包保存在 `training/local/wheels`。有关许可证请参阅原包和 `vendor` 内的发行信息。没有上传音频或发布模型。

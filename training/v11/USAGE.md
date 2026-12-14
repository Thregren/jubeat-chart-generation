# jubeat v1.1 生成参数与手法

输入一段音频，同时输出普通和长押两套。每套独立推荐 BSC、ADV、EXT 三档等级。推理阶段只读音频和本地模型。运行不需要原始曲库。

使用公开仓库或算法包时，请先按[安装说明](https://github.com/Thregren/jubeat-chart-generation/blob/v1.1.0/training/v11/README.md)下载权重和音频依赖。在项目根目录执行 `source .venv-training/bin/activate` 激活 Python 3.13 环境。自行制作的 Apple Silicon 离线副本已含音高模型和运行库，仍需 Python 依赖和系统 FFmpeg。只加载来源可信、校验通过的模型。

从项目根目录进入 `training`，清除指向外部训练目录的环境变量。替换命令里的音频路径，输出目录须尚未存在。

```bash
cd training
unset JUBEAT_V1_RUN
python -B -m v11.generate "/path/to/music.wav" "../my-set" --track both
```

继续在 `training` 目录运行，可单独生成长押套，指定三档等级、ADV 的反向箭头和 EXT 的阶梯。

```bash
python -B -m v11.generate "/path/to/music.wav" "../my-hold" --track hold \
  --levels 3 6 9.3 --technique ADV=arrow_opposite --technique EXT=stair
```

## 选项和文件

| 选项 | 含义 |
|---|---|
| `--track tap` / `hold` / `both` | 普通、长押或两套。普通三档无长押，长押三档每档必须有长押 |
| `--direction auto` / `casual` / `challenge` | 自动、偏轻松、偏挑战。普通套用新选级器，长押套保留 v1 的三档联合推荐器 |
| `--v1-levels` | 两套都用 v1 选级，便于比较手法和编排的改动。手动等级始终优先 |
| `--levels 3 6 9.3` | 直接指定非降序的三档目标，范围 1 至 10.9。双套模式下两套都采用这组等级 |
| `--technique EXT=ring8` | 指定某一档的偏好。省去档名时适用于三档。每个难度最多指定一种，可以多次使用该选项 |
| `--require-technique` | 目标手法须在相应成谱中检出。若无法满足，整次导出停止，不留下半套 |
| `--seed 1412` / `--candidates 3` | 默认种子和每档首轮候选数，每轮 1 到 8 个。换种子可改变排键 |
| `--device cpu` | 默认用 CPU 增量解码，可改用 `mps`。不同后端可能存在数值差异 |

双套时各自输出到 `tap/`、`hold/`。单套直接输出到指定目录。每套含三个 300 Hz 的 `*.events.json` 和 `set.json`。事件编码沿用 v1，版本以 `version` 字段为准。不能写入已有文件夹，不会上传到查看器。

- `charts` 给出目标、估级、音符数、长押数和原八类手法。估级仅作筛选参考。
- `level_source` 记录实际采用手动等级、普通套新模型或 v1 推荐器。`suggested_levels` 仍列出自动建议。
- `motion_details` 给出各档实际检测的动作及位置。时间单位是 tick，除以 300 得到秒数。`achieved` 表示成谱是否检出指定动作，`kept` 和 `missed` 记录常规动作在计划位置上的保留和缺失。
- `audio_character` 把三档等级均值与拟合区水平比较，提供偏轻、居中、偏难的相对分数。最高分低于 0.55 时返回 `uncertain`。它没有独立的曲风或作者意图真值，不覆盖手动设置。
- `shared_holds` 中的 01、02、12 分别是 BSC→ADV、BSC→EXT、ADV→EXT 的完整长押共享比例。一个起止对只计一次。
- 建议试听并检查复杂换手、长押收音、弱拍和变速处。当前采用全曲主脉冲，明显变速曲可能出现偏差。通过几何检查仍需要真人试玩。

## 可指定的动作

共 74 种。前四行的 31 种可以指定，其中多数也会按训练区频率参与自动编排。`knight` 在自动模式中由排键模型自然产生。中间五行是 34 种额外选项，只有明确指定时才会主动安排。最后两行只适用于长押套。

| 类别 | 标识 |
|---|---|
| 滑动、回转 | four_h、four_v、four_d、sweep_repeat、sweep_reverse、box_turn、stair、ring8、ring12 |
| 交互、连打 | lr_alt、weave4、pairs_run、point_run、all16 |
| 双押和变换 | knight、double_four、mirror_run、sym_run、rotate_chord、rows、columns |
| 图形同押 | mini_l、triangle、row3、col3、square、diamond4、cross5、plus5、t5、l5 |
| 三格移动、短连与缺拍 | three_h、three_v、three_d、bend、roll3、rapid_four、missing_step |
| 交织、双线与扫动 | weave、parallel、opposed、sweep_corner、sweep16 |
| 宽角、矩形、直线 | wide_l、rect、diagline、row4、col4 |
| 字形与轮廓 | l6、v5、h8、u7、heart8、bracket5、ladder6、hourglass6、oval6 |
| 块状与组合图形 | block5、block6、block8、block_bar8、bar_mid6、bar_ends6、zig_pair6、notches6 |
| 长押方向 | arrow_parallel、arrow_opposite、full_arrow |
| 长押组合 | hold_line、hold_alternate、hold_slide、hold_opposite、two_sides、relay_lr |

打算尝试大图形同押时，建议只在适合的高难档指定。五键及以上的新增图形要求已有重音和足够间隔，且不能有其他长押占位。`sweep16` 为四次四同押覆盖十六格，`all16` 为十六次单押。连续扫动、连续长押、两手交接及按住时滑动都需要对应的节奏空间。双套模式下，普通套会跳过长押专属动作。无法满足时，普通模式仍输出并报告是否命中，严格模式停止。更多参数可运行 `python -B -m v11.generate --help`。

明确指定最后一行的长押组合时，程序先对既有长押做排键。如果成谱缺少目标动作，可以为该档补试一轮。补试会在模型给出的时长和起音候选内调整松键，或在单押之间交换至多两处长押的分配，保持起音时刻、规划阶段的按键数与长押总数不变。首轮候选保留。选中补试方案时，`motion_details` 内的 `hold_intent.changes` 列出原松键和新松键。`decoder_all_candidates.extra_candidates` 给出实际增加的候选数。无指定动作的自动模式不走补试。

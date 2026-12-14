# jubeat v1.2.3 谱面生成

[下载正式版](https://github.com/Thregren/jubeat-chart-generation/releases/tag/v1.2.3) · [研究报告](../results/v12/v1.2.3/report.md) · [分级数据](../results/v12/v1.2.3/grades.csv)

## 安装与生成

从空目录开始。已检出对应版本源码时只需下载并校验推理权重，解压到包含 `training/` 的项目根目录。现有 v1.1 权重通过下面的文件清单校验后可以直接沿用。研究检查点用于复现，不参与新曲生成。

```bash
version=v1.2.3
base=https://github.com/Thregren/jubeat-chart-generation/releases/download/$version
curl -fLO "$base/SHA256SUMS.txt" &&
  curl -fLO "$base/Jubeat-Algorithms-$version.zip" &&
  curl -fLO "$base/Jubeat-Weights-$version.zip" &&
  grep -E '  Jubeat-(Algorithms|Weights)-.*[.]zip$' SHA256SUMS.txt | shasum -a 256 -c - &&
  unzip -n "Jubeat-Algorithms-$version.zip" &&
  unzip -n "Jubeat-Weights-$version.zip" -d "Jubeat-$version" &&
  cd "Jubeat-$version" &&
  shasum -a 256 -c training/results/v11/weights.sha256
```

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

激活环境后以自备音频生成。长押三档都会保留长押，普通三档不含长押。生成时无需原始曲库。请替换音频路径。

```bash
source .venv-training/bin/activate
unset JUBEAT_V1_RUN
cd training
python -B -m v12.generate "/path/to/music.wav" "../new-set" --track both
```

输出目录须尚未存在。普通套用 `--track tap`，长押套用 `--track hold`。每套仍输出 BSC、ADV、EXT。保留 [v1.1 的手法、难度和种子参数](../v11/USAGE.md)。需要原生成策略时使用 `python -B -m v11.generate`。

## 编排

- **低等级选拍**　BSC 1～3 级优先选择间隔宽松的起音。候选数量不足、需要补入低置信度弱音时，逐步放宽间隔。此时尚未决定哪些键要长押。
- **入门长押节奏**　对于 1～2 级的长押 BSC，若至少五个连续起音间隔规整且强弱交替明显，可以成组省略弱拍，留下重拍和首尾。整段无法按这个方式处理时保留原句。对短间隔的零散弱音，只有两侧仍有按键且不会拉出长空白时才留空。此步保护强起音和长押概率达到一半的候选，最多减少 15% 的候选起音。此后才分配长押。
- **普通谱补拍**　6 级起，先检查整体拍速稳定性和模型预测的起音总量。再核对连续乐句和重新进入前的引子，结合音频瞬态、当前难度的起音预测、邻近时间的预测和前后节奏。重复出现的八分音空位优先留空。每次补完整短句，新增时点只允许单点。BSC、ADV、EXT 的补点上限分别按原起音数的 1.2%、6.4%、6% 取整。长押套不走这一步。
- **同押**　自动编排时，低于 8 级最多四键同押，快速段把可选同押收紧到两键，已安排的长押起点优先。轻松曲 1～3 级可进一步限制为双押。6 级附近会按轻松曲的置信度减少弱重音上的同押，进入 7～8 级时逐步保留构成节奏声部的双押。用户明确指定的大图形可单独预留空间，仍受双手跨度、同键间隔及前后空隙限制。
- **分级长押**　用 169 首拟合曲、507 张谱按 BSC、ADV、EXT 分别估计负担。每档按实际等级做局部加权统计，小数级在线性插值后参与编排。低于本档常见区间时逐渐过渡到下一档位的同级参数。只随源码分发汇总数据 `hold_curves.json`。长押时长与持续期间的起音数分开处理，允许安静处的延音，也给高难谱保留带旋律的长音。
- **收尾和交接**　根据单根长押的内含起音、八秒窗口和多指并按情况选择收尾。模型也支持下一个长音起点时，允许把相邻两根接起来，既可以提早松手也可以延长。负担超出目标时优先在模型认可的时点中选较早的结尾，必要时把双长押中一指改为点按。收尾调整保留每组的起音和至少一个长押。重排指定手法时会重新检查可用手位。
- **长押中的双押**　ADV 和 EXT 从 8 级起，根据模型提出的同押数、成对重音和同级参考量挑选短句。两次连续双押必须都有原始重音支持。EXT 9 级起可以保留三至四次等间隔的双押，缺一处时允许从附近约八拍内的孤立双押调来一个点按。调动前后保留每次起音、长押起止和按键总数，另查同格冷却。此后的手位限制仍能裁掉额外的点按。
- **空闲手应答**　单根长押期间，如果一段短句中没有其他长押头，单侧八格也有余量，尝试让空闲手接下整句。给连续双押预留邻格，优先让下一组保持相同的指距。以最终分手结果统计两次双押是否都由空闲手完成。

## 歌曲与长押的配合

1. 从已有的 50 Hz 音频特征中跟踪 88 个音高。允许中间出现一两帧弱音，用明确的同音重奏分开前后两根音。至少连续六帧的音可以参与判断。在每个已有起音前后 90 毫秒内寻找最匹配的声部，给起按和相关的收尾候选加权。多个声部同时出现时取最佳分数，避免乐器叠加直接抬高按键数。
2. 根据模型认为可能长按的起音有多少、信心有多强，调整等级先验给出的组数。概率为 p 时，有效数量为 `sum(p)² / sum(p²)`。总置信度很低时限制放大幅度。根据本曲相对突出的短时值、和声和混合起按倾向，调整半拍以内的长押、同时按下的长押数和点按配合。实际数量还受起音间隔和可用手位限制。
3. 两根前后进入、持续时间重叠的长押，可以在模型同时支持的位置收尾。后处理只允许在无后续起按冲突的空档延长较短的一根，保护已有的交接点。适合同时松开的两个长押可优先放在相邻格，保留跨区展开的可能。
4. 普通与长押共用按键预留。若先排和弦会挤掉后面的拍，先给长押和每次起音留一个位置，再按重音补回多指长押和普通同押。若单点也会在 309 tick 内用完 16 格，优先保留长押组，并记录无法安排的起音。

## 长押乐句

给 4 级及以上的谱面寻找半拍或一拍一步的短句。第一个候选保留原编排。默认生成三个候选，后续候选可以尝试以下手法。只使用一个候选时不会触发自动的长押角色交换。明确指定的手法优先，仍可使用已有参数，例如 `--technique EXT=hold_alternate`。

- **长押左右交替和直线**　交替允许连续 3～7 步，直线允许 3～4 步。各步间隔最大差为 5 tick，约 17 毫秒。EXT 8 级起允许各拍之间有不同数量的单点。已有和弦、其他长押头会打断这一段。
- **角色交换**　在已有单点之间调换哪些键长按。检查原模型的起音支持和结束候选，保护三档之间已经共用的起止区间。角色交换这一步保持起音、各时刻的按键数和整谱长押数。不允许在已超过参考值的八秒段内继续增大负担。后续候选仍可按伴奏预算调整普通点按。
- **乐句再现**　同一音频里再次出现节奏、拍相和音频特征都相近的乐句时，可在第二处复现同一组长押键位。两段需留足同格冷却和收尾余量。实际得分按成谱中落在目标时间的交替或直线窗口计算，快速接键超出参考量时降低手法加分。
- **交叠与呼吸**　ADV 和 EXT 在长押重叠超过同级参考量时，优先检查短暂叠尾和前一根包住后一根的情况，优先保留有其他起音的配合。若本曲相邻长押很少自然成串，可以把孤立交接改成短休止，保持按住期间的起音数。两种改变都必须有模型支持的收尾时间。
- **箭头**　相邻成排的双长押偏好平行方向，跨角长押偏好相反方向。直线经过排键和分手复核后，若仍成直线，可以统一箭头方向，避开按住格、箭头路径和即将按下的键。

## 排键和复核

- **占手侧**　左两列和右两列用于估计常用手位。按住一侧时优先让对侧接键。双长押期间有其他起音时，优先把两指摆在同侧相邻格。松手当拍若还有普通点按，尝试由空闲侧接手，保留指定手法和复现乐句，并重算整段双手负担。
- **占手时的快速接键**　沿可行分手路径，跟踪每一个持续中的长押。按住它的手在 200 毫秒内接第二次，或在 450 毫秒内接第三次，都会提高候选代价。每个时点至多记一次，同格新长押重新计数。按等级、曲长和实际伴奏量给出容许量，伴奏稀疏时收紧。超过参考范围时，可把未被保护的单点移到相邻格交给空闲手。遇到快速双押也可以固定一键、微调另一键，同时保持两键间距。只有分手路径证实占手动作减少，且没有新的快速接键和整段姿势代价上升，才接受换位。这些阈值供生成器比较候选，属于编排偏好。
- **双手**　从按下到收尾，同一个长押归同一只手。收尾当拍和随后 12 tick 仍保留原手位。新键和仍占用的按键合计通常最多四格，BSC 在旧长押仍持续时最多三格。箭头端点不占手指。每手最多五格，手内任意两格的网格距离平方不超过 5。算法枚举分手方案，用动态规划检查整段，允许交叉和左右手越过中线。无解时尝试连同前后受影响的键一起换位。修复失败的候选不参与导出。
- **普通谱**　高速段里孤立的弱拍双押可以和附近较宽松的重拍单点交换。轻伴奏候选会保留紧密相连的双押。五键及以上和弦要给进出手留时间。手法插入、乐句复用和最后验收都受同押上限约束。
- **伴奏**　按谱面类型、难度和曲中起音数计算伴奏的疏密范围。参考同难度谱面的连续和弦比例，允许在八拍左右的范围内移动孤立双押，和附近的双押组成短句。这一步保留起音、和弦大小分布和总键数，避开指定的手法和持续中的长押。
- **快速换位**　短时间内难以连续够到的键位会增加候选代价。如果相邻两拍相隔不超过 120 毫秒，修正器可以把未受保护的点按移到相邻格，前提是不会引入新的同格冲突，也能兼顾前后手位。指定手法和复现乐句不参与这一步。快速换位属于软约束。
- **重复乐句**　用本曲的音频特征、相对时序和长押结构寻找复现位置。在添加装饰、复现和应答时重新检查可用手位与同格冷却。严格指定的手法须能从最终事件中检出。
- **验收**　导出前复核时间、和弦大小、长押起止、箭头冲突、同键间隔、三档顺序和连续分手。生成器只使用输入音频、本地模型和已有统计。

## 检查

在 `training` 下运行。单元测试使用合成片段，不要求曲库或已训练权重。

```bash
python -B -m unittest discover -s v12 -t .
python -B -m unittest discover -s v11 -t .
python -B v12/verify_report.py
```

本地配好权重和音频依赖后，可运行 `python -B -m v12.smoke`。它在临时目录里合成音频、生成两套六张谱并重新读取导出的事件，检查三档顺序、指定手法和双手分配。完成后会自动清理临时文件。

配置好本地曲库、特征缓存和内部划分后，可以运行以下离线对照。第一条只读取官方谱，第二条根据开发集音频自动定级，后四条只把同曲官方三档等级作为难度输入。官方键位仅用于评估。各命令只向标准输出写汇总统计。具体口径见[本轮对照](RESULTS.md)。

```bash
python -B -m v12.benchmark --official --track hold
python -B -m v12.benchmark --track both --candidates 3 --seed 1412
python -B -m v12.benchmark --track hold --match-levels --candidates 3 --seed 1412
python -B -m v12.study --candidates 3 --seed 1412
python -B -m v12.figures --candidates 3 --seed 1412
python -B -m v12.composition --candidates 3 --seed 1412
```

从 v1.2.2 起，`composition.json` 报告逐曲误差。使用上一版源码和相同的本地数据复算对照时，在本版 `training` 下运行 `PYTHONPATH="/previous-source/training:." python -B -P v12/composition.py`，替换为真实路径。模块搜索顺序保证使用上版生成器。

从 v1.2.3 起，`figures.json` 还报告长押下连续双押的形状和分手。按照相同方法执行 `PYTHONPATH="/previous-source/training:." python -B -P v12/figures.py` 可复算 `previous-figures.json`。

从 v1.2.1 起，`stability.json` 用三个种子复核同一批开发曲。以下命令在临时目录写入本地汇总文件。每次都是 144 张，三次包含相同的歌曲。

```bash
out=$(mktemp -d)
for seed in 1412 2718 5099
do
  python -B -m v12.study --candidates 3 --seed "$seed" > "$out/$seed.json" || break
done
python -B v12/verify_report.py --combine-seeds "$out/1412.json" "$out/2718.json" "$out/5099.json" > "$out/stability.json"
```

重建参考曲线需要配置好本地拟合集，在源码副本中运行 `python -B -m v12.collect`。这一步会重写本地 `v12/hold_curves.json`。日常生成直接读取随包附带的文件。

在 `set.json` 的 `motion_details[].checks` 中可以查到下列统计。

| 字段 | 含义 |
| --- | --- |
| `during`、`same_side`、`both_sides` | 长押持续中有新起音、该起音碰到占用侧、起音时两侧都被占用的时点数 |
| `same_hand` | 求解得到的可行分手方案里，有手还按住旧键时又要接新键的时点数 |
| `rapid_same_hand` | 同一只手持续按住同一个长押时，快速连续接键的时点数 |
| `release_side`、`release_handoffs` | 收尾前后 10 毫秒内同侧接键的时点数，以及修正器移交空闲侧的次数 |
| `pairs_with_work`、`same_side_pairs` | 两键均为长押且共同持续期间有新起音的组数，以及其中起点落在同一半区的组数 |
| `peak_inside_keys`、`peak_same_side` | 任意八秒内持续期间的新键数峰值，以及单根长押期间同侧新起音次数峰值 |
| `eased_groups`、`shorter_groups`、`mean_hold_ms` | 编排提前结束的长押组数、物理约束再次缩短的组数、长押平均毫秒数 |
| `untangled_groups`、`spaced_relays` | 减少多余重叠的长押组数，以及加入收尾留白的孤立交接数 |
| `chain_hits`、`phrase_credit` | 自动长押乐句在成谱中被重新识别的窗口数，以及候选评分中对应的手法加分。只在候选采用该方案时记录 |
| `linked_doubles`、`shared_taps` | 同一持续键下相隔不超过 450 毫秒的连续两次纯双押，以及整段分手复核后由另一只手接走的点按数，后者包括双押中移走的一键 |
| `pivoted_doubles`、`revoiced_doubles` | 保持指距调整手位的双押数，以及为三至四组连续双押调动的点按数。重新安排长押时沿用先前的调动计数 |
| `rapid_allowance`、`rapid_excess` | 候选评分中按住手快速接键的容许量和超出次数 |
| `recovered_attacks`、`chord_reduction` | 补拍新增的单点时刻数、按等级和风格收敛同押时去掉的额外键数 |
| `expected_groups`、`effective_heads`、`target_groups` | 等级先验给出的长押组数、模型概率的有效起音数、音乐调整后的目标组数 |
| `supported_heads`、`short_bias` | 音高支撑分超过 0.25 的可选起音数、半拍以内长押的额外偏好值 |
| `shared_cutoffs` | 平衡手位后在收尾协调步骤中改成同一结束时间的长押组对数。最终共同松手次数见成谱统计 |
| `reserved_attacks`、`unplaced_attacks`、`reduced_longs` | 预留算法救回的时点数、仍无法容纳的时点数、此步骤去掉的额外长押指数量 |

`set.json` 中的 `motion_details[].checks` 会记录 `path_faults`、`fast_travel`、`rapid_travel` 和编排改动。`grouped_accents` 统计重音编排时的移位次数，`soft_landings` 统计快速换位修正次数。需要复查录入事件时，`v12.hands.audit(notes)` 返回冲突时刻，或每个起音的左右手位掩码及代价。位 0 到 15 从左上至右下按行排列。时间单位为 1/300 秒。

40 毫秒余量、跨度和快速移动代价都是生成策略参数。分手检查没有模拟具体指长、手腕姿势、遮挡或玩家习惯，也不依赖中途换手接管长押。通过检查仍需要真人试打，文件里的 `accepted_by_playtest` 保持为 `false`。

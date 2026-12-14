"""Audit local experiment evidence and write a Chinese report from the measured results."""

import gzip
import json
import zipfile
from collections import defaultdict
from datetime import datetime

import numpy as np
from scipy.optimize import linear_sum_assignment

from core import FOLD, LOCAL, OUT, SEED, SLOTS, TAGS, charts, now, require_run, save, sha

from assessment import compare_schedule, playback_checks, set_consistency
from package_v1 import JOBS, read, verify, verify_models
from prepare import decode
from routing import plan_from_chart

TITLE = {"tap": "普通", "hold": "长押"}
LABELS = ("桂马押", "横扫", "纵扫", "左右交互", "同步双线", "交织双线", "八格回转", "外圈回转")
MODES = ("unguided", "guided", "picked")
TASK = {
    "layout": "基础排键",
    "hold_layout": "长押排键",
    "techniques": "手法辅助",
    "music": "音频选点",
    "joint": "联合微调",
}
POLICY = {"unguided": "单候选，无乐句引导", "guided": "单候选，有乐句引导", "picked": "三个候选择优"}
BUNDLE = LOCAL / "v1-inference"


def per(value):
    return f"{value * 100:.1f}%"


def real(value):
    return f"{value:.3f}"


def elapsed(a, b):
    s = (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()
    return f"{int(s // 60)} 分 {int(s % 60)} 秒"


def hold_pairs(ref, gen):
    """Match a complete hold on the two time axes, ignoring panel and arrow choices."""

    def unpack(chart):
        onsets = {t for t, _, _, _ in chart["notes"]}
        holds = [(t, e) for t, _, e, _ in chart["notes"] if e]
        if not holds:
            raise ValueError("missing hold")
        return np.asarray(sorted(set(holds))), sum(e in onsets for _, e in holds) / len(holds)

    a, aligned_ref = unpack(ref)
    b, aligned_gen = unpack(gen)
    adjacent = np.max(np.abs(a[:, None, :] - b[None, :, :]), axis=2) <= 15
    i, j = linear_sum_assignment(adjacent, maximize=True)
    paired = 2 * int(adjacent[i, j].sum()) / (len(a) + len(b))
    return (paired, aligned_ref, aligned_gen)


def verify_archive(root, result, original):
    """Reproduce published timing scores using the actual post-routing events."""
    path = root / "generated.jsonl.gz"
    if sha(path.read_bytes()) != result["archive_sha"]:
        raise ValueError("archive checksum")
    rows = {row["id"]: row for row in result["rows"]}
    expected = {c["id"]: c for c in original}
    paired = []
    with gzip.open(path, "rt") as f:
        for c in map(json.loads, f):
            ref = expected.pop(c["id"])
            if (c["track"], c["slot"]) != (ref["track"], ref["slot"]):
                raise ValueError("chart type or slot changed")
            playback_checks(c)
            actual = compare_schedule(ref, plan_from_chart(c))
            if any(rows[c["id"]][k] != v for k, v in actual.items()):
                raise ValueError(("timing metric changed", c["id"]))
            if c["track"] == "hold":
                paired.append(hold_pairs(ref, c))
    if expected:
        raise ValueError("incomplete archive")
    if not paired:
        return None
    return dict(
        zip(("pairs_f1", "aligned_reference", "aligned_generated"), np.mean(paired, axis=0).tolist())
    )


def verify_eval(tr, split):
    d = OUT / tr
    root = d / "validation_v1"
    n = split["tracks"][tr + "_valid"]["charts"]
    timing = {k: read(root / (k + "_timing.json")) for k in ("music", "joint")}
    auto = {k: read(root / (k + "_autonomous.json")) for k in MODES}
    route = {
        k: read(d / "rollout" / (k + ".json"))
        for k in ("reference", "rule", "frequency", *list(JOBS[tr])[:-2])
    }
    controls = read(d / "controls" / "results.json")
    audit = read(d / "technique_audit" / "summary.json")
    if audit["generated_sha"] != auto["picked"]["archive_sha"] or len(audit["rows"]) != n:
        raise ValueError("detector audit missing or stale")
    if controls["diagnostics"]["cooldown_relax"] or controls["charts"] != controls["n"] * 3 * 11:
        raise ValueError("control checks")
    for x in controls["rows"]:
        if (x["holds"] > 0) != (tr == "hold"):
            raise ValueError("mixed control suite")
    original = [c for c in charts() if c["val"] and c["track"] == tr]
    expected = {c["id"] for c in original}
    base = [plan_from_chart(c) for c in original]
    groups = [set_consistency(base[a : a + 3]) for a in range(0, len(base), 3)]
    sharing = {k: float(np.mean([row[k] for row in groups])) for k in groups[0]}
    if len(expected) != n:
        raise ValueError("chart count")
    for name, r in {**route, **timing, **auto}.items():
        if len(r["rows"]) != n or {c["id"] for c in r["rows"]} != expected:
            raise ValueError(("incomplete evaluation", tr, name))
        if any("family" in c and c["family"] not in split["valid_groups"] for c in r["rows"]):
            raise ValueError("wrong evaluation population")
    for name, r in auto.items():
        if r["diagnostics"]["cooldown_relax"] or len(r["sets"]) * 3 != n:
            raise ValueError("set audit")
        for c in r["rows"]:
            stats = c["stats"]
            if (stats["holds"] > 0) != (tr == "hold") or stats["short_reuse"] or not stats["events"]:
                raise ValueError("invalid chart metrics")
            if c["frames"] != stats["events"] or c["heads"] != stats["heads"]:
                raise ValueError("missed planned event")
    a = auto["picked"]["rows"]
    b = auto["guided"]["rows"]
    if not all(
        (x["id"], x["frames"], x["f1_50"]) == (y["id"], y["frames"], y["f1_50"]) for x, y in zip(a, b)
    ):
        raise ValueError("candidate selection changed the timing")
    level = {
        k: read(d / "levels" / (k + ".json")) for k in ("metrics", "check", "policy", "policy_valid")
    }
    models = {k: read(d / k / "finished.json")["best"] for k in JOBS[tr]}
    return dict(
        timing=timing,
        auto=auto,
        route=route,
        controls=controls,
        level=level,
        models=models,
        sharing=sharing,
        audit=audit["results"],
        hold_detail=verify_archive(root, auto["picked"], original),
    )


def worst(table):
    out = defaultdict(list)
    for r in table["rows"]:
        out[r["sid"]].append(r["f1_50"])
    return sorted((round(float(np.mean(v)), 4), k) for k, v in out.items())[:3]


def collect_examples(results, names):
    """Keep the already selected examples usable without access to the training drive."""
    table_rows = []
    files = {}
    for tr, v in results.items():
        root = OUT / tr / "validation_v1"
        examples = v["auto"]["picked"]["examples"]
        ids = {(3 * i + s + 1) for i in examples for s in range(3)}
        with gzip.open(root / "generated.jsonl.gz", "rt") as f:
            reference = {c["id"]: c for c in map(json.loads, f) if c["id"] in ids}
        for sid in examples:
            src = root / "picked_auto" / f"sample_{sid:04d}"
            name = f"{tr}-{sid:04d}"
            meta = read(src / "set.json")
            files[name + "/set.json"] = (src / "set.json").read_bytes()
            if meta["track"] != tr or meta["source_sid"] != sid:
                raise ValueError("sample metadata")
            for i, slot in enumerate(SLOTS):
                path = src / (slot + ".events.json")
                replay = decode(read(path))
                chart = reference.pop(3 * sid + i + 1)
                if chart["slot"] != slot or replay["notes"] != chart["notes"]:
                    raise ValueError("preview differs from validation archive")
                files[name + "/" + path.name] = path.read_bytes()
            levels = " / ".join(f"{x:g}" for x in meta["chosen_levels"])
            holds = " / ".join(str(c["longs"]) for c in meta["charts"])
            table_rows.append((names[sid], TITLE[tr], levels, holds, name))
        if reference:
            raise ValueError("unused preview")
    cols = ("曲目", "套型", "三档等级", "三档长押数", "目录")
    lines = [
        "# 第一版生成样例",
        "",
        "三档依次为 BSC、ADV、EXT。每秒 300 刻。压缩包只含本地生成的研究事件谱和生成摘要，不含录音或原谱。",
        "",
    ]
    lines.extend("| " + " | ".join(r) + " |" for r in [cols, ["---"] * len(cols), *table_rows])
    files["说明.md"] = ("\n".join(lines) + "\n").encode()
    target = LOCAL / "第一版生成样例.zip"
    tmp = target.with_suffix(".writing")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path, data in files.items():
            z.writestr(path, data)
    with zipfile.ZipFile(tmp) as z:
        if set(z.namelist()) != set(files) or any(z.read(k) != v for k, v in files.items()):
            raise ValueError("example archive changed")
    tmp.replace(target)
    return cols, table_rows


def render(verified, split, results, started):
    L = []

    def add(*lines):
        L.extend(str(x) for x in lines)
        L.append("")

    def table(headers, rows):
        L.append("| " + " | ".join(headers) + " |")
        L.append("|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|")
        for row in rows:
            assert len(row) == len(headers)
            L.append("| " + " | ".join(map(str, row)) + " |")
        L.append("")

    def pair(fn):
        return [(TITLE[k], *fn(v)) for k, v in results.items()]

    stop = max(s["finished"] for t in verified.values() for s in t.values())
    total = sum(s["epochs"] for t in verified.values() for s in t.values())
    n = sum(len(v["auto"]["picked"]["rows"]) for v in results.values())
    add(
        "# jubeat 第一版训练报告",
        "",
        f"2026-12-14 · M1 Max 64 GB · PyTorch MPS · 种子 {SEED} · 训练区内部第 {FOLD} 折",
        "",
        f"从 {started[11:19]} 开始复核数据，{stop[11:19]} 保存最后一个阶段的结果，训练与准备合计 {elapsed(started, stop)}。七个神经网络阶段共 {total} 轮。另做了独立生成、音频错配、延迟和控制实验。全程在本机完成。",
        "",
        "**先看结果**　从音乐自动推荐三档等级，再推断起音、同押数量和长押，最后排键。输出经过格式和冲突检查，尚未进行真人试玩。",
    )
    table(
        [
            "整套生成",
            "套数",
            "起音 F1 ±50 ms",
            "起音 F1 ±20 ms",
            "生成按键",
            "其中长押",
            "三档等级都在 ±1 内",
        ],
        pair(
            lambda v: (
                len(v["auto"]["picked"]["sets"]),
                real(v["auto"]["picked"]["aggregate"]["all"]["f1_50"]),
                real(v["auto"]["picked"]["aggregate"]["all"]["f1_20"]),
                v["auto"]["picked"]["totals"]["all"]["heads"],
                v["auto"]["picked"]["totals"]["all"]["holds"],
                per(v["level"]["policy_valid"]["automatic"]["all_one"]),
            )
        ),
    )
    add(
        f"对 {n // 3} 套、{n} 张内部验证谱，默认配置每档生成三个排键候选再成套选择。每个候选均检查 300 Hz 事件回读、同键重复、按住时占用、长押方向及时间边界。所有普通谱均没有长押，每张长押谱均有长押。单候选两组对照与默认配置共解码 {n * 5:,} 张，另有 {sum(v['controls']['charts'] for v in results.values()):,} 张控制实验谱。各组共用曲目，不能相加当成新样本量。",
        "",
        "只有内部折验证。全套输出按训练区先验和本轮内部指标调试过。没有把 calibration、selection、最终测试区或玩家试听结论用来拟合模型。",
    )
    add(
        "## 1　怎么评估音乐有没有起作用",
        "",
        "先给定三个官方等级，不提供原谱速度、拍点、落键数、长押或格位。将同一时刻的所有键合成一次起音，以 ±50 毫秒和 ±20 毫秒做一对一匹配，再对谱面 F1 求算术平均。F1 同时考虑漏点和多余的点，多种写法都可能合理。",
    )
    rows = []
    for tr, v in results.items():
        for k, r in v["timing"].items():
            a = r["aggregate"]["all"]
            rows.append(
                (
                    TITLE[tr] + " · " + TASK[k],
                    *[
                        real(a[i])
                        for i in (
                            "f1_50",
                            "f1_20",
                            "wrong_f1",
                            "shifted_f1",
                            "restored_f1",
                            "pulse_f1",
                            "bar_f1",
                        )
                    ],
                )
            )
    table(["条件", "原曲 50 ms", "原曲 20 ms", "换歌", "延后 80 ms", "校正后", "拍点", "小节"], rows)
    add(
        "换歌时换成其他曲族中时长差第三小的录音，保持目标等级与随机种子。延迟实验将两路音频输入特征向后平移 80 毫秒并重新生成，校正时再将生成结果平移回来。拍点、小节、换歌和延迟列均用 ±50 毫秒。"
    )
    for tr, v in results.items():
        a = v["timing"]["joint"]["aggregate"]["all"]
        ci = a["paired_onset"]
        add(
            f"{TITLE[tr]}谱联合模型相对换歌的起音 F1 差为 {ci['delta']:+.3f}，按 {ci['n_groups']} 个曲族重抽样 2,000 次，95% 区间为 [{ci['ci95'][0]:.3f}, {ci['ci95'][1]:.3f}]。预测平移一致性 F1 为 {a['translation_f1']:.3f}，容差 20 毫秒。"
        )
    a = results["hold"]["auto"]["picked"]["aggregate"]["all"]
    add(
        f"长押套完全自动生成时，长押起点 F1 为 {a['hold_f1']:.3f}，松键时刻 F1 为 {a['release_f1']:.3f}，均为 ±50 毫秒。它们按时刻去重，未要求键位相同。每档都有长押只说明套型符合要求。"
    )
    h = results["hold"]["hold_detail"]
    add(
        f"再要求同一个长押的起点、终点都在 ±50 毫秒内，完整长押 F1 为 {h['pairs_f1']:.3f}。按起止时刻组合去重后做一对一最大匹配，忽略键位和方向。按每张谱的长押数计算，松手时恰好还有新起音的比例在原谱中平均为 {per(h['aligned_reference'])}，在生成谱中为 {per(h['aligned_generated'])}。建议试听时留意松手是否过于依赖下一次按键。"
    )
    probe_path = LOCAL / "hold_probe.json"
    probe = read(probe_path) if probe_path.is_file() else {}
    if probe.get("checkpoint_sha256") == verified["hold"]["joint"]["sha256"] and probe.get(
        "decoder_sha256"
    ) == sha((BUNDLE / "training/arrange.py").read_bytes()):
        tests = probe["probes"]
        best = max(tests.values(), key=lambda p: p["release"])
        base = tests["0"]
        add(
            f"另在 {probe['fit_sets']} 套拟合曲上对照原方案与 {len(tests) - 1} 种松键评分。改用对数概率，减小拍点、旋律和邻近起音的影响后，松键 F1 最高从 {base['release']:.3f} 升至 {best['release']:.3f}，与新起音同步的比例却从 {per(base['exact'])} 升至 {per(best['exact'])}。增益小且未缓解同步偏多的问题，本版保留原方案。此项只在拟合区做诊断，与上面的内部验证分数分开看。"
        )
    rows = []
    for tr, v in results.items():
        for s in SLOTS:
            a = v["auto"]["picked"]["aggregate"][s]
            rows.append(
                (
                    TITLE[tr] + " · " + s,
                    real(a["precision_50"]),
                    real(a["recall_50"]),
                    real(a["f1_50"]),
                    per(a["count_match"]),
                    round(a["frames"]),
                    round(a["reference_frames"]),
                    real(a["requested_gap"]),
                    real(a["estimate_gap"]),
                )
            )
    table(
        [
            "自动生成",
            "精确率",
            "召回率",
            "起音 F1",
            "命中时同押数相同",
            "平均起音",
            "原谱起音",
            "定级误差",
            "谱面估级偏差",
        ],
        rows,
    )
    add(
        "定级误差是自动推荐相对原谱的绝对差。谱面估级偏差是独立估级器对生成结果的打分与目标之差，取绝对值。该估级器也参与候选排序，因此最后一列不能当作独立的质量验证。"
    )
    add(
        "## 2　轻松曲和高难曲的整套定级",
        "",
        "普通与长押分别用 306 项全曲音频特征拟合三输出 ExtraTrees。通过每棵树中落到同一叶子的训练样本，计算一个等级组合的预期误差与三档同时命中概率。只在四个拟合折内部交叉验证代价权重。自动推荐优先选择训练里出现过的等级组合，并给出两个补充选项。",
    )
    rows = []
    for tr, v in results.items():
        lv = v["level"]
        p = lv["policy_valid"]
        a = p["automatic"]
        m = lv["metrics"]
        rows.append(
            (
                TITLE[tr],
                real(m["median_mae"]),
                real(m["mae"]),
                real(a["mae"]),
                per(m["median_all_within_one"]),
                per(p["nearest"]["all_one"]),
                per(a["all_one"]),
                per(a["any_three"]),
                real(a["rank"]),
            )
        )
    table(
        [
            "套型",
            "中位数 MAE",
            "连续回归 MAE",
            "推荐 MAE",
            "固定 ±1",
            "最近组合 ±1",
            "首选 ±1",
            "三选一 ±1",
            "等级秩相关",
        ],
        rows,
    )
    add(
        "MAE 用等级作单位。±1 指一套中三档都在原谱上下一级内。三选一只看三组建议中有没有符合要求的组合，不能当成模型自动选中的比例。秩相关按每套三个等级的均值计算。"
    )
    for tr, v in results.items():
        r = v["level"]["policy_valid"]
        a, b = r["difficulty_tails"]["lower"], r["difficulty_tails"]["upper"]
        add(
            f"{TITLE[tr]}套按拟合区三档均值的下、上四分位分组。偏轻松的 {a['n']} 套平均偏差 {a['bias']:+.2f} 级，偏难的 {b['n']} 套平均偏差 {b['bias']:+.2f} 级。"
        )
    add(
        "整体难度仍向常见等级集中。曲库没有独立的轻松游玩、竞技挑战意图标注。音乐特征只能估计官方编排趋势，轻松或挑战方向可以额外指定。"
    )
    rows = []
    for tr, v in results.items():
        d = v["controls"]["directions"]
        for k, name in [("casual", "轻松"), ("auto", "自动"), ("challenge", "挑战")]:
            a = d[k]
            rows.append(
                (
                    TITLE[tr] + " · " + name,
                    f"{a['requested']:.2f}",
                    f"{a['estimated']:.2f}",
                    round(a["heads"]),
                    f"{a['holds']:.1f}",
                    per(a["heads_direction"]) if k != "auto" else "—",
                )
            )
    table(["同曲方向对照", "目标均值", "估级均值", "平均按键数", "长押均数", "按键数同向变化"], rows)
    add(
        "上表只用内部验证中普通与长押共用的 14 段录音，单候选，同一随机种子。按键数同向变化指相对自动版，轻松版变少或挑战版变多的谱面比例。"
    )
    add(
        "## 3　排键、手法和乐句",
        "",
        "先只给官方起音和同押数。长押套另给每次起音的长押数量与释放时刻集合。从空白开始排键，仅用已生成的历史继续走。对比规则、频次和学习模型。",
    )
    rows = []
    for tr, v in results.items():
        for k, r in v["route"].items():
            a = r["totals"]
            label = {"reference": "官方参照", "rule": "规则", "frequency": "频次", **TASK}[k]
            rows.append(
                (
                    TITLE[tr] + " · " + label,
                    real(a.get("descriptive_gap", 0)),
                    per(a["all"]["repeat8"]),
                    per(a["all"]["matching16"]),
                    a["all"]["short_reuse"],
                )
            )
    table(
        ["给定节奏后排键", "手法频率差 ↓", "同曲 8 起音重复", "拟合区 16 起音重合", "短间隔重用"], rows
    )
    add(
        "手法频率差是 8 项手法在 3 档中每千起音出现率与原谱之比取自然对数、取绝对值、再平均，两边各加 0.1 平滑。这里只衡量分布。短间隔重用统计同一格两次按下间隔短于 309 刻的次数。重复与重合只比较原始面板集合序列，忽略时距和长押尾，没有旋转或镜像归一化。",
        "",
        "普通谱加入手法监督后，分布与官方更接近。长押模型在这项分布指标上仍落后于频次法。两条路线的同曲乐句重复都偏少。",
    )
    rows = []
    for tr, v in results.items():
        for mode, x in v["auto"].items():
            a = x["totals"]["all"]
            d = x["consistency"]
            rows.append(
                (
                    TITLE[tr] + " · " + POLICY[mode],
                    real(x["descriptive_gap"]),
                    per(a["repeat8"]),
                    per(a["matching16"]),
                    per(d["head_ordered"]),
                    per(d["est_ordered"]),
                    per(d["bsc_ext"]),
                    per(d["adv_ext"]),
                )
            )
    table(
        [
            "自动生成",
            "手法差 ↓",
            "同曲重复",
            "拟合区重合",
            "按键数有序",
            "估级有序",
            "BSC 共享",
            "ADV 共享",
        ],
        rows,
    )
    add(
        "共享比例指低档起音恰好也在 EXT 中出现的比例。单候选两行用于检查乐句规划的影响。规划可以调整同押数，按能量和已预测的手法分配局部几何，并在相似音乐段落复用本曲已生成的走位。三个候选择优时另加入难度和排序选择。"
    )
    old = OUT / "tap" / "validation" / "picked_autonomous.json"
    if old.exists():
        before = read(old)
        after = results["tap"]["auto"]["picked"]
        src = results["tap"]["sharing"]
        add(
            f"本轮有一次解码调整。普通谱初次生成的 BSC 与 EXT 起音重合率为 {per(before['consistency']['bsc_ext'])}，原谱是 {per(src['bsc_ext'])}。在 56 首拟合区歌曲上比较后，去掉了低档对 EXT 起音的额外奖励，保留同时选中时的时间对齐。复测重合率为 {per(after['consistency']['bsc_ext'])}，BSC 起音 F1 从 {real(before['aggregate']['BSC']['f1_50'])} 变为 {real(after['aggregate']['BSC']['f1_50'])}。初次结果在 tap/validation，复测在 validation_v1。两次共用内部验证曲族，不作为独立测试。"
        )
    add("各档原谱共享比例供核对。")
    table(
        ["套型", "原谱 BSC 共享", "生成 BSC 共享", "原谱 ADV 共享", "生成 ADV 共享"],
        pair(
            lambda x: (
                per(x["sharing"]["bsc_ext"]),
                per(x["auto"]["picked"]["consistency"]["bsc_ext"]),
                per(x["sharing"]["adv_ext"]),
                per(x["auto"]["picked"]["consistency"]["adv_ext"]),
            )
        ),
    )
    rows = []
    for i, k in enumerate(TAGS):
        values = []
        for tr, v in results.items():
            source = v["route"]["reference"]["totals"]["all"]
            single = v["auto"]["unguided"]["totals"]["all"]
            final = v["auto"]["picked"]["totals"]["all"]
            control = v["controls"]["techniques"]["EXT"][k]
            values.extend(
                [
                    *[f"{m['per_1000'][k]:.2f}" for m in (source, single, final)],
                    f"{control['baseline']} → {control['observed']}",
                ]
            )
        rows.append((LABELS[i], *values))
    table(
        ["手法", "普原谱", "普无引导", "普默认", "普点选", "长原谱", "长无引导", "长默认", "长点选"],
        rows,
    )
    add(
        "原谱、无引导、默认三列的单位为每千起音次数。点选列为同一批 14 张 EXT 单候选谱中，自动规划与单独指定该手法后真正检出的谱面数。手法由规则重测，手型、换手与跨手舒适度仍需人工判断。"
    )
    add("### 手法库全部 200 条规则复核")
    rows = []
    for tr, v in results.items():
        a = v["audit"]["all"]
        for evidence in ("几何", "结构", "候选", "全部"):
            m = a["overlap"][evidence]
            rows.append(
                (
                    TITLE[tr] + " · " + evidence,
                    m["official"],
                    m["generated"],
                    m["shared"],
                    len(m["missing"]),
                    len(m["extra"]),
                )
            )
    table(["套型与证据", "原谱出现", "生成出现", "共同出现", "仅原谱", "仅生成"], rows)
    add(
        "先用默认算法选定各档谱面，再对同一批归档生成结果做全量复核。每个数字是至少出现过一次的规则种类数。200 项中有 96 项几何、90 项结构和 14 项动作候选。不同规则可能重叠，常见的双押也属于其中之一。覆盖不等于学会，更不能说明使用时机合适。直接进入手法辅助损失的是前表八项。详见[手法复核表](手法复核.csv)，其中按谱面先计算每千起音率再等权平均，与上表按起音加权的口径不同。"
    )
    add("## 4　复核依据与边界")
    rows = []
    for tr, stages in verified.items():
        for stage, meta in stages.items():
            stats = results[tr]["models"][stage]
            if stage in ("music", "joint"):
                detail = "验证目标 " + real(stats["selection"])
            else:
                detail = "真实历史下整帧命中 " + per(stats["frame_exact"])
            rows.append(
                (
                    TITLE[tr] + " · " + TASK[stage],
                    meta["epochs"],
                    meta["best_epoch"],
                    detail,
                    meta["sha256"][:12],
                )
            )
    table(["阶段", "完成轮数", "保留轮次", "选模记录", "SHA-256 前 12 位"], rows)
    add(
        "整帧命中在给定真实历史、节奏和同押数的条件下测量，自由生成会累积误差。长押排键在已知每帧长押数量时，长押角色 F1 为 0.940，箭头方向和距离联合命中约 30.5%，时长分箱约 13.2%。音频选点和联合微调按验证目标的最低值保存，训练后期拟合区损失继续下降时仍保留表现更好的早期版本。",
        "",
        f"只用暂定 train 的街机官方完整三档，{len(split['fit_groups'])} 个拟合曲族、{len(split['valid_groups'])} 个内部验证曲族。3,429 张谱完成 300 Hz 事件往返核对。926 套普通、217 套长押，普通 38 张重复 BSC 在独立排键训练中去重，联合训练中分摊损失。1 套音频身份不一致的普通谱仅参与谱面侧分析与训练，排除于歌曲定级和音频训练。",
        "",
        "1,142 套有合格录音，去重后 1,091 段、约 34.4 小时。50 Hz 前端含 128 个频谱、色度、能量及起音特征与 176 个冻结的 [Spotify Basic Pitch](https://github.com/spotify/basic-pitch) 音符和起音特征。所有预处理在本地完成。三档共享 8 秒音乐编码，普通与长押分开训练。排键采用 4 层、4 头、宽度 128 的因果 Transformer。每个同押按格号排序后无放回解码。",
        "",
        "本轮覆盖混合主线与局部对照。没有做全量五折、多种子、相同预算下直接音频端到端模型的完整对比，无法据此宣称某条路线普遍最优。自动拍速采用单一全局脉冲和四拍小节近似，变速曲、切分强的段落与长押尾值得优先复查。",
    )
    add("## 5　建议先听这些地方")
    names = {r["sid"]: r["name"] for r in charts() if r["val"] and r["slot"] == "EXT"}
    add(
        "打开[本地试听页](第一版试听.html)，可直接对照同一首歌的普通和长押编排。[下载生成样例](第一版生成样例.zip)可查看对应的事件文件与每套摘要。下表三档依次为 BSC、ADV、EXT。"
    )
    table(*collect_examples(results, names))
    for tr, v in results.items():
        selected = v["auto"]["picked"]
        hard = "、".join(f"{names[i]}（{s:.3f}）" for s, i in worst(selected))
        add(f"**{TITLE[tr]}套**　在完整内部验证中，三档平均起音 F1 最低的三套为 {hard}。")
    add(
        "试听页固定选取一首两种套型共有的录音，再按哈希顺序补足各三套。未按生成指标挑选。建议先听 BSC 能否自然跟上主旋律，再听 EXT 的重音与重复段，最后检查长押松手、尾格遮挡和忙手转场。",
        "",
        "运行记录与中间结果位于本地外接盘。",
        "",
        f"`{OUT}`",
        "",
        "训练日志为 `progress.jsonl`。各阶段目录保存最佳权重、按轮恢复点、配置、源码快照和指标。独立推理副本、试听页与本报告均在项目的 `training/local/` 下。请勿直接公开原曲路径、生成样例、检查点或依赖包。",
    )
    return "\n".join(L) + "\n"


def main():
    split = require_run()
    checks = verify_models()
    bundle = verify(BUNDLE)
    if bundle["checkpoints"] != checks:
        raise ValueError("bundle does not match the run")
    results = {tr: verify_eval(tr, split) for tr in JOBS}
    logs = list(map(json.loads, (OUT / "progress.jsonl").read_text().splitlines()))
    report = render(checks, split, results, logs[0]["time"])
    path = LOCAL / "第一版训练报告.md"
    tmp = path.with_suffix(".writing")
    tmp.write_text(report)
    tmp.replace(path)
    summary = {}
    for k, v in results.items():
        summary[k] = dict(
            controls=v["controls"]["directions"],
            levels=v["level"]["policy_valid"],
            technique_overlap=v["audit"]["all"]["overlap"],
            reference_sharing=v["sharing"],
            automatic=v["auto"]["picked"]["aggregate"],
            hold_detail=v["hold_detail"],
            consistency=v["auto"]["picked"]["consistency"],
            guided=v["auto"]["guided"]["descriptive_gap"],
            unguided=v["auto"]["unguided"]["descriptive_gap"],
            conditional=v["timing"]["joint"]["aggregate"],
        )
    save(
        LOCAL / "训练复核.json",
        dict(
            created=now(),
            checkpoints=checks,
            report_sha256=sha(path.read_bytes()),
            summary=summary,
            validation="internal train fold only",
            playtested=False,
        ),
    )
    print(path)


if __name__ == "__main__":
    main()

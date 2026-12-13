#!/usr/bin/env python3
"""
Chime `clade:RFC-112`: Zero-Leakage Deterministic + Contextual Chinese Spoken-Number ITN
Synthesizer for `Rewrite-LoRA v16`.

Synthesizes ~4,800 mathematically lossless, 100%-punctuated, strictly zero-leakage SFT & DPO
examples covering the full Neuro-Symbolic universal Chinese spoken-number ITN contract:
  Positive (convert to Arabic numerals, exact arithmetic):
    1. Multi-digit ordinals & paired chapter/section/page ordinals (`第三十七个 -> 第37个`)
    2. Digit-by-digit strings/codes/rooms/ports/years/OTPs/phones (`四零二 -> 402`, `一三八...`)
    3. Exact multi-digit quantities & counters including internal zeros (`一万零三十五 -> 10035`)
    4. Prices & `万/亿` shorthand preserving Chinese magnitude units (`三万五 -> 3.5万`, `两百零五万 -> 205万`)
    5. Full dates (`X月Y日/号`), exact clock minutes (`8点15`, `11点半`), and multi-digit durations
    6. Percentages, decimals, and multipliers (`百分之九十五点三 -> 95.3%`, `两点五倍 -> 2.5倍`)
    7. Joint multi-skill utterances (fillers + multi-numbers + code-switching -> single POLISH pass)
  Negative (strict `KEEP` + high-weight `numeric_over_itn` DPO):
    1. Lexicalized ordinal terms (`第一人称`, `第一反应`, `第二课堂`, `第一梯队`, etc.)
    2. Idioms & fixed phrases (`一目了然`, `三思而后行`, `五光十色`, `十全十美`, etc.)
    3. Adverbial/conjunctional numeral chars (`一贯`, `一律`, `万分`, `千万`, `十足`, etc.)
    4. Proper nouns & cultural terms (`五台山`, `千岛湖`, `十二生肖`, `三明治`, etc.)
    5. Approximate numbers (`三四个`, `五六分钟`, `二十来岁`, `几百条`, etc.)
    6. Casual single-char everyday numerals (`下午四点`, `三号楼`, `排到第七个`, `过两天`, etc.)
  Clean Arabic KEEP mirrors:
    - Already-formatted Arabic-numeral sentences -> `KEEP` (reinforces ~22 ms 1-token KEEP exit).

Hard Gate-0 invariants enforced programmatically:
  - 0% overlap with `benchmarks/voice_homophone_open_domain.json`,
    `benchmarks/voice_numeric_itn_open_domain.json`, and all 37 `v13`/`v14`/`v15` Gate-5 probes.
  - Exact byte-for-byte parity with `crates/rewrite/src/prompt.rs::VOICE_UNIFIED_POLISH_V16_INSTRUCTION`.
  - `punct_rate == 1.0` and `cjk_space_leak == 0`.

Usage:
  python3 tools/synth_rewrite_v16_numeric.py --smoke-test
  python3 tools/synth_rewrite_v16_numeric.py --out-dir /tmp/v16_numeric_data
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

for _p in (str(pathlib.Path(__file__).resolve().parent), "/content"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from batch_label_v13_claude_haiku import format_v13_input  # noqa: E402
from gpu_synth_rewrite_v15 import (  # noqa: E402
    cjk_only,
    has_cjk_space_leak,
    has_terminal_punct,
    load_heldout_ngrams as load_v15_heldout_ngrams,
    normalize_leakage_text,
    violates_heldout_leakage,
)

# MUST remain byte-for-byte identical to `crates/rewrite/src/prompt.rs::VOICE_UNIFIED_POLISH_V16_INSTRUCTION`.
VOICE_UNIFIED_POLISH_V16_INSTRUCTION = (
    "Polish this speech recognition transcript into clean, natural written text.\n"
    "Rules:\n"
    "1. [HISTORY] is read-only prior session context for topic/terminology disambiguation—NEVER "
    "repeat, merge, or replace [HISTORY].\n"
    "2. Remove hesitation fillers (呃/嗯/啊/um/uh), stutters, and spoken false starts (including "
    "non-adjacent restarts) while preserving legitimate correlative structures.\n"
    "3. Preserve EVERY factual clause, option, question, and meaning—NEVER delete valid content.\n"
    "4. Apply spoken self-corrections (including short cues like 不/呃不 and "
    "character-disambiguation cues like 瓶口的瓶) cleanly.\n"
    "5. Use [HISTORY] and [CTX] to fix acoustically confusable spellings, acronyms, and "
    "cross-lingual homophones ONLY when supported by both phonetics and context; NEVER insert "
    "unrelated distractors. For obvious open-domain Chinese ASR homophone, tone-collapse, or "
    "swallowed-syllable errors that make no sense in context, restore the phonetically matching "
    "intended characters—NEVER delete suspicious characters to evade correction, and keep valid "
    "names, places, and natural expressions untouched.\n"
    "6. Apply universal Chinese/bilingual spoken-number & technical ITN: convert multi-digit/compound "
    "numbers & ordinals (e.g. 第三十七个->第37个, 第十二章->第12章, 二十五个->25个, 三百五十块->350块), "
    "digit-by-digit strings/codes/rooms/years/phones (e.g. 四零二->402, 五零四->504, 二零二六->2026), "
    "full dates/clock minutes/decimals/percentages/万亿 quantities (e.g. 12月12日, 8点15, 95.3%, 3.5万), "
    "and technical symbols/CLI/paths/URLs into Arabic numerals with exact arithmetic, while preserving "
    "casual single-char everyday numerals (e.g. 下午三点, 二号会议室, 第八个, 一个人, 这两天), idioms, "
    "lexicalized terms (e.g. 第一性原理, 第一时间, 三言两语, 十分, 万一), proper nouns (e.g. 三亚, 九寨沟), "
    "and approximations (e.g. 两三个, 十几个).\n"
    "7. Output ONLY `KEEP` if [RAW] is already clean written text, `POLISH:<cleaned text>` if "
    "edited, `CANCEL` if aborting dictation, or `REPLACE:<cleaned prev>` if [PREV] is given and "
    "[RAW] corrects [PREV]."
)

ZH_DIGITS = "零一二三四五六七八九"
ZH_NUM_SET = set("零〇一二两三四五六七八九十百千万亿幺")


def contains_candidate_spoken_chinese_number(text: str) -> bool:
    """Mirrors `crates/rewrite/src/numeric_guard.rs::contains_candidate_spoken_chinese_number`."""
    n = len(text)
    for i, ch in enumerate(text):
        if ch == "第" and i + 2 < n and text[i + 1] in ZH_NUM_SET and text[i + 2] in ZH_NUM_SET:
            return True
        if ch == "百" and i + 3 < n and text[i + 1 : i + 3] == "分之" and text[i + 3] in ZH_NUM_SET:
            return True
        if ch not in ZH_NUM_SET:
            continue
        if i + 1 < n and text[i + 1] in ZH_NUM_SET:
            return True
        if i + 2 < n and text[i + 1] == "点" and (text[i + 2] in "零〇一二两三四五六七八九幺十"):
            return True
        if i + 3 < n and text[i + 1] == "月" and text[i + 2] in ZH_NUM_SET and text[i + 3] in "日号十":
            return True
    return False


def load_v16_heldout_guard(
    homophone_bench: Optional[pathlib.Path],
    numeric_bench: Optional[pathlib.Path],
) -> Tuple[Set[str], Set[str]]:
    """Loads held-out spans & n-grams from ALL benchmarks (homophone + numeric + v13/v14/v15 Gate-5)."""
    banned_spans, banned_ngrams = load_v15_heldout_ngrams(homophone_bench)
    extra_texts: List[str] = []
    if numeric_bench and numeric_bench.is_file():
        data = json.loads(numeric_bench.read_text("utf-8"))
        for case in data.get("positive_cases", []):
            extra_texts.append(str(case.get("draft", "")))
        for case in data.get("negative_cases", []):
            extra_texts.append(str(case.get("draft", "")))
    for t in extra_texts:
        ck = cjk_only(t)
        if len(ck) >= 12:
            for i in range(0, len(ck) - 11):
                banned_ngrams.add(ck[i : i + 12])
        elif len(ck) >= 4:
            banned_ngrams.add(f"__exact_cjk__:{ck}")
        norm = normalize_leakage_text(t)
        if len(norm) >= 12 and len(ck) < 4:
            banned_ngrams.add(f"__exact_norm__:{norm}")
    return banned_spans, banned_ngrams


def _section_to_zh(val: int, colloquial_two: bool = False, omit_leading_one_ten: bool = False) -> str:
    """Converts 0 <= val <= 9999 into natural spoken Mandarin Chinese."""
    assert 0 <= val <= 9999
    if val == 0:
        return "零"
    units = ["", "十", "百", "千"]
    digits = [val % 10, (val // 10) % 10, (val // 100) % 10, (val // 1000) % 10]
    parts: List[str] = []
    need_zero = False
    for pos in range(3, -1, -1):
        d = digits[pos]
        if d == 0:
            if parts:
                need_zero = True
            continue
        if need_zero:
            parts.append("零")
            need_zero = False
        if pos == 1 and d == 1 and omit_leading_one_ten and not parts:
            parts.append("十")
            continue
        if d == 2 and colloquial_two and pos >= 2 and not parts:
            d_ch = "两"
        else:
            d_ch = ZH_DIGITS[d]
        parts.append(d_ch + units[pos])
    return "".join(parts)


def int_to_zh(val: int, rng: random.Random, allow_colloquial: bool = True) -> str:
    """Converts 0 <= val <= 99_999_999 into natural spoken Chinese numerals."""
    assert 0 <= val <= 99_999_999
    if val < 10_000:
        colloq = allow_colloquial and rng.random() < 0.65
        omit_ten = (10 <= val <= 19) and (rng.random() < 0.85)
        s = _section_to_zh(val, colloquial_two=colloq, omit_leading_one_ten=omit_ten)
        # Occasional colloquial shorthand (`150 -> 一百五`, `2300 -> 两千三`)
        if allow_colloquial and val >= 110 and val % 100 == 0 and (val % 1000) != 0 and rng.random() < 0.35:
            # e.g. 2300 -> 两千三
            s = s[:-1]
        elif allow_colloquial and 110 <= val <= 990 and val % 10 == 0 and (val % 100) != 0 and rng.random() < 0.35:
            # e.g. 150 -> 一百五
            s = s[:-1]
        return s

    wan = val // 10_000
    rem = val % 10_000
    colloq = allow_colloquial and rng.random() < 0.65
    wan_str = _section_to_zh(wan, colloquial_two=colloq, omit_leading_one_ten=(10 <= wan <= 19))
    if rem == 0:
        return f"{wan_str}万"
    if allow_colloquial and rem % 1000 == 0 and rng.random() < 0.5:
        return f"{wan_str}万{ZH_DIGITS[rem // 1000]}"
    rem_str = _section_to_zh(rem, colloquial_two=False, omit_leading_one_ten=False)
    if rem < 1000:
        return f"{wan_str}万零{rem_str}"
    return f"{wan_str}万{rem_str}"


def digits_to_zh(digit_str: str, rng: random.Random) -> str:
    """Converts a digit-by-digit code string into spoken Mandarin (with occasional `幺` for `1`)."""
    use_yao = len(digit_str) >= 4 and "1" in digit_str and rng.random() < 0.25
    out = []
    for ch in digit_str:
        if ch == "1" and use_yao:
            out.append("幺")
        else:
            out.append(ZH_DIGITS[int(ch)])
    return "".join(out)


def corrupt_arabic_for_dpo(arabic: str, rng: random.Random) -> Optional[str]:
    """Generates a realistic carry/truncation failure hard negative for DPO."""
    digits = re.findall(r"\d+", arabic)
    if not digits:
        return None
    d = digits[0]
    if "0" in d and len(d) >= 3:
        # Simulate carry/zero drop (`10035 -> 1035`, `402 -> 42`)
        idx = d.find("0")
        bad = d[:idx] + d[idx + 1 :]
        if bad and bad != d:
            return arabic.replace(d, bad, 1)
    if len(d) >= 4:
        # Drop last digit (`13800138000 -> 1380013800`)
        return arabic.replace(d, d[:-1], 1)
    return None


# ---------------------------------------------------------------------------
# Strictly Disjoint Negative Banks (0% overlap with held-out benchmark!)
# ---------------------------------------------------------------------------

LEXICALIZED_ORDINAL_SENTENCES: Tuple[Tuple[str, str], ...] = (
    ("这篇日记是用第一人称视角来写的，读起来很有代入感。", "这篇日记是用第1人称视角来写的，读起来很有代入感。"),
    ("遇到突发情况时，大家的第一反应都是先保存现场日志。", "遇到突发情况时，大家的第1反应都是先保存现场日志。"),
    ("她高考填报的第一志愿就是计算机科学与技术专业。", "她高考填报的第1志愿就是计算机科学与技术专业。"),
    ("这套离线推理引擎的性能已经稳居行业第一梯队了。", "这套离线推理引擎的性能已经稳居行业第1梯队了。"),
    ("记者在风暴登陆后赶到了灾区第一现场进行报道。", "记者在风暴登陆后赶到了灾区第1现场进行报道。"),
    ("这篇顶会论文的第一作者目前在苏黎世做博士后。", "这篇顶会论文的第1作者目前在苏黎世做博士后。"),
    ("这批调研数据都是我们亲自走访拿到的第一手资料。", "这批调研数据都是我们亲自走访拿到的第1手资料。"),
    ("创业团队靠这个小工具赚到了公司成立后的第一桶金。", "创业团队靠这个小工具赚到了公司成立后的第1桶金。"),
    ("从长期来看，工程质量始终是团队的第一原则。", "从长期来看，工程质量始终是团队的第1原则。"),
    ("选架构的时候，可维护性应该放在第一要素来考虑。", "选架构的时候，可维护性应该放在第1要素来考虑。"),
    ("很多工程师把英语当成日常查文档的第二语言。", "很多工程师把英语当成日常查文档的第2语言。"),
    ("学校的社团活动构成了学生成长的第二课堂。", "学校的社团活动构成了学生成长的第2课堂。"),
    ("如果主方案延迟超标，我们还有备用的第二选择。", "如果主方案延迟超标，我们还有备用的第2选择。"),
    ("小说后半段切换成了第三人称叙事，节奏明快了不少。", "小说后半段切换成了第3人称叙事，节奏明快了不少。"),
    ("服务业属于第三产业，对就业拉动作用非常明显。", "服务业属于第3产业，对就业拉动作用非常明显。"),
    ("老医生常年坚守在临床第一线，经验极其丰富。", "老医生常年坚守在临床第1线，经验极其丰富。"),
    ("我的第一感觉是这个报错和内存对齐有关。", "我的第1感觉是这个报错和内存对齐有关。"),
    ("筛选原材料是整个生产流水线的第一道工序。", "筛选原材料是整个生产流水线的第1道工序。"),
    ("科学技术是推动效率跃升的第一生产力。", "科学技术是推动效率跃升的第1生产力。"),
    ("他们公司现在已经稳步迈入细分市场的第二梯队。", "他们公司现在已经稳步迈入细分市场的第2梯队。"),
)

IDIOM_NEGATIVE_SENTENCES: Tuple[Tuple[str, str], ...] = (
    ("这张架构图画得非常清爽，核心链路一目了然。", "这张架构图画得非常清爽，核心链路1目了然。"),
    ("祝你们新产品上线一切顺利，一路一帆风顺。", "祝你们新产品上线一切顺利，一路1帆风顺。"),
    ("整段代码写得一气呵成，几乎找不到多余的分支。", "整段代码写得1气呵成，几乎找不到多余的分支。"),
    ("团队对性能边界的要求一如既往地严格。", "团队对性能边界的要求1如既往地严格。"),
    ("他对底层渲染原理只是一知半解，还需要多补补课。", "他对底层渲染原理只是1知半解，还需要多补补课。"),
    ("这两代协议的设计理念其实是一脉相承的。", "这两代协议的设计理念其实是1脉相承的。"),
    ("线上故障排查面前，所有模块一视同仁都要过门禁。", "线上故障排查面前，所有模块1视同仁都要过门禁。"),
    ("听到需求变更，他二话不说就把测试环境搭好了。", "听到需求变更，他2话不说就把测试环境搭好了。"),
    ("涉及存储格式变更，上线前一定要三思而后行。", "涉及存储格式变更，上线前一定要3思而后行。"),
    ("做技术攻关最忌讳三心二意，得先把主线跑通。", "做技术攻关最忌讳3心2意，得先把主线跑通。"),
    ("这座城市的地铁线路四通八达，去哪儿都方便。", "这座城市的地铁线路4通8达，去哪儿都方便。"),
    ("他平时做事四平八稳，从来不冒没把握的险。", "他平时做事4平8稳，从来不冒没把握的险。"),
    ("夜幕降临以后，广场上的灯光五光十色特别热闹。", "夜幕降临以后，广场上的灯光5光10色特别热闹。"),
    ("这次开源聚会来了五湖四海的开发者，氛围很好。", "这次开源聚会来了5湖4海的开发者，氛围很好。"),
    ("突然看到线上报错刷屏，实习生一下子六神无主了。", "突然看到线上报错刷屏，实习生一下子6神无主了。"),
    ("等成绩公布的那几天，我心里一直七上八下的。", "等成绩公布的那几天，我心里一直7上8下的。"),
    ("会议室里大家七嘴八舌地提了好多有意思的点子。", "会议室里大家7嘴8舌地提了好多有意思的点子。"),
    ("他沟通协调能力极强，待人接物向来八面玲珑。", "他沟通协调能力极强，待人接物向来8面玲珑。"),
    ("这点内存开销跟大模型权重比起来简直是九牛一毛。", "这点内存开销跟大模型权重比起来简直是9牛1毛。"),
    ("软件工程里没有十全十美的方案，只有合适的权衡。", "软件工程里没有10全10美的方案，只有合适的权衡。"),
    ("经过三轮压测，我对这次灰度切换已经十拿九稳了。", "经过三轮压测，我对这次灰度切换已经10拿9稳了。"),
    ("正是靠这种百折不挠的韧劲，我们才啃下了硬骨头。", "正是靠这种100折不挠的韧劲，我们才啃下了硬骨头。"),
    ("开源社区百花齐放，各种创新思路层出不穷。", "开源社区100花齐放，各种创新思路层出不穷。"),
    ("他们千方百计把冷启动延迟压到了毫秒级别。", "他们1000方100计把冷启动延迟压到了毫秒级别。"),
    ("不同场景下的延迟分布千差万别，必须分桶统计。", "不同场景下的延迟分布1000差10000别，必须分桶统计。"),
    ("全队上下万众一心，提前两天完成了所有联调。", "全队上下10000众1心，提前两天完成了所有联调。"),
    ("上线前再核对一遍校验和，确保整个发布万无一失。", "上线前再核对一遍校验和，确保整个发布10000无1失。"),
    ("这两个模型的实测效果半斤八两，很难拉开差距。", "这两个模型的实测效果半斤8两，很难拉开差距。"),
    ("这套手写内核在端侧生态里几乎是独一无二的存在。", "这套手写内核在端侧生态里几乎是独1无2的存在。"),
    ("这两个版本的输出逐比特核对过，完全一模一样。", "这两个版本的输出逐比特核对过，完全1模1样。"),
    ("只要一心一意打磨核心体验，口碑自然会起来。", "只要1心1意打磨核心体验，口碑自然会起来。"),
    ("那咱们就一言为定，下周一准时开始联合压测。", "那咱们就1言为定，下周一准时开始联合压测。"),
    ("之前三番五次提醒过不要硬编码密钥，还是有人忘了。", "之前3番5次提醒过不要硬编码密钥，还是有人忘了。"),
    ("来自四面八方的反馈帮我们发现了不少边界问题。", "来自4面8方的反馈帮我们发现了不少边界问题。"),
    ("用户需求千变万化，底座抽象必须保持简洁稳定。", "用户需求1000变10000化，底座抽象必须保持简洁稳定。"),
)

ADVERB_PROPER_APPROX_CASES: Tuple[Tuple[str, str], ...] = (
    # Adverbial / conjunctional
    ("我们一贯坚持本地离线优先，绝不偷偷上传数据。", "我们1贯坚持本地离线优先，绝不偷偷上传数据。"),
    ("所有未通过门禁的构建产物一律禁止合入主分支。", "所有未通过门禁的构建产物1律禁止合入主分支。"),
    ("请把顺手修好的文档和测试一并打包进这个提交里。", "请把顺手修好的文档和测试1并打包进这个提交里。"),
    ("刚才一再确认过哈希值，确实是最新公证过的包。", "刚才1再确认过哈希值，确实是最新公证过的包。"),
    ("非预期异常不能一概吞掉，至少要写清楚上下文日志。", "非预期异常不能1概吞掉，至少要写清楚上下文日志。"),
    ("一旦检测到内存超限，后台工作进程就会主动退出。", "1旦检测到内存超限，后台工作进程就会主动退出。"),
    ("大家一起把最后的回归清单过一遍就可以下班了。", "大家1起把最后的回归清单过一遍就可以下班了。"),
    ("出门前千万记得检查充电器和转接头带齐了没有。", "出门前10000000记得检查充电器和转接头带齐了没有。"),
    ("对于各位同事的及时支援，我心里真是万分感谢。", "对于各位同事的及时支援，我心里真是10000分感谢。"),
    ("他做起性能调优来干劲十足，连跑了好几组实验。", "他做起性能调优来干劲10足，连跑了好几组实验。"),
    ("一方面要压低峰值内存，另一方面不能牺牲准确率。", "1方面要压低峰值内存，另1方面不能牺牲准确率。"),
    # Proper nouns & cultural terms
    ("趁着年假我打算开车去五台山和云冈石窟转一圈。", "趁着年假我打算开车去5台山和云冈石窟转一圈。"),
    ("春天的千岛湖湖水清澈，骑行环湖特别惬意。", "春天的1000岛湖湖水清澈，骑行环湖特别惬意。"),
    ("早餐随便买了个火腿三明治和一杯热拿铁。", "早餐随便买了个火腿3明治和一杯热拿铁。"),
    ("爷爷拉得一手好二胡，周末常在公园里和票友合奏。", "爷爷拉得一手好2胡，周末常在公园里和票友合奏。"),
    ("腊八节家里提前熬了一大锅香甜软糯的八宝粥。", "腊八节家里提前熬了一大锅香甜软糯的8宝粥。"),
    ("小朋友把十二生肖的顺序背得滚瓜烂熟。", "小朋友把12生肖的顺序背得滚瓜烂熟。"),
    ("老农对二十四节气的农时变化了如指掌。", "老农对24节气的农时变化了如指掌。"),
    ("这本兵法把三十六计结合历史战例讲得浅显易懂。", "这本兵法把36计结合历史战例讲得浅显易懂。"),
    ("南京作为六朝古都，城墙和梧桐大道都很有韵味。", "南京作为6朝古都，城墙和梧桐大道都很有韵味。"),
    ("把这张横图切成九宫格发朋友圈会更整齐。", "把这张横图切成9宫格发朋友圈会更整齐。"),
    ("暑假准备去安徽九华山避暑顺便爬山。", "暑假准备去安徽9华山避暑顺便爬山。"),
    ("传统七言绝句讲究平仄押韵和意境凝练。", "传统7言绝句讲究平仄押韵和意境凝练。"),
    ("晚饭炒了一盘干煸四季豆，配米饭特别香。", "晚饭炒了一盘干煸4季豆，配米饭特别香。"),
    # Approximations
    ("估计还得再跑三四个小时，全量评测结果才会出来。", "估计还得再跑34个小时，全量评测结果才会出来。"),
    ("等五六分钟编译完，咱们就能直接在真机上试了。", "等56分钟编译完，咱们就能直接在真机上试了。"),
    ("这个算法思路已经验证了七八成，只差最后收尾。", "这个算法思路已经验证了78成，只差最后收尾。"),
    ("新招来的这批毕业生大多都是二十来岁的年轻人。", "新招来的这批毕业生大多都是20来岁的年轻人。"),
    ("昨天一口气筛掉了几百条脏数据，效果立竿见影。", "昨天一口气筛掉了几100条脏数据，效果立竿见影。"),
    ("这个语料库前后累计清洗了上万条口语对话。", "这个语料库前后累计清洗了上10000条口语对话。"),
    ("活动现场挤满了四五十号人，连过道都站满了。", "活动现场挤满了450号人，连过道都站满了。"),
    ("仓库里大概还屯着十来箱备品，够用一阵子了。", "仓库里大概还屯着10来箱备品，够用一阵子了。"),
    # Casual single-character everyday numerals (matching GB/T 15835 & Chime Gate-5 keep_clean_zh_1!)
    ("明天下午四点咱们在三号会议室对一下接口细节。", "明天下午4点咱们在3号会议室对一下接口细节。"),
    ("排队排到第七个才轮到我办业务，效率有点低。", "排队排到第7个才轮到我办业务，效率有点低。"),
    ("麻烦顺手帮我带两杯冰美式和一份全麦面包。", "麻烦顺手帮我带2杯冰美式和1份全麦面包。"),
    ("过两天天气放晴了，咱们再约着去郊外骑车吧。", "过2天天气放晴了，咱们再约着去郊外骑车吧。"),
    ("我先看一眼报错堆栈，马上给你回复排查结论。", "我先看1眼报错堆栈，马上给你回复排查结论。"),
    ("楼下水果店刚到了一批十斤装的现摘红富士苹果。", "楼下水果店刚到了一批10斤装的现摘红富士苹果。"),
    ("这个功能再试一次，如果还复现我就抓个日志。", "这个功能再试1次，如果还复现我就抓个日志。"),
    ("换一种更轻量的思路，可能三行代码就能搞定。", "换1种更轻量的思路，可能3行代码就能搞定。"),
    ("帮我查一下这份合同里有没有漏掉的关键条款。", "帮我查1下这份合同里有没有漏掉的关键条款。"),
    ("我们俩先写一段最小复现用例，再提交给上游。", "我们俩先写1段最小复现用例，再提交给上游。"),
    ("今天上午九点刚开完站会，下午还得继续联调。", "今天上午9点刚开完站会，下午还得继续联调。"),
    ("麻烦把这三份材料按顺序整理好发到群里。", "麻烦把这3份材料按顺序整理好发到群里。"),
    ("他在六楼茶水间泡了杯茶，等会儿就回来。", "他在6楼茶水间泡了杯茶，等会儿就回来。"),
    ("这本书我已经完整翻过两遍了，重点都标好了。", "这本书我已经完整翻过2遍了，重点都标好了。"),
    ("把第五行那个多余的注释删掉就可以合并了。", "把第5行那个多余的注释删掉就可以合并了。"),
)


def synthesize_v16_numeric_dataset(
    seed: int = 20261216,
    total_pos: int = 2600,
    total_neg: int = 2000,
    homophone_bench: Optional[pathlib.Path] = None,
    numeric_bench: Optional[pathlib.Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Generates strictly zero-leakage v16 SFT train/val & DPO datasets."""
    rng = random.Random(seed)
    banned_spans, banned_ngrams = load_v16_heldout_guard(homophone_bench, numeric_bench)

    pos_pairs: List[Tuple[str, str, str, List[str], Optional[str]]] = []
    # Each tuple: (raw, clean, category, ctx, custom_hard_neg)

    # 1. Multi-digit ordinals (22% of positives)
    ord_templates = [
        ("这是第{z}个需要重点跟进的事项。", "这是第{a}个需要重点跟进的事项。"),
        ("刚才已经排查到第{z}条告警了，剩下的很快就能看完。", "刚才已经排查到第{a}条告警了，剩下的很快就能看完。"),
        ("请大家把文档翻到第{z}页，看中间那张流程图。", "请大家把文档翻到第{a}页，看中间那张流程图。"),
        ("我们正在验收第{z}轮回归测试的全部指标。", "我们正在验收第{a}轮回归测试的全部指标。"),
        ("今天已经排到第{z}号了，估计再等几分钟就轮到了。", "今天已经排到第{a}号了，估计再等几分钟就轮到了。"),
        ("这份讲义的第{z}章详细推导了量化误差上界。", "这份讲义的第{a}章详细推导了量化误差上界。"),
        ("请把第{z}步的中间缓存打印出来核对一下。", "请把第{a}步的中间缓存打印出来核对一下。"),
        ("这已经是本周修复的第{z}个边界缺陷了。", "这已经是本周修复的第{a}个边界缺陷了。"),
        ("他的座位正好在礼堂第{z}排靠过道的位置。", "他的座位正好在礼堂第{a}排靠过道的位置。"),
        ("先看看第{z}版的改动说明，再决定要不要升级。", "先看看第{a}版的改动说明，再决定要不要升级。"),
        ("电梯停在第{z}层，出电梯右转就能看到前台。", "电梯停在第{a}层，出电梯右转就能看到前台。"),
        ("这部纪录片一共更新到第{z}集，口碑一直很高。", "这部纪录片一共更新到第{a}集，口碑一直很高。"),
    ]
    n_ord = int(total_pos * 0.22)
    for idx in range(n_ord):
        if idx % 5 == 0:
            # Paired chapter + section / range ordinals
            ch = rng.choice([11, 12, 13, 14, 15, 16, 17, 18, 21, 24, 28, 32, 36, 42])
            sec = rng.randint(2, 9)
            p1 = rng.randint(11, 89)
            p2 = p1 + rng.randint(8, 65)
            if idx % 10 == 0:
                raw = f"参考手册第{int_to_zh(ch, rng)}章第{ZH_DIGITS[sec]}节有完整参数表。"
                clean = f"参考手册第{ch}章第{sec}节有完整参数表。"
            else:
                raw = f"麻烦把第{int_to_zh(p1, rng)}页到第{int_to_zh(p2, rng)}页重新排版一下。"
                clean = f"麻烦把第{p1}页到第{p2}页重新排版一下。"
        else:
            val = rng.choice([
                rng.randint(11, 99),
                rng.randint(11, 99),
                rng.randint(101, 399),
                rng.choice([10, 20, 30, 37, 45, 58, 64, 72, 88, 99, 105, 128, 204, 315]),
            ])
            t_raw, t_clean = ord_templates[idx % len(ord_templates)]
            raw = t_raw.format(z=int_to_zh(val, rng))
            clean = t_clean.format(a=val)
        pos_pairs.append((raw, clean, "numeric_ordinal", [], None))

    # 2. Digit-by-digit strings/codes/rooms/ports/years/OTPs/phones (22% of positives)
    n_code = int(total_pos * 0.22)
    for idx in range(n_code):
        sub = idx % 6
        if sub == 0:
            # Room number (3-4 digits, often containing 0)
            bldg = rng.choice(["A座", "B座", "C栋", "东楼", "西楼", "研发楼"])
            fl = rng.randint(2, 18)
            rm = rng.randint(1, 15)
            code = f"{fl}0{rm}" if rm < 10 else f"{fl}{rm}"
            raw = f"下午的方案同步改在{bldg}{digits_to_zh(code, rng)}室。"
            clean = f"下午的方案同步改在{bldg}{code}室。"
        elif sub == 1:
            # HTTP / error / port code
            if rng.random() < 0.5:
                code = rng.choice(["400", "401", "403", "404", "408", "429", "500", "502", "503", "504", "200", "204", "301", "302"])
                raw = f"监控看板显示这个接口刚才连续报了{digits_to_zh(code, rng)}错误。"
                clean = f"监控看板显示这个接口刚才连续报了{code}错误。"
            else:
                code = rng.choice(["3000", "5173", "5432", "6379", "8000", "8080", "8443", "9000", "9090", "3306"])
                raw = f"测试环境把服务绑定在了{digits_to_zh(code, rng)}端口上。"
                clean = f"测试环境把服务绑定在了{code}端口上。"
        elif sub == 2:
            # 4-digit year
            yr = str(rng.randint(2016, 2032))
            raw = f"从{digits_to_zh(yr, rng)}年开始，端侧芯片算力提升非常明显。"
            clean = f"从{yr}年开始，端侧芯片算力提升非常明显。"
        elif sub == 3:
            # 6-digit OTP / verification code
            code = "".join(str(rng.randint(0, 9)) for _ in range(6))
            raw = f"手机收到的动态校验码是{digits_to_zh(code, rng)}，请尽快输入。"
            clean = f"手机收到的动态校验码是{code}，请尽快输入。"
        elif sub == 4:
            # 11-digit phone / 8-digit order ID
            if rng.random() < 0.55:
                prefix = rng.choice(["135", "136", "139", "150", "158", "186", "188", "189"])
                code = prefix + "".join(str(rng.randint(0, 9)) for _ in range(8))
                raw = f"快递员留下的回拨电话是{digits_to_zh(code, rng)}。"
                clean = f"快递员留下的回拨电话是{code}。"
            else:
                code = "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([4, 5, 6, 8])))
                raw = f"麻烦帮我查一下工单号{digits_to_zh(code, rng)}的处理进度。"
                clean = f"麻烦帮我查一下工单号{code}的处理进度。"
        else:
            # Continuous spoken digit sequence
            length = rng.choice([4, 5, 6, 7, 8])
            code = "".join(str(rng.randint(0, 9)) for _ in range(length))
            raw = f"我把这串序列号念给你听：{digits_to_zh(code, rng)}。"
            clean = f"我把这串序列号念给你听：{code}。"
        bad_hn = corrupt_arabic_for_dpo(clean, rng)
        pos_pairs.append((raw, clean, "numeric_digit_string", [], f"POLISH:{bad_hn}" if bad_hn else None))

    # 3. Exact multi-digit quantities & counters including internal zeros (18% of positives)
    qty_templates = [
        ("这次压测一共模拟了{z}个并发客户端。", "这次压测一共模拟了{a}个并发客户端。"),
        ("新整理的词库里总共收录了{z}条高频词条。", "新整理的词库里总共收录了{a}条高频词条。"),
        ("这份调研手册一共有{z}页，重点都在后半段。", "这份调研手册一共有{a}页，重点都在后半段。"),
        ("目前后台队列里还积压着{z}件待处理任务。", "目前后台队列里还积压着{a}件待处理任务。"),
        ("今天活动现场一共签到了{z}位开发者。", "今天活动现场一共签到了{a}位开发者。"),
        ("这批样本经过清洗后保留了{z}组有效对比数据。", "这批样本经过清洗后保留了{a}组有效对比数据。"),
        ("系统日志显示过去一小时共拦截了{z}次异常请求。", "系统日志显示过去一小时共拦截了{a}次异常请求。"),
        ("新仓库目前有{z}台备用测试机可以随时调度。", "新仓库目前有{a}台备用测试机可以随时调度。"),
    ]
    n_qty = int(total_pos * 0.18)
    for idx in range(n_qty):
        bucket = idx % 5
        if bucket == 0:
            val = rng.randint(11, 99)
        elif bucket == 1:
            val = rng.randint(101, 999)
        elif bucket == 2:
            # Internal zero numbers (`105`, `1008`, `2040`, `10035`, `30502`)
            val = rng.choice([
                rng.randint(1, 9) * 100 + rng.randint(1, 9),
                rng.randint(1, 9) * 1000 + rng.randint(1, 99),
                rng.randint(1, 5) * 10_000 + rng.randint(1, 99),
                rng.randint(1, 9) * 10_000 + rng.randint(1, 9) * 100 + rng.randint(1, 9),
            ])
        elif bucket == 3:
            val = rng.randint(1100, 9999)
        else:
            val = rng.randint(10_100, 89_999)
        t_raw, t_clean = qty_templates[idx % len(qty_templates)]
        raw = t_raw.format(z=int_to_zh(val, rng))
        clean = t_clean.format(a=val)
        bad_hn = corrupt_arabic_for_dpo(clean, rng)
        pos_pairs.append((raw, clean, "numeric_cardinal", [], f"POLISH:{bad_hn}" if bad_hn else None))

    # 4. Prices & `万/亿` magnitude units (12% of positives)
    n_price = int(total_pos * 0.12)
    for idx in range(n_price):
        sub = idx % 4
        if sub == 0:
            val = rng.choice([rng.randint(15, 99), rng.randint(110, 980), rng.randint(1050, 9800)])
            unit = rng.choice(["块", "元"])
            raw = f"这台外接显示器的采购价是{int_to_zh(val, rng)}{unit}。"
            clean = f"这台外接显示器的采购价是{val}{unit}。"
        elif sub == 1:
            # `三万五 -> 3.5万`
            w = rng.randint(1, 9)
            d = rng.randint(1, 9)
            w_zh = "两" if (w == 2 and rng.random() < 0.7) else ZH_DIGITS[w]
            raw = f"这次机房扩容的硬件预算大概需要{w_zh}万{ZH_DIGITS[d]}。"
            clean = f"这次机房扩容的硬件预算大概需要{w}.{d}万。"
        elif sub == 2:
            # `两百零五万 -> 205万`
            w = rng.choice([rng.randint(12, 99), rng.randint(101, 499), rng.randint(1, 9) * 100 + rng.randint(1, 9)])
            raw = f"上线半年后累计下载量已经超过了{int_to_zh(w, rng)}万。"
            clean = f"上线半年后累计下载量已经超过了{w}万。"
        else:
            # `一点五亿 -> 1.5亿`
            y = rng.randint(1, 25)
            d = rng.randint(1, 9)
            y_zh = "两" if (y == 2 and rng.random() < 0.6) else int_to_zh(y, rng)
            raw = f"这个开源生态在全球已经覆盖了{y_zh}点{ZH_DIGITS[d]}亿台设备。"
            clean = f"这个开源生态在全球已经覆盖了{y}.{d}亿台设备。"
        bad_hn = corrupt_arabic_for_dpo(clean, rng)
        pos_pairs.append((raw, clean, "numeric_price_large", [], f"POLISH:{bad_hn}" if bad_hn else None))

    # 5. Dates & exact clock minutes / durations (10% of positives)
    n_dt = int(total_pos * 0.10)
    for idx in range(n_dt):
        sub = idx % 4
        if sub == 0:
            m = rng.randint(1, 12)
            d = rng.randint(1, 28)
            suf = rng.choice(["日", "号"])
            raw = f"正式封版时间定在{int_to_zh(m, rng, allow_colloquial=False)}月{int_to_zh(d, rng, allow_colloquial=False)}{suf}。"
            clean = f"正式封版时间定在{m}月{d}{suf}。"
        elif sub == 1:
            h = rng.randint(7, 11)
            mn = rng.choice([10, 15, 20, 25, 35, 40, 45, 50])
            period = rng.choice(["早上", "上午"])
            raw = f"明天{period}{int_to_zh(h, rng, allow_colloquial=False)}点{int_to_zh(mn, rng, allow_colloquial=False)}在会议室准时开始。"
            clean = f"明天{period}{h}点{mn}在会议室准时开始。"
        elif sub == 2:
            h = rng.choice([10, 11, 12])
            period = rng.choice(["上午", "中午", "晚上"])
            raw = f"我们从{period}{int_to_zh(h, rng, allow_colloquial=False)}点半开始做全量回归。"
            clean = f"我们从{period}{h}点半开始做全量回归。"
        else:
            dur = rng.choice([12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 75, 90])
            u = rng.choice(["分钟", "秒", "小时"])
            if u == "小时":
                dur = rng.choice([12, 16, 18, 24, 36, 48, 72])
            raw = f"整套增量编译和打包流程大约耗时{int_to_zh(dur, rng)}{u}。"
            clean = f"整套增量编译和打包流程大约耗时{dur}{u}。"
        pos_pairs.append((raw, clean, "numeric_datetime", [], None))

    # 6. Percentages, decimals & multipliers (8% of positives)
    n_pct = int(total_pos * 0.08)
    for idx in range(n_pct):
        sub = idx % 3
        if sub == 0:
            ip = rng.randint(1, 99)
            if rng.random() < 0.6:
                fp = rng.randint(1, 9)
                raw = f"这一版在测试集上的召回率提升到了百分之{int_to_zh(ip, rng)}点{ZH_DIGITS[fp]}。"
                clean = f"这一版在测试集上的召回率提升到了{ip}.{fp}%。"
            else:
                raw = f"优化之后空闲内存占用直接下降了百分之{int_to_zh(ip, rng)}。"
                clean = f"优化之后空闲内存占用直接下降了{ip}%。"
        elif sub == 1:
            ip = rng.randint(1, 9)
            fp = rng.randint(1, 9)
            ip_zh = "两" if (ip == 2 and rng.random() < 0.7) else ZH_DIGITS[ip]
            raw = f"原生金属内核的吞吐量比之前快了{ip_zh}点{ZH_DIGITS[fp]}倍。"
            clean = f"原生金属内核的吞吐量比之前快了{ip}.{fp}倍。"
        else:
            fp = f"{rng.randint(0, 9)}{rng.randint(1, 9)}"
            raw = f"把学习率衰减系数调整到零点{digits_to_zh(fp, rng)}效果最稳。"
            clean = f"把学习率衰减系数调整到0.{fp}效果最稳。"
        pos_pairs.append((raw, clean, "numeric_decimal_pct", [], None))

    # 7. Joint multi-skill sentences (fillers + multi-numbers + code-switching) (remainder ~8%)
    n_joint = max(120, total_pos - len(pos_pairs))
    for idx in range(n_joint):
        sub = idx % 3
        if sub == 0:
            n1 = rng.randint(12, 48)
            n2 = rng.randint(120, 480)
            filler = rng.choice(["呃，", "嗯，", "那个，"])
            raw = f"{filler}请把第{int_to_zh(n1, rng)}组实验的{int_to_zh(n2, rng)}条日志一起导出来。"
            clean = f"请把第{n1}组实验的{n2}条日志一起导出来。"
        elif sub == 1:
            p1 = rng.randint(15, 65)
            p2 = p1 + rng.randint(10, 35)
            cnt = p2 - p1 + 1
            raw = f"今天需要审阅第{int_to_zh(p1, rng)}页到第{int_to_zh(p2, rng)}页，总共{int_to_zh(cnt, rng)}页。"
            clean = f"今天需要审阅第{p1}页到第{p2}页，总共{cnt}页。"
        else:
            pr = rng.randint(1100, 4900)
            disc = rng.randint(120, 680)
            final = pr - disc
            raw = f"这套课程原价{int_to_zh(pr, rng)}元，满减{int_to_zh(disc, rng)}元之后实付{int_to_zh(final, rng)}元。"
            clean = f"这套课程原价{pr}元，满减{disc}元之后实付{final}元。"
        pos_pairs.append((raw, clean, "numeric_joint_multi", [], None))

    # Filter positives through Gate-0 invariants & build SFT + DPO
    sft_pos: List[Dict[str, Any]] = []
    dpo_pos: List[Dict[str, Any]] = []
    keep_mirrors_sft: List[Dict[str, Any]] = []
    keep_mirrors_dpo: List[Dict[str, Any]] = []

    seen_inputs: Set[str] = set()
    for raw, clean, cat, ctx, custom_hn in pos_pairs:
        if raw == clean or has_cjk_space_leak(raw) or has_cjk_space_leak(clean):
            continue
        if not has_terminal_punct(raw) or not has_terminal_punct(clean):
            continue
        if violates_heldout_leakage(raw, banned_spans, banned_ngrams) or violates_heldout_leakage(clean, banned_spans, banned_ngrams):
            continue
        inp = format_v13_input(raw, ctx, history="", prev_commit="")
        if inp in seen_inputs:
            continue
        seen_inputs.add(inp)

        sft_pos.append({
            "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
            "input": inp,
            "output": f"POLISH:{clean}",
            "category": cat,
        })
        dpo_pos.append({
            "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
            "input": inp,
            "chosen": f"POLISH:{clean}",
            "rejected": "KEEP",
            "neg_kind": "missed_numeric_itn",
        })
        if custom_hn is not None and custom_hn != f"POLISH:{clean}":
            dpo_pos.append({
                "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
                "input": inp,
                "chosen": f"POLISH:{clean}",
                "rejected": custom_hn,
                "neg_kind": "numeric_carry_error",
            })

        # Clean Arabic mirror -> KEEP (reinforces 1-token KEEP early-exit on already-formatted numbers!)
        if len(keep_mirrors_sft) < 550 and rng.random() < 0.25:
            m_inp = format_v13_input(clean, ctx, history="", prev_commit="")
            if m_inp not in seen_inputs:
                seen_inputs.add(m_inp)
                keep_mirrors_sft.append({
                    "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
                    "input": m_inp,
                    "output": "KEEP",
                    "category": "numeric_clean_keep_mirror",
                })
                keep_mirrors_dpo.append({
                    "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
                    "input": m_inp,
                    "chosen": "KEEP",
                    "rejected": f"POLISH:{raw}",
                    "neg_kind": "numeric_clean_keep_mirror",
                })

    # Build rich negative KEEP + DPO bank by combining all negative sentences with diverse contexts
    all_neg_base: List[Tuple[str, str, str]] = (
        [(s, bad, "neg_lexicalized_ordinal") for s, bad in LEXICALIZED_ORDINAL_SENTENCES]
        + [(s, bad, "neg_idiom") for s, bad in IDIOM_NEGATIVE_SENTENCES]
        + [(s, bad, "neg_adverb_proper_approx_casual") for s, bad in ADVERB_PROPER_APPROX_CASES]
    )
    ctx_distractors = [[], ["版本"], ["日志", "性能"], ["方案"], ["测试", "架构"], ["模型"], ["会议"], ["文档"]]
    prefixes = ["", "说实话，", "其实吧，", "整体来看，", "就目前而言，", "顺便提一句，", "按经验来说，", "另外，", "我觉得，", "坦白讲，"]
    suffixes = ["", "你觉得呢？", "回头再聊。", "先把这个记住。", "大家可以一起看看。", "这一点非常关键。", "不用太担心。", "挺靠谱的。"]

    sft_neg: List[Dict[str, Any]] = []
    dpo_neg: List[Dict[str, Any]] = []

    # First include every base negative sentence verbatim (with empty ctx)
    for sent, bad_sent, cat in all_neg_base:
        if violates_heldout_leakage(sent, banned_spans, banned_ngrams):
            continue
        assert has_terminal_punct(sent) and not has_cjk_space_leak(sent)
        inp = format_v13_input(sent, [], history="", prev_commit="")
        if inp not in seen_inputs:
            seen_inputs.add(inp)
            sft_neg.append({
                "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
                "input": inp,
                "output": "KEEP",
                "category": cat,
            })
            dpo_neg.append({
                "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
                "input": inp,
                "chosen": "KEEP",
                "rejected": f"POLISH:{bad_sent}",
                "neg_kind": "numeric_over_itn",
            })

    # Expand diverse natural variations up to `total_neg`
    target_neg_sft = max(len(sft_neg), total_neg - len(keep_mirrors_sft))
    attempts = 0
    while len(sft_neg) < target_neg_sft and attempts < target_neg_sft * 6:
        attempts += 1
        sent, bad_sent, cat = rng.choice(all_neg_base)
        pre = rng.choice(prefixes)
        suf = rng.choice(suffixes)
        ctx = rng.choice(ctx_distractors)
        if not pre and not suf and not ctx:
            continue
        raw_v = f"{pre}{sent}{suf}"
        bad_v = f"{pre}{bad_sent}{suf}"
        if violates_heldout_leakage(raw_v, banned_spans, banned_ngrams):
            continue
        if has_cjk_space_leak(raw_v) or not has_terminal_punct(raw_v):
            continue
        inp = format_v13_input(raw_v, ctx, history="", prev_commit="")
        if inp in seen_inputs:
            continue
        seen_inputs.add(inp)
        sft_neg.append({
            "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
            "input": inp,
            "output": "KEEP",
            "category": cat,
        })
        dpo_neg.append({
            "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
            "input": inp,
            "chosen": "KEEP",
            "rejected": f"POLISH:{bad_v}",
            "neg_kind": "numeric_over_itn",
        })

    all_sft = sft_pos + sft_neg + keep_mirrors_sft
    all_dpo = dpo_pos + dpo_neg + keep_mirrors_dpo

    # Gate 0 hard assertions
    assert len(sft_pos) >= 1500, f"Too few positive rows: {len(sft_pos)}"
    assert len(sft_neg) >= 800, f"Too few negative rows: {len(sft_neg)}"
    for r in all_sft:
        assert not violates_heldout_leakage(r["input"], banned_spans, banned_ngrams), f"Leak in input: {r['input']}"
        assert not violates_heldout_leakage(r["output"], banned_spans, banned_ngrams), f"Leak in output: {r['output']}"
        assert not has_cjk_space_leak(r["output"]), f"Space leak: {r['output']}"
        if r["output"].startswith("POLISH:"):
            assert has_terminal_punct(r["output"][len("POLISH:") :]), f"Missing punct: {r['output']}"

    rng.shuffle(all_sft)
    n_val = max(160, int(len(all_sft) * 0.05))
    val_rows = all_sft[:n_val]
    train_rows = all_sft[n_val:]
    val_inputs = {r["input"] for r in val_rows}
    train_rows = [r for r in train_rows if r["input"] not in val_inputs]
    dpo_rows = [d for d in all_dpo if d["input"] not in val_inputs]

    summary = {
        "sft_train": len(train_rows),
        "sft_val": len(val_rows),
        "dpo_pairs": len(dpo_rows),
        "sft_pos": len(sft_pos),
        "sft_neg": len(sft_neg),
        "keep_mirrors": len(keep_mirrors_sft),
        "categories": dict(Counter(r["category"] for r in all_sft)),
        "dpo_kinds": dict(Counter(d["neg_kind"] for d in dpo_rows)),
    }
    return train_rows, val_rows, dpo_rows, summary


def run_smoke_test() -> None:
    """Gate 3 mandatory local CPU smoke test (< 2s)."""
    t0 = time.perf_counter()
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    hom_bench = repo_root / "benchmarks" / "voice_homophone_open_domain.json"
    num_bench = repo_root / "benchmarks" / "voice_numeric_itn_open_domain.json"

    # 1. Exact prompt parity check against Rust source
    rs_prompt = repo_root / "crates" / "rewrite" / "src" / "prompt.rs"
    assert rs_prompt.is_file()
    rs_src = rs_prompt.read_text("utf-8")
    m = re.search(
        r'pub const VOICE_UNIFIED_POLISH_V16_INSTRUCTION: &str =\s*"\\\n(.*?)";',
        rs_src,
        flags=re.DOTALL,
    )
    assert m is not None, "Could not locate VOICE_UNIFIED_POLISH_V16_INSTRUCTION in prompt.rs"
    # Reconstruct Rust line-continued string literal
    raw_rust = re.sub(r"\\\n\s*", "", m.group(1)).replace(r"\n", "\n")
    assert raw_rust == VOICE_UNIFIED_POLISH_V16_INSTRUCTION, (
        f"Prompt drift vs Rust!\nRUST:\n{raw_rust!r}\nPY:\n{VOICE_UNIFIED_POLISH_V16_INSTRUCTION!r}"
    )

    # 2. Deterministic Chinese numeral round-trip sanity
    rng = random.Random(7)
    assert int_to_zh(37, rng, allow_colloquial=False) == "三十七"
    assert int_to_zh(10035, rng, allow_colloquial=False) == "一万零三十五"
    assert int_to_zh(108, rng, allow_colloquial=False) == "一百零八"
    assert digits_to_zh("402", rng) == "四零二"

    # 3. Leakage guard blocks every benchmark case (homophone + numeric + 37 Gate-5 probes)
    banned_spans, banned_ngrams = load_v16_heldout_guard(hom_bench, num_bench)
    num_data = json.loads(num_bench.read_text("utf-8"))
    for case in num_data["positive_cases"] + num_data["negative_cases"]:
        assert violates_heldout_leakage(case["draft"], banned_spans, banned_ngrams), (
            f"Leakage guard failed to block numeric benchmark case {case['id']}"
        )

    # 4. Synthesize full dataset and assert Gate-0 invariants
    train_rows, val_rows, dpo_rows, summary = synthesize_v16_numeric_dataset(
        seed=20261216,
        total_pos=2600,
        total_neg=2000,
        homophone_bench=hom_bench,
        numeric_bench=num_bench,
    )
    assert len(train_rows) >= 3800 and len(val_rows) >= 160 and len(dpo_rows) >= 3500
    print(f"[v16 NUMERIC SYNTH SMOKE PASS] Gate 0+3 passed in {time.perf_counter() - t0:.2f}s | {json.dumps(summary, ensure_ascii=False)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize zero-leakage v16 universal Chinese spoken-number ITN dataset")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/v16_numeric_data"))
    ap.add_argument("--homophone-bench", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "voice_homophone_open_domain.json")
    ap.add_argument("--numeric-bench", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "voice_numeric_itn_open_domain.json")
    ap.add_argument("--total-pos", type=int, default=2600)
    ap.add_argument("--total-neg", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    train_rows, val_rows, dpo_rows, summary = synthesize_v16_numeric_dataset(
        seed=args.seed,
        total_pos=args.total_pos,
        total_neg=args.total_neg,
        homophone_bench=args.homophone_bench if args.homophone_bench.is_file() else None,
        numeric_bench=args.numeric_bench if args.numeric_bench.is_file() else None,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "v16_numeric_sft_train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n", encoding="utf-8"
    )
    (args.out_dir / "v16_numeric_sft_val.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in val_rows) + "\n", encoding="utf-8"
    )
    (args.out_dir / "v16_numeric_dpo_pairs.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_rows) + "\n", encoding="utf-8"
    )
    (args.out_dir / "v16_numeric_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[v16 Numeric Synth COMPLETE] -> {args.out_dir} | {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()

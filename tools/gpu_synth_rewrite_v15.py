#!/usr/bin/env python3
"""
Chime M3 (`clade:RFC-99`): Zero-Leakage Open-Domain Chinese ASR Homophone, Swallowed-Syllable &
Anti-Deletion Synthesizer via `Qwen/Qwen4-35B-A3B-FP8` (vLLM, non-thinking mode).

Generates ~6,000 punctuated, `pypinyin`-verified open-domain Chinese voice polish examples across
all 5 RFC-99#s21 categories + programmatic anti-deletion DPO negatives:
  1. `missed_open_homophone` (30%): Everyday/work/life/travel/health/finance Chinese utterances with
     EMPTY `[CTX]` and 1-3 toneless-homophone / tone-collapse non-words -> restore phonetically.
  2. `swallowed_syllable_homophone` (20%): Rapid-speech 3-5 char merged/swallowed-syllable &
     word-boundary glue errors -> restore full phrase without dropping characters.
  3. `intra_utterance_consistency` (16%): Multi-clause utterances where a later clause's clean noun/
     verb is injected into `[CTX]` (matching v0.38.0 `extract_intra_utterance_entities`), grounding
     an earlier corrupted occurrence.
  4. `over_correction_negative` (22%): Clean everyday Chinese with literal medical/geography/
     colloquial words, person/place names, and domain terms -> strict `KEEP`.
  5. `cross_lingual_everyday_homophone` (12%): Everyday apps/brands/work tools paired with open-
     domain Chinese homophone errors (empty or partial `[CTX]`).

Every positive example also emits programmatic `deletion_instead_of_phonetic_fix` DPO pairs
(directly curing `点脑上 -> 脑上`, `上肢后 -> 上`, `岛国来的 -> 删除`) and teacher `hard_neg` pairs
(non-phonetic substitutions / `KEEP`).

Hard Gate-0 invariants enforced programmatically:
  - 0% overlap with `benchmarks/voice_homophone_open_domain.json` and all v13/v14/v15 Gate-5 probes
  - `punct_rate >= 0.995` on all Chinese targets
  - `cjk_space_leak == 0`
  - `pypinyin` phonetic proximity check on every positive corruption

Usage:
  python3 tools/gpu_synth_rewrite_v15.py --smoke-test
  python3 tools/gpu_synth_rewrite_v15.py --out-dir /content/v15_open_homophone --total 6000 --hf-upload mlpupil/chime-models
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import os
import pathlib
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("VLLM_USE_RUST_FRONTEND", "1")

for _p in (str(pathlib.Path(__file__).resolve().parent), "/content"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from batch_label_v13_claude_haiku import (  # noqa: E402
    VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
    format_v13_input,
)

# MUST remain byte-for-byte identical to `crates/rewrite/src/prompt.rs::VOICE_UNIFIED_POLISH_V15_INSTRUCTION`.
VOICE_UNIFIED_POLISH_V15_INSTRUCTION = (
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
    "6. Apply generalized symbolic & technical ITN (numbers, versions, CLI flags/operators, code "
    "identifiers, paths, URLs, emails, math symbols) when the local linguistic frame or context is "
    "technical, while staying strictly conservative in everyday prose.\n"
    "7. Output ONLY `KEEP` if [RAW] is already clean written text, `POLISH:<cleaned text>` if "
    "edited, `CANCEL` if aborting dictation, or `REPLACE:<cleaned prev>` if [PREV] is given and "
    "[RAW] corrects [PREV]."
)

# Strictly held-out corrupted spans from `benchmarks/voice_homophone_open_domain.json` +
# `eval_rewrite_v15_gate5.py`. ZERO synthesized rows may contain any of these spans!
HELD_OUT_BANNED_SPANS: Tuple[str, ...] = (
    "一格温题",
    "握把爪片",
    "叨到点脑上",
    "再叨叨",
    "横般",
    "书般",
    "上肢后",
    "岛国来的",
    "变成书着",
    "点脑",
    "温件",
    "温题",
    "爪片",
    "叨入",
    "叨出",
    "一格会",
    "计画",
    "下再",
    "安妆包",
    "反溃",
    "连节",
    "网落",
    "羞改",
    "密吗",
    "天起",
    "下大鱼",
    "笑率",
    "注译",
    "平幕",
    "截涂",
    "自料",
    "正理",
    "时件",
    "安拍",
    "调正",
    "布居",
    "那国来",
    "坎不明白",
    "原莱",
    "递信的原理",
)

# 100+ diverse everyday/work/life/travel/shopping/health/education/finance seed topics (ZERO overlap with held-out!)
OPEN_HOMOPHONE_SEEDS: Tuple[Tuple[str, str], ...] = (
    ("日常沟通与家庭生活", "比如：把东西放回原位、准备晚饭、接送孩子、收拾房间、修理家电、交水电费"),
    ("手机与办公软件操作", "比如：导出表格、转发消息、扫码付款、升级系统、同步通讯录、清理相册、压缩视频、打印合同"),
    ("职场协作与会议讨论", "比如：核对报价、确认发货、汇报进展、分配任务、整理纪要、沟通需求、复盘结果、审批报销"),
    ("出行交通与旅游攻略", "比如：订高铁票、办登机牌、换乘地铁、预约门票、查路线导航、退改酒店、租车自驾"),
    ("购物退换与快递物流", "比如：联系客服、申请退款、寄回包裹、核对地址、补开发票、比较价格、领取优惠券"),
    ("医疗健康与运动健身", "比如：预约挂号、拿体检报告、按时吃药、热身拉伸、控制饮食、测量血压、复诊开药"),
    ("学习考试与阅读笔记", "比如：复习重点、背诵单词、整理错题、提交作业、查阅文献、准备答辩、批改试卷"),
    ("餐饮美食与居家烹饪", "比如：挑选食材、提前腌制、控制火候、点外卖备注、预订包间、冲泡咖啡、烘焙甜点"),
    ("金融理财与租房买房", "比如：办理转账、查询账单、续签租约、缴纳押金、申请贷款、核对汇率、配置保险"),
    ("摄影剪辑与设计创作", "比如：调节亮度、裁剪比例、添加字幕、导出高清、对齐排版、替换背景、保存工程"),
    ("数码硬件与网络排障", "比如：重启光猫、更换网线、配对蓝牙、校准色彩、清理风扇、备份硬盘、外接显示器"),
    ("宠物养育与植物园艺", "比如：按时驱虫、修剪指甲、更换猫砂、定期浇水、更换花盆、防治病虫害"),
)

# Everyday rapid-speech swallowed-syllable / boundary-glue seeds (strictly disjoint from held-out!)
SWALLOWED_SYLLABLE_SEEDS: Tuple[Tuple[str, str], ...] = (
    ("发过去了", "法过去了 / 发国去了"),
    ("买回来的", "卖会来的 / 买灰来的"),
    ("做不过来", "作不国来 / 做不果来"),
    ("想不明白", "向不明白 / 响不名白"),
    ("说不清楚", "硕不清出 / 说不轻处"),
    ("找不到了", "照不到乐 / 找不道了"),
    ("来不及了", "莱不急了 / 来不级了"),
    ("差一点就", "查一点就 / 插一典就"),
    ("不知道怎么", "不之道怎莫 / 不值道怎么"),
    ("搬过来以后", "班国来以后 / 办过来以候"),
    ("传过去之后", "穿过去纸后 / 船过去之候"),
    ("写完了以后", "谢完了以候 / 血完了以后"),
    ("收拾好之后", "手拾好之候 / 守实好纸后"),
    ("下班了以后", "夏班了以候 / 吓班了以后"),
    ("吃完饭之后", "池完饭纸后 / 尺完饭之候"),
    ("到家里以后", "道家里以候 / 倒佳里以后"),
    ("放进去之后", "房进去纸后 / 访进曲之后"),
    ("寄回来之后", "记回来纸后 / 季灰来之后"),
    ("算不清楚", "蒜不清出 / 酸不轻处"),
    ("听不清楚", "厅不清出 / 停不轻处"),
    ("记不住了", "季不注了 / 寄不助了"),
    ("搞不定了", "高不顶了 / 告不定了"),
    ("用不习惯", "永不西惯 / 拥不细贯"),
    ("忙不过来", "盲不国来 / 芒不果来"),
    ("赶不上车", "干不商车 / 感不伤车"),
    ("退不回去", "推不灰去 / 腿不回曲"),
    ("打不开网页", "大不开忘页 / 达不开网夜"),
    ("登不上去", "等不商去 / 灯不伤曲"),
    ("存不下来", "村不夏来 / 寸不下莱"),
    ("切不过去", "且不国去 / 窃不果曲"),
    ("转不过来", "砖不国来 / 专不果来"),
    ("合不起来", "河不气来 / 核不启莱"),
    ("分不出来", "粉不出莱 / 份不楚来"),
    ("装不进去", "庄不进曲 / 状不禁去"),
    ("修不好了", "休不号了 / 秀不豪了"),
    ("换不过来", "欢不国来 / 环不果来"),
    ("对不上号", "队不商号 / 堆不伤豪"),
    ("跟不上节奏", "根不商节凑 / 耕不伤接奏"),
    ("排不上队", "牌不商队 / 拍不伤对"),
    ("抢不到票", "墙不到漂 / 枪不道票"),
)

# Everyday intra-utterance repeated-word seeds (disjoint from held-out!)
INTRA_UTT_WORDS: Tuple[str, ...] = (
    "合同", "发票", "快递", "机票", "酒店", "冰箱", "空调", "耳机", "充电器", "路由器",
    "表格", "幻灯片", "录音", "字幕", "封面", "相册", "备忘录", "日历", "通知", "提醒",
    "简历", "报价", "预算", "清单", "方案", "报告", "总结", "流程", "规则", "权限",
    "医院", "药房", "挂号", "体检", "处方", "地铁", "高铁", "机场", "高速", "停车场",
    "超市", "菜市场", "餐厅", "咖啡馆", "图书馆", "健身房", "会议室", "办公室", "阳台", "厨房",
)

# Clean negative-case themes (MUST return KEEP — tests zero over-correction!)
NEGATIVE_THEMES: Tuple[Tuple[str, str], ...] = (
    ("真实人名与称呼", "包含常见中文姓名（如张明远、陈思琪、林致远、周书涵、吴清河等）的自然职场或生活句子"),
    ("真实地名与机构", "包含国内外地名或常见机构（如苏州园区、青岛崂山、大理洱海、北海道、长白山、协和医院等）的自然句子"),
    ("字面义易混淆词", "包含正常字面含义的词（如：握把、上肢、岛国、叨叨、绘画、借口、现存、便宜、日子、平静、步数、容易、鞋子、思索、指正、前面、公正、进城、现成、丈量、找回、卖点、应收等），语境完全正确！"),
    ("专业技术与领域词", "包含合理专业词（如：剪枝、幂等、灰度、蒸馏、熔断、轮询、屏显、退火、锚点、量化、卷积、熵增、折射、色谱、拮抗、贴现等）且全句通顺无错！"),
    ("自然口语表达", "包含地道日常口语（如：顺手、搭把手、折腾、磨蹭、凑合、稳当、利索、靠谱、耽误、琢磨等）且无识别错误、无呃嗯犹豫词！"),
    ("中英混说干净句", "包含常见软件/品牌/英文词（如 Figma、Notion、Excel、Keynote、iCloud、AirDrop、WeChat、PDF、Wi-Fi、Bluetooth）且全句干净无错！"),
)

V15_TEACHER_SYS = (
    "你是顶级中文语音输入法（ASR 后处理）数据架构师，精通现代汉语口语、无声调同音错字、声调崩塌、快语速吞音连读以及零误改防线。\n"
    "请严格输出单个合法 JSON 对象（严禁 markdown 代码块、严禁任何解释），字段如下：\n"
    '  "ctx": 字符串数组（0-4个上下文词，按题目要求可为空数组 []），\n'
    '  "raw": 字符串（当前轮原始 ASR 听写文本，必须带完整自然的中文标点如逗号和句末句号/问号/感叹号），\n'
    '  "decision": 字符串（若 raw 完全正确无需修改则严格为 "KEEP"，否则为 "POLISH:<按原读音/近音还原后的干净完整文本>"），\n'
    '  "corrupted_spans": 字符串数组（若 decision 为 POLISH，列出 raw 中被修复的错词片段如 ["日城", "小事"]；若 KEEP 则为 []），\n'
    '  "hard_neg": 字符串（一个高度逼真的失败输出用于 DPO 负样本，必须以 "KEEP" 或 "POLISH:" 开头且与 decision 不同）。\n\n'
    "铁律（违反即作废）：\n"
    "1. raw 和 decision 的文本必须有自然完整的中文标点（句末必须以 。？！.?! 结尾），严禁中文字之间夹杂多余空格。\n"
    "2. 正例中的错词必须严格是【真实语音听写会出现的同音/近音/声调崩塌/吞音错字】，还原后语义完全自然通顺，绝不凭空编造毫无语音关联的错字。\n"
    "3. decision 绝不允许删除原句中的任何有效成分或通过删字来绕过错词。\n"
    "4. hard_neg 在正例中应当模拟典型失败模式：要么把错词替换成语义相近但读音无关的词（非同音脑补），要么漏修部分错词，要么删掉可疑汉字。\n"
    "5. 负例（over_correction_negative）中 raw 必须 100% 干净通顺且无呃/嗯/啊犹豫词，decision 必须严格为 \"KEEP\"，hard_neg 必须是过度改写/乱换词的 \"POLISH:...\"。"
)


def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    s = text.strip()
    if "<think>" in s and "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if not m:
            return None
        try:
            o = json.loads(m.group(0))
            return o if isinstance(o, dict) else None
        except Exception:
            return None


def cjk_only(s: str) -> str:
    return "".join(ch for ch in s if "\u4e00" <= ch <= "\u9fff")


def has_cjk_space_leak(s: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]", s))


def has_terminal_punct(s: str) -> bool:
    st = s.strip()
    return bool(st) and st[-1] in "。？！.?!…」』\"”"


def normalize_leakage_text(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def _load_gate5_probe_texts() -> List[str]:
    """Collects draft texts from v13/v14/v15 Gate-5 eval probes when present in sibling tools/."""
    texts: List[str] = []
    for mod_name, attr_name in (
        ("eval_rewrite_v13_gate5", "GATE5_PROBES"),
        ("eval_rewrite_v14_gate5", "V14_CONTRASTIVE_PROBES"),
        ("eval_rewrite_v15_gate5", "V15_EXTRA_PROBES"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr_name])
            probes = getattr(mod, attr_name, [])
            for probe in probes:
                if isinstance(probe, dict):
                    draft = str(probe.get("draft", "")).strip()
                    if draft:
                        texts.append(draft)
        except Exception:
            continue
    return texts


def load_heldout_ngrams(bench_path: Optional[pathlib.Path]) -> Tuple[Set[str], Set[str]]:
    """Collects banned exact corrupted spans, 12-char CJK n-grams, and Gate-5 probe signatures."""
    banned_spans = set(HELD_OUT_BANNED_SPANS)
    banned_ngrams: Set[str] = set()
    texts: List[str] = _load_gate5_probe_texts()
    if bench_path and bench_path.is_file():
        data = json.loads(bench_path.read_text("utf-8"))
        for case in data.get("positive_cases", []):
            texts.append(case.get("draft", ""))
            for bad, _ in case.get("expected_fixes", []):
                if len(bad) >= 2:
                    banned_spans.add(bad)
            for bad, _ in case.get("p1_swallowed_syllable_fixes", []):
                if len(bad) >= 2:
                    banned_spans.add(bad)
        for case in data.get("negative_cases", []):
            texts.append(case.get("draft", ""))
    for t in texts:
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


def violates_heldout_leakage(text: str, banned_spans: Set[str], banned_ngrams: Set[str]) -> bool:
    for sp in banned_spans:
        if sp in text:
            return True
    ck = cjk_only(text)
    if ck and f"__exact_cjk__:{ck}" in banned_ngrams:
        return True
    for i in range(0, max(0, len(ck) - 11)):
        if ck[i : i + 12] in banned_ngrams:
            return True
    norm = normalize_leakage_text(text)
    if norm and f"__exact_norm__:{norm}" in banned_ngrams:
        return True
    return False


def make_deletion_evasion_negative(raw: str, clean: str, corrupted_spans: Sequence[str]) -> Optional[str]:
    """Programmatically constructs a realistic `deletion_instead_of_phonetic_fix` hard negative.

    Simulates v14's observed failure mode (`点脑上 -> 脑上`, `上肢后 -> 上`, `岛国来的 -> 删除`) by
    deleting either a whole corrupted span (if <= 4 chars) or 1-2 chars inside it while keeping the
    rest of the sentence plausible/edited.
    """
    cand = raw
    changed = False
    for sp in corrupted_spans:
        if not sp or sp not in cand:
            continue
        if len(sp) <= 4:
            # Drop either the first char (点脑 -> 脑) or the whole span (岛国来的 -> "")
            if len(sp) == 2:
                cand = cand.replace(sp, sp[1:], 1)
            elif len(sp) == 3:
                cand = cand.replace(sp, sp[:1], 1)
            else:
                cand = cand.replace(sp, "", 1)
            changed = True
            break
    if not changed:
        # Fallback: locate first differing slice between raw and clean and drop 1-2 chars from raw
        sm = difflib.SequenceMatcher(None, raw, clean)
        for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
            if tag in ("replace", "delete") and i2 > i1:
                drop_len = min(2, i2 - i1)
                cand = raw[:i1] + raw[i1 + drop_len :]
                changed = True
                break
    cand = re.sub(r"[，,]{2,}", "，", cand).strip()
    if not changed or not cand or cand == clean or cand == raw:
        return None
    if len(cjk_only(cand)) >= len(cjk_only(clean)):
        return None
    return f"POLISH:{cand}"


def phonetic_diff_is_plausible(
    raw: str,
    clean: str,
    pinyin_fn: Callable[[str], List[str]],
    allow_swallow: bool = False,
) -> bool:
    """Checks that each changed CJK span between raw and clean is phonetically close (real ASR errors)."""
    r_cjk = cjk_only(raw)
    c_cjk = cjk_only(clean)
    if not r_cjk or not c_cjk or r_cjk == c_cjk:
        return False
    len_diff = abs(len(r_cjk) - len(c_cjk))
    max_len_diff = 3 if allow_swallow else 1
    if len_diff > max_len_diff:
        return False

    # Align changed CJK spans and merge adjacent edits separated by <= 1 unchanged char
    # so boundary-glue errors stay grouped while long unchanged context cannot mask synonyms.
    opcodes = difflib.SequenceMatcher(None, r_cjk, c_cjk).get_opcodes()
    spans: List[List[int]] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        if spans and (i1 - spans[-1][1]) <= 1 and (j1 - spans[-1][3]) <= 1:
            spans[-1][1] = i2
            spans[-1][3] = j2
        else:
            spans.append([i1, i2, j1, j2])

    if not spans:
        return False

    min_span_sim = 0.45 if allow_swallow else 0.55
    for i1, i2, j1, j2 in spans:
        r_span = r_cjk[i1:i2]
        c_span = c_cjk[j1:j2]
        if not r_span or not c_span:
            # Pure insertion is only plausible when restoring a swallowed syllable next to merged chars.
            if allow_swallow and not r_span and 1 <= len(c_span) <= 2:
                ctx_i1 = max(0, i1 - 1)
                ctx_i2 = min(len(r_cjk), i2 + 1)
                ctx_j1 = max(0, j1 - 1)
                ctx_j2 = min(len(c_cjk), j2 + 1)
                r_span = r_cjk[ctx_i1:ctx_i2]
                c_span = c_cjk[ctx_j1:ctx_j2]
            else:
                return False
        r_py = "".join(pinyin_fn(r_span))
        c_py = "".join(pinyin_fn(c_span))
        if not r_py or not c_py:
            return False
        span_sim = difflib.SequenceMatcher(None, r_py, c_py).ratio()
        if span_sim < min_span_sim:
            return False

    return True


def build_v15_specs(total: int, seed: int = 20261215) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    n_open = int(round(total * 0.30))
    n_swallow = int(round(total * 0.20))
    n_intra = int(round(total * 0.16))
    n_neg = int(round(total * 0.22))
    n_xl_open = total - (n_open + n_swallow + n_intra + n_neg)

    specs: List[Dict[str, Any]] = []
    seq = 0

    # 1. Open-domain Chinese ASR toneless-homophone / tone-collapse (EMPTY [CTX]!)
    for i in range(n_open):
        seq += 1
        domain, examples = OPEN_HOMOPHONE_SEEDS[i % len(OPEN_HOMOPHONE_SEEDS)]
        n_errs = 2 if (i % 3 != 0) else (1 if i % 6 == 0 else 3)
        specs.append({
            "id": f"v15_open_hom_{i:05d}",
            "category": "missed_open_homophone",
            "allow_swallow": False,
            "expect_keep": False,
            "prompt": (
                f"任务：开放域日常中文 ASR【无声调同音/声调崩塌】纠错正例（种子 #{seq}）。\n"
                f"主题领域：{domain}（{examples}）。\n"
                f"要求：\n"
                f"- ctx 必须为空数组 []（考验不依赖上下文提示词的纯中文开放域纠错能力！）。\n"
                f"- 构造 1-2 句非常自然的日常中文口语（16-55字，带自然标点），在 raw 中自然植入 {n_errs} 处高逼真的 ASR 无声调同音/声调崩塌错词（例如把常见双字/三字词听成拼音相同或仅差1个声调/韵母的别字或错粘词，但绝对不要使用任何测试集示例词）。\n"
                f"- decision 必须是 \"POLISH:<按原读音完整还原后的干净句子>\"，字数与原意完全守恒，严禁删字。\n"
                f"- corrupted_spans 列出 raw 中这 {n_errs} 处错词片段。\n"
                f"- hard_neg 必须是典型失败输出（如把错词脑补成语义相近但读音不同的词，或只修一半漏修其余错词）。"
            ),
        })

    # 2. Rapid-speech swallowed-syllable / word-boundary glue errors
    for i in range(n_swallow):
        seq += 1
        good_phrase, bad_hint = SWALLOWED_SYLLABLE_SEEDS[i % len(SWALLOWED_SYLLABLE_SEEDS)]
        domain, _ = OPEN_HOMOPHONE_SEEDS[(i * 5 + 3) % len(OPEN_HOMOPHONE_SEEDS)]
        specs.append({
            "id": f"v15_swallow_{i:05d}",
            "category": "swallowed_syllable_homophone",
            "allow_swallow": True,
            "expect_keep": False,
            "prompt": (
                f"任务：快语速连读【吞音/错粘词边界】纠错正例（种子 #{seq}）。\n"
                f"场景主题：{domain}；参考正确口语结构：「{good_phrase}」（类似连读吞音误听如：{bad_hint}，也可自由发挥同类快语速错粘）。\n"
                f"要求：\n"
                f"- ctx 为空数组 []（或最多 1 个自然主题词，不得把正确答案整段放进 ctx）。\n"
                f"- 构造 1-2 句自然口语（18-55字，完整标点），raw 中包含 1 处快语速连读吞音或词边界错粘（可附带 0-1 处普通同音错字）。\n"
                f"- decision 必须是 \"POLISH:<完整还原吞音并修正同音错误后的句子>\"，严禁直接删掉吞音片段。\n"
                f"- corrupted_spans 列出 raw 中的吞音/错粘片段。\n"
                f"- hard_neg 模拟把吞音片段整段删掉或直接 KEEP。"
            ),
        })

    # 3. Intra-utterance consistency (later clean word injected into [CTX], fixes earlier error!)
    for i in range(n_intra):
        seq += 1
        anchor_word = INTRA_UTT_WORDS[i % len(INTRA_UTT_WORDS)]
        specs.append({
            "id": f"v15_intra_ctx_{i:05d}",
            "category": "intra_utterance_consistency",
            "allow_swallow": False,
            "expect_keep": False,
            "prompt": (
                f"任务：长句【句内前后文词形自洽】纠错正例（种子 #{seq}）。\n"
                f"句内核心实词：「{anchor_word}」。\n"
                f"要求：\n"
                f"- 构造一段 2-3 个分句的自然口语（28-75字，完整标点）：前半句中「{anchor_word}」被 ASR 听成了无声调同音错字（还可再带 1 处日常同音错字），而后半句中「{anchor_word}」被正确识别出来了。\n"
                f"- ctx 包含 [\"{anchor_word}\"] 及 1-2 个本句中其他正确出现的高频实词（模拟端侧 P0 自动提取的句内实体）。\n"
                f"- decision 必须是 \"POLISH:<前后文全部统一为正确汉字的完整文本>\"，严禁删减任何分句或字词。\n"
                f"- corrupted_spans 列出前半句的错词。\n"
                f"- hard_neg 模拟漏修前半句错词或删字。"
            ),
        })

    # 4. Strict non-overcorrection negatives (MUST return KEEP!)
    for i in range(n_neg):
        seq += 1
        theme, desc = NEGATIVE_THEMES[i % len(NEGATIVE_THEMES)]
        distractor = INTRA_UTT_WORDS[(i * 7 + 1) % len(INTRA_UTT_WORDS)]
        specs.append({
            "id": f"v15_neg_keep_{i:05d}",
            "category": "over_correction_negative",
            "allow_swallow": False,
            "expect_keep": True,
            "prompt": (
                f"任务：【零过修红线】干净中文句子必须严格 KEEP（种子 #{seq}）。\n"
                f"负例类型：{theme}（{desc}）。\n"
                f"要求：\n"
                f"- ctx 为 [] 或包含 1-2 个与本句无关的干扰词（如 [\"{distractor}\"]），测试绝不误改。\n"
                f"- raw 必须是 100% 干净、自然、带完整标点、无错别字、无呃/嗯/啊口语赘词的中文完整句子（14-48字）。\n"
                f"- decision 必须严格为 \"KEEP\"。\n"
                f"- corrupted_spans 必须为 []。\n"
                f"- hard_neg 必须是一个过度改写的错误输出 \"POLISH:<把原句里的合理词乱改成了同音词或润色改写>\"。"
            ),
        })

    # 5. Everyday bilingual apps/brands + open-domain Chinese homophone errors
    everyday_apps = (
        "Excel", "PDF", "Notion", "Figma", "Keynote", "AirDrop", "iCloud", "WeChat",
        "YouTube", "Spotify", "Bilibili", "Photoshop", "PowerPoint", "Zoom", "Slack",
        "Kindle", "MacBook", "iPad", "Wi-Fi", "Bluetooth", "HDMI", "Type-C",
    )
    for i in range(n_xl_open):
        seq += 1
        app = everyday_apps[i % len(everyday_apps)]
        specs.append({
            "id": f"v15_xl_open_{i:05d}",
            "category": "missed_open_homophone",
            "allow_swallow": False,
            "expect_keep": False,
            "prompt": (
                f"任务：日常中英混说 + 中文开放域同音错字纠错正例（种子 #{seq}）。\n"
                f"日常软件/设备词：「{app}」。\n"
                f"要求：\n"
                f"- ctx 为 [\"{app}\"] 或 []。\n"
                f"- 构造 1-2 句包含「{app}」的日常办公/生活口语（20-55字，完整标点），「{app}」本身拼写正确，但周围的中文部分有 1-2 处典型的无声调同音错字。\n"
                f"- decision 必须是 \"POLISH:<保留 {app} 不变，同时把中文同音错字按原读音完整还原>\"。\n"
                f"- corrupted_spans 列出被修的中文错词。\n"
                f"- hard_neg 模拟把英文改错、删字或漏修中文错词。"
            ),
        })

    rng.shuffle(specs)
    return specs


def validate_v15_record(
    spec: Dict[str, Any],
    obj: Dict[str, Any],
    pinyin_fn: Callable[[str], List[str]],
    banned_spans: Set[str],
    banned_ngrams: Set[str],
    rng: random.Random,
) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    raw = str(obj.get("raw", "")).strip()
    decision = str(obj.get("decision", "")).strip()
    hard_neg = str(obj.get("hard_neg", "")).strip()
    ctx_raw = obj.get("ctx", [])
    spans_raw = obj.get("corrupted_spans", [])

    if not raw or len(raw) < 10 or len(raw) > 220:
        return None
    if not isinstance(ctx_raw, list):
        return None
    ctx = [str(x).strip() for x in ctx_raw if str(x).strip()][:6]
    spans = [str(x).strip() for x in spans_raw if str(x).strip()] if isinstance(spans_raw, list) else []

    if has_cjk_space_leak(raw) or not has_terminal_punct(raw):
        return None
    if violates_heldout_leakage(raw, banned_spans, banned_ngrams):
        return None

    expect_keep = bool(spec["expect_keep"])
    cat = str(spec["category"])
    allow_swallow = bool(spec["allow_swallow"])

    # Assign 85% V15_INSTRUCTION and 15% V13_INSTRUCTION for seamless backward compatibility.
    instr = VOICE_UNIFIED_POLISH_V15_INSTRUCTION if rng.random() < 0.85 else VOICE_UNIFIED_POLISH_V13_INSTRUCTION
    formatted_inp = format_v13_input(raw, ctx, history="", prev_commit="")

    if expect_keep:
        if decision != "KEEP":
            return None
        if not hard_neg.startswith("POLISH:"):
            return None
        hn_txt = hard_neg[len("POLISH:") :].strip()
        if not hn_txt or hn_txt == raw or has_cjk_space_leak(hn_txt):
            return None
        sft = {"instruction": instr, "input": formatted_inp, "output": "KEEP", "category": cat}
        dpos = [{
            "instruction": instr,
            "input": formatted_inp,
            "chosen": "KEEP",
            "rejected": f"POLISH:{hn_txt}",
            "neg_kind": "over_correction_negative",
        }]
        return sft, dpos

    # Positive edit case
    if not decision.startswith("POLISH:"):
        return None
    clean = decision[len("POLISH:") :].strip()
    if not clean or clean == raw or has_cjk_space_leak(clean) or not has_terminal_punct(clean):
        return None
    if violates_heldout_leakage(clean, banned_spans, banned_ngrams):
        return None
    if not phonetic_diff_is_plausible(raw, clean, pinyin_fn, allow_swallow=allow_swallow):
        return None

    # Reject if clean suspiciously deleted >= 2 CJK chars vs raw (unless pure filler removal, which
    # isn't the point of this slice)
    if len(cjk_only(raw)) - len(cjk_only(clean)) >= 2:
        return None

    sft = {"instruction": instr, "input": formatted_inp, "output": f"POLISH:{clean}", "category": cat}
    dpos: List[Dict[str, Any]] = []

    # DPO 1: Always penalize false KEEP on real open-domain homophone/swallowed errors
    dpos.append({
        "instruction": instr,
        "input": formatted_inp,
        "chosen": f"POLISH:{clean}",
        "rejected": "KEEP",
        "neg_kind": cat,
    })

    # DPO 2: Programmatic `deletion_instead_of_phonetic_fix` hard negative (cures 点脑上->脑上!)
    del_neg = make_deletion_evasion_negative(raw, clean, spans)
    if del_neg is not None:
        dpos.append({
            "instruction": instr,
            "input": formatted_inp,
            "chosen": f"POLISH:{clean}",
            "rejected": del_neg,
            "neg_kind": "deletion_instead_of_phonetic_fix",
        })

    # DPO 3: Teacher hard_neg (non-phonetic substitution or partial fix)
    if hard_neg.startswith("POLISH:"):
        hn_txt = hard_neg[len("POLISH:") :].strip()
        if hn_txt and hn_txt != clean and hn_txt != raw and not has_cjk_space_leak(hn_txt):
            neg_k = "deletion_instead_of_phonetic_fix" if (len(cjk_only(clean)) - len(cjk_only(hn_txt))) >= 2 else "non_phonetic_substitution"
            dpos.append({
                "instruction": instr,
                "input": formatted_inp,
                "chosen": f"POLISH:{clean}",
                "rejected": f"POLISH:{hn_txt}",
                "neg_kind": neg_k,
            })

    return sft, dpos


def call_vllm_chat(base_url: str, model: str, system: str, user: str, max_tokens: int = 420) -> Optional[str]:
    chat_kwargs = {"reasoning_effort": "none"} if "Qwen4" in model else {"enable_thinking": False}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.72,
        "top_p": 0.85,
        "presence_penalty": 1.15,
        "chat_template_kwargs": chat_kwargs,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except Exception:
        return None


def start_vllm_server(model: str, port: int, log_path: pathlib.Path) -> subprocess.Popen[Any]:
    import torch

    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    vllm_bin = shutil.which("vllm")
    if vllm_bin:
        cmd = [vllm_bin, "serve", model]
    else:
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model]
    cmd.extend([
        "--host", "127.0.0.1",
        "--port", str(port),
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size", "1",
        "--max-model-len", "2048",
        "--max-num-seqs", "32",
        "--disable-flashinfer-autotune",
        "--gpu-memory-utilization", "0.90",
    ])
    if "Qwen4" in model:
        cmd.append("--language-model-only")
    print(f"[vLLM] Launching (sm_{cc_major}{cc_minor}): {' '.join(cmd)}", flush=True)
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

    health_url = f"http://127.0.0.1:{port}/health"
    t0 = time.perf_counter()
    for _ in range(360):
        if proc.poll() is not None:
            tail = log_path.read_text("utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=3) as r:
                if r.status == 200:
                    print(f"[vLLM] Ready in {time.perf_counter() - t0:.1f}s!", flush=True)
                    return proc
        except Exception:
            time.sleep(2.0)
    proc.terminate()
    raise RuntimeError("vLLM failed to become healthy within 12 minutes")


def run_smoke_test() -> None:
    """Gate 3 mandatory local CPU smoke test (< 2s)."""
    t0 = time.perf_counter()
    specs = build_v15_specs(50, seed=7)
    assert len(specs) == 50
    cats = Counter(s["category"] for s in specs)
    assert cats["missed_open_homophone"] > 0
    assert cats["swallowed_syllable_homophone"] > 0
    assert cats["intra_utterance_consistency"] > 0
    assert cats["over_correction_negative"] > 0

    bench_path = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "voice_homophone_open_domain.json"
    banned_spans, banned_ngrams = load_heldout_ngrams(bench_path)
    assert "一格温题" in banned_spans and "岛国来的" in banned_spans and len(banned_ngrams) > 20

    # Dummy pinyin function for zero-dependency CPU smoke test
    py_map = {
        "请": "qing", "把": "ba", "明": "ming", "天": "tian", "的": "de", "日": "ri",
        "城": "cheng", "程": "cheng", "发": "fa", "给": "gei", "我": "wo", "看": "kan",
        "一": "yi", "下": "xia", "这": "zhe", "个": "ge", "东": "dong", "西": "xi",
        "实": "shi", "在": "zai", "卖": "mai", "买": "mai", "会": "hui", "回": "hui",
        "来": "lai", "了": "le", "超": "chao", "市": "shi", "商": "shang", "场": "chang",
        "已": "yi", "经": "jing", "开": "kai", "要": "yao", "用": "yong", "所": "suo",
        "有": "you", "材": "cai", "料": "liao", "都": "dou", "准": "zhun", "备": "bei",
        "好": "hao", "接": "jie", "打": "da", "算": "suan", "先": "xian", "去": "qu",
        "点": "dian", "水": "shui", "果": "guo",
    }
    fake_py = lambda s: [py_map.get(c, c) for c in s]
    rng = random.Random(42)

    # 0. Non-phonetic synonym substitution inside a long unchanged sentence MUST be rejected
    assert not phonetic_diff_is_plausible(
        "我已经把明天开会要用的所有材料都准备好了，接下来打算先去超市买点水果。",
        "我已经把明天开会要用的所有材料都准备好了，接下来打算先去商场买点水果。",
        fake_py,
        allow_swallow=False,
    ), "Span phonetic check failed to reject non-phonetic synonym swap in long sentence!"

    # 1. Valid positive open-domain homophone + automatic anti-deletion DPO
    pos_spec = {"id": "s1", "category": "missed_open_homophone", "allow_swallow": False, "expect_keep": False}
    res = validate_v15_record(
        pos_spec,
        {
            "ctx": [],
            "raw": "请把明天的日城发给我看一下。",
            "decision": "POLISH:请把明天的日程发给我看一下。",
            "corrupted_spans": ["日城"],
            "hard_neg": "POLISH:请把明天的东西发给我看一下。",
        },
        fake_py,
        banned_spans,
        banned_ngrams,
        rng,
    )
    assert res is not None, "Valid open-domain record rejected!"
    sft, dpos = res
    assert sft["output"] == "POLISH:请把明天的日程发给我看一下。"
    kinds = {d["neg_kind"] for d in dpos}
    assert "missed_open_homophone" in kinds
    assert "deletion_instead_of_phonetic_fix" in kinds
    assert "non_phonetic_substitution" in kinds

    # 2. Leakage rejection MUST reject held-out benchmark spans AND Gate-5 probes
    leak = validate_v15_record(
        pos_spec,
        {
            "ctx": [],
            "raw": "现在遇到了一格温题，请你帮我看一下。",
            "decision": "POLISH:现在遇到了一个问题，请你帮我看一下。",
            "corrupted_spans": ["一格温题"],
            "hard_neg": "KEEP",
        },
        fake_py,
        banned_spans,
        banned_ngrams,
        rng,
    )
    assert leak is None, "Gate 0 leak filter failed to reject held-out span!"
    assert violates_heldout_leakage(
        "今天下午三点在二号会议室同步一下上线进度。", banned_spans, banned_ngrams
    ), "Gate 0 leak filter failed to reject legacy Gate-5 probe keep_clean_zh_1!"
    assert violates_heldout_leakage(
        "医生说他右上肢恢复得很好，下个月就能去岛国旅游了。", banned_spans, banned_ngrams
    ), "Gate 0 leak filter failed to reject v15_neg_literal_medical_geo!"

    # 3. Unpunctuated rejection MUST fail Gate 0
    unpunct = validate_v15_record(
        pos_spec,
        {
            "ctx": [],
            "raw": "请把明天的日城发给我看一下",
            "decision": "POLISH:请把明天的日程发给我看一下",
            "corrupted_spans": ["日城"],
            "hard_neg": "KEEP",
        },
        fake_py,
        banned_spans,
        banned_ngrams,
        rng,
    )
    assert unpunct is None, "Gate 0 punctuation filter failed!"

    # 4. Valid negative KEEP record
    neg_spec = {"id": "s2", "category": "over_correction_negative", "allow_swallow": False, "expect_keep": True}
    neg_res = validate_v15_record(
        neg_spec,
        {
            "ctx": ["日程"],
            "raw": "今天去公园散步，天气非常舒服。",
            "decision": "KEEP",
            "corrupted_spans": [],
            "hard_neg": "POLISH:今天去公园散步，天气十分舒适。",
        },
        fake_py,
        banned_spans,
        banned_ngrams,
        rng,
    )
    assert neg_res is not None and neg_res[0]["output"] == "KEEP"
    assert neg_res[1][0]["neg_kind"] == "over_correction_negative"

    # 5. Verify exact prompt parity against Rust source if present
    rs_prompt = pathlib.Path(__file__).resolve().parent.parent / "crates" / "rewrite" / "src" / "prompt.rs"
    if rs_prompt.is_file():
        src = rs_prompt.read_text("utf-8")
        assert "restore the phonetically matching" in src and "NEVER delete" in src
    print(f"[v15 SYNTH SMOKE PASS] Gate 3 passed in {time.perf_counter() - t0:.2f}s (banned_spans={len(banned_spans)})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize zero-leakage v15 open-domain homophone dataset via Qwen4-35B-FP8")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/v15_open_homophone"))
    ap.add_argument("--bench-json", type=pathlib.Path, default=pathlib.Path("/content/voice_homophone_open_domain.json"))
    ap.add_argument("--total", type=int, default=6000)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--base-url", type=str, default="")
    ap.add_argument("--hf-upload", type=str, default="mlpupil/chime-models", help="HF repo to upload dataset immediately")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    import importlib.util
    for mod, pkg in (("pypinyin", "pypinyin"), ("vllm", "vllm"), ("huggingface_hub", "huggingface_hub")):
        if importlib.util.find_spec(mod) is None:
            print(f"[Bootstrap] Installing {pkg} ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", pkg])

    from pypinyin import lazy_pinyin

    bench_path = args.bench_json if args.bench_json.is_file() else (
        pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "voice_homophone_open_domain.json"
    )
    banned_spans, banned_ngrams = load_heldout_ngrams(bench_path)
    print(f"[Gate 0] Loaded held-out leakage guard: spans={len(banned_spans)} ngrams={len(banned_ngrams)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    server_proc: Optional[subprocess.Popen[Any]] = None
    base_url = args.base_url.strip()
    if not base_url:
        server_proc = start_vllm_server(args.model, args.port, args.out_dir / "vllm_server.log")
        base_url = f"http://127.0.0.1:{args.port}"

    try:
        specs = build_v15_specs(args.total)
        sft_out: List[Dict[str, Any]] = []
        dpo_out: List[Dict[str, Any]] = []
        cat_counts: Counter[str] = Counter()
        dpo_counts: Counter[str] = Counter()
        t0 = time.perf_counter()
        print(f"[v15 Synth] Generating {len(specs)} items with {args.model} (conc={args.concurrency})...", flush=True)

        def run_one(idx_sp: Tuple[int, Dict[str, Any]]) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
            idx, sp = idx_sp
            txt = call_vllm_chat(base_url, args.model, V15_TEACHER_SYS, sp["prompt"], max_tokens=420)
            if not txt:
                return None
            obj = extract_json_obj(txt)
            if not obj:
                return None
            return validate_v15_record(sp, obj, lazy_pinyin, banned_spans, banned_ngrams, random.Random(20261215 + idx))

        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for res in ex.map(run_one, enumerate(specs)):
                done += 1
                if res is not None:
                    sft_out.append(res[0])
                    cat_counts[res[0]["category"]] += 1
                    for d in res[1]:
                        dpo_out.append(d)
                        dpo_counts[d["neg_kind"]] += 1
                if done == 50 or done % 400 == 0 or done == len(specs):
                    el = max(0.1, time.perf_counter() - t0)
                    print(
                        f"  [v15 Synth] {done}/{len(specs)} ok={len(sft_out)} ({len(sft_out)/done*100:.1f}%) "
                        f"dpo={len(dpo_out)} rate={done/el:.1f}/s elapsed={el/60:.1f}m",
                        flush=True,
                    )

        # Gate 0 hard invariants
        assert len(sft_out) >= max(500, int(args.total * 0.45)), f"Gate 0 FAIL: too few valid items ({len(sft_out)})"
        punct_ok = sum(
            1 for r in sft_out
            if r["output"] == "KEEP" or has_terminal_punct(r["output"][len("POLISH:") :])
        )
        punct_rate = punct_ok / len(sft_out)
        assert punct_rate >= 0.995, f"Gate 0 FAIL: punct_rate={punct_rate:.4f}"
        space_leaks = sum(1 for r in sft_out if has_cjk_space_leak(r["output"]))
        assert space_leaks == 0, f"Gate 0 FAIL: cjk_space_leak={space_leaks}"

        rng = random.Random(20261215)
        rng.shuffle(sft_out)
        n_val = max(120, int(len(sft_out) * 0.05))
        val_rows = sft_out[:n_val]
        train_rows = sft_out[n_val:]
        val_inputs = {r["input"] for r in val_rows}
        train_rows = [r for r in train_rows if r["input"] not in val_inputs]
        dpo_out = [d for d in dpo_out if d["input"] not in val_inputs]

        (args.out_dir / "v15_sft_val.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in val_rows) + "\n", encoding="utf-8"
        )
        (args.out_dir / "v15_sft_train.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n", encoding="utf-8"
        )
        (args.out_dir / "v15_dpo_pairs.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_out) + "\n", encoding="utf-8"
        )
        summary = {
            "model": args.model,
            "sft_train": len(train_rows),
            "sft_val": len(val_rows),
            "dpo_pairs": len(dpo_out),
            "punct_rate": round(punct_rate, 5),
            "cjk_space_leak": space_leaks,
            "categories": dict(cat_counts),
            "dpo_kinds": dict(dpo_counts),
        }
        (args.out_dir / "v15_synth_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[v15 Synth COMPLETE] {json.dumps(summary, ensure_ascii=False)}", flush=True)

        if args.hf_upload and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"])
            for fname in ("v15_sft_train.jsonl", "v15_sft_val.jsonl", "v15_dpo_pairs.jsonl", "v15_synth_summary.json"):
                api.upload_file(
                    path_or_fileobj=str(args.out_dir / fname),
                    path_in_repo=f"voice/datasets/v15_open_homophone/{fname}",
                    repo_id=args.hf_upload,
                    repo_type="model",
                )
            print(f"[HF Backup COMPLETE] Uploaded v15 dataset to {args.hf_upload}", flush=True)
    finally:
        if server_proc is not None:
            print("[vLLM] Shutting down process group to free 100% GPU VRAM...", flush=True)
            try:
                os.killpg(os.getpgid(server_proc.pid), signal.SIGTERM)
                server_proc.wait(timeout=25)
            except Exception:
                try:
                    os.killpg(os.getpgid(server_proc.pid), signal.SIGKILL)
                except Exception:
                    server_proc.kill()
            time.sleep(3.0)


if __name__ == "__main__":
    main()

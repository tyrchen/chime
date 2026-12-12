#!/usr/bin/env python3
"""
Chime M3 (`clade:RFC-99`): `Rewrite-LoRA v15_r2` Training on Colab GPU (Warm-Start from `golden_base` `v14`).

Fixes every Gate-5 finding from `v15_r1` directly from first principles:
  1. Rebalances `v15_clean` SFT to ~1:1 (`POLISH` vs `KEEP`) by pairing cached clean punctuated Qwen4
     sentences as `KEEP` anchors (preventing over-editing drift).
  2. Adds explicit `synonym_over_rewrite` DPO (`weight=5.0`) guarding colloquial verbs/expressions,
     domain/hardware abbreviations, and everyday time/date prose (`Rule 6`) so negative false-edit
     rate returns to `0/20 (0.0%)`.
  3. Adds a strictly zero-leakage 3<->4 char rapid-speech swallowed-syllable & phonetic-restoration
     boost (`SFT` + `deletion_instead_of_phonetic_fix=5.5` + `non_phonetic_substitution=5.0`).
  4. Reserves >= 40 `missed_cancel` DPO pairs and 8x `v13_cancel` SFT replay so `CANCEL` never drops
     in any candidate (`sft`, `dpo`, `soup_20`, `soup_35`, `soup_50`).
  5. Reuses cached `voice/datasets/v15_open_homophone_clean/` on HF (0 synthesis overhead) and
     persists all 5 `v15_r2` candidates to `rewrite/qwen3_17b_rewrite_r16_v15_r2_candidates/`.

Usage:
  python3 tools/colab_train_unified_rewrite_v15.py --smoke-test
  python3 tools/colab_train_unified_rewrite_v15.py --out-dir /content/out_rewrite_v15_r2 --hf-repo mlpupil/chime-models
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
import shutil
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

for _p in (str(pathlib.Path(__file__).resolve().parent), "/content"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from batch_label_v13_claude_haiku import (  # noqa: E402
    VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
    format_v13_input,
)
from colab_train_unified_rewrite_v13 import (  # noqa: E402
    attach_quant_parity_lora,
    build_lora_soup,
    build_qwen3_chatml,
    compute_response_logp,
    compute_weighted_dpo_loss,
    export_clean_lora_safetensors,
    load_bit_exact_mlx_4bit_student,
    load_warm_start_lora,
    run_smoke_test as v13_smoke_test,
    tokenize_sft_example,
    write_progress,
)
from colab_train_unified_rewrite_v14 import (  # noqa: E402
    V14_DPO_WEIGHTS,
    build_targeted_contrastive_boost,
    ensure_v14_delta_files,
)
from gpu_synth_rewrite_v15 import (  # noqa: E402
    VOICE_UNIFIED_POLISH_V15_INSTRUCTION,
    has_cjk_space_leak,
    has_terminal_punct,
    load_heldout_ngrams,
    violates_heldout_leakage,
)

V15_DPO_WEIGHTS: Dict[str, float] = {
    **V14_DPO_WEIGHTS,
    "deletion_instead_of_phonetic_fix": 5.5,
    "synonym_over_rewrite": 5.0,
    "missed_cancel": 5.0,
    "non_phonetic_substitution": 5.0,
    "missed_open_homophone": 4.5,
    "swallowed_syllable_homophone": 4.5,
    "intra_utterance_consistency": 4.0,
    "over_correction_negative": 4.0,
}


def build_v15_r2_precision_boost(
    rng: random.Random,
    banned_spans: set[str],
    banned_ngrams: set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Builds strictly zero-leakage (1) 3<->4 char swallowed-syllable + anti-deletion boost and
    (2) colloquial/domain-term/time-prose anti-synonym-rewrite KEEP boost."""
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []

    # 1. Universal 3<->4 char rapid-speech swallowed-syllable & phonetic-only restoration
    #    (100% disjoint from held-out `岛国来的`, `那国来`, `坎不明白`, `原莱`, `上肢后`, `点脑`!)
    swallow_bank: List[Tuple[str, str, str, str, str]] = [
        # (raw_corrupted, clean_restored, deleted_evasion, non_phonetic_sub, ctx_word)
        ("把同事传国来的表格重新核对了一遍，数字完全对得上。",
         "把同事传过来的表格重新核对了一遍，数字完全对得上。",
         "把同事的表格重新核对了一遍，数字完全对得上。",
         "把同事发来的表格重新核对了一遍，数字完全对得上。", "表格"),
        ("刚才把手机里发国来的录音转成文字了，效果还不错。",
         "刚才把手机里发过来的录音转成文字了，效果还不错。",
         "刚才把手机里的录音转成文字了，效果还不错。",
         "刚才把手机里录的录音转成文字了，效果还不错。", "录音"),
        ("客户上周寄国来的样品已经签收了，下午安排测试。",
         "客户上周寄过来的样品已经签收了，下午安排测试。",
         "客户上周的样品已经签收了，下午安排测试。",
         "客户上周送来的样品已经签收了，下午安排测试。", "样品"),
        ("新买的书柜太重了，我一个人根本搬国来，你帮忙扶一下。",
         "新买的书柜太重了，我一个人根本搬不过来，你帮忙扶一下。",
         "新买的书柜太重了，我一个人根本不行，你帮忙扶一下。",
         "新买的书柜太重了，我一个人根本扛不过来，你帮忙扶一下。", "书柜"),
        ("这周需求排得太满，我们两个人实在做国来，得排到下周。",
         "这周需求排得太满，我们两个人实在做不过来，得排到下周。",
         "这周需求排得太满，我们两个人实在不行，得排到下周。",
         "这周需求排得太满，我们两个人实在干不完，得排到下周。", "需求"),
        ("旺季订单突然翻倍，客服团队每天都忙国来。",
         "旺季订单突然翻倍，客服团队每天都忙不过来。",
         "旺季订单突然翻倍，客服团队每天都很忙。",
         "旺季订单突然翻倍，客服团队每天都应付不了。", "订单"),
        ("这条窄巷子太挤了，车头在里面完全转国来。",
         "这条窄巷子太挤了，车头在里面完全转不过来。",
         "这条窄巷子太挤了，车头在里面完全不行。",
         "这条窄巷子太挤了，车头在里面完全拐不过去。", "车头"),
        ("刚从老家带会来的腊肉我先放进冷冻室里存着了。",
         "刚从老家带回来的腊肉我先放进冷冻室里存着了。",
         "刚从老家的腊肉我先放进冷冻室里存着了。",
         "刚从老家寄来的腊肉我先放进冷冻室里存着了。", "冷冻室"),
        ("在超市买会来的水果记得先洗干净再放冰箱。",
         "在超市买回来的水果记得先洗干净再放冰箱。",
         "在超市的水果记得先洗干净再放冰箱。",
         "在超市拿的水果记得先洗干净再放冰箱。", "冰箱"),
        ("现场背景太吵了，你刚才说的话我实在厅不清出。",
         "现场背景太吵了，你刚才说的话我实在听不清楚。",
         "现场背景太吵了，你刚才说的话我实在不懂。",
         "现场背景太吵了，你刚才说的话我实在听不懂。", "现场"),
        ("这个报销规则写得太复杂，我算了半天还是蒜不清出。",
         "这个报销规则写得太复杂，我算了半天还是算不清楚。",
         "这个报销规则写得太复杂，我算了半天还是不懂。",
         "这个报销规则写得太复杂，我算了半天还是搞不懂。", "报销"),
        ("这件事前因后果太乱了，我到现在都向不明白为什么会这样。",
         "这件事前因后果太乱了，我到现在都想不明白为什么会这样。",
         "这件事前因后果太乱了，我到现在都不懂为什么会这样。",
         "这件事前因后果太乱了，我到现在都搞不懂为什么会这样。", "原因"),
        ("这两个版本差别太小了，肉眼几乎粉不出莱。",
         "这两个版本差别太小了，肉眼几乎分不出来。",
         "这两个版本差别太小了，肉眼几乎看不出。",
         "这两个版本差别太小了，肉眼几乎辨别不了。", "版本"),
        ("箱子塞得太满了，盖子用力按也河不启来。",
         "箱子塞得太满了，盖子用力按也合不起来。",
         "箱子塞得太满了，盖子用力按也不行。",
         "箱子塞得太满了，盖子用力按也关不上。", "箱子"),
        ("把材料上传纸后再通知财务那边审核一下。",
         "把材料上传之后再通知财务那边审核一下。",
         "把材料上传后再通知财务那边审核一下。",
         "把材料提交后再通知财务那边审核一下。", "材料"),
        ("合同改完纸后记得导出成PDF发给法务确认。",
         "合同改完之后记得导出成PDF发给法务确认。",
         "合同改完再记得导出成PDF发给法务确认。",
         "合同修改完记得导出成PDF发给法务确认。", "PDF"),
        ("把旧设备拆下来装完纸后，再通电测试一下稳定性。",
         "把旧设备拆下来装完之后，再通电测试一下稳定性。",
         "把旧设备拆下来，再通电测试一下稳定性。",
         "把旧设备拆下来安装完，再通电测试一下稳定性。", "设备"),
        ("我把本莱的预算表和现再的报价单放在同一个文件夹里了。",
         "我把本来的预算表和现在的报价单放在同一个文件夹里了。",
         "我把预算表和报价单放在同一个文件夹里了。",
         "我把之前的预算表和最新的报价单放在同一个文件夹里了。", "报价单"),
        ("刚菜开会的时候，大家已精把下个月的排期定下来了。",
         "刚才开会的时候，大家已经把下个月的排期定下来了。",
         "开会的时候，大家把下个月的排期定下来了。",
         "刚刚开会的时候，大家确定了把下个月的排期定下来了。", "排期"),
        ("如果之谦的方案行不通，我们应改尽早准备备选方案。",
         "如果之前的方案行不通，我们应该尽早准备备选方案。",
         "如果方案行不通，我们尽早准备备选方案。",
         "如果以前的方案行不通，我们必须尽早准备备选方案。", "方案"),
        ("他把相册里的旧照偏全部按年份整理好了。",
         "他把相册里的旧照片全部按年份整理好了。",
         "他把相册里的旧物全部按年份整理好了。",
         "他把相册里的旧图片全部按年份整理好了。", "相册"),
        ("你可以先把演示文稿转成横板，再投影到大屏幕上看看效果。",
         "你可以先把演示文稿转成横版，再投影到大屏幕上看看效果。",
         "你可以先把演示文稿转成，再投影到大屏幕上看看效果。",
         "你可以先把演示文稿转成横向，再投影到大屏幕上看看效果。", "投影"),
        ("手机相册里的竖板海报直接发朋友圈清晰度会更高。",
         "手机相册里的竖版海报直接发朋友圈清晰度会更高。",
         "手机相册里的海报直接发朋友圈清晰度会更高。",
         "手机相册里的竖向海报直接发朋友圈清晰度会更高。", "海报"),
        ("请帮我把桌面上那份合通和发漂一起打印出来。",
         "请帮我把桌面上那份合同和发票一起打印出来。",
         "请帮我把桌面上那份和一起打印出来。",
         "请帮我把桌面上那份文件和单据一起打印出来。", "打印"),
        ("昨天刚续费的宽带，今天早上居燃连不上网了。",
         "昨天刚续费的宽带，今天早上居然连不上网了。",
         "昨天刚续费的宽带，今天早上连不上网了。",
         "昨天刚续费的宽带，今天早上竟然连不上网了。", "宽带"),
        ("出发去机场之前，一定要检查好护照和登基牌。",
         "出发去机场之前，一定要检查好护照和登机牌。",
         "出发去机场之前，一定要检查好护照和牌。",
         "出发去机场之前，一定要检查好护照和机票。", "机场"),
        ("这份体检报高显示各项指标都很正常，不用太担心。",
         "这份体检报告显示各项指标都很正常，不用太担心。",
         "这份体检显示各项指标都很正常，不用太担心。",
         "这份体检结果显示各项指标都很正常，不用太担心。", "体检"),
        ("下班顺路去药房买盒感冒要，顺便再带点水果回家。",
         "下班顺路去药房买盒感冒药，顺便再带点水果回家。",
         "下班顺路去药房买盒，顺便再带点水果回家。",
         "下班顺路去药房买盒退烧药，顺便再带点水果回家。", "药房"),
        ("麻烦你把会议纪要发到群里，好让没参会的同事也了节一下进展。",
         "麻烦你把会议纪要发到群里，好让没参会的同事也了解一下进展。",
         "麻烦你把会议纪要发到群里，好让没参会的同事也一下进展。",
         "麻烦你把会议纪要发到群里，好让没参会的同事也知道一下进展。", "会议纪要"),
        ("快递柜显示包裹已精签收了，但我下楼找了一圈还是没找到。",
         "快递柜显示包裹已经签收了，但我下楼找了一圈还是没找到。",
         "快递柜显示包裹签收了，但我下楼找了一圈还是没找到。",
         "快递柜显示包裹全部签收了，但我下楼找了一圈还是没找到。", "快递柜"),
    ]

    for raw, clean, del_neg, sub_neg, ctx_w in swallow_bank:
        assert not violates_heldout_leakage(raw, banned_spans, banned_ngrams), f"Leakage in boost raw: {raw}"
        assert not violates_heldout_leakage(clean, banned_spans, banned_ngrams), f"Leakage in boost clean: {clean}"
        for ctx in ([], [ctx_w]):
            instr = VOICE_UNIFIED_POLISH_V15_INSTRUCTION if rng.random() < 0.85 else VOICE_UNIFIED_POLISH_V13_INSTRUCTION
            inp = format_v13_input(raw, ctx, history="", prev_commit="")
            sft_rows.append({"instruction": instr, "input": inp, "output": f"POLISH:{clean}"})
            dpo_rows.append({
                "instruction": instr, "input": inp,
                "chosen": f"POLISH:{clean}", "rejected": "KEEP",
                "neg_kind": "swallowed_syllable_homophone",
            })
            dpo_rows.append({
                "instruction": instr, "input": inp,
                "chosen": f"POLISH:{clean}", "rejected": f"POLISH:{del_neg}",
                "neg_kind": "deletion_instead_of_phonetic_fix",
            })
            dpo_rows.append({
                "instruction": instr, "input": inp,
                "chosen": f"POLISH:{clean}", "rejected": f"POLISH:{sub_neg}",
                "neg_kind": "non_phonetic_substitution",
            })

    # 2. Strict Anti-Synonym-Rewrite / Colloquial / Domain-Abbrev / Everyday-Time KEEP Boost!
    #    Directly cures `屏显 -> 显示屏`, `叨叨 -> 唠叨`, `怎么弄 -> 怎么处理`, `3点半 -> 3:30`!
    keep_anti_synonym: List[Tuple[str, str, List[str]]] = [
        # (clean_raw_keep, bad_over_rewrite, distractor_ctx)
        ("这个便携显示器的高刷效果在暗光环境下依然很顺滑。",
         "这个便携显示器的高刷新率效果在暗光环境下依然很顺滑。", ["显示", "亮度"]),
        ("新固件优化了独显直连的功耗策略，续航明显更长了。",
         "新固件优化了独立显卡直连的功耗策略，续航明显更长了。", []),
        ("这套方案上线之前先走冷启压测，确认帧率稳住再放量。",
         "这套方案上线之前先走冷启动压力测试，确认帧率稳定再放量。", ["性能"]),
        ("如果下游出现抖动，就自动触发降级和回源保护。",
         "如果下游出现抖动，就自动触发服务降级和回源保护。", []),
        ("相机开了防抖和超分之后，夜景画质提升非常明显。",
         "相机开了防抖和超分辨率之后，夜景画质提升非常明显。", ["画质"]),
        ("我爸每次打电话都要念叨好半天，提醒我按时吃饭。",
         "我爸每次打电话都要唠叨好半天，提醒我按时吃饭。", []),
        ("他平时话不多，但一聊起老电影就能跟你唠嗑一晚上。",
         "他平时话不多，但一聊起老电影就能跟你聊天一晚上。", []),
        ("这种边角料该怎么弄最省事呢？",
         "这种边角料该怎么处理最省事呢？", []),
        ("这台旧电脑我折腾了一下午，总算是装好系统了。",
         "这台旧电脑我调试了一下午，总算是装好系统了。", ["电脑"]),
        ("出门别磨蹭了，再晚十分钟就要赶不上早班车了。",
         "出门别拖延了，再晚十分钟就要赶不上早班车了。", []),
        ("时间紧的话午饭先凑合吃一口，晚上咱们再好好聚餐。",
         "时间紧的话午饭先随便吃一口，晚上咱们再好好聚餐。", []),
        ("你帮我搭把手把这个箱子抬到柜子顶上去。",
         "你帮我帮个忙把这个箱子抬到柜子顶上去。", []),
        ("这件事我得再琢磨一下，明天上午给你准信。",
         "这件事我得再考虑一下，明天上午给你准信。", []),
        ("周末在家没什么安排，就想去附近公园溜达溜达。",
         "周末在家没什么安排，就想去附近公园散散步。", []),
        ("他做事一向很利索，交给他的活儿从来不耽误进度。",
         "他做事一向很麻利，交给他的工作从来不耽误进度。", []),
        ("明天下午4点半在三楼会议室过一下下季度的预算。",
         "明天下午4:30在三楼会议室过一下下季度的预算。", ["预算"]),
        ("这周五上午9点半大家一起碰个头，对齐一下上线节奏。",
         "这周五上午9:30大家一起碰个头，对齐一下上线节奏。", []),
        ("我定了个明天早上7点半的闹钟，准备早点去赶高铁。",
         "我定了个明天早上7:30的闹钟，准备早点去赶高铁。", []),
        ("晚上8点半以后健身房人就少多了，器械基本不用排队。",
         "晚上8:30以后健身房人就少多了，器械基本不用排队。", []),
        ("2026年10月18日上午10点半在西区报告厅举行发布会。",
         "2026年10月18日上午10:30在西区报告厅举行发布会。", []),
        ("医生建议做完手术先固定前臂两周，不要提重物。",
         "医生建议做完手术先固定手臂两周，不要提重物。", []),
        ("我们计划今年冬天去那个热带群岛晒晒太阳。",
         "我们计划今年冬天去那个热带海岛晒晒太阳。", []),
        ("这款游戏手柄的把手设计非常贴合手掌，久玩不累。",
         "这款游戏手柄的手柄设计非常贴合手掌，久玩不累。", []),
        ("周末去水库钓鱼，结果真让我钓上来一条十斤重的草鱼。",
         "周末去水库钓鱼，结果真让我钓上来一条十斤重的暴雨。", ["天气"]),
        ("他俩在客厅里碎碎念了半个小时，还是没决定晚上吃什么。",
         "他俩在客厅里唠叨了半个小时，还是没决定晚上吃什么。", []),
        ("这段接口需要做脱敏和鉴权，避免把原始手机号写进日志。",
         "这段接口需要做数据脱敏和身份鉴权，避免把原始手机号写进日志。", []),
        ("我们在端侧直接跑编解码和降噪，延迟控制在二十毫秒以内。",
         "我们在端侧直接跑编码解码和降噪，延迟控制在20毫秒以内。", []),
        ("这种老式插头接触不太稳当，最好换一个带保护门的插座。",
         "这种老式插头接触不太稳定，最好换一个带保护门的插座。", []),
        ("老板说这个需求先放一放，大家把手头的事儿先收尾。",
         "老板说这个需求先放一放，大家把手头的工作先收尾。", []),
        ("刚才顺手把阳台上的衣服收进来了，感觉外面快变天了。",
         "刚才顺便把阳台上的衣服收进来了，感觉外面快变天了。", []),
    ]

    for clean_raw, bad_over, ctx in keep_anti_synonym:
        assert not violates_heldout_leakage(clean_raw, banned_spans, banned_ngrams), f"Leakage in keep boost: {clean_raw}"
        for _ in range(3):
            instr = VOICE_UNIFIED_POLISH_V15_INSTRUCTION if rng.random() < 0.85 else VOICE_UNIFIED_POLISH_V13_INSTRUCTION
            inp = format_v13_input(clean_raw, ctx, history="", prev_commit="")
            sft_rows.append({"instruction": instr, "input": inp, "output": "KEEP"})
            dpo_rows.append({
                "instruction": instr,
                "input": inp,
                "chosen": "KEEP",
                "rejected": f"POLISH:{bad_over}",
                "neg_kind": "synonym_over_rewrite",
            })

    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)
    return sft_rows, dpo_rows


def ensure_v15_r2_assets(
    work_dir: pathlib.Path,
    v14_delta_dir: pathlib.Path,
    v15_clean_dir: pathlib.Path,
    warm_start_lora: pathlib.Path,
    hf_repo: str = "mlpupil/chime-models",
) -> Dict[str, pathlib.Path]:
    """Downloads all cached datasets + golden v14 LoRA from HuggingFace Hub (0 synthesis cost!)."""
    from huggingface_hub import hf_hub_download

    work_dir.mkdir(parents=True, exist_ok=True)
    v15_clean_dir.mkdir(parents=True, exist_ok=True)
    ensure_v14_delta_files(v14_delta_dir, hf_repo=hf_repo)

    targets = {
        "v13_sft": (work_dir / "v13_sft_train.jsonl", "voice/datasets/v13_unified_replay/v13_sft_train.jsonl"),
        "v13_dpo": (work_dir / "v13_dpo_pairs.jsonl", "voice/datasets/v13_unified_replay/v13_dpo_pairs.jsonl"),
        "v15_sft": (v15_clean_dir / "v15_clean_sft_train.jsonl", "voice/datasets/v15_open_homophone_clean/v15_clean_sft_train.jsonl"),
        "v15_val": (v15_clean_dir / "v15_clean_sft_val.jsonl", "voice/datasets/v15_open_homophone_clean/v15_clean_sft_val.jsonl"),
        "v15_dpo": (v15_clean_dir / "v15_clean_dpo_pairs.jsonl", "voice/datasets/v15_open_homophone_clean/v15_clean_dpo_pairs.jsonl"),
    }
    paths: Dict[str, pathlib.Path] = {}
    for key, (dst, hf_path) in targets.items():
        if not dst.is_file():
            print(f"[HF Fetch] Downloading {hf_repo}:{hf_path} ...", flush=True)
            cached = hf_hub_download(repo_id=hf_repo, filename=hf_path, repo_type="model")
            shutil.copy2(cached, dst)
        paths[key] = dst

    if not warm_start_lora.is_file():
        warm_start_lora.parent.mkdir(parents=True, exist_ok=True)
        print(f"[HF Fetch] Downloading golden_base v14 LoRA from {hf_repo} ...", flush=True)
        cached = hf_hub_download(
            repo_id=hf_repo,
            filename="rewrite/qwen3_17b_rewrite_r16_v14/rewrite_lora.safetensors",
            repo_type="model",
        )
        shutil.copy2(cached, warm_start_lora)

    return paths


def make_clean_keep_mirrors(
    v15_sft: List[Dict[str, Any]],
    rng: random.Random,
    max_count: int = 2000,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Turns clean punctuated `POLISH:<good>` targets into balanced `KEEP` SFT rows so `edit:KEEP`
    stays 1:1 and the model never drifts toward over-editing clean Chinese sentences."""
    mirrors_sft: List[Dict[str, Any]] = []
    mirrors_dpo: List[Dict[str, Any]] = []
    cands = [r for r in v15_sft if str(r.get("output", "")).startswith("POLISH:")]
    rng.shuffle(cands)
    for r in cands[:max_count]:
        clean = str(r["output"])[len("POLISH:") :].strip()
        if not clean or not has_terminal_punct(clean) or has_cjk_space_leak(clean):
            continue
        instr = VOICE_UNIFIED_POLISH_V15_INSTRUCTION if rng.random() < 0.85 else VOICE_UNIFIED_POLISH_V13_INSTRUCTION
        inp = format_v13_input(clean, [], history="", prev_commit="")
        mirrors_sft.append({"instruction": instr, "input": inp, "output": "KEEP"})
        if rng.random() < 0.25:
            mirrors_dpo.append({
                "instruction": instr,
                "input": inp,
                "chosen": "KEEP",
                "rejected": f"POLISH:{clean}",
                "neg_kind": "verbose_polish_when_clean",
            })
    return mirrors_sft, mirrors_dpo


def harmonize_unified_instruction(row: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    instr = str(row.get("instruction", ""))
    if not instr.startswith("Polish this speech recognition"):
        return row
    out = dict(row)
    out["instruction"] = (
        VOICE_UNIFIED_POLISH_V15_INSTRUCTION if rng.random() < 0.85 else VOICE_UNIFIED_POLISH_V13_INSTRUCTION
    )
    return out


def stamp_v15_config(out_dir: pathlib.Path, extra: Optional[Dict[str, Any]] = None) -> None:
    cfg_p = out_dir / "rewrite_lora_config.json"
    cfg = json.loads(cfg_p.read_text("utf-8"))
    cfg["version"] = "v15"
    cfg["supports_open_homophone_rescue"] = True
    cfg["keep_early_exit_margin"] = 6.0
    if extra:
        cfg.update(extra)
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def run_smoke_test() -> None:
    """Gate 3 mandatory local CPU smoke test (< 6s)."""
    v13_smoke_test()
    bench_path = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "voice_homophone_open_domain.json"
    banned_spans, banned_ngrams = load_heldout_ngrams(bench_path)
    sft_b, dpo_b = build_v15_r2_precision_boost(random.Random(42), banned_spans, banned_ngrams)
    assert len(sft_b) >= 140 and len(dpo_b) >= 240
    kinds = Counter(d["neg_kind"] for d in dpo_b)
    assert kinds["deletion_instead_of_phonetic_fix"] >= 50
    assert kinds["synonym_over_rewrite"] >= 80
    assert kinds["swallowed_syllable_homophone"] >= 50
    # Verify clean KEEP mirror generator
    m_sft, m_dpo = make_clean_keep_mirrors(
        [{"output": "POLISH:今天天气真不错，适合出门散步。"}], random.Random(1), max_count=10
    )
    assert len(m_sft) == 1 and m_sft[0]["output"] == "KEEP"
    print(f"[v15_r2 SMOKE PASS] Gate 3 passed (boost_sft={len(sft_b)}, boost_dpo={len(dpo_b)}, kinds={dict(kinds)}).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Rewrite-LoRA v15_r2 (balanced 1:1 KEEP + anti-synonym + swallowed-syllable DPO)")
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/v15_r2_work"))
    ap.add_argument("--v14-delta-dir", type=pathlib.Path, default=pathlib.Path("/content/qwen4_v34_data"))
    ap.add_argument("--v15-clean-dir", type=pathlib.Path, default=pathlib.Path("/content/v15_open_homophone_clean"))
    ap.add_argument("--warm-start-lora", type=pathlib.Path, default=pathlib.Path("/content/rewrite_lora_v14.safetensors"))
    ap.add_argument("--bench-json", type=pathlib.Path, default=pathlib.Path("/content/voice_homophone_open_domain.json"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/out_rewrite_v15_r2"))
    ap.add_argument("--mlx-base-repo", type=str, default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--hf-repo", type=str, default="mlpupil/chime-models")
    ap.add_argument("--max-sft-steps", type=int, default=600)
    ap.add_argument("--dpo-steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--lr-sft", type=float, default=3.0e-5)
    ap.add_argument("--lr-dpo", type=float, default=7.0e-6)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    rng = random.Random(20261216)

    from transformers import AutoTokenizer

    paths = ensure_v15_r2_assets(
        args.work_dir, args.v14_delta_dir, args.v15_clean_dir, args.warm_start_lora, hf_repo=args.hf_repo
    )
    bench_path = args.bench_json if args.bench_json.is_file() else (
        pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "voice_homophone_open_domain.json"
    )
    banned_spans, banned_ngrams = load_heldout_ngrams(bench_path)

    v13_sft = [json.loads(ln) for ln in paths["v13_sft"].read_text("utf-8").splitlines() if ln.strip()]
    v13_dpo = [json.loads(ln) for ln in paths["v13_dpo"].read_text("utf-8").splitlines() if ln.strip()]
    v14_sft = [json.loads(ln) for ln in (args.v14_delta_dir / "v14_delta_sft_train.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v14_val = [json.loads(ln) for ln in (args.v14_delta_dir / "v14_delta_sft_val.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v14_dpo = [json.loads(ln) for ln in (args.v14_delta_dir / "v14_delta_dpo_pairs.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v15_sft = [json.loads(ln) for ln in paths["v15_sft"].read_text("utf-8").splitlines() if ln.strip()]
    v15_val = [json.loads(ln) for ln in paths["v15_val"].read_text("utf-8").splitlines() if ln.strip()]
    v15_dpo = [json.loads(ln) for ln in paths["v15_dpo"].read_text("utf-8").splitlines() if ln.strip()]
    v14_boost_sft, v14_boost_dpo = build_targeted_contrastive_boost(rng)
    r2_boost_sft, r2_boost_dpo = build_v15_r2_precision_boost(rng, banned_spans, banned_ngrams)
    keep_mirror_sft, keep_mirror_dpo = make_clean_keep_mirrors(v15_sft, rng, max_count=2000)

    # Gate 0 assertions: zero eval leakage & crisp punctuation
    for tag, dataset in (("v15_sft", v15_sft), ("r2_boost", r2_boost_sft)):
        leaked = sum(
            1 for r in dataset
            if violates_heldout_leakage(r["input"], banned_spans, banned_ngrams)
            or violates_heldout_leakage(r["output"], banned_spans, banned_ngrams)
        )
        assert leaked == 0, f"Gate 0 FAIL: {tag} has {leaked} held-out leakage rows!"

    v13_non_unified = [r for r in v13_sft if not str(r.get("instruction", "")).startswith("Polish this speech recognition")]
    v13_unified = [r for r in v13_sft if str(r.get("instruction", "")).startswith("Polish this speech recognition")]
    v13_cancel = [r for r in v13_unified if str(r.get("output", "")).strip() == "CANCEL"]
    v13_replace = [r for r in v13_unified if str(r.get("output", "")).strip().startswith("REPLACE:")]

    assert len(v13_non_unified) >= 500 and len(v13_cancel) >= 20 and len(v14_sft) >= 1000 and len(v15_sft) >= 2000

    # Balanced canonical multi-task replay + 1:1 KEEP balance + 8x CANCEL replay + precision boost!
    sft_raw = (
        v13_non_unified
        + v13_unified
        + (v13_cancel * 8)
        + (v13_replace * 2)
        + v14_sft
        + (v14_boost_sft * 2)
        + v15_sft
        + keep_mirror_sft
        + (r2_boost_sft * 4)
    )
    val_inputs = {r["input"] for r in v14_val} | {r["input"] for r in v15_val}
    sft_rows = [harmonize_unified_instruction(r, rng) for r in sft_raw if r["input"] not in val_inputs]
    rng.shuffle(sft_rows)

    # Strictly structured 1000-pair DPO pool (50% edit/cancel vs 50% KEEP, guaranteed quotas!)
    cancel_dpo: List[Dict[str, Any]] = [
        {
            "instruction": VOICE_UNIFIED_POLISH_V15_INSTRUCTION,
            "input": r["input"],
            "chosen": "CANCEL",
            "rejected": "KEEP",
            "neg_kind": "missed_cancel",
        }
        for r in v13_cancel
    ]
    rng.shuffle(cancel_dpo)

    v15_dpo_clean = [d for d in v15_dpo if d["input"] not in val_inputs]
    legacy_dpo = [
        harmonize_unified_instruction(d, rng)
        for d in (v14_dpo + v14_boost_dpo + v13_dpo)
        if d["input"] not in val_inputs
    ]

    r2_syn_keep = [d for d in r2_boost_dpo if d["neg_kind"] == "synonym_over_rewrite"]
    r2_swallow_edit = [d for d in r2_boost_dpo if d["neg_kind"] != "synonym_over_rewrite"]
    v15_edit = [d for d in v15_dpo_clean if not str(d.get("chosen", "")).strip().startswith("KEEP")]
    v15_keep = [d for d in v15_dpo_clean if str(d.get("chosen", "")).strip().startswith("KEEP")]
    leg_edit = [d for d in legacy_dpo if not str(d.get("chosen", "")).strip().startswith("KEEP")]
    leg_keep = [d for d in legacy_dpo if str(d.get("chosen", "")).strip().startswith("KEEP")]
    for lst in (r2_syn_keep, r2_swallow_edit, v15_edit, v15_keep, leg_edit, leg_keep, keep_mirror_dpo):
        rng.shuffle(lst)

    n_total_dpo = args.dpo_steps * 4  # 1000 pairs
    # 500 edit/cancel pairs: 40 cancel + 150 r2 swallowed/anti-del + 190 v15 open/anti-del + 120 legacy
    dpo_edit_pool = (
        cancel_dpo[:40]
        + r2_swallow_edit[:150]
        + v15_edit[:190]
        + leg_edit[:120]
    )
    # 500 KEEP pairs: 120 anti-synonym + 160 v15 over-correction KEEP + 120 legacy KEEP + 100 verbose mirror KEEP
    dpo_keep_pool = (
        (r2_syn_keep * 2)[:120]
        + v15_keep[:160]
        + leg_keep[:120]
        + keep_mirror_dpo[:100]
    )
    dpo_rows = (dpo_edit_pool + dpo_keep_pool)[:n_total_dpo]
    rng.shuffle(dpo_rows)

    n_keep_sft = sum(1 for r in sft_rows if str(r.get("output", "")).strip() == "KEEP")
    print(
        f"[Gate 0 PASS] v15_r2 sft={len(sft_rows)} (keep_rows={n_keep_sft}, cancel={len(v13_cancel)}x9, "
        f"v15_clean={len(v15_sft)}, keep_mirror={len(keep_mirror_sft)}, r2_boost={len(r2_boost_sft)}x4) | "
        f"dpo={len(dpo_rows)} kinds={dict(Counter(r.get('neg_kind', 'unk') for r in dpo_rows))}",
        flush=True,
    )

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, snap, _ = load_bit_exact_mlx_4bit_student(args.mlx_base_repo, device, model_dtype=amp_dtype)
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=False)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>") or tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    attached = attach_quant_parity_lora(model, rank=args.rank, alpha=args.alpha, group_size=64, already_quantized=True)
    assert attached == 112
    load_warm_start_lora(model, args.warm_start_lora, device)

    sft_enc = [
        item for r in sft_rows
        if (item := tokenize_sft_example(tok, build_qwen3_chatml(r["input"], r["instruction"]), r["output"], eos_id, max_len=args.max_seq_len)) is not None
    ]
    v15_val_enc = [
        item for r in v15_val[:160]
        if (item := tokenize_sft_example(tok, build_qwen3_chatml(r["input"], r["instruction"]), r["output"], eos_id, max_len=args.max_seq_len)) is not None
    ]
    v14_val_enc = [
        item for r in v14_val[:120]
        if (item := tokenize_sft_example(tok, build_qwen3_chatml(r["input"], VOICE_UNIFIED_POLISH_V15_INSTRUCTION), r["output"], eos_id, max_len=args.max_seq_len)) is not None
    ]

    def collate_padded(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mx_l = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), mx_l), pad_id, dtype=torch.long, device=device)
        lbs = torch.full((len(batch), mx_l), -100, dtype=torch.long, device=device)
        att = torch.zeros((len(batch), mx_l), dtype=torch.long, device=device)
        for bi, (inp, lab) in enumerate(batch):
            n = len(inp)
            ids[bi, :n] = torch.tensor(inp, dtype=torch.long, device=device)
            lbs[bi, :n] = torch.tensor(lab, dtype=torch.long, device=device)
            att[bi, :n] = 1
        return ids, lbs, att

    def eval_nll(enc: List[Tuple[List[int], List[int]]]) -> float:
        model.eval()
        losses: List[float] = []
        with torch.no_grad():
            for i in range(0, len(enc), 8):
                ids, lbs, att = collate_padded(enc[i : i + 8])
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(input_ids=ids, attention_mask=att)
                    ls = F.cross_entropy(
                        out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)),
                        lbs[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                if torch.isfinite(ls):
                    losses.append(float(ls.item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    base_v15_val = eval_nll(v15_val_enc)
    base_v14_val = eval_nll(v14_val_enc)
    print(f"[Baseline golden v14 Val NLL] v15_open={base_v15_val:.4f} | v14_contrastive={base_v14_val:.4f}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr_sft, weight_decay=0.01)
    sft_sorted = sorted(sft_enc, key=lambda x: len(x[0]))
    microbatches = [sft_sorted[j : j + args.batch_size] for j in range(0, len(sft_sorted), args.batch_size)]
    rng.shuffle(microbatches)
    total_sft_steps = min(args.max_sft_steps, max(1, len(microbatches) // args.grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_sft_steps, eta_min=args.lr_sft * 0.08)

    model.train()
    opt.zero_grad()
    opt_step = 0
    acc_loss = 0.0
    t0 = time.perf_counter()
    for mb_idx, batch in enumerate(microbatches):
        if opt_step >= total_sft_steps:
            break
        ids, lbs, att = collate_padded(batch)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(input_ids=ids, attention_mask=att)
            loss = F.cross_entropy(
                out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)),
                lbs[:, 1:].reshape(-1),
                ignore_index=-100,
            ) / args.grad_accum
        loss.backward()
        acc_loss += float(loss.item())
        if (mb_idx + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            opt_step += 1
            if opt_step % 25 == 0 or opt_step <= 5 or opt_step == total_sft_steps:
                print(
                    f"[v15_r2 SFT {opt_step}/{total_sft_steps}] loss={acc_loss:.4f} lr={sched.get_last_lr()[0]:.2e} "
                    f"elapsed={(time.perf_counter()-t0)/60:.1f}m",
                    flush=True,
                )
                write_progress("v15_r2_sft", opt_step, total_sft_steps, acc_loss)
            acc_loss = 0.0

    sft_v15_val = eval_nll(v15_val_enc)
    sft_v14_val = eval_nll(v14_val_enc)
    sft_dir = args.out_dir / "sft"
    sft_st, _ = export_clean_lora_safetensors(model, sft_dir, rank=args.rank, alpha=args.alpha)
    stamp_v15_config(sft_dir, {
        "v15_val_nll": round(sft_v15_val, 5),
        "base_v15_val_nll": round(base_v15_val, 5),
        "v14_val_nll": round(sft_v14_val, 5),
        "base_v14_val_nll": round(base_v14_val, 5),
    })
    print(
        f"[v15_r2 SFT Saved] v15_val={sft_v15_val:.4f} ({sft_v15_val-base_v15_val:+.4f}) | "
        f"v14_val={sft_v14_val:.4f} ({sft_v14_val-base_v14_val:+.4f}) -> {sft_st}",
        flush=True,
    )

    # Stage 2: 50/50 Balanced Anti-Synonym, Anti-Deletion & Swallowed-Syllable DPO
    dpo_enc: List[Tuple[Tuple[List[int], List[int]], Tuple[List[int], List[int]], float]] = []
    for r in dpo_rows:
        p = build_qwen3_chatml(r["input"], r["instruction"])
        c = tokenize_sft_example(tok, p, r["chosen"], eos_id, max_len=args.max_seq_len)
        j = tokenize_sft_example(tok, p, r["rejected"], eos_id, max_len=args.max_seq_len)
        if c is not None and j is not None:
            dpo_enc.append((c, j, float(V15_DPO_WEIGHTS.get(r.get("neg_kind", ""), 2.0))))
    dpo_enc = dpo_enc[: args.dpo_steps * 4]
    print(f"[v15_r2 DPO] Precomputing frozen SFT reference logps for {len(dpo_enc)} pairs...", flush=True)

    model.eval()
    ref_lps: List[Tuple[float, float]] = []
    with torch.no_grad():
        for i in range(0, len(dpo_enc), 4):
            sl = dpo_enc[i : i + 4]
            c_ids, c_lbs, c_att = collate_padded([x[0] for x in sl])
            r_ids, r_lbs, r_att = collate_padded([x[1] for x in sl])
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                c_lp = compute_response_logp(model(input_ids=c_ids, attention_mask=c_att).logits, c_lbs)
                r_lp = compute_response_logp(model(input_ids=r_ids, attention_mask=r_att).logits, r_lbs)
            ref_lps.extend(zip(c_lp.tolist(), r_lp.tolist()))

    n_dpo = max(1, len(dpo_enc) // 4)
    opt_dpo = torch.optim.AdamW(trainable, lr=args.lr_dpo, weight_decay=0.01)
    sched_dpo = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dpo, T_max=n_dpo, eta_min=args.lr_dpo * 0.05)
    model.train()
    opt_dpo.zero_grad()
    t_dpo0 = time.perf_counter()
    dpo_step = 0
    for i in range(0, len(dpo_enc), 4):
        sl = dpo_enc[i : i + 4]
        rl = ref_lps[i : i + 4]
        c_ids, c_lbs, c_att = collate_padded([x[0] for x in sl])
        r_ids, r_lbs, r_att = collate_padded([x[1] for x in sl])
        w_t = torch.tensor([x[2] for x in sl], dtype=torch.float32, device=device)
        ref_c = torch.tensor([x[0] for x in rl], dtype=torch.float32, device=device)
        ref_r = torch.tensor([x[1] for x in rl], dtype=torch.float32, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            pol_c = compute_response_logp(model(input_ids=c_ids, attention_mask=c_att).logits, c_lbs)
            pol_r = compute_response_logp(model(input_ids=r_ids, attention_mask=r_att).logits, r_lbs)
            loss = compute_weighted_dpo_loss(
                pol_c, pol_r, ref_c, ref_r, w_t, beta=0.15, sft_nll_bonus=0.15,
                chosen_tok_counts=(c_lbs[:, 1:] != -100).sum(dim=-1).float(),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_dpo.step()
        sched_dpo.step()
        opt_dpo.zero_grad()
        dpo_step += 1
        if dpo_step % 25 == 0 or dpo_step <= 5 or dpo_step == n_dpo:
            print(
                f"[v15_r2 DPO {dpo_step}/{n_dpo}] loss={float(loss.item()):.4f} elapsed={(time.perf_counter()-t_dpo0)/60:.1f}m",
                flush=True,
            )
            write_progress("v15_r2_dpo", dpo_step, n_dpo, float(loss.item()))

    dpo_dir = args.out_dir / "dpo"
    dpo_st, n_t = export_clean_lora_safetensors(model, dpo_dir, rank=args.rank, alpha=args.alpha)
    stamp_v15_config(dpo_dir)
    for w, tag in ((0.20, "soup_20"), (0.35, "soup_35"), (0.50, "soup_50")):
        sd_dir = args.out_dir / tag
        build_lora_soup(sft_st, dpo_st, sd_dir, dpo_weight=w, rank=args.rank, alpha=args.alpha)
        stamp_v15_config(sd_dir, {"soup_dpo_weight": w})
    print(f"[v15_r2 COMPLETE] Exported {n_t} tensors across sft/dpo/soup_20/soup_35/soup_50 -> {args.out_dir}", flush=True)

    # Gate 4.1: Immediately persist all exported candidates off-VM to HuggingFace Hub!
    if args.hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        for tag in ("sft", "dpo", "soup_20", "soup_35", "soup_50"):
            cdir = args.out_dir / tag
            for fname in ("rewrite_lora.safetensors", "rewrite_lora_config.json"):
                fp = cdir / fname
                if fp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"rewrite/qwen3_17b_rewrite_r16_v15_r2_candidates/{tag}/{fname}",
                        repo_id=args.hf_repo,
                        repo_type="model",
                    )
        print(f"[HF Backup COMPLETE] Uploaded all 5 v15_r2 candidate checkpoints to {args.hf_repo}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

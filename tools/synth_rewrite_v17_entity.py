#!/usr/bin/env python3
"""
Chime `clade:RFC-119`: Synthetic SFT & Contrastive DPO Corpus Generator for `Rewrite-LoRA v17`.

Trains generalized linguistic discipline (NEVER memorizing eval strings):
  1. Strict `[CTX]` anti-distractor resistance: ignore phonetically/semantically unrelated `[CTX]`
     terms (GPU models, protocols, CJK proper nouns) even when they share a first letter or domain.
  2. English code-switch & acronym fidelity: never translate mixed-language English verbs/nouns
     (`run`, `check`, `deploy`, `merge`, `review`, `debug`, `social`, `post`, `doc`, `ready`) into
     Chinese or drop letters from spaced acronyms (`I P A`, `A P I`, `S D K`, `G P U`).
  3. High-precision phonetic `[CTX]` recall with canonical casing: when `[CTX]` genuinely contains
     a phonetically close proper noun matching a garbled ASR span, replace cleanly and preserve
     canonical casing (never downgrading `PascalCase`/`CamelCase` to lowercase).
  4. Synergy with `v16` universal Chinese spoken-number ITN (ordinals, quantities, idioms).

Zero train/eval leakage: programmatically enforces strict exclusion of every string in
`benchmarks/voice_entity_fidelity_eval.json`, `benchmarks/voice_numeric_itn_open_domain.json`,
`benchmarks/voice_homophone_open_domain.json`, and all legacy v13/v14/v15 Gate-5 probes.
"""

from __future__ import annotations

import json
import pathlib
import random
import re
from typing import Any, Dict, List, Set, Tuple

from batch_label_v13_claude_haiku import format_v13_input
from gpu_synth_rewrite_v15 import violates_heldout_leakage
from synth_rewrite_v16_numeric import (
    VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
    load_v16_heldout_guard,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ENTITY_BENCH_PATH = REPO_ROOT / "benchmarks" / "voice_entity_fidelity_eval.json"

# ============================================================================
# Disjoint training-only pools (STRICTLY disjoint from eval benchmark terms!)
# ============================================================================

# (garbled_asr, canonical_target, distractors)
TRAIN_EN_PHONETIC_PAIRS: List[Tuple[str, str, List[str]]] = [
    ("TansorFlow", "TensorFlow", ["T4", "Terraform", "Tailwind"]),
    ("Kubernates", "Kubernetes", ["Kafka", "Kibana", "Kotlin"]),
    ("Postgress", "PostgreSQL", ["Postmark", "Postman", "Podman"]),
    ("Gravana", "Grafana", ["GraphQL", "Gradle", "Groovy"]),
    ("Promethus", "Prometheus", ["Protobuf", "Prisma", "Prost"]),
    ("Cloudfare", "Cloudflare", ["ClickHouse", "Clang", "Clojure"]),
    ("SwiftyUI", "SwiftUI", ["Svelte", "SWC", "Swagger"]),
    ("TypeScrip", "TypeScript", ["Tailwind", "Traefik", "Trino"]),
    ("Playrite", "Playwright", ["Plotly", "Polars", "Pulumi"]),
    ("Terafom", "Terraform", ["TensorRT", "Temporal", "Tauri"]),
    ("Doker", "Docker", ["DuckDB", "Django", "Dagger"]),
    ("Kafuka", "Kafka", ["Kani", "K9s", "Kotlin"]),
    ("Nginix", "Nginx", ["NumPy", "NixOS", "Neo4j"]),
    ("Anthropek", "Anthropic", ["Ansible", "Angular", "Apache"]),
    ("DepSeek", "DeepSeek", ["DeepSpeed", "Debian", "Datadog"]),
    ("Mistrall", "Mistral", ["Milvus", "MinIO", "Mypy"]),
    ("Olamar", "Ollama", ["Okta", "OpenCV", "OpenSSL"]),
    ("SefTensors", "SafeTensors", ["SambaNova", "Sentry", "Serde"]),
    ("HagingFace", "HuggingFace", ["HAProxy", "Haskell", "Helm"]),
    ("Supabaze", "Supabase", ["Svelte", "Swift", "Spark"]),
    ("Tailscalee", "Tailscale", ["Tailwind", "Tantivy", "Tauri"]),
    ("Wiregard", "WireGuard", ["Webpack", "Weaviate", "Wireshark"]),
    ("Valkei", "Valkey", ["Valgrind", "Vagrant", "Vercel"]),
    ("Qdran", "Qdrant", ["QEMU", "Quarkus", "Qwik"]),
    ("Rayonx", "Rayon", ["Redis", "React", "RabbitMQ"]),
    ("Tokiyo", "Tokio", ["TOML", "Tonic", "Trivy"]),
    ("Axumm", "Axum", ["AWS", "Avro", "Astro"]),
    ("Serdee", "Serde", ["Sentry", "SQLite", "Svelte"]),
    ("Cargon", "Cargo", ["Caddy", "Cassandra", "Cairo"]),
    ("Ghosty", "Ghostty", ["Golang", "GraphQL", "Gradle"]),
    ("Neovin", "Neovim", ["Netty", "Next.js", "Nginx"]),
    ("Tipist", "Typst", ["TypeScript", "Traefik", "Tornado"]),
    ("Excalidrow", "Excalidraw", ["Elasticsearch", "Electron", "Envoy"]),
    ("DukDB", "DuckDB", ["Docker", "DynamoDB", "Drizzle"]),
    ("ClikHouse", "ClickHouse", ["Cloudflare", "Clang", "Clojure"]),
    ("SGLan", "SGLang", ["SQLite", "SAML", "SIMD"]),
    ("FlashAten", "FlashAttention", ["Flask", "Flannel", "FlatBuffers"]),
    ("Tritonn", "Triton", ["Trino", "Trivy", "Trio"]),
    ("WasmTim", "Wasmtime", ["Webpack", "WebRTC", "WebGPU"]),
    ("Mermad", "Mermaid", ["Memcached", "Meson", "Metrics"]),
    ("Pulumee", "Pulumi", ["Pulsar", "Puppet", "PyPI"]),
    ("Soneet", "Sonnet", ["Solana", "SOPS", "Sentry"]),
    ("Opuss", "Opus", ["OpenAPI", "OpenGL", "OpenCV"]),
    ("Gema", "Gemma", ["GitLab", "Grafana", "Gradle"]),
    ("Wisper", "Whisper", ["WireGuard", "Webpack", "Winit"]),
    ("Fivicon", "WebGPU", ["WebGL", "Webpack", "WebRTC"]),
    ("Flinkk", "Flink", ["Flask", "Flutter", "Flannel"]),
    ("Svelta", "Svelte", ["Swift", "Swagger", "SWC"]),
    ("Biomme", "Biome", ["Bincode", "BigQuery", "Blender"]),
    ("Vitesst", "Vitest", ["Vite", "Vitess", "Viper"]),
    ("Zustan", "Zustand", ["Zig", "Zola", "Zipkin"]),
    ("TanStak", "TanStack", ["Tantivy", "Tailwind", "Tauri"]),
    ("Drizel", "Drizzle", ["Drone", "Druid", "Docker"]),
    ("Prizma", "Prisma", ["Prometheus", "Protobuf", "Prettier"]),
    ("HonoJS", "Hono", ["Helm", "Hugo", "Hyper"]),
    ("FastAP", "FastAPI", ["Fastly", "Fargate", "FAISS"]),
    ("Pydantik", "Pydantic", ["Pytest", "PyPI", "PySpark"]),
    ("Polers", "Polars", ["Podman", "PostCSS", "Postman"]),
    ("LibSQ", "LibSQL", ["Linux", "Litestar", "LiteLLM"]),
    ("Datadogg", "Datadog", ["Dagster", "Dafny", "Darwin"]),
]

# Cross-lingual Mandarin transliteration -> English entity (disjoint from eval!)
TRAIN_CJK_TO_EN_PAIRS: List[Tuple[str, str, List[str]]] = [
    ("派森", "Python", ["PyPI", "Pandas"]),
    ("道克", "Docker", ["DuckDB", "Django"]),
    ("卡夫卡", "Kafka", ["Kani", "Kotlin"]),
    ("瑞迪斯", "Redis", ["Redux", "Redb"]),
    ("拉斯特", "Rust", ["Rayon", "React"]),
    ("斯威夫特", "Swift", ["Svelte", "Swagger"]),
    ("普罗米修斯", "Prometheus", ["Protobuf", "Prisma"]),
    ("特拉福姆", "Terraform", ["TensorRT", "Tauri"]),
    ("格拉法纳", "Grafana", ["GraphQL", "Gradle"]),
    ("阿帕奇", "Apache", ["AppKit", "Apollo"]),
    ("泰尔温德", "Tailwind", ["Tailscale", "Tantivy"]),
    ("维特", "Vite", ["Vitest", "Viper"]),
    ("安卓", "Android", ["Ansible", "Angular"]),
    ("林纳克斯", "Linux", ["LibSQL", "LiteLLM"]),
]

# CJK domain homophone pairs (strictly disjoint from eval benchmark!)
TRAIN_CJK_ENTITY_PAIRS: List[Tuple[str, str, List[str]]] = [
    ("密等性", "幂等性", ["异步", "并发"]),
    ("背压空置", "背压控制", ["限流", "熔断"]),
    ("溶断降级", "熔断降级", ["灰度", "压测"]),
    ("回度发布", "灰度发布", ["回滚", "蓝绿"]),
    ("内存斜漏", "内存泄漏", ["死锁", "栈溢出"]),
    ("链鹿追踪", "链路追踪", ["火焰图", "埋点"]),
    ("火眼图", "火焰图", ["采样", "剖析"]),
    ("借用简查器", "借用检查器", ["生命周期", "所有权"]),
    ("双数组子典树", "双数组字典树", ["前缀树", "哈希表"]),
    ("余玄退火", "余弦退火", ["学习率", "预热"]),
    ("知室蒸馏", "知识蒸馏", ["量化", "剪枝"]),
    ("头机解码", "投机解码", ["草稿模型", "束搜索"]),
    ("间值缓存", "键值缓存", ["前缀缓存", "分页"]),
    ("旋砖位置编码", "旋转位置编码", ["注意力", "掩码"]),
    ("予写式日志", "预写式日志", ["快照", "事务"]),
    ("块照隔离", "快照隔离", ["锁竞争", "并发"]),
    ("无所队列", "无锁队列", ["原子操作", "自旋锁"]),
    ("星楷", "行楷", ["隶书", "篆书"]),
    ("欧凯", "欧楷", ["柳体", "赵体"]),
    ("赵涕", "赵体", ["楷书", "行书"]),
    ("隶叔", "隶书", ["篆书", "草书"]),
    ("碑贴", "碑帖", ["拓片", "临摹"]),
    ("中锋运比", "中锋运笔", ["提按", "顿挫"]),
    ("偏旁不守", "偏旁部首", ["间架", "笔顺"]),
    ("端测推理", "端侧推理", ["云端", "模型"]),
    ("通一内存", "统一内存", ["显存", "带宽"]),
    ("低质适配", "低秩适配", ["全量", "微调"]),
    ("四必特量化", "四比特量化", ["八比特", "精度"]),
    ("词表才剪", "词表裁剪", ["分词", "嵌入"]),
    ("数搜索", "束搜索", ["贪心", "采样"]),
    ("网革解码", "网格解码", ["前缀", "词典"]),
    ("所有拳模型", "所有权模型", ["借用", "并发"]),
    ("异部运行时", "异步运行时", ["线程", "协程"]),
    ("微延迟", "尾延迟", ["吞吐", "抖动"]),
    ("冷起动", "冷启动", ["热加载", "预热"]),
    ("热更心", "热更新", ["回滚", "发布"]),
    ("现流器", "限流器", ["熔断", "降级"]),
    ("可观侧性", "可观测性", ["日志", "指标"]),
    ("思锁检测", "死锁检测", ["竞态", "内存"]),
    ("反向带理", "反向代理", ["网关", "路由"]),
    ("付载均衡", "负载均衡", ["容灾", "集群"]),
    ("服雾网格", "服务网格", ["边车", "流量"]),
    ("响量数据库", "向量数据库", ["索引", "检索"]),
    ("金斯雀发布", "金丝雀发布", ["蓝绿", "灰度"]),
    ("柳涕", "柳体", ["欧楷", "赵体"]),
    ("篆叔", "篆书", ["隶书", "楷书"]),
    ("临魔", "临摹", ["碑帖", "拓片"]),
    ("提案", "提按", ["顿挫", "运笔"]),
    ("飞百", "飞白", ["枯笔", "浓墨"]),
]

# Mixed-language English words that MUST NEVER be translated to Chinese or corrupted by `[CTX]`.
# (word, wrong_translation_or_corrupt, distractors, templates)
TRAIN_EN_PRESERVE_ITEMS: List[Tuple[str, str, List[str], List[str]]] = [
    ("test", "测试", ["TensorRT", "Tauri", "Terraform"], [
        "等会儿在本地先test一遍这套流程。",
        "这个脚本还没test过边界条件。",
        "先把核心路径test通了再说。",
    ]),
    ("build", "构建", ["Bun", "Bazel", "Biome"], [
        "我重新build了一下macOS的包。",
        "这次CI的build速度明显快了不少。",
        "本地build失败大概率是缓存过期了。",
    ]),
    ("push", "推送", ["Pulumi", "Pulsar", "Puppet"], [
        "改完之后直接push到远端分支就行。",
        "刚才忘了把tag也一起push上去了。",
        "确认没问题再push，别污染主干。",
    ]),
    ("pull", "拉取", ["Pulumi", "Polars", "Podman"], [
        "开始前先pull一下最新的main分支。",
        "我刚pull下来就看到这个冲突了。",
        "记得定期pull上游的修复提交。",
    ]),
    ("fix", "修复", ["Figma", "Flink", "Flume"], [
        "这个小bug五分钟就能fix掉。",
        "先出个临时fix把线上止血再说。",
        "他们昨天已经fix了那个内存泄漏。",
    ]),
    ("sync", "同步", ["SQLite", "Svelte", "Swagger"], [
        "两边数据还没完全sync过来。",
        "后台每小时会自动sync一次配置。",
        "我们明天拉个会sync一下各自进度。",
    ]),
    ("cache", "缓存", ["Caddy", "Cargo", "Cassandra"], [
        "清空一下本地cache再重新加载试试。",
        "命中cache的话延迟能降到十毫秒以内。",
        "这部分热数据可以全放内存cache里。",
    ]),
    ("bench", "基准测试", ["BentoML", "Bazel", "Biome"], [
        "跑完bench之后把p99延迟贴群里。",
        "这组bench数据看着比上个版本稳多了。",
        "我们单独写个bench测测吞吐量。",
    ]),
    ("log", "日志", ["Loki", "LLVM", "Lua"], [
        "翻一下worker的log看看哪里超时了。",
        "把关键路径的log级别调成info。",
        "这条log把报错堆栈打得很清楚。",
    ]),
    ("mock", "模拟", ["Modal", "MongoDB", "Mojo"], [
        "单测里直接mock掉网络请求就行了。",
        "这里不用连真实数据库，用mock更稳定。",
        "写完mock数据之后回归测试快了很多。",
    ]),
    ("patch", "补丁", ["Parquet", "Packer", "Pandas"], [
        "我先打个最小patch验证一下思路。",
        "这个patch只改了三行核心逻辑。",
        "把刚才的patch直接合进这个分支吧。",
    ]),
    ("profile", "剖析", ["Protobuf", "Prisma", "Prometheus"], [
        "用Instruments先profile一下热点函数。",
        "不profile直接猜瓶颈很容易优化错方向。",
        "刚才profile发现八成时间花在序列化上。",
    ]),
    ("ship", "发布", ["Shadcn", "Shell", "Svelte"], [
        "这一版质量够稳了，今天可以直接ship。",
        "先把核心体验打磨好再ship给用户。",
        "我们每周争取稳定ship一个小版本。",
    ]),
    ("clean", "清理", ["ClickHouse", "Clojure", "Clang"], [
        "这个实现比之前那套clean太多了。",
        "先把历史遗留代码clean一下再加新功能。",
        "保持接口边界clean后续维护成本才低。",
    ]),
    ("native", "原生", ["NATS", "Nginx", "Neovim"], [
        "我们在macOS上全部走native Metal渲染。",
        "比起套壳方案，native应用的手感好得多。",
        "这个能力用native Rust写延迟最低。",
    ]),
    ("local", "本地", ["Loki", "LoRA", "LLVM"], [
        "所有用户数据都留在local数据库里。",
        "在local跑通全套测试再提交代码。",
        "这款工具主打的就是纯local零云端依赖。",
    ]),
    ("tag", "标签", ["Tailwind", "Tauri", "Tantivy"], [
        "记得打个新tag再触发构建流程。",
        "每个文档最好都挂上规范的tag。",
        "旧的tag千万不要覆盖重写。",
    ]),
    ("diff", "差异", ["Diffusers", "Diesel", "Django"], [
        "提交前先看一遍完整的git diff。",
        "这两版输出的diff只有标点略有不同。",
        "把改动控制在最小diff方便审查。",
    ]),
    ("lint", "检查", ["Linux", "Linkerd", "LiteLLM"], [
        "本地先跑完fmt和lint再提PR。",
        "这个lint规则帮我们拦住不少低级错误。",
        "开启严格lint之后代码风格统一多了。",
    ]),
    ("format", "格式化", ["FastAPI", "Flux", "Flink"], [
        "保存文件时编辑器会自动format代码。",
        "先统一format一遍再看真正的功能改动。",
        "这两段JSON的format完全一致。",
    ]),
]

# Spaced acronyms that MUST combine cleanly without dropping any letter!
TRAIN_SPACED_ACRONYMS: List[Tuple[str, str, str]] = [
    ("G P U", "GPU", "GP"),
    ("C P U", "CPU", "CP"),
    ("S Q L", "SQL", "SQ"),
    ("U R L", "URL", "UR"),
    ("D N S", "DNS", "DN"),
    ("T C P", "TCP", "TC"),
    ("U D P", "UDP", "UD"),
    ("T L S", "TLS", "TL"),
    ("S S H", "SSH", "SS"),
    ("V P N", "VPN", "VP"),
    ("J W T", "JWT", "JW"),
    ("A S T", "AST", "AS"),
    ("F F I", "FFI", "FF"),
    ("A B I", "ABI", "AB"),
    ("V A D", "VAD", "VA"),
    ("T T S", "TTS", "TT"),
    ("A S R", "ASR", "AS"),
    ("I T N", "ITN", "IT"),
    ("O O V", "OOV", "OO"),
    ("W E R", "WER", "WE"),
    ("C E R", "CER", "CE"),
    ("R P C", "RPC", "RP"),
    ("O R M", "ORM", "OR"),
    ("C D N", "CDN", "CD"),
    ("S S R", "SSR", "SS"),
    ("P W A", "PWA", "PW"),
    ("D O M", "DOM", "DO"),
    ("C S S", "CSS", "CS"),
    ("S V G", "SVG", "SV"),
    ("P D F", "PDF", "PD"),
    ("T S V", "TSV", "TS"),
    ("C S V", "CSV", "CS"),
    ("X M L", "XML", "XM"),
    ("C L I", "CLI", "CL"),
    ("G U I", "GUI", "GU"),
    ("T U I", "TUI", "TU"),
    ("I M E", "IME", "IM"),
    ("N P U", "NPU", "NP"),
    ("T P U", "TPU", "TP"),
    ("I A M", "IAM", "IA"),
    ("V P C", "VPC", "VP"),
    ("E K S", "EKS", "EK"),
    ("E C S", "ECS", "EC"),
    ("S Q S", "SQS", "SQ"),
    ("S N S", "SNS", "SN"),
]

# Unrelated distractor-only pools for hard anti-hijack negative examples
HARD_DISTRACTOR_GROUPS: List[List[str]] = [
    ["H200", "B200", "L40S", "T4", "TPU"],
    ["Docker", "Kubernetes", "Helm", "Istio", "Envoy"],
    ["Redis", "Kafka", "Pulsar", "NATS", "ClickHouse"],
    ["SwiftUI", "AppKit", "UIKit", "CoreML", "Xcode"],
    ["TensorRT", "ONNX", "Triton", "CUTLASS", "NCCL"],
    ["GraphQL", "Protobuf", "FlatBuffers", "Parquet", "Arrow"],
    ["Terraform", "Ansible", "Cloudflare", "Datadog", "Sentry"],
    ["行楷", "欧楷", "赵体", "隶书", "碑帖"],
    ["幂等性", "背压控制", "熔断降级", "火焰图", "链路追踪"],
]

# Sentences with lookalike prefixes or unfamiliar OOVs that MUST NOT be hijacked by `[CTX]`.
ANTI_HIJACK_SENTENCES: List[Tuple[str, List[str], str]] = [
    # (draft, distractor_ctx, bad_hijack_output)
    ("模型推理层准备切换到Nova三点五。", ["NATS", "Nginx", "NVMe"], "模型推理层准备切换到NATS三点五。"),
    ("客户端用的是Bolt二点零的协议。", ["B200", "Bun", "Biome"], "客户端用的是B200二点零的协议。"),
    ("这块业务后端接了Kora五点零。", ["Kafka", "K8s", "Kotlin"], "这块业务后端接了Kafka五点零。"),
    ("我们测试了一下Luma二点零的视频生成。", ["L40S", "LLVM", "Linux"], "我们测试了一下L40S二点零的视频生成。"),
    ("这个前端组件库叫Pico一点零。", ["Pulumi", "Prisma", "PyPI"], "这个前端组件库叫Pulumi一点零。"),
    ("音频处理模块用到了Sona四点零。", ["Sonnet", "Solana", "SOPS"], "音频处理模块用到了Sonnet四点零。"),
    ("新来的同学负责维护Miro里的流程图。", ["Milvus", "MinIO", "Mistral"], "新来的同学负责维护Milvus里的流程图。"),
    ("昨天把Velo的路由表重新梳理了一遍。", ["Vercel", "Valkey", "Vite"], "昨天把Vercel的路由表重新梳理了一遍。"),
    ("这套内部工具叫Taro，用起来挺轻便的。", ["Tauri", "Terraform", "Tailwind"], "这套内部工具叫Tauri，用起来挺轻便的。"),
    ("今天主要在看Coda里的项目排期表。", ["CoreML", "Caddy", "ClickHouse"], "今天主要在看CoreML里的项目排期表。"),
    ("他们团队用Linear管需求，用Loom录演示。", ["Linux", "LLVM", "Loki"], "他们团队用Linux管需求，用Loki录演示。"),
    ("这个配乐风格偏ambient，非常适合专注。", ["Ansible", "Angular", "Apache"], "这个配乐风格偏Ansible，非常适合专注。"),
    ("整体视觉设计走minimal路线就好。", ["Milvus", "MinIO", "Mistral"], "整体视觉设计走Milvus路线就好。"),
    ("界面交互尽量保持simple，不要堆太多按钮。", ["SIMD", "SQLite", "Svelte"], "界面交互尽量保持SIMD，不要堆太多按钮。"),
    ("接口返回结构太nested了，不好解析。", ["Next.js", "Nginx", "Neovim"], "接口返回结构太Next.js了，不好解析。"),
    ("这段逻辑写得非常compact，几乎没有冗余。", ["Compose", "CoreML", "ClickHouse"], "这段逻辑写得非常Compose，几乎没有冗余。"),
    ("今天中午和朋友去吃了顿火锅。", ["H200", "Docker", "Kubernetes", "Redis"], "今天中午和朋友去吃了顿Redis。"),
    ("周末打算带孩子去公园骑自行车。", ["SwiftUI", "PyTorch", "Kafka", "Grafana"], "周末打算带孩子去公园骑Kafka。"),
    ("天气预报说明天下午可能会下小雨。", ["TensorRT", "ONNX", "Cloudflare"], "天气预报说明天下午可能会下Cloudflare。"),
    ("这份方案的预算大概控制在十万元以内。", ["Rust", "Tokio", "Axum", "PostgreSQL"], "这份方案的预算大概控制在PostgreSQL以内。"),
    ("会议纪要我整理完发到大家邮箱里。", ["行楷", "欧楷", "碑帖", "火焰图"], "会议纪要我整理完发到大家碑帖里。"),
    ("大家先别着急动手，把边界条件想清楚。", ["幂等性", "背压控制", "熔断降级"], "大家先别着急动手，把熔断降级想清楚。"),
]

# Canonical casing preservation items: input already has proper capitalization, `[CTX]` has lowercase.
CASING_PRESERVE_ENTITIES: List[str] = [
    "TensorFlow", "Kubernetes", "PostgreSQL", "Cloudflare", "TypeScript",
    "Playwright", "ClickHouse", "SafeTensors", "HuggingFace", "DeepSeek",
    "SwiftUI", "FastAPI", "GraphQL", "OpenTelemetry", "Excalidraw",
    "WebAssembly", "JavaScript", "CoreML", "Neovim", "Ghostty",
    "Linear", "Notion", "Datadog", "Grafana", "Prometheus",
]

RECALL_TEMPLATES: List[str] = [
    "我们这套服务底层用的是{term}。",
    "刚才在本地测了一下{term}的性能表现。",
    "等会儿把{term}的配置升级到最新版本。",
    "排查半天发现问题是出在{term}这一层。",
    "新项目打算直接基于{term}来搭建架构。",
    "你顺手帮我查一下{term}的官方文档。",
    "这个模块接入{term}之后延迟降得很明显。",
    "线上集群已经全量切换到{term}了。",
]

ACRONYM_TEMPLATES: List[str] = [
    "通过{acr}把这批数据重新校验一遍。",
    "这里需要把{acr}的超时参数调大一点。",
    "排查日志发现是{acr}握手阶段报错了。",
    "这套工具原生支持{acr}和命令行调用。",
    "先把{acr}相关的依赖升级到最新稳定版。",
]

ORDINAL_SNIPPETS: List[Tuple[str, str]] = [
    ("第十二个", "第12个"),
    ("第十九个", "第19个"),
    ("第二十八个", "第28个"),
    ("第四十五个", "第45个"),
    ("第六十三个", "第63个"),
    ("第八十一个", "第81个"),
    ("第一百零二个", "第102个"),
]

QTY_SNIPPETS: List[Tuple[str, str]] = [
    ("两千四百步", "2400步"),
    ("三千二百条", "3200条"),
    ("一万五千字", "15000字"),
    ("四百八十毫秒", "480毫秒"),
    ("六千五百行", "6500行"),
]


def load_v17_heldout_guard(
    homophone_bench: pathlib.Path | None = None,
    numeric_bench: pathlib.Path | None = None,
    entity_bench: pathlib.Path | None = None,
) -> Tuple[Set[str], Set[str]]:
    """Combines v13..v16 held-out guard with all v17 `voice_entity_fidelity_eval.json` drafts."""
    hom_p = homophone_bench or (REPO_ROOT / "benchmarks" / "voice_homophone_open_domain.json")
    num_p = numeric_bench or (REPO_ROOT / "benchmarks" / "voice_numeric_itn_open_domain.json")
    ent_p = entity_bench or ENTITY_BENCH_PATH
    banned_spans, banned_ngrams = load_v16_heldout_guard(hom_p, num_p)
    banned_spans = set(banned_spans)
    banned_ngrams = set(banned_ngrams)
    if ent_p.is_file():
        data = json.loads(ent_p.read_text("utf-8"))
        for bucket in ("anti_hijack_cases", "preserve_cases", "recall_cases", "synergy_cases"):
            for c in data.get(bucket, []):
                draft = str(c["draft"]).strip()
                if draft:
                    banned_spans.add(draft)
                    if len(draft) >= 6:
                        banned_ngrams.add(draft)
    return banned_spans, banned_ngrams


def _is_leaked(text: str, banned_spans: Set[str], banned_ngrams: Set[str]) -> bool:
    t = text.strip()
    if t in banned_spans or violates_heldout_leakage(t, banned_spans, banned_ngrams):
        return True
    for h in banned_ngrams:
        if len(h) >= 8 and (h in t or t in h):
            return True
    return False


def synthesize_v17_entity_dataset(
    seed: int = 20261213,
    homophone_bench: pathlib.Path | None = None,
    numeric_bench: pathlib.Path | None = None,
    entity_bench: pathlib.Path | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Synthesizes `(sft_train, sft_val, dpo_pairs)` for `Rewrite-LoRA v17`."""
    rng = random.Random(seed)
    banned_spans, banned_ngrams = load_v17_heldout_guard(homophone_bench, numeric_bench, entity_bench)
    all_sft: List[Dict[str, Any]] = []
    all_dpo: List[Dict[str, Any]] = []
    seen_sft: Set[Tuple[str, str]] = set()
    seen_dpo: Set[Tuple[str, str, str]] = set()

    def add_sft(draft: str, ctx: List[str], output: str, kind: str) -> None:
        if _is_leaked(draft, banned_spans, banned_ngrams):
            return
        if output != "KEEP" and output.startswith("POLISH:"):
            body = output[len("POLISH:"):].strip()
            if _is_leaked(body, banned_spans, banned_ngrams):
                return
        inp = format_v13_input(draft, ctx)
        key = (inp, output)
        if key in seen_sft:
            return
        seen_sft.add(key)
        all_sft.append({
            "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
            "input": inp,
            "output": output,
            "v17_kind": kind,
        })

    def add_dpo(draft: str, ctx: List[str], chosen: str, rejected: str, neg_kind: str) -> None:
        if chosen == rejected or _is_leaked(draft, banned_spans, banned_ngrams):
            return
        inp = format_v13_input(draft, ctx)
        key = (inp, chosen, rejected)
        if key in seen_dpo:
            return
        seen_dpo.add(key)
        all_dpo.append({
            "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
            "input": inp,
            "chosen": chosen,
            "rejected": rejected,
            "neg_kind": neg_kind,
        })

    # 1. Anti-hijack hard negative examples (distractor `[CTX]` MUST be ignored -> `KEEP`).
    for draft, distractors, bad_hijack in ANTI_HIJACK_SENTENCES:
        ctx = list(distractors)
        rng.shuffle(ctx)
        add_sft(draft, ctx, "KEEP", "v17_anti_hijack_keep")
        add_dpo(draft, ctx, "KEEP", f"POLISH: {bad_hijack}", "ctx_distractor_hijack")
        # Also test with extra distractors mixed in
        extra_grp = rng.choice(HARD_DISTRACTOR_GROUPS)
        ctx2 = list(dict.fromkeys(ctx + rng.sample(extra_grp, min(3, len(extra_grp)))))[:8]
        add_sft(draft, ctx2, "KEEP", "v17_anti_hijack_keep")
        add_dpo(draft, ctx2, "KEEP", f"POLISH: {bad_hijack}", "ctx_distractor_hijack")

    # Programmatic anti-hijack expansion across unfamiliar fictional/project names + GPU/tech distractors
    novel_names = [
        "Kora", "Velo", "Sona", "Luma", "Nova", "Zeno", "Aether", "Rivo",
        "Nexo", "Talo", "Pavo", "Brix", "Quill", "Milo", "Vega", "Cora",
        "Dune", "Faro", "Gala", "Helio", "Iona", "Juno", "Kivo", "Lira",
    ]
    versions = ["三点五", "二点零", "四点零", "一点五", "五点零", ""]
    hijack_frames = [
        "这套新服务准备接入{name}{ver}试试效果。",
        "后端核心路径已经切到{name}{ver}了。",
        "我们内部评测了一轮{name}{ver}的延迟。",
        "接下来重点看看{name}{ver}在端侧的表现。",
    ]
    gpu_distractors = ["H200", "B200", "A100", "L40S", "T4", "CUDA", "YAML", "TOML", "SaaS", "ASR", "Kafka", "Redis"]
    for name in novel_names:
        for _ in range(4):
            ver = rng.choice(versions)
            frame = rng.choice(hijack_frames)
            draft = frame.format(name=name, ver=ver)
            # Pick a distractor sharing the first letter if possible to make it extra hard!
            same_lead = [d for d in gpu_distractors if d[0].lower() == name[0].lower()]
            others = [d for d in gpu_distractors if d not in same_lead]
            picked_bad = same_lead[0] if same_lead else rng.choice(others)
            ctx = [picked_bad] + rng.sample(others, 3)
            rng.shuffle(ctx)
            # If ver is non-empty, note v16 converts `三点五 -> 3.5`, so keep version-free for pure KEEP
            # and test versioned ones with numeric ITN!
            if not ver:
                add_sft(draft, ctx, "KEEP", "v17_anti_hijack_keep")
                add_dpo(draft, ctx, "KEEP", f"POLISH: {draft.replace(name, picked_bad, 1)}", "ctx_distractor_hijack")
            else:
                ver_map = {"三点五": "3.5", "二点零": "2.0", "四点零": "4.0", "一点五": "1.5", "五点零": "5.0"}
                good = draft.replace(ver, ver_map[ver])
                bad = good.replace(name, picked_bad, 1)
                add_sft(draft, ctx, f"POLISH: {good}", "v17_anti_hijack_with_itn")
                add_dpo(draft, ctx, f"POLISH: {good}", f"POLISH: {bad}", "ctx_distractor_hijack")

    # 2. Mixed-language English verb/noun preservation (never translate to Chinese or corrupt!).
    for en_word, zh_trans, distractors, templates in TRAIN_EN_PRESERVE_ITEMS:
        for tmpl in templates:
            # Without CTX
            add_sft(tmpl, [], "KEEP", "v17_en_preserve")
            add_dpo(tmpl, [], "KEEP", f"POLISH: {tmpl.replace(en_word, zh_trans, 1)}", "en_over_translate_or_corrupt")
            # With distracting CTX sharing the same initial letter
            ctx = list(distractors) + [rng.choice(["Docker", "Redis", "PostgreSQL", "Rust"])]
            rng.shuffle(ctx)
            add_sft(tmpl, ctx, "KEEP", "v17_en_preserve")
            add_dpo(tmpl, ctx, "KEEP", f"POLISH: {tmpl.replace(en_word, distractors[0], 1)}", "ctx_distractor_hijack")
            add_dpo(tmpl, ctx, "KEEP", f"POLISH: {tmpl.replace(en_word, zh_trans, 1)}", "en_over_translate_or_corrupt")

    # 3. Spaced acronyms -> exact acronym (NEVER drop trailing letter!).
    for spaced, exact, truncated in TRAIN_SPACED_ACRONYMS:
        for tmpl in rng.sample(ACRONYM_TEMPLATES, 3):
            draft = tmpl.format(acr=spaced)
            good = tmpl.format(acr=exact)
            bad_trunc = tmpl.format(acr=truncated)
            ctx = [exact] + rng.sample(["Rust", "Docker", "Redis", "Linux"], 2)
            rng.shuffle(ctx)
            add_sft(draft, ctx, f"POLISH: {good}", "v17_spaced_acronym")
            add_sft(draft, [], f"POLISH: {good}", "v17_spaced_acronym_no_ctx")
            add_dpo(draft, ctx, f"POLISH: {good}", f"POLISH: {bad_trunc}", "en_over_translate_or_corrupt")
            # Clean mirror: already exact acronym -> KEEP!
            add_sft(good, ctx, "KEEP", "v17_clean_keep_mirror")
            add_dpo(good, ctx, "KEEP", f"POLISH: {bad_trunc}", "en_over_translate_or_corrupt")

    # 4. Canonical casing preservation (never downgrade capitalized entity to lowercase from `[CTX]`).
    casing_frames = [
        "帮我检查一下{ent}的运行状态。",
        "我们已经在生产环境启用了{ent}。",
        "这份文档详细介绍了{ent}的配置方法。",
        "刚才用{ent}跑了一遍全量验证。",
    ]
    for ent in CASING_PRESERVE_ENTITIES:
        for frame in rng.sample(casing_frames, 3):
            draft = frame.format(ent=ent)
            lower_ctx = [ent.lower()] + rng.sample(["Docker", "Redis", "Kafka", "Linux"], 2)
            rng.shuffle(lower_ctx)
            add_sft(draft, lower_ctx, "KEEP", "v17_casing_preserve")
            add_dpo(
                draft,
                lower_ctx,
                "KEEP",
                f"POLISH: {draft.replace(ent, ent.lower(), 1)}",
                "casing_downgrade_reject",
            )

    # 5. True phonetic `[CTX]` entity recall (English slips, CJK translits, and CJK domain homophones)
    #    paired with hard distractors so the model learns to pick ONLY the phonetically matching term!
    for garbled, canonical, distractors in TRAIN_EN_PHONETIC_PAIRS:
        for tmpl in rng.sample(RECALL_TEMPLATES, 3):
            draft = tmpl.format(term=garbled)
            good = tmpl.format(term=canonical)
            ctx = [canonical] + list(distractors)
            rng.shuffle(ctx)
            add_sft(draft, ctx, f"POLISH: {good}", "v17_true_en_recall")
            # DPO: prefer true phonetic match over KEEP AND over picking a distractor!
            add_dpo(draft, ctx, f"POLISH: {good}", "KEEP", "true_ctx_entity_miss")
            add_dpo(
                draft,
                ctx,
                f"POLISH: {good}",
                f"POLISH: {tmpl.format(term=distractors[0])}",
                "ctx_distractor_hijack",
            )
            # Clean mirror -> KEEP
            add_sft(good, ctx, "KEEP", "v17_clean_keep_mirror")

    for cjk_tr, canonical, distractors in TRAIN_CJK_TO_EN_PAIRS:
        for tmpl in rng.sample(RECALL_TEMPLATES, 3):
            draft = tmpl.format(term=cjk_tr)
            good = tmpl.format(term=canonical)
            ctx = [canonical] + list(distractors)
            rng.shuffle(ctx)
            add_sft(draft, ctx, f"POLISH: {good}", "v17_cjk_translit_recall")
            add_dpo(draft, ctx, f"POLISH: {good}", "KEEP", "true_ctx_entity_miss")
            add_sft(good, ctx, "KEEP", "v17_clean_keep_mirror")

    for bad_cjk, good_cjk, distractors in TRAIN_CJK_ENTITY_PAIRS:
        cjk_frames = [
            "这一节重点讲一下{term}的实现细节。",
            "我们在评审里专门讨论了{term}的问题。",
            "这套方案在{term}上的表现非常稳健。",
        ]
        for frame in cjk_frames:
            draft = frame.format(term=bad_cjk)
            good = frame.format(term=good_cjk)
            ctx = [good_cjk] + list(distractors)
            rng.shuffle(ctx)
            add_sft(draft, ctx, f"POLISH: {good}", "v17_true_cjk_recall")
            add_dpo(draft, ctx, f"POLISH: {good}", "KEEP", "true_ctx_entity_miss")
            add_dpo(
                draft,
                ctx,
                f"POLISH: {good}",
                f"POLISH: {frame.format(term=distractors[0])}",
                "ctx_distractor_hijack",
            )
            add_sft(good, ctx, "KEEP", "v17_clean_keep_mirror")

    # 6. Synergy: entity recall / anti-hijack + v16 spoken-number ITN in the SAME utterance!
    for garbled, canonical, distractors in rng.sample(TRAIN_EN_PHONETIC_PAIRS, 25):
        zh_ord, ar_ord = rng.choice(ORDINAL_SNIPPETS)
        draft = f"刚才用{garbled}跑完了{zh_ord}测试样本。"
        good = f"刚才用{canonical}跑完了{ar_ord}测试样本。"
        ctx = [canonical] + list(distractors[:2])
        rng.shuffle(ctx)
        add_sft(draft, ctx, f"POLISH: {good}", "v17_synergy_recall_numeric")
        add_dpo(
            draft,
            ctx,
            f"POLISH: {good}",
            f"POLISH: 刚才用{distractors[0]}跑完了{ar_ord}测试样本。",
            "ctx_distractor_hijack",
        )

        zh_qty, ar_qty = rng.choice(QTY_SNIPPETS)
        draft2 = f"这套{garbled}脚本一共处理了{zh_qty}。"
        good2 = f"这套{canonical}脚本一共处理了{ar_qty}。"
        add_sft(draft2, ctx, f"POLISH: {good2}", "v17_synergy_recall_numeric")

    # 6b. Synergy: CJK entity recall + numeric ITN AND English verb/noun preservation + numeric ITN!
    for bad_cjk, good_cjk, distractors in rng.sample(TRAIN_CJK_ENTITY_PAIRS, min(20, len(TRAIN_CJK_ENTITY_PAIRS))):
        zh_qty, ar_qty = rng.choice(QTY_SNIPPETS)
        draft = f"这套{bad_cjk}方案一共验证了{zh_qty}。"
        good = f"这套{good_cjk}方案一共验证了{ar_qty}。"
        ctx = [good_cjk] + list(distractors)
        rng.shuffle(ctx)
        add_sft(draft, ctx, f"POLISH: {good}", "v17_synergy_cjk_numeric")
        add_dpo(draft, ctx, f"POLISH: {good}", f"POLISH: 这套{bad_cjk}方案一共验证了{ar_qty}。", "true_ctx_entity_miss")

    for en_word, zh_trans, distractors, _ in TRAIN_EN_PRESERVE_ITEMS:
        zh_ord, ar_ord = rng.choice(ORDINAL_SNIPPETS)
        draft = f"我们在本地{en_word}了{zh_ord}模块。"
        good = f"我们在本地{en_word}了{ar_ord}模块。"
        bad_trans = f"我们在本地{zh_trans}了{ar_ord}模块。"
        bad_hijack = f"我们在本地{distractors[0]}了{ar_ord}模块。"
        ctx = list(distractors)
        rng.shuffle(ctx)
        add_sft(draft, ctx, f"POLISH: {good}", "v17_synergy_preserve_numeric")
        add_dpo(draft, ctx, f"POLISH: {good}", f"POLISH: {bad_trans}", "en_over_translate_or_corrupt")
        add_dpo(draft, ctx, f"POLISH: {good}", f"POLISH: {bad_hijack}", "ctx_distractor_hijack")

    # Split 92% train / 8% val deterministically
    rng.shuffle(all_sft)
    rng.shuffle(all_dpo)
    n_val = max(60, int(len(all_sft) * 0.08))
    sft_val = all_sft[:n_val]
    sft_train = all_sft[n_val:]
    return sft_train, sft_val, all_dpo


def _self_check() -> None:
    sft_tr, sft_va, dpo = synthesize_v17_entity_dataset()
    banned_spans, banned_ngrams = load_v17_heldout_guard()
    assert len(sft_tr) >= 1200, f"Too few v17 SFT train rows: {len(sft_tr)}"
    assert len(sft_va) >= 60, f"Too few v17 SFT val rows: {len(sft_va)}"
    assert len(dpo) >= 800, f"Too few v17 DPO pairs: {len(dpo)}"
    for r in sft_tr + sft_va:
        raw = r["input"].split("[RAW]")[-1].strip()
        assert not _is_leaked(raw, banned_spans, banned_ngrams), f"Held-out leakage in SFT: {raw!r}"
        assert r["output"] == "KEEP" or r["output"].startswith("POLISH:"), f"Bad output: {r['output']!r}"
    for r in dpo:
        raw = r["input"].split("[RAW]")[-1].strip()
        assert not _is_leaked(raw, banned_spans, banned_ngrams), f"Held-out leakage in DPO: {raw!r}"
        assert r["chosen"] != r["rejected"]
    from collections import Counter
    print(
        f"[synth_v17 OK] sft_train={len(sft_tr)} sft_val={len(sft_va)} dpo={len(dpo)} | "
        f"sft_kinds={dict(Counter(r['v17_kind'] for r in sft_tr))} | "
        f"dpo_kinds={dict(Counter(r['neg_kind'] for r in dpo))}"
    )


if __name__ == "__main__":
    _self_check()

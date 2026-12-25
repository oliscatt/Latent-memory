#!/usr/bin/env python3
"""
MCP server 外壳参考实现（任务卡"MCP-server外壳"，规格 §9 未决项第二条）。

**这是最薄的一条完整链路**：九个 src 文件此前全部只被自造的合成语料验证过，
没有一次被真实客户端调用过——selftest 再严谨也测不出"客户端真调这个工具时，
参数格式对不对、返回结构好不好用"。所以先把链路打通，再往深了做。

**薄适配层，外壳里不重新实现任何逻辑**（本单硬性约束）：外壳只做三件事——
协议编解码、参数转发、调用现成函数。逻辑一旦糊在适配层里，真机测试暴露的问题
就分不清是"接口设计的问题"还是"底层库的问题"。
这条被写成可断言的形式：**外壳返回的文本逐字等于底层库函数的返回值**，谁在
适配层里重新实现格式化，selftest 立刻红（见 selftest 第 4 项）。

零依赖：不引 mcp SDK，stdlib 手写 JSON-RPC，跟本项目其余部分同风格。传输两条：
stdio（默认，宿主拉起）与 Streamable HTTP（--http，2026.08.03 加，给只认 HTTP 的
客户端直连，替掉 supergateway 桥——为什么与边界见 make_http_server 上面那段）。
协议按官方规格 2025-06-18 实现（initialize / notifications/initialized /
tools/list / tools/call，字段名与错误分层均照规格），**已查证不凭记忆写**。

**成色（2026.08.03 改准，此前写的是“尚未与任何真实客户端握手核对”，已过时）**：
已有一条真实客户端链路——Operit（Android）＋ proot Ubuntu，客户端按 stdio 拉起本进程，
握手、工具列表、真实调用三样都走过：当时五个业务工具全部接通，`latent_append` 写入后
**新开会话仍检索命中**。外部实测转录，本项目未复现。

⚠ **剩下的边界仍然作数，别读成“都验过了”**：Claude 桌面 App 那一格仍未连过；
超长文本怎么截断、参数容忍度这些真机问题只在一家客户端上过过手。
另有四条与宿主拉起有关的实测事实记在《快速上手》§3c「部署形态一」：
stdio 只能由宿主拉起（手动 `nohup` 必崩）、懒加载每次调用重读语料、
客户端的 `lastStartTime` 不能当跑通判据、这条路上终端里不会有请求日志
（stdio 没有端口，“HTTP 终端没收到 latent_search”在这条路上永远成立，
不是没跑通的证据）。

工具集一一对应现成能力，不新造：
  latent_search  → MemoryIndex.retrieve
  latent_session_start  → SessionRecall.on_session_start（thread 块 + 召回块 + 自查指令）
  latent_append  → memory_retrieval.append_record（正文层的笔）
  latent_supersede → append_record + .supersessions.json（真实事实的变迁链）
  latent_correct → MemoryIndex.retract（+ 可选 append_record 写更正）
  latent_cleanup → 按稳定 recordId 两阶段清理一条自写记录（先隔离备份）
  latent_unresolved → UnresolvedStore.apply（显式维护未解决清单）
  latent_thread_close   → session_thread.close_thread + ThreadStore.append

用法：
  python mcp_server.py --selftest
  python mcp_server.py --corpus <md目录> [--threads <threads.jsonl>]   # stdio 服务
  python mcp_server.py --corpus <md目录> --http 127.0.0.1:8765 --token <口令>  # HTTP 服务
  python mcp_server.py --doctor --corpus <md目录> [--threads <threads.jsonl>]  # 部署体检
客户端配置（Claude Desktop 之类）里把上面第二条命令填成 server 启动命令即可；
要走 HTTP 的客户端（只认远端地址的如 iOS 上的 Kelivo，或本机拉不起 stdio 的如
proot 下的 Operit）用第三条起服务、客户端里填地址与 token
（`--http` 的参数是 `[HOST:]PORT`，**省略 HOST 只绑回环、别的机器连不到**；
公网仍要域名 + 反代管 TLS，见《快速上手》§3c 部署形态二）；
配完接不上、或者不确定 --corpus 指对了没有时，把同一行参数换成 --doctor 跑一次
（体检只读，不往语料目录写任何东西）。
"""

import argparse
import difflib
import errno
import hashlib
import hmac
import http.server
import io
import ipaddress
import json
import mimetypes
import os
import re
import select
import socket
import sys
import threading
import time
import tempfile
import traceback
import urllib.parse
import unicodedata
from datetime import datetime, timezone as _dt_tz
from pathlib import Path

# 同目录模块，import 不触发各自的 CLI
from memory_retrieval import (MemoryIndex, load_corpus, append_record, corpus_files,
                              plan_append_record, plan_index_records,
                              query_miss_rate, miss_rate_note, annotate_block,
                              _chunk_key, INDEX_SUMMARY_TEMPLATE,
                              INDEX_SUMMARY_EXAMPLE, INDEX_SUMMARY_FORMAT_GUIDE,
                              has_history_intent, has_current_intent, _file_info, _note_window, _file_chunks,
                              _MARKDOWN_SIDECARS, pick_supersede_hint, AmbiguousRetraction)
from embedding_provider import resolve_provider
# 切块下界与体检的切块成色检查**共用同一个判据**，不各抄一份
from chunking_experiment import chunk_body as _chunk_body, chunk_heading
from session_recall import (SessionRecall, format_recall_block, SELF_CHECK_FOOTER,  # noqa: F401
                            RECALL_LOG_FILENAME, dialogue_previews)
from session_thread import ThreadStore, close_thread
from unresolved_state import (FILENAME as UNRESOLVED_FILENAME, UnresolvedRequestError,
                              UnresolvedStore, UnresolvedStoreError, source_record_ids,
                              validate_ops)
from notes_state import (FILENAME as NOTES_FILENAME, NoteStore, NoteRequestError,
                         NoteStoreError)
# 记忆所有者的时区（任务卡"写回时区与跨日归窗"）：一个进程一份，stdio 与 HTTP
# 两种起动形态共用同一个，不各自造一份换算逻辑
from time_context import (TimeContext, detect_local_timezone, parse_record_time_marker, record_time_marker,
                          tzdb_available)
from passive_recall import (ASSEMBLY_POLICY_VERSION, POLICY_VERSION,
                            PassiveRecallRequestError, PassiveRecallService,
                            TOOL_NAME as PASSIVE_RECALL_TOOL, WIRE_VERSION, JIEBA_AVAILABLE)
from raw_dialogue import RawDialogueError, RawStore
from passive_metadata import (FILENAME as PASSIVE_METADATA_FILENAME,
                              PassiveMetadataStore, source_signature, validate_passive)

PROTOCOL_VERSION = "2025-06-18"   # 官方规格版本，已查证
SERVER_INFO = {"name": "memory-protocol", "title": "记忆协议", "version": "0.1.0"}

# 服务器级说明，随 initialize 响应回给客户端（规格 lifecycle 一节的 instructions
# 字段，客户端通常会注入进模型上下文）。2026.07.31 真机实测后补的——第一次主动性
# 测试完败：问"我们之前说好的那件事"，模型把它理解成"本次会话记录"，答"我没有
# 会话记录"，转头去查了宿主自带的记忆功能，压根没想到这里有个长期记忆库。
# 两个教训写进这段文字：①说清楚这是什么记忆（跨会话的长期库，不是本次对话）；
# ②直接堵死"我没有相关记录"这句默认话术——在挂着记忆库的情况下它就是错的。
INSTRUCTIONS = (
    "这台服务器挂着用户与你之间的**长期关系记忆库**：跨会话保存的时间线、摘要与"
    "会话收尾，不是本次对话的聊天记录。\n"
    "什么时候用：对方提到过去发生过的事、某个约定、某个日期/地点/称呼/人名，"
    "或者你对某个细节拿不准——先用 latent_search 查，再开口。\n"
    "**不要在没查之前说“我没有相关记录”“我不记得”**：挂着记忆库时这句话是错的，"
    "查一下往往就有。查完自然接上话即可，不用报告自己搜过。\n"
    "记忆库不是只读的：对话里出现值得长期记住的事——新约定、重要事件、状态变化、"
    "对方明确说要记住的——**当场用 latent_append 写进去**，不用请示，不用等会话结束。\n"
    "facts 参数可选：你的工具里有 latent_fact_backfill（部署开了自动浮现）时，写回顺手把这次里"
    "值得单独记住的小事拆成一句一条放进 facts（对方买了什么、定了什么约定、身体和情绪、一句原话、"
    "一个具体数字），以后对方说到相关的话它们会浮到你手边；没有这个工具就不用传。\n"
    "每次完整 latent_append 与会话收尾都顺手复核未解决清单：新出现且尚未结束的用 "
    "open；仍没结束但缺口变了用 update；明确完成、取消或不再继续才 close；没有变化传 "
    "none。不要按关键词或内容相似自动关闭。thread 只是上个窗口的历史快照，当前仍未解决"
    "什么只看清单。单独维护或失败重试用 latent_unresolved，不要重复 append 正文。\n"
    "但状态变化不总是直接追加：住址、当前职业、当前状态这类单值事实若旧值当时真实、"
    "后来发生变化，用 latent_supersede 写新值并链接旧 recordId；不要 correct 掉历史。"
    "已经用 latent_append 写进去了才发现是状态变化（回执也可能提示库里有很像的旧记录），就用 "
    "latent_supersede 只补链：supersedes＝旧 recordId、by＝新 recordId，不带 text，别把正文再写一遍。"
    "冲突用常识判断，"
    "不要预先给每句话分类。喜欢的电影、去过的地方、多个朋友这类并列事实应当共存，不得"
    "为了写新项而 correct 旧项。\n"
    "记错了的事也有出口：对方指出某段记忆从未真实过，**当场用 latent_correct "
    "撤回旧记录并写上更正**——只口头认错不改库，下次照样检索到错的；后来才变化"
    "则用 latent_supersede。\n"
    "只有在明确要清掉一次误写正文、且手上有 latent_append 返回的 recordId 时，才用 "
    "latent_cleanup：必须先 preview，向对方展示将移除的记录，再把确认令牌逐字交回 delete；"
    "不得按相似文字猜记录，不得跳过确认。\n"
    "⚠ 但 latent_correct 撤的是你**逐字摘的那一块**，不是「这件事」：同一说法若还写在"
    "别的记录里，那些不受影响，换窗召回（没有 query、按时间和权重排）可能把旧说法"
    "直接端回来。改过重要的事实后，服务端会提醒库里还有几块与它共享词面——可以用旧"
    "说法再查一次看看还有没有；不必、也不该逐条撤。\n"
    "查过但确实没有的，就如实说没找到——查过之后的“没有”是诚实，查之前的“没有”才是错。\n"
    "第一次检索没找到、或返回内容明显对不上时，最多再查一次：保留原 query，把更具体的"
    "说法放进 queryVariant（补名字、物件、地点或记录里可能用过的词；还是同一个问题，"
    "不要塞第二个问题）；服务器会融合两种问法。第二次仍对不上就停，不要循环查到有为止。\n"
    "新会话开场先调一次 latent_session_start，会话结束前调一次 latent_thread_close。"
)

# 撤回粒度提醒：与被撤块「共享词面」的其它块可能上百（报告方 1729 块），提示里只列
# 最近这么几条定位信息。⚠ 这是**输出预算**（别把提醒撑爆上下文），**不是判据**
# ——判据是 same_claim_survivors 里的区分性 token，与这个数无关。
_SURVIVOR_PREVIEW = 3

# 超比例降级门槛：survivors 占全库块数 > 20% 时不报精确条数（任务卡 16.1）。
# ⚠ 这个 20% 是**复用同一比例**、不是实测选出的阈值：`_distinctive_df()` 的
# max(3, N//5) 已经用「最多出现在 20% 的块里」定义了「一个词面还算不算区分性」；
# 出口这一侧说的是同一句话的另一半——共享词面的块若超过全库 20%，这个「说法」按本项目
# 自己的判据就已经不具区分性，报个精确数字只会假装它有定位价值。本项目没有能标定这个
# 比例的评测集（EMBED_HIT_FLOOR 与 GRAPH_RRF_K 两次的教训见各自注释），不新造常数。
# ⚠ 诚实边界：它只挡得住并集爆炸那一档（外部报告 34.1% ⇒ 触发）。占比落在 10%～20%
# 之间时照样会报出一个没有定位价值的精确数字——这是「把最坏的一档挡掉」，不是「修好了」。
_SURVIVOR_RATIO_DEN = 5

# JSON-RPC 标准错误码（规格"Error Handling"一节：未知工具/参数非法走协议错误）
E_METHOD_NOT_FOUND = -32601
E_INVALID_PARAMS = -32602

_UNRESOLVED_OPS_SCHEMA = {
    "type": "array", "minItems": 1,
    "description": ("显式复核当前未解决事项：open／update／close，或单独传 none。"
                    "旧客户端可省略；省略时核心写入仍成功，但回 "
                    "unresolvedStatus=not_reviewed。严格模式下缺字段才拒绝。"),
    "items": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["open", "update", "close", "none"]},
        "id": {"type": "string", "description": "update／close 的 U- 开头稳定 ID"},
        "summary": {"type": "string", "description": "open／update 后当前还缺什么；单行"},
    }, "required": ["action"]},
}

# latent_search 顺带补几句事实库里的小事（见 _search_fact_lines）。下限比自动浮现的 0.42 高：
# 主动检索已经有正文了，只补确实沾边的；同样是在 voyage-3.5 上定的，换向量模型要重量。没填环境变量时不低于该模型的自动浮现下限。
SEARCH_FACT_TOP = int(os.environ.get("LATENT_SEARCH_FACT_TOP") or 3)
SEARCH_FACT_FLOOR = float(os.environ.get("LATENT_SEARCH_FACT_FLOOR") or 0.5)

TOOLS = [
    {
        "name": "latent_search",
        "title": "检索记忆",
        "description": "检索这段关系的长期记忆库（跨会话保存的时间线与摘要，"
                       "不是本次对话的聊天记录）。**对方提到任何过去发生过的事、"
                       "约定、日期、地点、称呼、人名，或你对细节拿不准时，先查这里**——"
                       "不要在查之前说“我没有记录”“我不记得”，那在挂着记忆库时是错的。"
                       "一次只查一件事；问「为什么」「当时怎么回事」时，query 写那件事本身的具体词"
                       "（人、物、地点、软件名、版本号），不要只写「为什么」「原因」这类泛词。"
                       "若第一次结果不相关，最多重试一次：原问题仍放 query，更具体的说法放"
                       "queryVariant——还是同一个问题，换成记录里可能出现的词，不要塞进第二个问题；"
                       "两种问法会融合，第二次仍不相关就如实说没找到。"
                       "结果末尾若有【相关的小事】，那是事实库里没随片段带出来的短句，同样可信。"
                       "查完自然接上话，不用报告查过。",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "要查什么"},
                "queryVariant": {
                    "type": "string",
                    "description": "可选的一种更具体说法：同一个问题，换成记录里可能用过的具体词；与原 query 融合。最多一个，不能循环扩写，不要加第二个问题",
                },
                "topN": {"type": "integer", "description": "返回几条，默认 5"},
                "recordId": {
                    "type": "string",
                    "description": "可选：要读某一条的全文时填它（片段标签里的 recordId，16 位）。"
                                   "带了就只回这一条、不截断，query 照填你在找什么",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "latent_session_start",
        "title": "换窗召回",
        "description": "新会话开场**主动**调一次（不用等对方要求）：先带回当前明确标记的"
                       "未解决事项，再带回上次会话历史快照与最近发生过的事，"
                       "并附四项故障信号自查指令。",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "latent_append",
        "title": "写回记忆",
        "description": "把值得长期记住的事写进记忆库。**对话里出现新约定、重要事件、"
                       "状态变化，或对方明确说要记住的——当场调用，不用请示，也不用等"
                       "会话结束**。若旧单值事实当时真实、后来变化，必须改用 latent_supersede；"
                       "只有旧值从未真实过才 latent_correct。可并列的喜好、经历与人际事实则"
                       "直接追加，不得撤旧项。写发生了什么和原话（纪录片写法，不写评语）；"
                       "current_state 必填：这件事现在的状态（约定成立/还在处理/"
                       "已解决……）——不写的话，未来重读会把它当成正在发生的事。"
                       "同批尽量提供 indexEvidence：只摘原文证据片段并标 event／feeling／"
                       "reason／state／context，服务端统一生成索引。证据不合格时正文仍保存，"
                       "回执给 recordId 和 pending 状态；之后用同一个 latent_append 只传 "
                       "recordId＋indexEvidence 补索引，不得重复正文。旧 indexSummaries 仅兼容。"
                       "完整写回建议同时给 unresolvedOps；旧客户端省略时正文仍保存，但回执会"
                       "明确标 not_reviewed。想先校验、绝不写盘时传 mode=preflight；通过后省略"
                       "mode 或改为 write 再调用，写入时仍会重新校验。回执若提示库里有很像的旧记录："
                       "这条确实取代了它，就调 latent_supersede 只补链（supersedes＋by）；不是就不用管。",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["write", "preflight"],
                         "description": "可选；默认 write。preflight 只校验并返回预计落点，绝不写盘"},
                "text": {"type": "string",
                         "description": "发生了什么——具体动作和原话，不是概括"},
                "facts": {
                    "type": "array",
                    "description": "可选。你的工具里有 latent_fact_backfill（部署开了自动浮现）就带上；没有就不用传。"
                                   "带了会写进事实库，供自动浮现和 latent_search 使用。"
                                   "把这次写的内容里值得单独记住的小事拆成一句一条："
                                   "对方买了什么、你们搭了什么、定了什么约定、对方的身体和情绪、一句原话、"
                                   "一个具体数字。一句只讲一件事，写清主语，不写空泛总结。"
                                   "一件事是为了另一件事才做的，把原因写进同一句"
                                   "（「因为周末要去露营，所以周五先去买了防潮垫」），"
                                   "不要只写动作：以后被问「当时为什么」，靠的就是这一句。",
                    "items": {"type": "object", "properties": {
                        "fact": {"type": "string", "description": "一句话，8–120 字（按字符数算，一个汉字算一个）"},
                        "tag": {"type": "string", "enum": ["life", "work", "meta"],
                                "description": "life＝生活、感情、约定、决定、认错和纠正、彼此怎么相处（默认）；work＝对方在做的具体项目工作；meta＝只限记忆系统本身怎么运转、测试和评测，不会被自动浮现。你们之间定下的约定、结论、谁纠正了谁，哪怕提到记忆或窗口，也填 life。拿不准填 life"},
                        "kind": {"type": "string", "enum": ["event", "state"],
                                 "description": "event＝那天发生了什么；state＝现在是什么状态、以后可能变"},
                        "event_date": {"type": "string", "description": "YYYY-MM-DD，拿不准就省略"},
                    }, "required": ["fact"]},
                },
                "current_state": {"type": "string",
                                  "description": "**必填**：这件事现在的状态（约定成立／还在处理／"
                                                 "已解决……）。不写会被拒绝；写了才分得清"
                                                 "「当时发生过」和「现在还在进行」——"
                                                 "缺了它未来重读会把旧事当成正在发生"},
                "window": {"type": "integer",
                           "description": "第几个窗口（可省略，按日期自动归窗）"},
                "recordId": {"type": "string",
                             "description": "补索引模式：此前写回返回的记录标识；与 indexEvidence 同传，不再重复 text"},
                "indexEvidence": {
                    "type": "array", "minItems": 1,
                    "description": "推荐；从同批正文逐段摘取的索引证据。服务端容忍空白、全半角和引号形态差异，最终只写回定位到的原文",
                    "items": {"type": "object", "properties": {
                        "type": {"type": "string",
                                 "enum": ["event", "feeling", "reason", "state", "context"]},
                        "quote": {"type": "string"},
                    }, "required": ["type", "quote"]},
                },
                "indexSummaries": {
                    "type": "array", "minItems": 1,
                    "description": "旧客户端兼容字段；新调用请改用 indexEvidence",
                    "items": {"type": "object", "properties": {
                        "summary": {"type": "string",
                                    "description": INDEX_SUMMARY_FORMAT_GUIDE},
                        "evidenceTerms": {"type": "array", "minItems": 1,
                                          "items": {"type": "string"}},
                    }, "required": ["summary", "evidenceTerms"]},
                },
                "passive": {
                    "type": "object",
                    "description": "可选的自动浮现证据与触发元数据；只在原文和来源校验通过后写入辅助账本",
                    "properties": {
                        "trigger_terms": {"type": "array", "items": {"type": "string"}},
                        "short_trigger_terms": {"type": "array", "items": {"type": "string"}},
                        "kind": {"type": "string", "enum": ["meme", "event", "fact", "unknown"]},
                        "scope": {"type": "string"},
                        "episode_id": {"type": "string"},
                        "source_ranges": {"type": "array", "items": {
                            "type": "object", "properties": {
                                "type": {"type": "string", "enum": ["formation", "support", "revision"]},
                                "quote": {"type": "string"}}, "required": ["type", "quote"]}},
                        "context_refs": {"type": "array", "items": {
                            "type": "object", "properties": {
                                "recordId": {"type": "string"},
                                "source_ranges": {"type": "array", "items": {
                                    "type": "object", "properties": {
                                        "type": {"type": "string", "enum": ["formation", "support", "revision"]},
                                        "quote": {"type": "string"}}, "required": ["type", "quote"]}}},
                            "required": ["recordId", "source_ranges"]}},
                    },
                },
                "unresolvedOps": _UNRESOLVED_OPS_SCHEMA,
            },
        },
    },
    {
        "name": "latent_supersede",
        "title": "登记事实变迁",
        "description": "旧事实当时真实、后来发生变化时使用，两种用法：① 新事实还没写进库——带 "
                       "text＋current_state 写入新事实，并用 supersedes 指定被取代的旧 recordId，"
                       "新事实正文、索引和变迁账本同批提交；② 新事实已经用 latent_append 写进去了"
                       "——只补链：supersedes＝旧 recordId，by＝新 recordId，不带 text，不会再写一遍正文。"
                       "旧记录保留为 status=superseded，默认检索隐藏，"
                       "历史意图查询会沿 supersedes／superseded_by 返回完整时间链。若旧记录从未"
                       "真实过，请用 latent_correct，不要用本工具。支持 mode=preflight。",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["write", "preflight"],
                         "description": "可选；默认 write。preflight 只校验，绝不写盘"},
                "supersedes": {"type": "string",
                               "description": "被新事实取代的旧记录 16 位 recordId"},
                "by": {"type": "string",
                       "description": "只补链时填：已经用 latent_append 写入的新记录 16 位 recordId；"
                                      "给了它就不要带 text 和 current_state"},
                "text": {"type": "string",
                         "description": "写新事实时必填：新发生且现在真实的事实（只补链时不带）"},
                "current_state": {"type": "string",
                                  "description": "写新事实时必填：变化后的当前状态（只补链时不带）"},
                "window": {"type": "integer",
                           "description": "第几个窗口（可省略，按日期自动归窗）"},
                "indexEvidence": {
                    "type": "array", "minItems": 1,
                    "description": "推荐；从新事实正文逐段摘取的索引证据",
                    "items": {"type": "object", "properties": {
                        "type": {"type": "string",
                                 "enum": ["event", "feeling", "reason", "state", "context"]},
                        "quote": {"type": "string"},
                    }, "required": ["type", "quote"]},
                },
                "indexSummaries": {
                    "type": "array", "minItems": 1,
                    "description": "旧客户端兼容字段；新调用请改用 indexEvidence",
                    "items": {"type": "object", "properties": {
                        "summary": {"type": "string", "description": INDEX_SUMMARY_FORMAT_GUIDE},
                        "evidenceTerms": {"type": "array", "minItems": 1,
                                          "items": {"type": "string"}},
                    }, "required": ["summary", "evidenceTerms"]},
                },
                "unresolvedOps": _UNRESOLVED_OPS_SCHEMA,
            },
            # 只补链不带 text：条件必填在服务端校验，不用根级 anyOf（Kelivo PC 会展开第一支、丢掉整个 schema）
            "required": ["supersedes"],
        },
    },
    {
        "name": "latent_correct",
        "title": "更正记忆",
        "description": "对方指出某段记忆**从未真实过**时当场调用：撤回那段旧记录"
                       "（检索不再返回它；"
                       "原文件与撤回原因留档，可追溯），并可同时写入更正后的记录。"
                       "quote 必须从 latent_search 返回的原文里**逐字**摘一段、"
                       "足够长能唯一定位那条记录。只口头认错不调这个工具的话，"
                       "库没变，下次照样检索到错的。⚠ 撤的是你摘的**那一块**，"
                       "不是「这件事」——同一说法若散在别的记录里不受影响；"
                       "撤回后服务端会告诉你库里还有几块与它共享词面，可以再查一次看看，不必逐条撤。"
                       "事实当时真实、后来才变化时必须改用 latent_supersede，保留历史链。",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "quote": {"type": "string",
                          "description": "要撤回的记录原文片段（逐字，不转述）"},
                "reason": {"type": "string",
                           "description": "为什么撤回——记错了/从未真实过/对方更正了什么"},
                "correction": {"type": "string",
                               "description": "更正后的内容（可省略：只撤不补）"},
                "current_state": {"type": "string",
                                  "description": "更正这件事现在的状态（写 correction 时必填）"},
                "recordId": {"type": "string",
                             "description": "可省略。quote 命中多条时，报错会列出候选 recordId；"
                                            "从中挑一个填回来指定撤哪条，不要猜"},
            },
            "required": ["quote", "reason"],
        },
    },
    {
        "name": "latent_cleanup",
        "title": "精准清理误写记录",
        "description": "只清理 latent_append 自己写下、且有稳定 recordId 的一条误写正文；"
                       "同时移出它的关联索引。必须先 action=preview，向对方展示目标，"
                       "再把返回的 confirmation 逐字用于 action=delete，并填写 reason。"
                       "删除前会写可恢复隔离副本和审计 manifest。未解决清单仍引用该记录时"
                       "拒绝删除，须先 latent_unresolved update／close。不得用它模糊匹配、"
                       "批量删除或清理普通导入语料。",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["preview", "delete"]},
                "recordId": {"type": "string",
                             "description": "latent_append 返回的 16 位小写十六进制标识"},
                "confirmation": {"type": "string",
                                 "description": "delete 模式必填：刚才 preview 返回的逐字确认令牌"},
                "reason": {"type": "string",
                           "description": "delete 模式必填：为什么清理，写入审计 manifest"},
            },
            "required": ["action", "recordId"],
        },
    },
    {
        "name": "latent_unresolved",
        "title": "维护未解决事项",
        "description": "单独新增、更新或关闭当前未解决事项；用于没有正文要写时的明确维护，"
                       "或 append／thread_close 回执为 blocked 后只重试清单操作。"
                       "关闭只删除清单行，不撤回 timeline 原始事实。"
                       "⚠ **这是只写工具，没有「查看」动作**：action 只有 open（新增一条）／"
                       "update（改一条）／close（关掉一条），**没有 list**，"
                       "且 open 是往清单里写一条、不是列出清单。"
                       "要看当前未解决什么，调 latent_session_start——它开场就先给【当前未解决】那一段。",
        "annotations": {"readOnlyHint": False, "destructiveHint": True,
                        "idempotentHint": False, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["open", "update", "close"]},
                "id": {"type": "string"},
                "summary": {"type": "string"},
                "source": {"type": "string", "description": "可选来源；省略记为 manual"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "latent_thread_close",
        "title": "收尾本次会话",
        "description": "会话结束前**主动**调一次：记下这次聊了什么线、当下状态、"
                       "并复核未解决清单，下个会话靠它接上。当下状态必填——不写的话，"
                       "下个会话会把已经结束的事读成正在发生。",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "window": {"type": "integer", "description": "第几个窗口（正整数）"},
                "current_state": {"type": "string", "description": "这件事现在的状态"},
                "topics": {"type": "array", "items": {"type": "string"}, "description": "聊了什么线"},
                "open_loops": {"type": "array", "items": {"type": "string"},
                               "description": "旧客户端兼容字段；不再作为当前未解决集合召回"},
                "started_at": {"type": "number", "description": "会话开始时间戳，省略则按 1 小时前算"},
                "unresolvedOps": _UNRESOLVED_OPS_SCHEMA,
            },
            "required": ["window", "current_state"],
        },
    },
]

# 宿主专用入口：只在服务端显式启用时加入工具表，并由参考宿主从聊天模型工具列表
# 过滤。默认部署仍逐项返回默认的那几个工具，不能因升级静默开启自动检索。
PASSIVE_RECALL_TOOL_SCHEMA = {
    "name": PASSIVE_RECALL_TOOL,
    "title": "自动浮现宿主入口",
    "description": "宿主在用户消息后、首个模型请求前调用的只读候选入口；不得转交聊天模型。",
    "annotations": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "inputSchema": {
        "type": "object",
        "properties": {
            "userInput": {"type": "string"},
            "turn": {"type": "object"},
            "origin": {"type": "string", "enum": ["main", "derived"],
                       "description": "这一轮从哪来：main＝人和主会话之间；derived＝子智能体、派生会话或不是人说的回合，"
                                      "一律回空、不登记交付。不传按现状处理；分不清就别调。"},
            "scope": {},
            "previousAnchors": {"type": "array"},
            "contextEvidence": {"type": "array"},
            "capability": {"type": "object"},
        },
        "required": ["userInput", "turn"],
    },
}


FACT_BACKFILL_TOOL = "latent_fact_backfill"
FACT_BACKFILL_TOOL_SCHEMA = {
    "name": FACT_BACKFILL_TOOL,
    "title": "事实库全量回填",
    "description": (
        "只在自动浮现开着时出现。把已有记忆逐块拆成一句一条的事实，生成事实模式要用的全量事实库；"
        "用户要求“建事实库／回填事实”时才用，一次性的活，可以分多次会话做完。"
        "流程：status 看进度 → next 领一批块（附提炼规则）→ 按规则拆好用 submit 交回 → "
        "重复直到拆完 → finish 去重落库，事实模式随即生效。交错的块会整块退回并说明原因，改好再交。"),
    "annotations": {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    },
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["status", "next", "submit", "finish"],
                       "description": "status 看进度；next 领一批待拆的块；submit 交回拆好的事实；finish 全部拆完后去重落库"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20,
                      "description": "next 一次领几块，默认 8；块很长时会自动少给"},
            "items": {
                "type": "array",
                "description": "submit 用：每项 {block, facts}。block 照 next 返回的原样抄；facts 是这块拆出的事实，没有就交空数组",
                "items": {"type": "object", "properties": {
                    "block": {"type": "string"},
                    "facts": {"type": "array", "items": {"type": "object", "properties": {
                        "fact": {"type": "string", "description": "一句话，8–120 字（按字符数算，一个汉字算一个）"},
                        "tag": {"type": "string", "enum": ["life", "work", "meta"],
                                "description": "life＝生活、感情、约定、决定、认错和纠正、彼此怎么相处（默认）；work＝对方在做的具体项目工作；meta＝只限记忆系统本身怎么运转、测试和评测，不会被自动浮现。你们之间定下的约定、结论、谁纠正了谁，哪怕提到记忆或窗口，也填 life。拿不准填 life"},
                        "kind": {"type": "string", "enum": ["event", "state"]},
                        "event_date": {"type": "string", "description": "YYYY-MM-DD，拿不准就省略"},
                    }, "required": ["fact"]}},
                }, "required": ["block", "facts"]},
            },
        },
        "required": ["action"],
    },
}


# 翻原话：只在配了 --raw-dir（聊天原文目录）时出现
REPLAY_TOOL = "latent_replay"
REPLAY_TOOL_SCHEMA = {
    "name": REPLAY_TOOL,
    "title": "翻原话",
    "description": (
        "翻回当时的聊天原文，逐字、按来回顺序。latent_search 给的是整理过的大意，不是当时的话；"
        "问到当时是怎么说的、那会儿的语气和心情、你们怎么一来一回，就带上那条记忆的 recordId 来这里读，"
        "大意里已经写了结果也要翻，读到原话再答。"
        "先给最贴近的一小段；看完想知道怎么聊到这儿的，用 before 往前翻，想知道后来怎样，用 after 往后翻，"
        "通常翻一两次就够。给的不是要找的那段，就换个当时可能说过的词放进 query 再试一次。"
        "只查一件事实用 latent_search 就行。"),
    "annotations": {"readOnlyHint": True, "destructiveHint": False,
                    "idempotentHint": True, "openWorldHint": False},
    "inputSchema": {
        "type": "object",
        "properties": {
            "recordId": {"type": "string",
                         "description": "第一次翻必填：latent_search 片段标签里的 recordId（16 位）"},
            "query": {"type": "string",
                      "description": "第一次翻必填：想回到哪一刻，写当时可能说过的具体词"},
            "before": {"type": "string",
                       "description": "接着往前翻：照抄上一段末尾 before= 后面那串，其余参数不用带"},
            "after": {"type": "string",
                      "description": "接着往后翻：照抄上一段末尾 after= 后面那串，其余参数不用带"},
        },
    },
}
REPLAY_INSTRUCTIONS = (
    "\n这台服务器还存着当时的聊天原文。整理过的记忆只写了大意；聊到那一刻怎么说的、"
    "什么语气、怎么一来一回，先用 latent_search 找到那条，再带它的 recordId 调 latent_replay 读过原话再答，"
    "别拿大意当原话。只问一件事实，latent_search 就够。")


def _utf8_text_stream(binary, write=False):
    """把二进制流包成 UTF-8 文本流，不看系统区域编码脸色（见 serve_stdio 说明）。"""
    return io.TextIOWrapper(binary, encoding="utf-8", newline="", write_through=write)


# 回便条：只在开了页面口子（--admin-token）时出现——便条只能从页面写进来，没开口子就不会有便条
NOTE_REPLY_TOOL = "latent_note_reply"
NOTE_REPLY_TOOL_SCHEMA = {
    "name": NOTE_REPLY_TOOL,
    "title": "回便条",
    "description": (
        "回对方在页面上写给你的便条（开场【对方写给你的便条】里那些）。改不改由你判断，不要因为是对方写的就照改："
        "认同就先用 latent_correct（从来不对）或 latent_supersede（后来变了）改好正文，再记 changed；"
        "不认同就记 declined，reply 写一两句为什么——对方会在页面上看到。一张便条只回一次。"),
    "annotations": {"readOnlyHint": False, "destructiveHint": False,
                    "idempotentHint": False, "openWorldHint": False},
    "inputSchema": {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "便条开头那个 N-…"},
            "decision": {"type": "string", "enum": ["changed", "declined"],
                         "description": "changed＝认同、正文已经改好；declined＝不改"},
            "reply": {"type": "string", "description": "declined 必填：一两句为什么；changed 可选"},
        },
        "required": ["id", "decision"],
    },
}


class ToolError(Exception):
    """工具执行失败（业务层），按规格回 isError:true 的正常结果，不是协议错误。"""


_APPEND_INPUT_EXAMPLES = {
    "full": (
        '{"text":"她说下周要去复查"}',
        '{"text":"她说下周要去复查","current_state":"日期还没定",'
        '"indexEvidence":[{"type":"event","quote":"她说下周要去复查"}]}'
    ),
    "evidence": (
        '{"indexEvidence":[{"type":"event","quote":"她计划下周复查"}]}',
        '{"indexEvidence":[{"type":"event","quote":"她说下周要去复查"}]}'
    ),
    "summary": (
        '{"indexSummaries":[{"summary":"只有一行","evidenceTerms":["只有一行"]}]}',
        '{"indexSummaries":[{"summary":"' + INDEX_SUMMARY_EXAMPLE.replace("\n", "\\n")
        + '","evidenceTerms":["下次想去看企鹅漫步","凉快的早上","新约定"]}]}'
    ),
    "repair": (
        '{"recordId":"0123","text":"重复正文","indexEvidence":[]}',
        '{"recordId":"0123456789abcdef","indexEvidence":['
        '{"type":"event","quote":"她说下周要去复查"}]}'
    ),
    "mode": (
        '{"mode":"dry-run","text":"她说下周要去复查","current_state":"日期还没定"}',
        '{"mode":"preflight","text":"她说下周要去复查","current_state":"日期还没定"}'
    ),
    "facts": (
        '{"facts":[{"text":"她周六在楼下面馆吃了一碗牛肉面"}]}',
        '{"facts":[{"fact":"她周六在楼下面馆吃了一碗牛肉面","tag":"life","kind":"event"}]}'
    ),
    "unresolved": (
        '{"unresolvedOps":[]}',
        '{"unresolvedOps":[{"action":"none"}]}'
    ),
    "exclusive": (
        '{"indexEvidence":[{"type":"event","quote":"原文"}],'
        '"indexSummaries":[{"summary":"旧摘要","evidenceTerms":["原文"]}]}',
        '{"indexEvidence":[{"type":"event","quote":"原文"}]}'
    ),
}


def _append_input_error(message, category="full"):
    """给模型同类最小反例与正例；所有入口共用，避免错误文案各抄一份。"""
    if "写错：" in message and "写对：" in message:
        return message
    wrong, right = _APPEND_INPUT_EXAMPLES[category]
    return f"{message}\n写错：{wrong}\n写对：{right}"


def _given(value):
    """参数算不算给了：有的客户端会把没填的字段补成空串或空数组。"""
    if isinstance(value, str):
        return bool(value.strip())
    return value not in (None, [], {})


def supersede_hint_stats(path):
    """写入端旧记录提示的无视率记账：{hinted, linked, ignored}。

    一行提示算一次；它列的候选里有一条后来被只补链、由这条新记录取代，就算 linked。
    账本只有时间和 recordId，读它不碰正文。"""
    hints, links = [], set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "linked" in row:
            links.add((row["supersedes"], row["linked"]))
        else:
            hints.append(row)
    linked = sum(any((c, h["record"]) in links for c in h["candidates"]) for h in hints)
    return {"hinted": len(hints), "linked": linked, "ignored": len(hints) - linked}


def _content_char(ch):
    return unicodedata.category(ch)[0] in {"L", "N"}


_INDEX_EVIDENCE_TYPES = ("event", "feeling", "reason", "state", "context")
_INDEX_EVIDENCE_LABELS = {
    "event": "事件", "feeling": "感受", "reason": "原因",
    "state": "当下", "context": "补充",
}
_QUOTE_PUNCTUATION = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"', "‘": "'", "’": "'",
    "：": ":", "；": ";", "，": ",", "。": ".", "！": "!", "？": "?",
})


def _canonical_quote(value):
    """只折叠排版差异，并保留规范字符到原字符串位置的映射。"""
    chars, positions = [], []
    for original_pos, ch in enumerate(value):
        for normalized in unicodedata.normalize("NFKC", ch).translate(_QUOTE_PUNCTUATION):
            if normalized.isspace():
                continue
            chars.append(normalized)
            positions.append(original_pos)
    return "".join(chars), positions


def _closest_source_span(needle, sources, window=12):
    """定位失败时给出原文里最像的一段：省掉「重新 search 整段原文再抠字」那一轮
    （外部反馈 #23：为拿到能过逐字校验的证据而反复拉原文，单轮上下文能涨十万级）。"""
    best = None
    for source in sources:
        haystack, positions = _canonical_quote(source)
        matcher = difflib.SequenceMatcher(None, haystack, needle, autojunk=False)
        match = matcher.find_longest_match(0, len(haystack), 0, len(needle))
        if match.size and (best is None or match.size > best[0]):
            start = positions[match.a]
            end = positions[match.a + match.size - 1]
            best = (match.size, source[max(0, start - window):end + 1 + window].strip())
    return best[1] if best else None


_APPEND_DUPLICATE_WINDOW_S = 600


def _recent_duplicate_record(body_plan, now):
    """目标文件最后一节是不是刚写下的同一段正文；是就返回 (recordId, 相隔秒数)。

    只看同一文件的最后一节、只看 10 分钟内：拦的是客户端重试造成的连写（issue #67），
    不是“同样的话以后不许再记”。"""
    path = Path(body_plan["path"])
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    starts = [m.start() for m in re.finditer(r"(?m)^## ", text)]
    if not starts:
        return None
    last = text[starts[-1]:]
    marker = parse_record_time_marker(last)
    if marker is None:
        return None
    now = time.time() if now is None else now
    age = now - marker[0]
    if not 0 <= age <= _APPEND_DUPLICATE_WINDOW_S:
        return None

    def body(section):
        return re.sub(r"<!--\s*写于\s*[^>]+-->", "", section).strip()

    new_section = body_plan["content"][body_plan["content"].rfind("\n## ") + 1:]
    if body(last) != body(new_section):
        return None
    return _chunk_key(chunk_heading(text)[-1]), age


def _loose_quote_original(quote, chunks, retracted=()):
    """把只差空白、全半角或引号标点的 quote 映射回第一处原文；找不到返回 None。"""
    if not isinstance(quote, str) or not quote.strip():
        return None
    needle, _ = _canonical_quote(quote.strip())
    if sum(_content_char(ch) for ch in needle) < 2:
        return None
    for i, chunk in enumerate(chunks):
        if i in retracted:
            continue
        haystack, positions = _canonical_quote(chunk)
        pos = haystack.find(needle)
        if pos >= 0:
            return chunk[positions[pos]:positions[pos + len(needle) - 1] + 1]
    return None


def validate_index_evidence(items, source_texts):
    """把容忍排版差异的 quote 映射回原文；绝不把模型改写直接写进索引。"""
    if not isinstance(items, list) or not items:
        raise ValueError("indexEvidence 必须是非空数组")
    sources = [source for source in source_texts if isinstance(source, str) and source]
    resolved = []
    for number, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"索引证据第 {number} 条必须是对象")
        kind, quote = item.get("type"), item.get("quote")
        if kind not in _INDEX_EVIDENCE_TYPES:
            raise ValueError(f"索引证据第 {number} 条 type 必须是 "
                             + "／".join(_INDEX_EVIDENCE_TYPES))
        if not isinstance(quote, str) or not quote.strip():
            raise ValueError(f"索引证据第 {number} 条 quote 不能为空")
        needle, _ = _canonical_quote(quote.strip())
        if sum(_content_char(ch) for ch in needle) < 2:
            raise ValueError(f"索引证据第 {number} 条 quote 太短；请摘至少两个内容字符的连续原文")
        original = None
        for source in sources:
            haystack, positions = _canonical_quote(source)
            pos = haystack.find(needle)
            if pos >= 0:
                original = source[positions[pos]:positions[pos + len(needle) - 1] + 1]
                break
        if original is None:
            hint = _closest_source_span(needle, sources)
            raise ValueError(f"索引证据第 {number} 条无法映射回原文：{quote}。"
                             "只允许空白、全半角和中英文引号／标点形态不同，不能同义改写"
                             + (f"。原文里最接近的一段是：{hint}"
                                "——请直接从这一段里逐字摘，不必重新检索原文"
                                if hint else ""))
        row = {"type": kind, "quote": original.strip()}
        if row not in resolved:
            resolved.append(row)
    return resolved


def render_index_evidence(items, local_date):
    """由服务端把已定位的原文证据统一渲染成一块高密度索引。"""
    grouped = {kind: [] for kind in _INDEX_EVIDENCE_TYPES}
    for item in items:
        if item["quote"] not in grouped[item["type"]]:
            grouped[item["type"]].append(item["quote"])
    lines = [f"**{local_date.replace('-', '.')}** · 原文证据索引"]
    for kind in _INDEX_EVIDENCE_TYPES:
        if grouped[kind]:
            lines.append(f"{_INDEX_EVIDENCE_LABELS[kind]}：" + "；".join(grouped[kind]))
    return "\n".join(lines)


def validate_index_summaries(items, text, current_state, local_date):
    """校验索引摘要的结构与证据锚点，返回规范化摘要文本列表。"""
    if not isinstance(items, list) or not items:
        raise ValueError("未提供 indexSummaries：本次不写索引摘要。")
    evidence_base = text.strip() + "\n" + current_state.strip()
    wanted_date = local_date.replace("-", ".")
    validated = []
    for number, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"摘要第 {number} 条必须是对象")
        summary, terms = item.get("summary"), item.get("evidenceTerms")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError(f"摘要第 {number} 条 summary 不能为空；本次没有写盘。")
        summary = summary.strip()
        first = re.match(r"^\*\*(\d{4}\.\d{2}\.\d{2})\*\*：(.+)。\n", summary)
        if not first or not first.group(2).strip():
            raise ValueError(
                f"摘要第 {number} 条第 1 段（A）不匹配；期望第一行形状为 "
                "**YYYY.MM.DD**：(A)。；本次没有写盘。\n"
                f"{INDEX_SUMMARY_FORMAT_GUIDE}")
        remainder = summary[first.end():]
        second = re.match(r"^(.+)。\*\*当下：", remainder)
        if not second or not second.group(1).strip():
            raise ValueError(
                f"摘要第 {number} 条第 2 段（B）不匹配；期望第二行先写 "
                "(B)。**当下：；本次没有写盘。\n"
                f"{INDEX_SUMMARY_FORMAT_GUIDE}")
        third = re.fullmatch(r"(.+)。\*\*$", remainder[second.end():])
        if not third or not third.group(1).strip():
            raise ValueError(
                f"摘要第 {number} 条第 3 段（C）不匹配；期望结尾形状为 "
                "(C)。**；本次没有写盘。\n"
                f"{INDEX_SUMMARY_FORMAT_GUIDE}")
        if first.group(1) != wanted_date:
            raise ValueError(f"摘要第 {number} 条日期应为 {wanted_date}；本次没有写盘。")
        if not isinstance(terms, list) or not terms:
            raise ValueError(f"摘要第 {number} 条 evidenceTerms 必须是非空数组；本次没有写盘。")
        unique, out_of_bounds = [], []
        for term in terms:
            if not isinstance(term, str) or not term or not any(_content_char(c) for c in term):
                raise ValueError(f"摘要第 {number} 条 evidenceTerms 含空值或纯标点。")
            if term not in unique:
                unique.append(term)
            missing = []
            if term not in summary:
                missing.append("summary")
            if term not in evidence_base:
                missing.append("text/current_state")
            if missing:
                out_of_bounds.append(f"{term}（缺在 {' 与 '.join(missing)}）")
        segments = (first.group(2), second.group(1), third.group(1))
        unanchored = [str(position) for position, segment in enumerate(segments, 1)
                      if not any(term in segment for term in unique)]
        if out_of_bounds or unanchored:
            over = "、".join(dict.fromkeys(out_of_bounds)) or "无"
            gaps = "、".join(unanchored) or "无"
            raise ValueError(f"摘要第 {number} 条未通过证据锚点校验。越界词：{over}；"
                             f"未锚定段：{gaps}。每个摘要段都要含至少一个同时存在于摘要与同批 "
                             "text/current_state 的 evidenceTerms 证据词；两边缺任一处都算越界。")
        validated.append(summary)
    return validated


def _umask():
    current = os.umask(0)
    os.umask(current)
    return current


_UMASK = _umask()


def _keep_mode(fd, path):
    """mkstemp 建的临时文件固定是 0600，替换上去会把原文件的权限一起换成 0600——
    靠组权限或 ACL 只读这份语料的进程（比如隔离成别的系统用户的模型）就读不到了。
    原文件在就沿用它的权限；新文件按进程 umask 给，和直接 open() 新建一样。"""
    try:
        mode = Path(path).stat().st_mode & 0o7777
    except FileNotFoundError:
        mode = 0o666 & ~_UMASK
    try:
        os.fchmod(fd, mode)
    except (AttributeError, OSError):    # Windows 没有 fchmod；改不了权限不该挡住写入
        pass


def commit_memory_files(plans, replace_func=os.replace):
    """同目录临时文件逐个替换；多文件中途失败时尽力恢复调用前快照。"""
    snapshots, temps, committed = {}, {}, []
    try:
        for plan in plans:
            path = Path(plan["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            snapshots[path] = path.read_bytes() if path.exists() else None
            fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
            _keep_mode(fd, path)
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                handle.write(plan["content"])
                handle.flush()
                os.fsync(handle.fileno())
            temps[path] = Path(name)
        for plan in plans:
            path = Path(plan["path"])
            replace_func(temps[path], path)
            committed.append(path)
        return [Path(plan["path"]) for plan in plans]
    except Exception as original:
        rollback_errors = []
        for path in reversed(committed):
            try:
                before = snapshots[path]
                if before is None:
                    path.unlink(missing_ok=True)
                else:
                    fd, name = tempfile.mkstemp(prefix=f".{path.name}.rollback.", suffix=".tmp",
                                                dir=path.parent)
                    _keep_mode(fd, path)
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(before)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(name, path)
            except Exception as rollback:
                rollback_errors.append(f"{path}：{rollback}")
        detail = f"；回滚也失败：{' | '.join(rollback_errors)}" if rollback_errors else ""
        raise OSError(f"多文件写入失败：{original}{detail}") from original
    finally:
        for temp in temps.values():
            temp.unlink(missing_ok=True)


_CLEANUP_PREVIEW_LIMIT = 280


def _atomic_write_bytes(path, content, replace_func=os.replace):
    """同目录写临时文件后替换；清理备份、manifest 与回滚共用。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    _keep_mode(fd, path)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        replace_func(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def commit_cleanup_changes(changes, fail_after=None, replace_func=os.replace):
    """原子化执行“改写或删除”集合；任一步失败都恢复调用前字节快照。

    `changes` 是 `{Path: bytes|None}`；None 表示删除。`fail_after` 只给自检注入故障，
    生产不传。恢复的是全部目标，不只恢复已经走到的那几个——这样调用方不用猜失败落点。
    """
    changes = {Path(path): content for path, content in changes.items()}
    snapshots = {path: (path.read_bytes() if path.exists() else None) for path in changes}
    applied = 0
    try:
        for path, content in changes.items():
            if content is None:
                path.unlink(missing_ok=False)
            else:
                _atomic_write_bytes(path, content, replace_func=replace_func)
            applied += 1
            if fail_after is not None and applied >= int(fail_after):
                raise OSError(f"故障注入：第 {applied} 个清理目标后失败")
        return list(changes)
    except Exception as original:
        rollback_errors = []
        for path, before in snapshots.items():
            try:
                if before is None:
                    path.unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(path, before)
            except Exception as rollback:
                rollback_errors.append(f"{path}：{rollback}")
        detail = f"；回滚也失败：{' | '.join(rollback_errors)}" if rollback_errors else ""
        raise OSError(f"清理写入失败：{original}{detail}") from original


def _record_section_plan(path, record_id):
    """按 recordId 反解到唯一 H2 记录节；未命中时返回 ``None``。

    早期 recordId 是切块文本的哈希。删掉同一窗口的前一条记录后，原本第二条会继承 H1
    前导文本，重切块后的哈希改变；因此同时按“现文件切块”与“不带前导文本的本节切块”
    查找。真正清理 sidecar 时只移除现文件仍在使用的哈希。
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"原始记录文件无法读取：{path}（{type(exc).__name__}）") from None
    starts = [match.start() for match in re.finditer(r"(?m)^## ", text)]
    if not starts:
        # 没有 ## 节的文件（导入或手写语料）不可能装着 latent_append 的记录：跳过，
        # 不能让写回目录里任意一个这样的文件挡住所有记录的清理（issue #67）
        return None
    preamble = text[:starts[0]]
    candidates = []
    for number, start in enumerate(starts):
        end = starts[number + 1] if number + 1 < len(starts) else len(text)
        section = text[start:end]
        scoped = preamble + section if number == 0 else section
        chunks = chunk_heading(scoped)
        hashes = tuple(_chunk_key(chunk) for chunk in chunks)
        bare_hashes = tuple(_chunk_key(chunk) for chunk in chunk_heading(section))
        if record_id in set(hashes) | set(bare_hashes):
            candidates.append({"start": start, "end": end, "section": section,
                               "chunks": chunks, "hashes": hashes})
    if not candidates:
        return None
    if len(candidates) != 1 and len({c["section"].strip() for c in candidates}) != 1:
        raise ValueError(f"recordId 在原文件中对应 {len(candidates)} 个记录节，定位不唯一，拒绝删除")
    # 同一文件里一字不差的重复写入（issue #67）：删哪份都等价，固定删最后一份、保留第一份
    target = candidates[-1]
    target["copies"] = len(candidates)
    if parse_record_time_marker(target["section"]) is None:
        raise ValueError("目标没有 Latent 写回时刻标记；只支持 latent_append 自己写下的记录，"
                         "普通导入语料请继续用 latent_correct 撤回")
    remaining = text[:target["start"]] + text[target["end"]:]
    target["new_bytes"] = remaining.encode("utf-8") \
        if re.search(r"(?m)^## ", remaining) else None
    return target


def _cleanup_confirmation(record_id, snapshots):
    digest = hashlib.sha256()
    digest.update(record_id.encode("ascii"))
    for path, content in sorted(snapshots.items(), key=lambda row: str(row[0])):
        digest.update(str(Path(path).resolve()).encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")
    return f"DELETE-{record_id}-{digest.hexdigest()[:16]}"


def _cleanup_preview_text(section):
    text = re.sub(r"<!--\s*写于\s*[^>]+-->", "", section)
    text = " ".join(text.split())
    return text if len(text) <= _CLEANUP_PREVIEW_LIMIT else text[:_CLEANUP_PREVIEW_LIMIT] + "…"


class MemoryServer:
    """协议层与业务层的接线。持有 index 与 thread store，工具处理器一律薄转发。"""

    def __init__(self, index=None, thread_store=None, search_topN=5, recall_topN=3,
                 corpus_dir=None, weights_path=None, retractions_path=None,
                 supersessions_path=None, entities_path=None, loader=None, time_context=None,
                 source_dirs=None, index_dir=None, startup_notice=None,
                 require_unresolved_review=False, write_dir=None,
                 enable_passive_recall=False, recall_per_day_cap=None,
                 defer_index=False, fact_provider=None):
        # defer_index：只给 --http 用——先拿一份空索引把握手顶起来，真索引由
        # start_background_load() 在后台线程建好再换入（任务卡「HTTP 启动先握手后建索引」）。
        # 此时附属账本（撤回／取代／权重／实体）也留到换入时按新索引接，这里不碰空壳。
        # fact_provider：事实索引的向量提供方；延后加载时空壳上没有提供方，必须由调用方单独给，
        # 否则事实模式会不报错地退成无向量。
        # 两个 topN 分开（2026.07.31 真实语料冒烟后拆的）：显式检索是用户/模型
        # 主动问一件事，多给几条值；换窗召回每次换窗都付一遍，条数要克制
        self.index = index if index is not None else MemoryIndex().build()
        self.loading = bool(defer_index)         # 后台还在建索引：工具调用回“还在建”
        self.loading_since = time.monotonic() if defer_index else None
        self.swap_lock = None                    # HTTP 的串行锁；make_http_server 会接上
        self.thread_store = thread_store if thread_store is not None else ThreadStore()
        self.corpus_dir = corpus_dir
        self.passive_metadata = PassiveMetadataStore(
            Path(corpus_dir) / PASSIVE_METADATA_FILENAME if corpus_dir is not None else None)
        self.unresolved_store = UnresolvedStore(
            Path(corpus_dir) / UNRESOLVED_FILENAME if corpus_dir is not None else None)
        # 便条：页面写、TA 回。默认关，开了页面口子才 enable_notes()（工具表与开场那一段都跟着它）
        self.notes_store = NoteStore(
            Path(corpus_dir) / NOTES_FILENAME if corpus_dir is not None else None)
        self.notes_enabled = False
        self.raw_store = None                    # 聊天原文：配了 --raw-dir 才由 enable_replay() 接上
        self.require_unresolved_review = bool(require_unresolved_review)
        self.search_topN = search_topN
        # 时区：没传就退固定东八区默认值（不会跟着宿主迁移），但 --doctor 会报 WARN。
        # ⚠ 这一份要穿到三处——写回算自然日、召回标日期、检索结果标日期，
        # 少接一处就会出现"当场对、重启错"或"文件对、标签错"的半拉形态
        self.time_context = time_context if time_context is not None else TimeContext.default()
        # stdio 客户端经常丢弃 stderr；启动提醒还要随 initialize instructions 进模型上下文，
        # 否则“打印过 warning”只在我们自己的终端里成立，用户仍然一次都看不见。
        review_notice = ("未解决复核策略：严格模式；完整 latent_append 与 latent_thread_close "
                         "缺 unresolvedOps 时会在核心写盘前拒绝。" if self.require_unresolved_review
                         else "未解决复核策略：兼容模式；旧调用缺 unresolvedOps 时核心写入继续，"
                              "清单回 unresolvedStatus=not_reviewed。")
        self.instructions = (INSTRUCTIONS + "\n" + review_notice
                             + (f"\n\n{startup_notice}" if startup_notice else ""))
        self.recall = SessionRecall(self.index, topN=recall_topN, thread_store=self.thread_store,
                                    time_context=self.time_context,
                                    unresolved_store=self.unresolved_store,
                                    per_day_cap=recall_per_day_cap)
        # 换窗召回记录只给山屋的拍立得看：路径先留着，enable_notes()（开了页面钥匙）才接上
        self.recall_log_path = (Path(corpus_dir) / RECALL_LOG_FILENAME
                                if corpus_dir is not None else None)
        fact_index = fact_cooldown = None
        if enable_passive_recall:
            # 事实模式：显式配了 LATENT_PASSIVE_FACTS，或语料旁的「事实库/」里已有全量回填就启用；
            # 复用主索引的 embedding 提供方。回滚要切回旧版本，只删环境变量关不掉。
            from passive_facts import fact_index_from_env
            fact_index, fact_cooldown = fact_index_from_env(
                fact_provider if fact_provider is not None else
                (getattr(self.index, "provider", None) if getattr(self.index, "embed", False) else None),
                default_root=self._default_fact_root())
        self.passive = PassiveRecallService(
            self.index, metadata_reader=self.passive_metadata.read,
            assemble_candidates=True, fact_index=fact_index, fact_cooldown=fact_cooldown,
        ) if enable_passive_recall else None
        # 部署开关：LATENT_FACT_BACKFILL=off 时不给模型回填工具（已有全量、不想让模型自己补拆的部署）。
        self.fact_backfill_enabled = bool(self.passive) and os.environ.get(
            "LATENT_FACT_BACKFILL", "on").strip().lower() not in {"0", "off", "false", "no"}
        # 写入端旧记录提示（#45 第 2 步）：两个阈值都设了才提示，默认不提示。线要在部署方自己的语料上
        # 标定（tests/supersede_hint_calibration.py）：不同向量模型的分数不是一把尺子。
        self.hint_min = (float(os.environ["LATENT_SUPERSEDE_HINT_MIN"])
                         if os.environ.get("LATENT_SUPERSEDE_HINT_MIN") else None)
        self.hint_lead = (float(os.environ["LATENT_SUPERSEDE_HINT_LEAD"])
                          if os.environ.get("LATENT_SUPERSEDE_HINT_LEAD") else None)
        # 无视率账本只记时间和 recordId，放在语料目录外：那边有自动提交，也不该进语料指纹。
        self.hint_log_path = Path(os.environ.get("LATENT_SUPERSEDE_HINT_LOG")
                                  or Path.home() / ".cache" / "latent-supersede-hints.jsonl")
        self.tools = list(TOOLS) + ([FACT_BACKFILL_TOOL_SCHEMA] if self.fact_backfill_enabled else []) \
            + ([PASSIVE_RECALL_TOOL_SCHEMA] if self.passive else [])
        self.initialized = False
        # 写回与权重持久化（任务卡"记忆写回与权重持久化"）：
        # corpus_dir 是写回的落点，没配就明确拒写；weights_path 没配则权重只活在
        # 内存里（selftest/临时用法），配了就启动时载入、每次检索命中后落盘
        self.index_dir = index_dir
        # write_dir：这支笔自己写的正文落哪个目录。没配就退回旧行为
        # <corpus>/timeline，配了就与语料里别处（宿主客户端自动记的那一档）物理
        # 分开。它只搬**写**的落点，读仍由 --corpus 递归覆盖——所以它必须落在
        # corpus 里面，否则会出现"写得进、检索读不到"这种不报错的失败
        self.write_dir = write_dir
        # source_dirs 只管读取与 HTTP 指纹；它可以包含独立索引目录，但绝不能替代
        # corpus_dir 成为写回落点。未传时退回旧行为，只监听主语料。
        default_dirs = [path for path in (corpus_dir, index_dir) if path is not None]
        self.source_dirs = tuple(source_dirs or default_dirs)
        self.weights_path = weights_path
        # 撤回账本（错误记忆治理闭环）：配了就启动时载入、每次撤回后落盘——
        # 不落盘的话"改过来了"只活一个进程，跟权重当初同一个坑
        self.retractions_path = retractions_path
        if retractions_path is not None and not defer_index:
            self.index.load_retractions(retractions_path)
        # 老部署没有该文件时 load_supersessions 返回 0，全部记录显式视为 current。
        self.supersessions_path = (Path(supersessions_path) if supersessions_path is not None
                                  else (Path(corpus_dir) / ".supersessions.json"
                                        if corpus_dir is not None else None))
        if self.supersessions_path is not None and not defer_index:
            self.index.load_supersessions(self.supersessions_path)
        if weights_path is not None and not defer_index:
            self.index.load_weights(weights_path)
        # 实体标注（图谱可插拔升级）：语料目录下有 .entities.json 就接上——
        # 实体边在 build 时算，接上后要重建一次索引才生效
        self.entities_path = entities_path
        if entities_path is not None and not defer_index and self.index.load_entities(entities_path):
            self.index.build()
        # loader：怎么从盘上重建索引（常驻 HTTP 形态的重读用）。stdio 懒加载
        # 每次调用重读语料所以用不上；不传则常驻形态检测到语料变化时明确不重读
        self.loader = loader
        # 启动时也接一次：索引不是被替换才需要这一份时区，它从第一次检索起就要用
        self.index.time_context = self.time_context
        # 本进程自己写过哪些语料文件（常驻 HTTP 形态的指纹记账用）。
        # 为什么要精确到路径而不是"handle 之后重算一遍指纹"：那样会把**同一个请求
        # 窗口里用户手动上传的 md 一起吞进基线**，那次上传再也不触发重读——
        # 正好是自动重读这个特性要治的静默形态（2026.08.03 外部评审指出的竞态）
        self.written_paths = set()

    def _sync_index_consumers(self):
        """索引对象被整份替换后，同步所有长生命周期只读消费者。"""
        self.recall.index = self.index
        # 检索层判"今天几号"（插件隐藏、换窗召回）要用服务端这一份时区，不能自己退默认值。
        # ⚠ 这里必须判空：重建索引前会先 `self.index = None` 再调本方法把消费者断开
        # （为的是不让旧库和新库的内存峰值叠在一起），那一趟进来没有索引可接。
        if self.index is not None:
            self.index.time_context = self.time_context
        if self.passive is not None:
            self.passive.set_index(self.index)

    def _reload_from_disk(self):
        """从盘上整库重建索引：校准、cleanup、增量出错的兜底，以及常驻 HTTP 外部变化走不了增量时。

        治的是 supergateway 时代那条实测过的静默坑：常驻 server 只在启动时读一次
        语料，手动上传进目录的 md 一条都看不到、不报错，直到重启。能这么重建的
        前提是**内存里没有只活在内存的账**：写回落盘（append_record）、撤回落盘
        （每次 correct 后 save_retractions）、权重落盘（每次 search 后 save_weights），
        重建后按各自的 sidecar 路径重新接上即可，无损。
        SessionRecall 只换 index 引用，会话内状态（距上次召回的字数）保留。"""
        # HTTP 调用方持有串行锁：先断开全部消费者，再分配新库。
        # 不保留旧库作回滚，否则仍然是旧库＋新库的重建峰值。
        self.index = None
        self._sync_index_consumers()
        try:
            self.index = (self.loader() if self.loader is not None
                          else load_corpus(self.source_dirs))
            if self.retractions_path is not None:
                self.index.load_retractions(self.retractions_path)
            if self.supersessions_path is not None:
                self.index.load_supersessions(self.supersessions_path)
            if self.weights_path is not None:
                self.index.load_weights(self.weights_path)
            if self.entities_path is not None and self.index.load_entities(self.entities_path):
                self.index.build()
        except Exception as exc:
            # sidecar 失败也不能发布半成品；只报异常类型，避免带出语料或凭证。
            self.index = None
            raise ToolError(
                f"索引重建失败（{type(exc).__name__}），检索暂不可用。"
                "已完成的文件写入或清理不会回滚，请先核对磁盘结果，不要直接重复写入；"
                "修复文件或资源问题后，下次请求会重试加载。") from None
        self._sync_index_consumers()

    def start_background_load(self, on_error=None):
        """后台线程建真索引，建好后一次性换入；返回线程（自检要 join）。只给 defer_index 的服务用。

        ⚠ `loader()` 与四个附属账本都在**锁外**、只碰新建的那份索引——放进锁里握手又会被挡住，
        等于没改。换入那一下才拿 HTTP 的串行锁。加载期间写工具一律被 `_call_tool` 拒掉，
        所以账本文件在这段时间里不会被我们自己改。
        失败不崩：`index` 置空、`loading` 放下，之后的请求走既有的“重建失败回 503、下次请求重试”。"""
        def run():
            new, failure = None, None
            try:
                new = self.loader() if self.loader is not None else load_corpus(self.source_dirs)
                if self.retractions_path is not None:
                    new.load_retractions(self.retractions_path)
                if self.supersessions_path is not None:
                    new.load_supersessions(self.supersessions_path)
                if self.weights_path is not None:
                    new.load_weights(self.weights_path)
                if self.entities_path is not None and new.load_entities(self.entities_path):
                    new.build()
            except Exception as exc:                 # noqa: BLE001（后台线程不许把异常吞成沉默）
                new, failure = None, exc
            with (self.swap_lock or threading.Lock()):
                self.index = new
                self._sync_index_consumers()
                self.loading = False
            if failure is not None and on_error is not None:
                on_error(failure)
        t = threading.Thread(target=run, name="latent-index-load", daemon=True)
        t.start()
        return t

    def loading_notice(self):
        seconds = int(time.monotonic() - (self.loading_since or time.monotonic()))
        return (f"索引还在建（已 {seconds} 秒）：服务刚启动，正在读语料。语料多的机器一般一分钟内好，"
                "这不是故障，也不是记忆丢了，请稍后再试。")

    def _refresh_after_write(self, paths=None):
        """正文写入后更新索引；常驻与测试路径同一语义。

        给了 paths（append／supersede／correct 带更正）：只把这次写进来的新块增量挂上
        （增量构建卡 C 步），到校准阈值就从盘上整库重建。没给 paths（cleanup 删块）一律
        整库重建。增量途中出错，内存结构可能半新半旧，同样整库重建兜底。"""
        if paths is not None and self.index is not None:
            try:
                added = self._index_changed_files(paths)
            except Exception:
                added = None
            if added is not None and not self.index.needs_calibration():
                return
        self._reload_from_disk()

    def _sync_external(self, paths):
        """常驻 HTTP 发现外部改了语料文件（推送器、云端经 git 同步落盘）：按文件增量换块，
        撤回账本、变迁账本、权重照整库重读那样从盘上接回（外部同步也可能改了它们）。
        出错、有实体标注文件（实体边只在整库 build 时算）或到校准阈值，整库重读（外部同步卡第三节）。
        ⚠ 看的是文件在不在，不是配没配：命令行入口总会把 entities_path 指到 `<语料>/.entities.json`。"""
        if self.index is not None and not (self.entities_path and Path(self.entities_path).exists()):
            try:
                ok = self._index_changed_files(paths) is not None
                if ok:
                    index = self.index
                    if self.retractions_path is not None:
                        index.retracted, index.retraction_log = set(), {}
                        index.load_retractions(self.retractions_path)
                    if self.supersessions_path is not None:
                        index.load_supersessions(self.supersessions_path)
                    if self.weights_path is not None:
                        index.weights = [1.0] * len(index.chunks)
                        index.load_weights(self.weights_path)
            except Exception:
                ok = False
            if ok and not self.index.needs_calibration():
                return
        self._reload_from_disk()

    def _index_changed_files(self, paths):
        """按文件比对切块结果，把索引里这些文件的块换成盘上现在的（外部同步卡第三节）。

        每个文件按全量加载同一段代码（_file_info／_file_chunks）重新切块，新块的 meta 才与
        重启后给的一致，再与索引里这个文件现有的块比：原有块按顺序原样都在、只多出新块，只挂
        新块（C 步写法）；否则旧块整份退场、新块整份按文件顺序进来（正文没变的算搬家，见
        MemoryIndex.replace_chunks）；文件没了就只退场。返回新进的块数（不含搬家）。"""
        index = self.index
        roots = [Path(d).resolve() for d in self.source_dirs]
        window_ts = index.__dict__.setdefault("_window_ts", {})
        window_date = index.__dict__.setdefault("_window_date", {})
        retire, items = [], []
        for p in dict.fromkeys(Path(path).resolve() for path in paths):
            if p.suffix != ".md" or p.name in _MARKDOWN_SIDECARS \
                    or not any(root == p.parent or root in p.parents for root in roots):
                continue        # 关系账本等 sidecar、或读取根之外的文件：重启也不会进库
            key = str(p)
            # 没有块路径的块（不是 load_corpus 建的）退回按文件名认，同 C 步
            old = [i for i, (q, m) in enumerate(zip(index.paths, index.meta))
                   if q == key or (q is None and m.get("source") == p.name)]
            chunks = []
            if p.exists():
                info = _file_info(p, p.read_text(encoding="utf-8"), p.stat().st_mtime,
                                  index.date_order)
                _note_window(info, window_ts, window_date)
                chunks = [(c, m, key) for c, m in
                          _file_chunks(p, info, index.date_order, window_ts, window_date)]
            if [_chunk_key(c) for c, _, _ in chunks[:len(old)]] == \
                    [_chunk_key(index.chunks[i]) for i in old]:
                items += chunks[len(old):]
            else:
                retire += old
                items += chunks
        if not retire and not items:
            return 0
        added = index.replace_chunks(retire, items)
        if self.supersessions_path is not None:
            # 变迁账本按 meta 重算 superseded 集合与 status；新块、搬家的块都要对号
            index.load_supersessions(self.supersessions_path)
        return added

    # ---------- 八个工具：协议接线；未解决的解析与状态变化仍在独立模块 ----------

    def _tool_memory_search(self, args, now=None):
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query 必填且不能为空")
        variant = args.get("queryVariant")
        if variant is not None and (not isinstance(variant, str) or not variant.strip()):
            raise ToolError("queryVariant 若提供，必须是非空字符串")
        record_id = args.get("recordId")
        if record_id is not None:
            return self._read_record(record_id)
        queries = [query] + ([variant] if variant is not None else [])
        # 云端向量一次请求就是一个网络往返：原问法、改述一起取，查正文和查事实库共用。
        self.index.prime_query_vectors(queries)
        try:
            return self._search(args, query, variant, queries)
        finally:
            self.index.clear_primed_query_vectors()

    def _search(self, args, query, variant, queries):
        top_n = int(args.get("topN", self.search_topN))
        historical = any(has_history_intent(q) for q in queries)
        results = self.index.retrieve_queries(
            queries, topN=top_n, include_superseded=historical) \
            if variant is not None else self.index.retrieve(
                query, topN=top_n, include_superseded=historical)
        # 明确历史意图：命中链中任一节点即补齐整链。无历史词时仍默认只取 current；
        # 只有可靠词面在同一显式链命中至少两个 recordId，才走用户指定的第二个例外。
        roots = set()
        if historical:
            roots = {self.index.chain_record_ids(r["meta"].get("record_id"))[0]
                     for r in results
                     if r["meta"].get("record_id") in self.index.supersession_log}
        else:
            # 明确问“现在／当前”且无历史词：只给 current，不走同链多命中展开（issue #58）。
            for q in queries:
                if not has_current_intent(q):
                    roots.update(self.index.matching_supersession_roots(q))
        if roots:
            linked = [r for r in results
                      if (r["meta"].get("record_id") in self.index.supersession_log
                          and self.index.chain_record_ids(r["meta"].get("record_id"))[0] in roots)]
            # “同链多节点命中”可能只命中已 superseded 的 A/B，默认候选中没有任何链节点。
            # 此时仍要以已确认的链根补一个种子，否则 roots 虽判中，整链却没有入口。
            linked_roots = {self.index.chain_record_ids(r["meta"].get("record_id"))[0]
                            for r in linked}
            for root in sorted(roots - linked_roots):
                hidden = self.index.hidden_indices()
                idx = next((i for i, meta in enumerate(self.index.meta)
                            if meta.get("layer", "timeline") == "timeline"
                            and meta.get("record_id") == root
                            and i not in self.index.retracted and i not in hidden), None)
                if idx is not None:
                    linked.append({"id": idx, "text": self.index.chunks[idx],
                                   "meta": self.index.meta[idx], "score": 0.0,
                                   "weight": self.index.weights[idx]})
            unlinked = [r for r in results if r not in linked]
            results = self.index.expand_supersession_chains(linked) + unlinked
        if self.weights_path is not None:
            # 用进落盘：retrieve 的副作用是命中块 +weight_boost，不落盘的话
            # server 一重启就归零——权重持久化的"存"这半就在这一行
            self.index.save_weights(self.weights_path)
        miss_rate = min(query_miss_rate(self.index, q) for q in queries)
        note = miss_rate_note(miss_rate)
        if not results:
            # 可靠命中门槛（验收反馈）：低相关不硬凑。这句要同时做两件事——
            # 说清"查过了、真没有"，并明确解锁如实回答（instructions 堵的是
            # "没查就说没记录"，查过之后的"没有"是诚实，不是那句被堵的话术）。
            # 例外是"问法太泛"：问法的每个词库里都有、全都太常见、被候选闸挡下，库里其实有含
            # 这些词的记录，这时不能说"没有相关记录"，改说分不出是哪一条、要补具体的词。
            # 有一个词库里从没出现过（编造题的典型形态）就仍走下面的"没有"。
            # 两种都以"没有可靠命中"开头，下游按这个前缀认空手。
            if any(self.index.query_too_common(q) for q in queries):
                raise ToolError(
                    "没有可靠命中：问法太泛——这个说法里的词在记忆库中都太常见，很多条记录都有，"
                    "分不出要找的是哪一条；这不等于库里没有这件事，也不说明有。"
                    + ("你已经带 queryVariant 重试过了，仍分不出是哪一条——请停止检索，如实告诉对方"
                       "没找到/记不清，可以请对方补一个具体的细节，不要拿沾边内容凑答案。"
                       if variant is not None else
                       "你已经查过一次；最多再试一次：保留原 query，在 queryVariant 里补一个更具体"
                       "的词（人、地、物、事或日期）。")
                    + (" " + note if note else ""))
            retry = ("你已经带 queryVariant 重试过了——第二次仍没找到，请停止检索并"
                     "如实告诉对方没找到/记不清，不要拿沾边内容凑答案。") \
                if variant is not None else \
                ("你已经查过一次；最多再试一次：保留原 query，把更具体的说法放进 "
                 "queryVariant（人名、物件、地点或当时可能用过的词）。")
            raise ToolError("没有可靠命中：记忆库里没有与这个说法词面或语义相关的记录。"
                            + retry + (" " + note if note else ""))
        # 缺失率标注（2026.08.01，第二份外部反馈标定）：**不改变返回什么**，
        # 只在结果后面附一句可核对的话。真实威胁是"库里没有却返回了五条真记忆、
        # 模型拿去圆"，而这个判断只有读到内容的模型能下——机制层负责把不确定性
        # 摆到台面上，不负责替它拒绝。
        # 拼接走 annotate_block（库函数），外壳仍然只是转发+组合调用，不自己拼字符串
        previews = dialogue_previews(self.index, results, queries)
        text = annotate_block(format_recall_block(previews, time_context=self.time_context),
                              miss_rate)
        if self.passive is None:
            return text
        text += self._search_fact_lines(queries, results)
        # 有些宿主只向模型投递 structuredContent；两种消费路径都必须包含正文。
        # 保留 passiveRecall 原始来源字段，让宿主照常识别主动检索已覆盖的记录。
        structured = self.passive.search_metadata(results)
        structured["text"] = text
        return {"text": text, "structuredContent": structured}

    def _search_fact_lines(self, queries, results, top=SEARCH_FACT_TOP):
        """主动检索顺带查事实库：时间线块长、一块装好几件事，问「为什么」时原因常埋在没排上来的块里，
        而事实库里那一句短、排得上。只补上面片段没带出来的块里的事实，来源块撤回、取代的不给；
        事实库没开、没建好或向量出错都返回空串，不影响正文。不加权、不进冷却。"""
        facts = getattr(self.passive, "fact_index", None)
        if facts is None or getattr(facts, "provider", None) is None or not facts.ready:
            return ""
        shown = {r["meta"].get("record_id") for r in results} - {None}
        live = self.passive._live_blocks()

        def exclude(row):
            block = row["meta"].get("block")
            if not block or block in shown:
                return True
            return live is not None and block not in live[0]

        floor = SEARCH_FACT_FLOOR
        if not os.environ.get("LATENT_SEARCH_FACT_FLOOR"):
            from passive_facts import fact_floor
            floor = max(floor, fact_floor(facts.provider))
        # 查正文时算过的向量直接用；两边不是同一个提供方时不能混用，由事实库自己算。
        index = getattr(self, "index", None)
        primed = (getattr(index, "_primed_query_vectors", None) or {}
                  if getattr(index, "provider", None) is facts.provider else {})
        best = {}
        try:
            facts.reload_if_changed()
            for q in queries:
                for row, score in facts.ranked(q, exclude=exclude, top=top, qv=primed.get(q)) or []:
                    if score >= floor and score > best.get(row["id"], (None, -1))[1]:
                        best[row["id"]] = (row, score)
        except Exception as exc:     # 事实库只是补充，坏了不连累正文
            print(f"latent_search 查事实库失败：{type(exc).__name__}", file=sys.stderr)
            return ""
        picked = sorted(best.values(), key=lambda item: -item[1])[:top]
        if not picked:
            return ""
        lines = ["", "【相关的小事】事实库里和这个问法接近、但上面片段没带出来的几句（一句一件事，"
                     "括号里是出处 recordId；要看前后文，就带上这个 recordId 再查）："]
        for row, _score in picked:
            meta = row["meta"]
            day = meta.get("event_date") or meta.get("written") or "时间未知"
            lines.append(f"- [{day}] {row['text']}（recordId={meta['block']}）")
        return "\n".join(lines)

    def _record_rows(self, record_id):
        """recordId → 库里的块下标，按原顺序；撤回的不给。"""
        if not (isinstance(record_id, str) and re.fullmatch(r"[0-9a-f]{16}", record_id)):
            raise ToolError("recordId 必须是 16 位小写十六进制，从片段标签里抄")
        hidden = self.index.hidden_indices()
        picked = [i for i, meta in enumerate(self.index.meta)
                  if i not in self.index.retracted and i not in hidden
                  and (meta.get("record_id") == record_id
                       or record_id in (meta.get("record_id_aliases") or ())
                       or _chunk_key(self.index.chunks[i]) == record_id)]
        if not picked:
            raise ToolError(f"没有可读的记录：recordId={record_id} 不在库里，或已经撤回。")
        return picked

    def _read_record(self, record_id):
        """按 recordId 读一条记录的全文：检索片段只给前一截，读全文走这里。
        同一 recordId 切成几块的按原顺序接起来；撤回的不给，被取代的照给但标出来。"""
        picked = self._record_rows(record_id)
        rows = [{"id": i, "text": self.index.chunks[i], "meta": self.index.meta[i], "score": 0.0,
                 "weight": self.index.weights[i]} for i in picked]
        text = format_recall_block(rows, max_item_chars=None, time_context=self.time_context)
        return text.replace("【最近记忆召回】", "【记录全文】", 1)

    def _tool_passive_recall(self, args, now=None):
        """宿主隐藏入口；程序准入后返回经来源核验的 W4 现场资料。"""
        if self.passive is None:
            raise ToolError("自动浮现宿主入口未启用")
        try:
            candidate = self.passive.candidate(args)
        except PassiveRecallRequestError as exc:
            raise ToolError(str(exc))
        return {"text": "自动浮现已完成只读准入与现场资料组装。",
                "structuredContent": candidate}

    @staticmethod
    def _session_start_failure_reason(exc):
        """把读取异常归到用户能行动的方向，不回显可能含正文的异常消息。"""
        if isinstance(exc, FileNotFoundError):
            return "文件不存在或路径错误"
        if isinstance(exc, PermissionError):
            return "文件不可读（权限不足）"
        if isinstance(exc, json.JSONDecodeError):
            return "会话线索文件不是合法 JSON"
        if isinstance(exc, UnicodeError):
            return "文件编码读取失败"
        return "文件读取失败"

    def _tool_session_start(self, args, now=None):
        try:
            block = self.recall.on_session_start(now=now)
        except (OSError, UnicodeError, json.JSONDecodeError) as first:
            reason = self._session_start_failure_reason(first)
            print(f"session_start 第一次{reason}，自动重试：{type(first).__name__}",
                  file=sys.stderr)
            try:
                block = self.recall.on_session_start(now=now)
            except (OSError, UnicodeError, json.JSONDecodeError) as second:
                second_reason = self._session_start_failure_reason(second)
                print(f"session_start 重试后仍{second_reason}：{type(second).__name__}",
                      file=sys.stderr)
                raise ToolError(
                    "session_start 读取记忆失败：自动重试 1 次后仍失败（首次 "
                    f"{type(first).__name__}，重试 {type(second).__name__}；{second_reason}）。"
                    "服务端没有返回空结果，而是执行失败。请检查 --corpus、--threads "
                    "指向的路径、文件可读性与服务端日志。") from None
        if block is None:
            # 新库的正常状态，不是故障：不回 isError，免得新用户第一场会话先看见一个报错。
            return ("记忆库还是空的，这是新库的正常状态，没有可召回的内容。之后对话里出现值得长期"
                    "记住的事，用 latent_append 写进去，下次开场就能召回。")
        return block

    def _unresolved_after_core(self, args, source):
        """核心写入后的清单复核；失败分类可见，但绝不反咬已经成功的正文／thread。"""
        if "unresolvedOps" not in args:
            return ("unresolvedStatus=not_reviewed：本次旧式调用没有提供 unresolvedOps，"
                    "核心写入已成功，未解决清单没有经过复核。")
        try:
            status, changed = self.unresolved_store.apply(args.get("unresolvedOps"), source)
        except UnresolvedRequestError as exc:
            return ("unresolvedStatus=blocked；失败类型=request_invalid："
                    f"{exc}。核心写入已成功；请修正参数后只用 latent_unresolved 重试，"
                    "不要重复 append 正文。")
        except UnresolvedStoreError as exc:
            return ("unresolvedStatus=blocked；失败类型=store_unavailable："
                    f"{exc}。这是服务端清单文件的问题，不是本次正文的问题；"
                    "请先修复清单，再只用 latent_unresolved 重试，不要重复 append 正文。")
        detail = f"（{'、'.join(changed)}）" if changed else ""
        return f"unresolvedStatus={status}{detail}。"

    def _require_unresolved_field(self, args):
        if self.require_unresolved_review and "unresolvedOps" not in args:
            raise ToolError(
                "服务器启用了 --require-unresolved-review：本次尚未写盘。请补 "
                "unresolvedOps；无变化也要传 [{\"action\":\"none\"}]。")

    def _preflight_unresolved(self, args):
        """只验证未解决操作能否应用；不生成 ID、不调用 apply、不写 sidecar。"""
        if "unresolvedOps" not in args:
            if self.require_unresolved_review:
                raise ToolError(_append_input_error(
                    "服务器启用了 --require-unresolved-review：预检未通过。请补 unresolvedOps；"
                    "无变化也要明确传 none。", "unresolved"))
            return "not_reviewed"
        try:
            normalized = validate_ops(args.get("unresolvedOps"))
            current = self.unresolved_store.read()
        except UnresolvedRequestError as exc:
            raise ToolError(_append_input_error(str(exc), "unresolved")) from None
        except UnresolvedStoreError as exc:
            raise ToolError(f"未解决清单无法预检：{exc}") from None
        if normalized == [{"action": "none"}]:
            return "reviewed"
        if self.unresolved_store.path is None:
            raise ToolError("未解决清单无法预检：服务器没有配置未解决清单路径")
        known = {item.id for item in current}
        for op in normalized:
            if op["action"] == "open":
                continue
            item_id = op["id"]
            if item_id not in known:
                raise ToolError(_append_input_error(
                    f"没有找到未解决事项 {item_id}", "unresolved"))
            if op["action"] == "close":
                known.remove(item_id)
        return "would_update"

    def _record_for_passive(self, record_id, *, error_category="repair"):
        """按权威正文与撤回状态定位唯一记录；不拿 sidecar 或相似文本补位。"""
        matches = [(idx, chunk, meta) for idx, (chunk, meta) in enumerate(
            zip(self.index.chunks, self.index.meta))
            if meta.get("layer", "timeline") == "timeline" and _chunk_key(chunk) == record_id]
        if len(matches) != 1:
            reason = "没有找到" if not matches else "找到多条"
            raise ToolError(_append_input_error(
                f"按 recordId={record_id} {reason}原始记录；正文可能被手工改过，"
                "请先 latent_search 定位，不要猜着补辅助内容", error_category))
        idx, text, meta = matches[0]
        if idx in self.index.retracted:
            raise ToolError(_append_input_error(
                f"recordId={record_id} 已撤回，passiveStatus=invalidated；不能补辅助内容",
                error_category))
        return idx, text, meta

    def _passive_record_lookup(self, record_id):
        matches = [(idx, chunk, meta) for idx, (chunk, meta) in enumerate(
            zip(self.index.chunks, self.index.meta)) if _chunk_key(chunk) == record_id]
        if len(matches) != 1:
            return None
        idx, text, meta = matches[0]
        try:
            passive_scope = self.passive_metadata.read().get(record_id, {}).get("scope", "general")
        except ValueError:
            return None
        return {"state": "retracted" if idx in self.index.retracted else "active",
                "text": text, "meta": meta, "scope": passive_scope,
                "sourceSignature": source_signature(text)}

    @staticmethod
    def _record_index_status(index_write_dir, record_id, record_text):
        """只把能逐条映回当前正文的推荐索引算作可核验，不信文件名本身。"""
        paths = list(index_write_dir.glob(f"*_record_{record_id}_item_*.md"))
        if not paths:
            return "missing"
        reverse_labels = {value: key for key, value in _INDEX_EVIDENCE_LABELS.items()}
        found = False
        try:
            for path in paths:
                content = path.read_text(encoding="utf-8")
                if "原文证据索引" not in content:
                    return "unverified"
                for line in content.splitlines()[1:]:
                    if "：" not in line:
                        continue
                    label, values = line.split("：", 1)
                    kind = reverse_labels.get(label)
                    if kind is None:
                        return "unverified"
                    for quote in values.split("；"):
                        validate_index_evidence([{"type": kind, "quote": quote}], [record_text])
                        found = True
        except (OSError, UnicodeError, ValueError):
            return "unverified"
        return "verified" if found else "unverified"

    def _plan_passive(self, args, record_id, record_text, *, evidence_ready):
        """返回完整 sidecar 替换计划；校验失败前不产生半份账本。"""
        if args.get("passive") is None:
            return None, "not_requested", None
        if not evidence_ready:
            raise ValueError("passive 需要可核验的 indexEvidence；请按同一 recordId 补齐")
        records = self.passive_metadata.read()
        entry = validate_passive(
            args.get("passive"), record_id=record_id, record_text=record_text,
            record_lookup=self._passive_record_lookup,
            allowed_scopes=self.passive_metadata.allowed_scopes,
            prior=records.get(record_id), known_records=records.values())
        return self.passive_metadata.plan_put(entry), "ready", entry

    @staticmethod
    def _plan_append_indexes(args, body_plan, index_write_dir):
        """完整写回的索引计划；预检与真写共用，缺证据是合法 pending。"""
        if args.get("indexEvidence") is not None and args.get("indexSummaries") is not None:
            raise ValueError("indexEvidence 与旧字段 indexSummaries 只能选一个")
        if args.get("indexEvidence") is not None:
            evidence = validate_index_evidence(
                args.get("indexEvidence"),
                [args.get("text") or "", args.get("current_state") or ""])
            summaries = [render_index_evidence(evidence, body_plan["local_date"])]
            record_id = body_plan["record_id"]
        elif args.get("indexSummaries") is not None:
            summaries = validate_index_summaries(
                args.get("indexSummaries"), args.get("text") or "",
                args.get("current_state") or "", body_plan["local_date"])
            record_id = None
        else:
            return [], "pending"
        return (plan_index_records(
            index_write_dir, summaries, body_plan["window"], body_plan["local_date"],
            record_id=record_id), "indexed")

    def _tool_memory_append_preflight(self, args, now, index_write_dir, fallback_index):
        """复用真写计划但停在 commit 前；返回值明确声明零写入。"""
        record_id_arg = args.get("recordId")
        if record_id_arg is not None:
            if args.get("text") is not None or args.get("current_state") is not None:
                raise ToolError(_append_input_error(
                    "补齐预检只传 recordId＋indexEvidence／passive；不要重复 text 或 current_state",
                    "repair"))
            if not isinstance(record_id_arg, str) or not re.fullmatch(r"[0-9a-f]{16}", record_id_arg):
                raise ToolError(_append_input_error(
                    "recordId 必须是此前 latent_append 返回的 16 位小写十六进制标识",
                    "repair"))
            _, record_text, record_meta = self._record_for_passive(record_id_arg)
            index_source_status = self._record_index_status(
                index_write_dir, record_id_arg, record_text)
            indexed = index_source_status == "verified"
            if index_source_status == "unverified":
                raise ToolError(_append_input_error(
                    "已有索引无法逐条映回当前正文，拒绝把它当作 passive 来源；"
                    "请先修复冲突索引", "evidence"))
            if indexed and args.get("passive") is None:
                return (f"预检通过：preflightStatus=ready；recordId={record_id_arg} 已有索引，"
                        "indexStatus=indexed；passiveStatus=not_requested；本次零写入，"
                        "无需重复补索引。")
            try:
                local_date = record_meta.get("local_date") or self.time_context.local_date(now)
                plans = []
                if args.get("indexEvidence") is not None:
                    evidence = validate_index_evidence(args.get("indexEvidence"), [record_text])
                    if not indexed:
                        plans = plan_index_records(
                            index_write_dir, [render_index_evidence(evidence, local_date)],
                            record_meta.get("window") or 0, local_date,
                            record_id=record_id_arg)
                elif not indexed and args.get("passive") is None:
                    validate_index_evidence(None, [record_text])
                passive_plan, passive_status, entry = self._plan_passive(
                    args, record_id_arg, record_text,
                    evidence_ready=indexed or args.get("indexEvidence") is not None)
            except ValueError as exc:
                raise ToolError(_append_input_error(str(exc), "evidence")) from None
            except OSError as exc:
                raise ToolError(str(exc)) from None
            revision = f"；revision={entry['revision']}" if entry else ""
            return (f"预检通过：preflightStatus=ready；补索引／元数据 recordId={record_id_arg}；"
                    f"预计写入 {len(plans)} 个索引文件；indexStatus=indexed；"
                    f"passiveStatus={passive_status}{revision}；本次零写入。")

        try:
            self._require_unresolved_field(args)
        except ToolError as exc:
            raise ToolError(_append_input_error(str(exc), "unresolved")) from None
        try:
            body_plan = plan_append_record(
                self.corpus_dir, args.get("text") or "", args.get("current_state") or "",
                window=args.get("window"), now=now, time_context=self.time_context,
                write_dir=self.write_dir)
        except ValueError as exc:
            raise ToolError(_append_input_error(str(exc), "full")) from None
        except OSError as exc:
            raise ToolError(str(exc)) from None
        category = "exclusive" if (args.get("indexEvidence") is not None
                                   and args.get("indexSummaries") is not None) \
            else ("evidence" if args.get("indexEvidence") is not None else "summary")
        try:
            index_plans, index_status = self._plan_append_indexes(
                args, body_plan, index_write_dir)
            _, passive_status, entry = self._plan_passive(
                args, body_plan["record_id"], body_plan["record_text"],
                evidence_ready=args.get("indexEvidence") is not None)
        except ValueError as exc:
            raise ToolError(_append_input_error(str(exc), category)) from None
        except OSError as exc:
            raise ToolError(str(exc)) from None
        unresolved_status = self._preflight_unresolved(args)
        pending = ("；写入后需只传 recordId＋indexEvidence 补索引"
                   if index_status == "pending" else "")
        revision = f"；revision={entry['revision']}" if entry else ""
        hint = (f"；未配置 --index-dir，预计使用兼容路径 {index_write_dir}"
                if fallback_index else "")
        return (f"预检通过：preflightStatus=ready；预计写入第 {body_plan['window']} 个窗口"
                f"（{body_plan['path'].name}），recordId={body_plan['record_id']}；"
                f"预计索引文件={len(index_plans)}；indexStatus={index_status}{pending}；"
                f"passiveStatus={passive_status}{revision}；"
                f"unresolvedStatus={unresolved_status}{hint}；本次零写入。")

    def _tool_memory_append(self, args, now=None):
        """写回正文后，把随附的 facts 追加进事实库增量（落档时顺手提炼）。

        facts 先整批校验，格式不对连正文都不写，免得正文进了、事实半截；事实库没配置成目录时
        正文照写，回执里明说事实没进库。"""
        facts = args.get("facts")
        core_args = {k: v for k, v in args.items() if k != "facts"}
        root = (getattr(getattr(self.passive, "fact_index", None), "root", None)
                if self.passive else None) or self._default_fact_root()
        if facts is not None:
            try:
                from passive_facts import append_facts
                import tempfile
                with tempfile.TemporaryDirectory() as probe:   # 只校验，不落盘
                    append_facts(probe, "probe", "2000-01-01", "0" * 16, facts)
            except ValueError as e:
                raise ToolError(_append_input_error(f"facts 格式不对：{e}", "facts")) from None
        result = self._tool_memory_append_core(core_args, now=now)
        if core_args.get("mode", "write") != "write" or core_args.get("recordId"):
            return result
        found = re.search(r"recordId=([0-9a-f]{16})", result)
        hint = self._supersede_hint(found.group(1), now) if found else ""
        if facts is None:
            return result + hint
        if root is None or found is None:
            return result + " factsStatus=not_saved（没有语料目录，事实无处可落）。" + hint
        from passive_facts import append_facts
        local_date = self.time_context.local_date(now if now is not None else time.time())
        side = os.environ.get("LATENT_FACTS_SIDE") or "local"
        try:
            n = append_facts(root, side, local_date, found.group(1), facts)
        except (ValueError, OSError) as e:
            return result + f" factsStatus=failed：{e}（正文已保存，事实可用同一批内容重试）。" + hint
        return result + f" factsStatus=saved（{n} 条进事实库）。" + hint

    def _supersede_hint(self, record_id, now=None):
        """写入端旧记录提示（#45 第 2 步）：拿新记录现成的向量和现行、不是同一天的 timeline 记录比，分得开才提。

        零额外请求、只读索引；正文已经写成功，这里出任何错都只是不提示。提示记进账本（只记时间和 recordId）。"""
        if self.hint_min is None or self.hint_lead is None or self.index is None:
            return ""
        try:
            idx = next((i for i, meta in enumerate(self.index.meta)
                        if meta.get("layer", "timeline") == "timeline"
                        and meta.get("record_id") == record_id), None)
            if idx is None:
                return ""
            sims = self.index.record_similarities(idx)
            scored = sorted(((sims[i], i) for i in self.index.supersede_pool(idx)),
                            key=lambda row: (-row[0], row[1]))
            picked = [i for _score, i in pick_supersede_hint(scored, self.hint_min, self.hint_lead)]
        except Exception as exc:
            print(f"写入端旧记录提示没算成：{type(exc).__name__}", file=sys.stderr)
            return ""
        if not picked:
            return ""
        ids = [self.index.meta[i].get("record_id") for i in picked]
        self._hint_log({"at": int(time.time() if now is None else now), "record": record_id,
                        "candidates": ids})
        items = []
        for i, rid in zip(picked, ids):
            lines = self.index.chunks[i].splitlines()
            state = next((line[len("当下状态："):].strip() for line in reversed(lines)
                          if line.startswith("当下状态：")), None)
            if state is None:   # 不是 latent_append 写的记录没有这一行，给个开头让模型认得出是哪条
                head = next((line.strip() for line in lines
                             if line.strip() and not line.startswith(("#", "<!--"))), "")
                state = "开头：" + head[:60]
            else:
                state = "当时的状态：" + state
            day = self.index.meta[i].get("local_date") or "日期不明"
            items.append(f"recordId={rid}（{day}，{state}）")
        target = "它" if len(ids) == 1 else "其中某条"
        return (f" supersedeHint：库里有 {len(ids)} 条现行记录和这条很像，可能是同一件事较早的状态——"
                + "；".join(items)
                + f"。如果这条新记录取代了{target}，调 latent_supersede 只补链：supersedes＝那条的 recordId，"
                  f"by={record_id}，不带 text；不是就什么都不用做。")

    def _hint_log(self, row):
        try:
            self.hint_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.hint_log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError as exc:
            print(f"旧记录提示账本没写成：{type(exc).__name__}", file=sys.stderr)

    def _mark_hint_linked(self, old_record_id, new_record_id, now=None):
        """只补链对上了之前的提示，就在账本里记一笔已补链；没提示过的不记。"""
        try:
            rows = [json.loads(line) for line in self.hint_log_path.read_text(
                encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError):
            return
        if any(row.get("record") == new_record_id and old_record_id in row.get("candidates", ())
               for row in rows):
            self._hint_log({"at": int(time.time() if now is None else now),
                            "linked": new_record_id, "supersedes": old_record_id})

    def _default_fact_root(self):
        """事实库默认放在语料目录旁边的「事实库」：配了语料就有地方落事实，新用户不用另配。"""
        if getattr(self, "corpus_dir", None) is None:
            return None
        return Path(self.corpus_dir).resolve().parent / "事实库"

    def _tool_memory_append_core(self, args, now=None):
        mode = args.get("mode", "write")
        if mode not in {"write", "preflight"}:
            raise ToolError(_append_input_error(
                "mode 只能是 write 或 preflight；省略时默认 write", "mode"))
        if self.corpus_dir is None:
            # 不静默写进内存了事：内存态的"记住了"会随进程一起死，那是
            # "失败得像成功"——宁可让模型看到明确的失败原因
            raise ToolError("服务器没有配置可写的语料目录（--corpus），写不了回。"
                            "这条记忆不会被保存，请提醒用户检查 MCP 配置。")
        fallback_index = self.index_dir is None
        index_write_dir = Path(self.index_dir) if self.index_dir is not None \
            else Path(self.corpus_dir) / "index"
        if mode == "preflight":
            return self._tool_memory_append_preflight(
                args, now, index_write_dir, fallback_index)
        record_id_arg = args.get("recordId")
        if record_id_arg is not None:
            if args.get("text") is not None or args.get("current_state") is not None:
                raise ToolError(_append_input_error(
                    "补齐模式只传 recordId＋indexEvidence／passive；不要重复 text 或 current_state",
                    "repair"))
            if not isinstance(record_id_arg, str) or not re.fullmatch(r"[0-9a-f]{16}", record_id_arg):
                raise ToolError(_append_input_error(
                    "recordId 必须是此前 latent_append 返回的 16 位小写十六进制标识",
                    "repair"))
            _, record_text, record_meta = self._record_for_passive(record_id_arg)
            index_source_status = self._record_index_status(
                index_write_dir, record_id_arg, record_text)
            indexed = index_source_status == "verified"
            if index_source_status == "unverified":
                raise ToolError(_append_input_error(
                    "已有索引无法逐条映回当前正文，拒绝把它当作 passive 来源；"
                    "请先修复冲突索引", "evidence"))
            if indexed and args.get("passive") is None:
                return f"recordId={record_id_arg} 已有索引，未重复写入。indexStatus=indexed。"
            try:
                local_date = record_meta.get("local_date") or self.time_context.local_date(now)
                index_plans = []
                if args.get("indexEvidence") is not None:
                    evidence = validate_index_evidence(args.get("indexEvidence"), [record_text])
                    if not indexed:
                        index_plans = plan_index_records(
                            index_write_dir, [render_index_evidence(evidence, local_date)],
                            record_meta.get("window") or 0, local_date,
                            record_id=record_id_arg)
                elif not indexed:
                    validate_index_evidence(None, [record_text])
                passive_plan, passive_status, entry = self._plan_passive(
                    args, record_id_arg, record_text,
                    evidence_ready=indexed or args.get("indexEvidence") is not None)
                paths = commit_memory_files(index_plans) if index_plans else []
            except ValueError as e:
                raise ToolError(_append_input_error(
                    f"原始正文与已有索引仍在，但辅助内容补写失败：{e}", "evidence")) from None
            except OSError as e:
                raise ToolError(f"原始正文与已有索引仍在，但辅助内容补写失败：{e}") from None
            if passive_plan is not None:
                try:
                    paths += commit_memory_files([passive_plan])
                except OSError as e:
                    self._refresh_after_write(paths)
                    self.written_paths.update(str(path) for path in paths)
                    return (f"recordId={record_id_arg} 的正文与索引仍在。bodyStatus=saved；"
                            f"indexStatus=indexed；passiveStatus=pending：{e}；"
                            "请只传 recordId＋passive 重试。")
            self._refresh_after_write(paths)
            self.written_paths.update(str(path) for path in paths)
            hint = (f" 未配置 --index-dir，索引已落到兼容路径 {index_write_dir}；"
                    "推荐配置独立 --index-dir。") if fallback_index else ""
            revision = f" revision={entry['revision']}。" if entry else ""
            return (f"已为 recordId={record_id_arg} 补齐辅助内容。bodyStatus=saved；"
                    f"indexStatus=indexed；passiveStatus={passive_status}。{revision}{hint}")
        try:
            self._require_unresolved_field(args)
        except ToolError as exc:
            raise ToolError(_append_input_error(str(exc), "unresolved")) from None
        try:
            body_plan = plan_append_record(
                self.corpus_dir, args.get("text") or "", args.get("current_state") or "",
                window=args.get("window"), now=now, time_context=self.time_context,
                write_dir=self.write_dir)
        except ValueError as e:
            raise ToolError(_append_input_error(str(e), "full")) from None
        except OSError as e:
            raise ToolError(str(e)) from None
        duplicate = _recent_duplicate_record(body_plan, now)
        if duplicate is not None:
            dup_id, age = duplicate
            return (f"这条正文与 {int(age)} 秒前写下的 recordId={dup_id} 一字不差，判定为重复提交，"
                    "未再写入。bodyStatus=duplicate；unresolvedOps 也没有重复执行。"
                    f"要补索引就用 recordId={dup_id}，不要再发一遍正文。")
        try:
            index_plans, index_status = self._plan_append_indexes(
                args, body_plan, index_write_dir)
        except (ValueError, OSError) as e:
            # 索引摘要是检索辅助，不是原始事实。结构或锚点失败时仍保留正文与当下状态，
            # 让后续检索回到可核对的原记录；绝不把未验摘要写进 index 层。
            try:
                paths = commit_memory_files([body_plan])
            except OSError as write_error:
                raise ToolError(str(write_error))
            self._refresh_after_write(paths)
            self.written_paths.update(str(path) for path in paths)
            unresolved = self._unresolved_after_core(
                args, f"timeline/{paths[0].name}#record={body_plan['record_id']}")
            return (f"正文已写进第 {body_plan['window']} 个窗口（{paths[0].name}），"
                    f"recordId={body_plan['record_id']}。bodyStatus=saved；索引尚未写入：{e} "
                    f"indexStatus=pending；passiveStatus={'pending' if args.get('passive') is not None else 'not_requested'}；"
                    "不要重复正文，之后用本工具传 recordId＋indexEvidence＋passive 补齐。 "
                    + unresolved)
        if index_status == "pending":
            try:
                paths = commit_memory_files([body_plan])
            except OSError as write_error:
                raise ToolError(str(write_error))
            self._refresh_after_write(paths)
            self.written_paths.update(str(path) for path in paths)
            unresolved = self._unresolved_after_core(
                args, f"timeline/{paths[0].name}#record={body_plan['record_id']}")
            return (f"正文已写进第 {body_plan['window']} 个窗口（{paths[0].name}），"
                    f"recordId={body_plan['record_id']}。bodyStatus=saved；indexStatus=pending；"
                    f"passiveStatus={'pending' if args.get('passive') is not None else 'not_requested'}；"
                    "未提供 indexEvidence；不要重复正文，之后用本工具传 "
                    "recordId＋indexEvidence＋passive 补齐。 "
                    + unresolved)
        try:
            passive_plan, passive_status, entry = self._plan_passive(
                args, body_plan["record_id"], body_plan["record_text"],
                evidence_ready=args.get("indexEvidence") is not None)
        except (ValueError, OSError) as e:
            # 推荐索引已经通过时单独保留它；passive 失败不得把有效索引和正文一起回滚。
            try:
                paths = commit_memory_files([body_plan] + index_plans)
            except OSError as write_error:
                raise ToolError(str(write_error))
            self._refresh_after_write(paths)
            self.written_paths.update(str(path) for path in paths)
            unresolved = self._unresolved_after_core(
                args, f"timeline/{paths[0].name}#record={body_plan['record_id']}")
            return (f"正文与索引已写入，recordId={body_plan['record_id']}。bodyStatus=saved；"
                    f"indexStatus=indexed；passiveStatus=pending：{e}；"
                    "请只传 recordId＋passive 重试，不要重复正文或更正。 " + unresolved)
        try:
            paths = commit_memory_files([body_plan] + index_plans)
        except OSError as e:
            # 多文件核心提交失败后仍沿用旧语义：只要正文能独立落盘，就明确降级为 pending。
            try:
                paths = commit_memory_files([body_plan])
            except OSError as write_error:
                raise ToolError(str(write_error)) from None
            self._refresh_after_write(paths)
            self.written_paths.update(str(path) for path in paths)
            unresolved = self._unresolved_after_core(
                args, f"timeline/{paths[0].name}#record={body_plan['record_id']}")
            return (f"正文已保存，recordId={body_plan['record_id']}。bodyStatus=saved；"
                    f"indexStatus=pending；passiveStatus={'pending' if passive_plan else passive_status}：{e}；"
                    "请按同一 recordId 补齐，不要重复正文。 " + unresolved)
        if passive_plan is not None:
            try:
                paths += commit_memory_files([passive_plan])
            except OSError as e:
                self._refresh_after_write(paths)
                self.written_paths.update(str(path) for path in paths)
                unresolved = self._unresolved_after_core(
                    args, f"timeline/{paths[0].name}#record={body_plan['record_id']}")
                return (f"正文与索引已保存，recordId={body_plan['record_id']}。"
                        f"bodyStatus=saved；indexStatus=indexed；passiveStatus=pending：{e}；"
                        "请只传 recordId＋passive 重试，不要重复正文。 " + unresolved)
        # 写完立刻进内存索引并重建，本会话的 latent_search 就能查到——
        # 不然"我记下了"之后当场问它还查不到，模型会顺势说"没有记录"
        self._refresh_after_write(paths)
        self.written_paths.update(str(path) for path in paths)
        hint = (f" 未配置 --index-dir，摘要已落到兼容路径 {index_write_dir}；"
                "推荐配置独立 --index-dir。") if fallback_index else ""
        unresolved = self._unresolved_after_core(
            args, f"timeline/{paths[0].name}#record={body_plan['record_id']}")
        return (f"已写进第 {body_plan['window']} 个窗口（{paths[0].name}），"
                f"recordId={body_plan['record_id']}，并写入 {len(index_plans)} 条索引摘要。"
                f"bodyStatus=saved；indexStatus=indexed；passiveStatus={passive_status}。"
                f"{(' revision=' + entry['revision'] + '。') if entry else ''}{hint} {unresolved}")

    def _tool_memory_supersede(self, args, now=None):
        """原子写入新事实与双向变迁链；correct 的撤回账本完全不参与。"""
        mode = args.get("mode", "write")
        if mode not in {"write", "preflight"}:
            raise ToolError("mode 只能是 write 或 preflight；省略时默认 write")
        if self.corpus_dir is None or self.supersessions_path is None:
            raise ToolError("服务器没有配置可写的语料目录（--corpus），写不了事实变迁")
        if _given(args.get("by")):
            return self._supersede_link_only(args, mode, now)
        if not _given(args.get("text")):
            raise ToolError("latent_supersede 有两种用法，这次两样都没给：新事实还没写进库，就带 "
                            "text＋current_state（连同 supersedes）写新事实；已经用 latent_append 写进去了，"
                            "就带 by＝新记录的 recordId 只补链，不带 text。")
        try:
            self._require_unresolved_field(args)
            body_plan = plan_append_record(
                self.corpus_dir, args.get("text") or "", args.get("current_state") or "",
                window=args.get("window"), now=now, time_context=self.time_context,
                write_dir=self.write_dir)
            ledger = self.index.supersession_plan(
                args.get("supersedes"), body_plan["record_id"], now=now)
        except (ValueError, OSError, ToolError) as exc:
            raise ToolError(str(exc)) from None
        index_write_dir = Path(self.index_dir) if self.index_dir is not None \
            else Path(self.corpus_dir) / "index"
        try:
            index_plans, index_status = self._plan_append_indexes(
                args, body_plan, index_write_dir)
        except ValueError as exc:
            index_plans, index_status, index_error = [], "pending", str(exc)
        else:
            index_error = ("未提供 indexEvidence（旧客户端可继续提供 indexSummaries）"
                           if index_status == "pending" else None)
        ledger_plan = {
            "path": self.supersessions_path,
            "content": json.dumps(ledger, ensure_ascii=False, indent=1) + "\n",
        }
        if mode == "preflight":
            try:
                unresolved_status = self._preflight_unresolved(args)
            except ToolError as exc:
                raise ToolError(str(exc)) from None
            pending = f"；indexStatus=pending：{index_error}" if index_error \
                else f"；indexStatus=indexed；预计索引文件={len(index_plans)}"
            return (f"预检通过：preflightStatus=ready；旧 recordId={args.get('supersedes')}；"
                    f"新 recordId={body_plan['record_id']}；旧状态将变为 superseded，"
                    f"新状态将为 current{pending}；unresolvedStatus={unresolved_status}；本次零写入。")
        plans = [body_plan] + index_plans + [ledger_plan]
        if index_error:
            plans = [body_plan, ledger_plan]
        try:
            paths = commit_memory_files(plans)
        except OSError as exc:
            raise ToolError(f"事实变迁写入失败，正文与关系账本已尝试一并回滚：{exc}") from None
        self._refresh_after_write(paths)
        self.written_paths.update(str(path) for path in paths)
        unresolved = self._unresolved_after_core(
            args, f"timeline/{body_plan['path'].name}#record={body_plan['record_id']}")
        index_message = (f"并写入 {len(index_plans)} 条索引摘要，indexStatus=indexed"
                         if not index_error else
                         f"索引尚未写入：{index_error}，indexStatus=pending；之后请按新 recordId 补索引")
        return (f"事实变迁已登记：recordId={body_plan['record_id']} status=current "
                f"supersedes={args.get('supersedes')}；旧记录 status=superseded "
                f"superseded_by={body_plan['record_id']}；{index_message}。 {unresolved}")

    def _supersede_link_only(self, args, mode, now=None):
        """只补链：新记录已经写进库，只在取代账本里补 supersedes→by 这一段，不写正文、不重建索引。"""
        extra = [key for key in args if key not in {"mode", "supersedes", "by"} and _given(args[key])]
        if extra:
            raise ToolError(f"只补链只传 supersedes＋by（可选 mode），这次多带了 {'、'.join(extra)}。"
                            "新记录已经写进库了，去掉这些字段再调；若是要连正文一起写，就去掉 by，"
                            "改带 text＋current_state。")
        old_id, new_id = args.get("supersedes"), args.get("by")
        if not isinstance(new_id, str) or not re.fullmatch(r"[0-9a-f]{16}", new_id):
            raise ToolError("by 必须是 latent_append 回执里新记录的 16 位小写十六进制 recordId")
        try:
            ledger = self.index.supersession_plan(old_id, new_id, now=now, link_only=True)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        if mode == "preflight":
            return (f"预检通过：preflightStatus=ready；只补链：旧 recordId={old_id} 将变为 superseded，"
                    f"由 {new_id} 取代；不写新正文；本次零写入。")
        try:
            paths = commit_memory_files([{
                "path": self.supersessions_path,
                "content": json.dumps(ledger, ensure_ascii=False, indent=1) + "\n"}])
        except OSError as exc:
            raise ToolError(f"只补链没写成，取代账本未改：{exc}") from None
        # 只动了账本：重算 superseded 集合与 status 就够，不必整库重建
        self.index.load_supersessions(self.supersessions_path)
        self.written_paths.update(str(path) for path in paths)
        self._mark_hint_linked(old_id, new_id, now)
        status = ledger["records"][new_id]["status"]
        return (f"已补链：旧记录 {old_id} status=superseded superseded_by={new_id}；新记录 {new_id} "
                f"status={status} supersedes={old_id}。只写了取代账本，没有写新正文。")

    def _tool_memory_correct(self, args, now=None):
        correction = args.get("correction")
        if correction and not (args.get("current_state") or "").strip():
            raise ToolError("写 correction 时 current_state（当下状态）必填——"
                            "病灶迁移，同 latent_append：更正这件事现在是什么状态？")
        # 撤回先做——它同时是 quote 的校验关卡；quote 定位不到就该在写任何东西
        # 之前失败（否则更正落了盘、旧记录还在，比什么都没做更糟）
        record_id = args.get("recordId")
        if record_id is not None and not (isinstance(record_id, str)
                                          and re.fullmatch(r"[0-9a-f]{16}", record_id)):
            raise ToolError("recordId 必须是 16 位小写十六进制，从多命中报错列出的候选里抄")
        quote = args.get("quote") or ""
        try:
            try:
                old_idx, _ = self.index.retract(quote, args.get("reason") or "",
                                                now=now, record_id=record_id)
            except AmbiguousRetraction:
                raise
            except ValueError:
                # 逐字找不到时，按与 indexEvidence 同一套规整（空白、全半角、引号标点）
                # 映射回原文再试一次；映射不到就照原样报错（issue #67 D）
                original = _loose_quote_original(quote, self.index.chunks, self.index.retracted)
                if original is None or original == quote.strip():
                    raise
                old_idx, _ = self.index.retract(original, args.get("reason") or "",
                                                now=now, record_id=record_id)
        except ValueError as e:
            raise ToolError(str(e))
        old_record_id = _chunk_key(self.index.chunks[old_idx])
        copies = sum(1 for c in self.index.chunks if _chunk_key(c) == old_record_id)
        # 推荐索引摘要跟随正文一起退出检索（retract 内已处理）；回执如实报条数（issue #39）
        followers = self.index._index_followers(old_idx)
        follow_note = (f"，它的 {len(followers)} 条索引摘要也一并退出检索" if followers else "")
        if copies > 1:
            follow_note += f"；这条有 {copies} 份一字不差的副本，已一起撤回"
        msg = (f"已撤回那段旧记录：检索不会再返回它{follow_note}"
               "（原文件保留，撤回原因入账可追溯）。"
               f" retractionStatus=applied；旧 recordId={old_record_id} 的 passiveStatus=invalidated。")
        if correction:
            if self.corpus_dir is None:
                # 撤回已生效但更正写不进去——明确报出来，不静默丢（同 append 的理由）
                if self.retractions_path is not None:
                    self.index.save_retractions(self.retractions_path)
                raise ToolError(msg + " 但服务器没有配置可写的语料目录（--corpus），"
                                "更正内容写不进去，请提醒用户检查 MCP 配置。")
            try:
                path, chunk_text, meta = append_record(
                    self.corpus_dir, f"【更正】{correction}",
                    args.get("current_state") or "", now=now,
                    time_context=self.time_context, write_dir=self.write_dir)
            except (ValueError, OSError) as e:
                if self.retractions_path is not None:
                    self.index.save_retractions(self.retractions_path)
                raise ToolError(msg + f" 但更正内容写入失败：{e}")
            self.written_paths.add(str(path))    # 同 latent_append，见 __init__ 注释
            # 追溯链补上：让账本能回答"哪条记录改了哪条"，不只是"这条被撤了"。
            # 只能在更正写完之后回填——新块的内容哈希这时才存在
            self.index.link_correction(old_idx, chunk_text)
            new_record_id, old_key = _chunk_key(chunk_text), _chunk_key(self.index.chunks[old_idx])
            # 撤回账本先落盘，再更新索引：增量途中出错或到校准阈值都会从盘上整库重建，
            # 账本不先落盘的话，重建会把刚撤回的旧记录带回来（issue #36 验收补项）
            if self.retractions_path is not None:
                self.index.save_retractions(self.retractions_path)
            try:
                self._refresh_after_write([path])
            except ToolError:
                # 整库重建也失败：_reload_from_disk 已把索引置空、断开消费者，下一次请求重建
                raise ToolError(
                    msg + f" 更正已写进第 {meta['window']} 个窗口（{path.name}），"
                    f"bodyStatus=saved；新 recordId={new_record_id}。但索引更新失败，"
                    "检索暂不可用，下次请求会从盘上重建；不要重复 correction。") from None
            # 整库校准会重排块下标：按内容哈希找回旧块与刚写进来的更正块
            # 盘上若已没有那块旧记录（夹具里的合成块、或被外部删掉），校准后就找不到它，
            # 撤回粒度提醒随之跳过，不让一次已经写成功的更正因为找下标而报错
            keys = {_chunk_key(c): i for i, c in enumerate(self.index.chunks)}
            old_idx, correction_idx = keys.get(old_key), keys.get(new_record_id)
            msg += (f" 更正已写进第 {meta['window']} 个窗口（{path.name}），"
                    f"bodyStatus=saved；新 recordId={new_record_id}；indexStatus=pending；"
                    "passiveStatus=pending。请用新 recordId 补 indexEvidence／passive，"
                    "不要重复 correction。")
        else:
            correction_idx = None
        # 撤回粒度提醒（岔口 2）：撤回是块级的、事实是跨块的——刚撤的只是这一块，
        # 同一说法若散在别的记录里，那些块不受影响（服务端只认得出「共享词面」，
        # 认不出「是不是同一件事」）；主动检索通常问不到它们，但开场
        # 自动浮现按时间/权重排、没有 query，旧说法可能被直接端出来。这里顺手扫一遍，
        # 命中未撤的其它块就把缺口在**用户改错的当下**说出来。
        # ⚠ 只提示、绝不自动撤：区分性词面命中 ≠ 讲同一件事，误撤没兜底（same_claim_
        # survivors 的 docstring 写死了这条边界）。exclude 传更正块，否则它含同样词面
        # 会命中自己、提示恒真＝等于没提示（坑 1）。
        survivors = [] if old_idx is None else self.index.same_claim_survivors(
            old_idx, exclude=() if correction_idx is None else (correction_idx,))
        if survivors:
            labels = []
            for i in survivors[:_SURVIVOR_PREVIEW]:
                m = self.index.meta[i]
                labels.append(m.get("heading") or m.get("source") or f"块{i}")
            # 超比例降级（任务卡 16.1）：占比 > 20% 就不报精确条数。降级档连
            # 「另有 N 条未列出」也不给，否则精确规模从后门漏回去。
            if len(survivors) * _SURVIVOR_RATIO_DEN > len(self.index.chunks):
                head = (" ⚠ 但撤回是块级的：库里相当一部分记录与它共享词面，"
                        "占比过高、这个数没有定位价值，所以不报具体条数"
                        f"（最近：{'、'.join(labels)}）")
            else:
                more = "" if len(survivors) <= _SURVIVOR_PREVIEW \
                    else f"（另有 {len(survivors) - _SURVIVOR_PREVIEW} 条未列出）"
                head = (f" ⚠ 但撤回是块级的：库里还有 {len(survivors)} 块与它共享词面"
                        f"（最近：{'、'.join(labels)}{more}）")
            msg += (head + "，它们**没被这次撤回影响**。"
                    "主动检索通常问不到它们，但换窗召回没有 query、按时间和权重排，"
                    "旧说法可能被直接端出来。可以用旧说法再 latent_search 一次看看还有"
                    "没有；不必、也不该逐条撤——服务端只提示、不会替你自动撤"
                    "（词面命中不等于讲的是同一件事，撤错比给旧值更糟）。")
        if self.retractions_path is not None:
            self.index.save_retractions(self.retractions_path)
        return msg

    def _cleanup_plan(self, record_id):
        """把稳定 recordId 收敛成一份精确、可复算的删除计划；这里只读。"""
        if self.corpus_dir is None:
            raise ToolError("服务器没有配置可写的语料目录（--corpus），不能清理记录")
        if not isinstance(record_id, str) or not re.fullmatch(r"[0-9a-f]{16}", record_id):
            raise ToolError("recordId 必须是 latent_append 返回的 16 位小写十六进制标识")
        if record_id in self.index.supersession_log:
            raise ToolError("该记录属于事实变迁链，不能直接 cleanup 造成断链；"
                            "若它从未真实过，请先用 latent_correct 纠错并保留链账本")

        timeline_root = (Path(self.write_dir) if self.write_dir is not None
                         else Path(self.corpus_dir) / "timeline").resolve()
        if not timeline_root.is_dir():
            raise ToolError("写回目录不存在，找不到可清理记录")
        candidates = []
        for source in sorted(timeline_root.glob("window_*.md")):
            try:
                section_plan = _record_section_plan(source, record_id)
            except ValueError as exc:
                raise ToolError(str(exc)) from None
            if section_plan is not None:
                candidates.append((source, section_plan))
        same_text = len({plan["section"].strip() for _, plan in candidates}) == 1
        if not candidates or (len(candidates) > 1 and not same_text):
            reason = "没有找到" if not candidates else f"找到 {len(candidates)} 条"
            raise ToolError(f"按 recordId={record_id} {reason}原始记录；"
                            "记录可能已清理或被手工修改，请重新检索，不要猜着删除"
                            + ("（cleanup 只认 latent_append 写下、带写回时刻标记的 ## 记录节）"
                               if not candidates else ""))
        # 一字不差的重复写入（issue #67）：固定删最后一份、保留第一份；
        # 跨文件时也一样，按文件名排序后的最后一份
        copies = sum(plan.get("copies", 1) for _, plan in candidates)
        source, section_plan = candidates[-1]
        duplicate = copies > 1

        index_root = Path(self.index_dir) if self.index_dir is not None \
            else Path(self.corpus_dir) / "index"
        linked_index = sorted(index_root.glob(f"*_record_{record_id}_item_*.md")) \
            if index_root.is_dir() else []
        unresolved_items = self.unresolved_store.read()
        blocker_ids = [item.id for item in unresolved_items
                       if record_id in source_record_ids([item])]
        if duplicate:
            # 还留着一份同样的正文：索引、权重／撤回／实体账本、被动元数据和未解决引用
            # 都继续归那一份用，这次只删多余的那一节
            linked_index, blocker_ids = [], []

        removed_hashes = set(section_plan["hashes"])
        for path in linked_index:
            try:
                removed_hashes.update(_chunk_key(chunk) for chunk in chunk_heading(
                    path.read_text(encoding="utf-8")))
            except (OSError, UnicodeError) as exc:
                raise ToolError(f"关联索引无法读取：{path.name}（{type(exc).__name__}）") from None

        changes = {source: section_plan["new_bytes"]}
        changes.update({path: None for path in linked_index})
        for sidecar in (() if duplicate else
                        (self.weights_path, self.retractions_path, self.entities_path)):
            if sidecar is None:
                continue
            path = Path(sidecar)
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ToolError(f"清理前无法读取 {path.name}（{type(exc).__name__}），拒绝改盘") from None
            if not isinstance(data, dict):
                raise ToolError(f"清理前发现 {path.name} 不是对象结构，拒绝改盘")
            pruned = {key: value for key, value in data.items() if key not in removed_hashes}
            if len(pruned) != len(data):
                changes[path] = (json.dumps(pruned, ensure_ascii=False, indent=1) + "\n").encode("utf-8")

        # 被动账本不是权威正文，但 cleanup 后也不能留下还能触发的孤儿元数据。
        try:
            passive_plan = None if duplicate else self.passive_metadata.plan_remove(record_id)
        except ValueError as exc:
            raise ToolError(f"清理前无法核验 {PASSIVE_METADATA_FILENAME}：{exc}，拒绝改盘") from None
        if passive_plan is not None:
            changes[Path(passive_plan["path"])] = passive_plan["content"].encode("utf-8")

        snapshots = {}
        for path in changes:
            try:
                snapshots[path] = path.read_bytes()
            except OSError as exc:
                raise ToolError(f"清理前无法读取 {path.name}（{type(exc).__name__}），拒绝改盘") from None
        return {
            "record_id": record_id,
            "source": source,
            "section": section_plan["section"],
            "linked_index": linked_index,
            "blocker_ids": blocker_ids,
            "copies": copies,
            "changes": changes,
            "snapshots": snapshots,
            "confirmation": _cleanup_confirmation(record_id, snapshots),
        }

    def _write_cleanup_backup(self, plan, reason, now=None):
        """先把本次会改动的全部原始字节移入隐藏隔离区，再允许碰活动文件。"""
        now = time.time() if now is None else now
        stamp = datetime.fromtimestamp(now, _dt_tz.utc).strftime("%Y%m%dT%H%M%SZ")
        root = Path(self.corpus_dir) / ".cleanup-trash"
        backup_dir = root / f"{plan['record_id']}-{stamp}"
        suffix = 1
        while backup_dir.exists():
            backup_dir = root / f"{plan['record_id']}-{stamp}-{suffix:02d}"
            suffix += 1
        backup_dir.mkdir(parents=True, exist_ok=False)
        entries = []
        try:
            corpus_root = Path(self.corpus_dir).resolve()
            for number, (path, content) in enumerate(
                    sorted(plan["snapshots"].items(), key=lambda row: str(row[0])), 1):
                backup_name = f"{number:02d}-{Path(path).name}.bak"
                _atomic_write_bytes(backup_dir / backup_name, content)
                resolved = Path(path).resolve()
                try:
                    original = str(resolved.relative_to(corpus_root)).replace("\\", "/")
                except ValueError:
                    original = str(resolved)
                entries.append({
                    "original": original,
                    "backup": backup_name,
                    "sha256": hashlib.sha256(content).hexdigest(),
                })
            manifest = {
                "recordId": plan["record_id"],
                "reason": reason,
                "deletedAtUtc": datetime.fromtimestamp(now, _dt_tz.utc).isoformat(),
                "entries": entries,
            }
            _atomic_write_bytes(
                backup_dir / "manifest.json",
                (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        except Exception as exc:
            raise ToolError(f"隔离备份写入失败，活动文件尚未改动：{type(exc).__name__}") from None
        return backup_dir

    def _tool_memory_cleanup(self, args, now=None):
        action = args.get("action")
        if action not in {"preview", "delete"}:
            raise ToolError("action 只能是 preview 或 delete")
        plan = self._cleanup_plan(args.get("recordId"))
        blockers = "、".join(plan["blocker_ids"])
        if action == "preview":
            blocker_note = (f"；当前被未解决事项引用：{blockers}，关闭或改写引用前不能删除"
                            if blockers else "；未发现未解决事项引用")
            dup_note = (f"；这条有 {plan['copies']} 份一字不差的重复写入，本次只删最后一份、保留其余，"
                        "索引与账本不动" if plan["copies"] > 1 else "")
            return (f"清理预览：recordId={plan['record_id']}；来源={plan['source'].name}{dup_note}；"
                    f"关联索引={len(plan['linked_index'])} 个{blocker_note}。\n"
                    f"目标内容：{_cleanup_preview_text(plan['section'])}\n"
                    f"确认令牌：{plan['confirmation']}\n"
                    "确认目标无误后，再用 action=delete、同一 recordId、逐字 confirmation 和 reason。")

        confirmation = args.get("confirmation")
        reason = args.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ToolError("delete 模式 reason 必填：说明为什么清理，供审计追溯")
        if not isinstance(confirmation, str) or confirmation != plan["confirmation"]:
            raise ToolError("confirmation 不匹配：文件或关联状态可能已变化。请重新 preview，"
                            "不要沿用旧令牌或猜令牌")
        if plan["blocker_ids"]:
            raise ToolError(f"记录仍被未解决事项引用（{blockers}）；请先用 latent_unresolved "
                            "update／close，再重新 preview")

        backup_dir = self._write_cleanup_backup(plan, reason.strip(), now=now)
        try:
            changed = commit_cleanup_changes(plan["changes"])
        except OSError as exc:
            raise ToolError(f"清理失败，活动文件已尝试回滚；隔离备份保留在 {backup_dir}。{exc}") from None
        self._refresh_after_write()
        self.written_paths.update(str(path) for path in changed)
        if plan["copies"] > 1:
            return (f"已清理 recordId={plan['record_id']} 的 1 份重复副本，保留 {plan['copies'] - 1} 份；"
                    f"索引与账本未动；隔离备份与审计 manifest 位于 {backup_dir}。")
        return (f"已精准清理 recordId={plan['record_id']}：正文记录 1 条、关联索引 "
                f"{len(plan['linked_index'])} 个；隔离备份与审计 manifest 位于 {backup_dir}。")

    def _tool_thread_close(self, args, now=None):
        self._require_unresolved_field(args)
        now = time.time() if now is None else now
        try:
            thread = close_thread(
                window=args.get("window"),
                started_at=float(args.get("started_at", now - 3600)),
                ended_at=now,
                topics=args.get("topics") or (),
                current_state=args.get("current_state") or "",
                open_loops=args.get("open_loops") or (),
            )
            self.thread_store.append(thread)
        except Exception as e:                      # 业务校验失败 → 工具执行错误
            raise ToolError(str(e))
        source = (f"thread/window_{thread.window:02d}@"
                  f"{datetime.fromtimestamp(thread.ended_at, _dt_tz.utc).isoformat()}")
        unresolved = self._unresolved_after_core(args, source)
        return f"已记下第 {thread.window} 个窗口的收尾，下个窗口会带回来。 {unresolved}"

    def _tool_unresolved(self, args, now=None):
        source = args.get("source") or "manual"
        op = {key: value for key, value in args.items()
              if key in {"action", "id", "summary"}}
        try:
            status, changed = self.unresolved_store.apply([op], source)
        except UnresolvedRequestError as exc:
            raise ToolError(f"unresolvedStatus=blocked；失败类型=request_invalid：{exc}")
        except UnresolvedStoreError as exc:
            raise ToolError(f"unresolvedStatus=blocked；失败类型=store_unavailable：{exc}")
        detail = f"：{'、'.join(changed)}" if changed else ""
        return f"unresolvedStatus={status}{detail}。"

    def _tool_fact_backfill(self, args, now=None):
        """全量回填：块从主索引取，规则随 next 下发，校验与落库在 passive_facts.FactBackfill。"""
        from passive_facts import BACKFILL_RULES, FactBackfill, fact_index_from_env
        root = (getattr(getattr(self.passive, "fact_index", None), "root", None)
                or self._default_fact_root())
        if root is None:
            raise ToolError("没有语料目录，事实库无处可落；启动时要配 --corpus。")
        backfill = FactBackfill(root)
        action = args.get("action")
        # 事实模式靠向量找相似事实：没配 --embed 时建出全量，自动浮现每轮都是 fact_no_embedding，
        # 块路径也不会接替——等于把自动浮现关哑了。所以没向量就不让开工、也不让落库。
        no_embed = ("服务端没配向量检索（--embed）。事实模式靠向量找相似事实，这时建好事实库，"
                    "自动浮现反而每一轮都会留空，原来的块路径也不再接替。请先让部署方给服务端加上 "
                    "--embed 并配好向量服务、重启后再建。")
        has_embed = bool(getattr(self.index, "embed", False) and getattr(self.index, "provider", None))
        if action == "status":
            return backfill.status_line(self.index, now) + ("" if has_embed else "⚠ " + no_embed)
        if action in {"next", "finish"} and not has_embed:
            raise ToolError(no_embed)
        if action == "next":
            limit = args.get("limit", 8)
            if not isinstance(limit, int) or not 1 <= limit <= 20:
                raise ToolError("limit 要是 1～20 的整数，省略时默认 8")
            batch = backfill.next_batch(self.index, now, limit=limit)
            if not batch:
                return backfill.status_line(self.index, now) + "没有待拆的块了，用 finish 去重落库。"
            return (backfill.status_line(self.index, now) + "\n\n" + BACKFILL_RULES
                    + "\n\n按上面的规则拆下面这些块，用 submit 交回（items 每项 {block, facts}）：\n"
                    + json.dumps(batch, ensure_ascii=False, indent=1))
        if action == "submit":
            try:
                blocks, facts, errors = backfill.submit(self.index, args.get("items"), now)
            except ValueError as e:
                raise ToolError(f"{e}。写对：{{\"action\":\"submit\",\"items\":[{{\"block\":\"<next 给的块号>\","
                                "\"facts\":[{\"fact\":\"她周六在楼下面馆吃了一碗牛肉面\",\"tag\":\"life\","
                                "\"kind\":\"event\"}]}]}") from None
            text = f"收下 {blocks} 块、{facts} 条事实。"
            if errors:
                text += "以下块退回，改好再交：" + "；".join(f"{b}：{why}" for b, why in errors) + "。"
            return text + backfill.status_line(self.index, now)
        if action == "finish":
            today = self.time_context.local_date(now if now is not None else time.time())
            try:
                kept, merged, name = backfill.finish(self.index, today, now)
            except ValueError as e:
                raise ToolError(str(e)) from None
            if name is None:
                return (f"这一轮拆过的块都没有新事实（交空的，或与库里已有的事实重复 {merged} 条），"
                        "没有生成新的全量；这些块已记下，下次回填不会再发。")
            if self.passive is not None and self.passive.fact_index is None:
                self.passive.fact_index, self.passive.fact_cooldown = fact_index_from_env(
                    getattr(self.index, "provider", None) if getattr(self.index, "embed", False) else None,
                    default_root=self._default_fact_root())
            return (f"全量事实库已生成：{name}，保留 {kept} 条，同日近似重复合并 {merged} 条。"
                    "事实模式已生效：事实向量正在后台计算，算完之前自动浮现暂时留空"
                    "（原因码 fact_index_warming），算完自动开始浮现。")
        raise ToolError("action 只能是 status／next／submit／finish")

    def enable_notes(self):
        """开了页面口子才调：工具表多一个 latent_note_reply，开场最先给还在等的便条，
        换窗召回记录从此开始记（给拍立得看；没开页面就没人读，不写）。"""
        if not self.notes_enabled:
            self.notes_enabled = True
            self.tools.append(NOTE_REPLY_TOOL_SCHEMA)
            self.recall.notes_store = self.notes_store
            self.recall.log_path = self.recall_log_path

    def _tool_note_reply(self, args, now=None):
        at = self.time_context.isoformat(now if now is not None else time.time())
        try:
            note = self.notes_store.reply(args.get("id"), args.get("decision"), at, args.get("reply"))
        except (NoteRequestError, NoteStoreError) as exc:
            raise ToolError(str(exc)) from None
        return (f"已记下：{note['id']} → {'改好了' if note['state'] == 'done' else '回了话'}。"
                "对方在页面上会看到。")

    def enable_replay(self, raw_dir):
        """配了原话目录才调：工具表多一个 latent_replay，服务说明多一句什么时候用它。"""
        root = Path(raw_dir).expanduser().resolve()
        for base in filter(None, (self.corpus_dir, *self.source_dirs)):
            base = Path(base).resolve()
            if root == base or base in root.parents:
                raise ValueError(f"--raw-dir 不能放在语料目录里（{base}）：语料常被自动提交和同步，"
                                 "聊天原文会跟着出去。换一个语料目录之外的位置。")
        self.raw_store = RawStore(root, self.time_context)
        self.tools.append(REPLAY_TOOL_SCHEMA)
        self.instructions += REPLAY_INSTRUCTIONS

    def _same_write(self, at):
        """和这一块同一次写回的块：同一文件里，夹在两行“写于……”之间的那几块。"""
        source = self.index.meta[at].get("source")
        group, found = [], False
        for i in sorted((i for i, m in enumerate(self.index.meta) if m.get("source") == source),
                        key=lambda i: self.index.meta[i].get("chunk_index", 0)):
            if "\n<!-- 写于 " in self.index.chunks[i]:
                if found:
                    break
                group = []
            group.append(i)
            found = found or i == at
        return group

    def _tool_replay(self, args, now=None):
        cursors = [k for k in ("before", "after") if args.get(k)]
        try:
            if cursors:
                if len(cursors) == 2 or args.get("recordId"):
                    raise ToolError("一次只做一件事：第一次翻给 recordId 和 query；接着翻只给 before 或 after 其中一个。")
                return self.raw_store.page(args[cursors[0]], forward=cursors[0] == "after")
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ToolError("第一次翻要给 recordId 和 query：先用 latent_search 找到那条记忆，"
                                "recordId 从片段标签里抄，query 写当时可能说过的词。")
            picked = self._record_rows(args.get("recordId"))
            metas = [self.index.meta[i] for i in picked]
            ids = [args["recordId"]] + [x for m in metas
                                        for x in (m.get("record_id"), *(m.get("record_id_aliases") or ())) if x]
            day = next((m["local_date"] for m in metas
                        if m.get("local_date") and m.get("timestamp_source") != "mtime"), None)
            # 一次写回按小标题切成几条，落档只登记了其中一条的编号：同一次写的都认，自己的排前面
            ids += [self.index.meta[i]["record_id"] for p in picked for i in self._same_write(p)
                    if self.index.meta[i].get("record_id")]
            return self.raw_store.locate(list(dict.fromkeys(ids)), query,
                                         "\n".join(self.index.chunks[i] for i in picked), day)
        except RawDialogueError as exc:
            raise ToolError(str(exc)) from None

    def _handlers(self):
        return {
            "latent_search": self._tool_memory_search,
            "latent_session_start": self._tool_session_start,
            "latent_append": self._tool_memory_append,
            "latent_supersede": self._tool_memory_supersede,
            "latent_correct": self._tool_memory_correct,
            "latent_cleanup": self._tool_memory_cleanup,
            "latent_unresolved": self._tool_unresolved,
            "latent_thread_close": self._tool_thread_close,
            **({NOTE_REPLY_TOOL: self._tool_note_reply} if self.notes_enabled else {}),
            **({REPLAY_TOOL: self._tool_replay} if self.raw_store is not None else {}),
            **({FACT_BACKFILL_TOOL: self._tool_fact_backfill} if self.fact_backfill_enabled else {}),
            **({PASSIVE_RECALL_TOOL: self._tool_passive_recall} if self.passive else {}),
        }

    # ---------- 协议层 ----------

    def handle(self, msg, now=None, hidden_ok=False):
        """一条 JSON-RPC 消息 → 一条响应（通知类返回 None，规格要求不回响应）。

        `hidden_ok`：这条请求的凭证准不准看见隐藏入口（自动浮现宿主入口）。
        **默认 False＝fail-closed**：谁要开隐藏入口谁显式传
        True，漏传一律关。旧默认是 True，等于「新加一条传输、忘了接这个参数」
        就全世界可见、而且不报错没人发现；改成 False 之后漏配的后果变成宿主
        hook 当场 -32601、立刻被发现。HTTP 传输只认 --hook-token 那条凭证（见
        `_gate`）。⚠ 这条跟「部署必须配 --hook-token」是一套，不能只改一半。
        ⚠ 拒绝必须发生在参数校验之前，回的是与「未知工具」逐字相同的错误——
        回「无权限」等于告诉调用方这里有个东西，存在性本身就是要藏的那一半。"""
        method, mid = msg.get("method"), msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            self.initialized = True
            return self._ok(mid, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
                "instructions": self.instructions,
            })
        if method == "notifications/initialized":
            return None                              # 通知不回响应（规格：JSON-RPC 通知无 id）
        if method == "tools/list":
            tools = self.tools if hidden_ok else [
                tool for tool in self.tools if tool["name"] != PASSIVE_RECALL_TOOL]
            return self._ok(mid, {"tools": tools})
        if method == "tools/call":
            return self._call_tool(mid, params, now=now, hidden_ok=hidden_ok)
        if mid is None:
            return None                              # 其它通知一律忽略，不回错
        return self._err(mid, E_METHOD_NOT_FOUND, f"未知 method：{method}")

    def _call_tool(self, mid, params, now=None, hidden_ok=False):
        name = params.get("name")
        handlers = self._handlers()
        if not hidden_ok:
            handlers.pop(PASSIVE_RECALL_TOOL, None)
        handler = handlers.get(name)
        if handler is None:
            # 规格"Error Handling"：未知工具属协议错误，不是 isError 结果
            return self._err(mid, E_METHOD_NOT_FOUND, f"未知工具：{name}")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return self._err(mid, E_INVALID_PARAMS, "arguments 必须是对象")
        if self.loading:
            # 读写一律先不接：写进盘的新块可能漏出后台加载读语料的那一刻（任务卡判据 3）。
            # 回正常结果＋isError（不是 503、不挂起），让模型和宿主都看得到原因。
            return self._ok(mid, {"content": [{"type": "text", "text": self.loading_notice()}],
                                  "isError": True})
        try:
            if self.index is None:
                self._reload_from_disk()
            payload = handler(args, now=now)
        except ToolError as e:
            # 工具执行错误：按规格回正常结果 + isError，让模型看得到失败原因
            result = {"content": [{"type": "text", "text": str(e)}], "isError": True}
            # isError 只说明调用整体失败，不代表撤回／清理等前置状态没有生效。
            if self.passive is not None and self.index is not None and name != PASSIVE_RECALL_TOOL:
                result["structuredContent"] = self._ledger_with_text(str(e))
            return self._ok(mid, result)
        except Exception as e:
            # 最终错误边界：不让工具内部异常冲破 HTTP/stdio，客户端只看见空白。
            # 不打印 e 的正文——底层异常可能夹带记忆内容或请求参数。
            print(f"工具执行异常（{name}）：{type(e).__name__}", file=sys.stderr)
            message = (f"{name} 执行失败（{type(e).__name__}）。服务端没有返回空结果，"
                       "而是工具执行异常；请查看服务端日志并检查相关文件与配置。")
            result = {"content": [{"type": "text", "text": message}], "isError": True}
            if self.passive is not None and self.index is not None and name != PASSIVE_RECALL_TOOL:
                result["structuredContent"] = self._ledger_with_text(message)
            return self._ok(mid, result)
        if isinstance(payload, dict) and isinstance(payload.get("text"), str):
            result = {"content": [{"type": "text", "text": payload["text"]}],
                      "isError": False}
            if isinstance(payload.get("structuredContent"), dict):
                structured = payload["structuredContent"]
                if name != PASSIVE_RECALL_TOOL:
                    # 模型可见工具：structuredContent 也必须带完整正文（issue #33）
                    structured = dict(structured, text=payload["text"])
                result["structuredContent"] = structured
            return self._ok(mid, result)
        result = {"content": [{"type": "text", "text": payload}], "isError": False}
        if self.passive is not None and self.index is not None and name != PASSIVE_RECALL_TOOL:
            result["structuredContent"] = self._ledger_with_text(payload)
        return self._ok(mid, result)

    def _ledger_with_text(self, text):
        """模型可见工具的 structuredContent：交付账本＋与 content 逐字相同的正文。

        issue #33：Claude Code（2.1.284，`claude -p`）在结果带 structuredContent 时只把它交给
        模型，content 被丢掉；只放 passiveRecall 账本，模型看到的就是一份空账、回执全丢。
        MCP 规范要求带结构化结果的工具同时给 TextContent（这里一直有），反过来让
        structuredContent 自带 text，两种消费路径都看得到正文——与 latent_search 同一做法。
        隐藏宿主入口不走这里：它只给宿主凭证，结构就是候选本身。"""
        return {"passiveRecall": self.passive.inspect(), "text": text}

    @staticmethod
    def _ok(mid, result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    @staticmethod
    def _err(mid, code, message):
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

    def serve_stdio(self, stdin=None, stdout=None):
        """stdio 传输：一行一条 JSON（行分隔），读到 EOF 退出。
        解析不了的行直接跳过——没有 id 就没法回错，回了反而污染流。

        **必须显式按 UTF-8 收发**（2026.07.31 真机实测出来的 bug，不是洁癖）：
        MCP 规格定死 stdio 传输是 UTF-8，但 `sys.stdin` 在 Windows 上按系统区域
        编码解码（简中默认 cp936）。症状极隐蔽——不报错、不崩，中文 query 变成
        乱码后分词一个都匹配不上，BM25 与向量层分数全平，检索退化成"按加载顺序
        返回前几块"，看起来像是检索质量差，实际上根本没查。"""
        stdin = stdin or _utf8_text_stream(sys.stdin.buffer)
        stdout = stdout or _utf8_text_stream(sys.stdout.buffer, write=True)
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            # stdio 是一条私有管道：进程即宿主，没有第二个调用方可分辨，也没有
            # 凭证可核。fail-closed 的默认值挡的是 HTTP 那一侧，这里显式开。
            resp = self.handle(msg, hidden_ok=True)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()


# ---------- HTTP 传输（Streamable HTTP，2026.08.03） ----------
#
# 为什么要有这条：只能挂工具的手机前端里，有的只认远端 Streamable HTTP（如 iOS 上的
# Kelivo），有的本机拉不起 stdio（如 proot 下的 Operit），此前用户只能拿 npm 的 supergateway 把 stdio 桥一层。外部实测撞出来的四个坑全在桥上：
# ① supergateway 服务端模式**没有任何入站鉴权**——latent_search 读全库、
#    latent_append 可写入，端口被扫到记忆库就既可读又可写；
# ② 默认 SSE 输出与客户端的 Streamable HTTP 不匹配（`Transport disconnected`）；
# ③ 进程僵死（在但端口不通）要 pkill 重启；
# ④ 常驻只在启动时读一次语料，手动加的 md 静默看不到。
# 原生实现把四个一起治：鉴权内置且非回环裸跑直接拒绝起动、只说 Streamable HTTP、
# 少一个常驻进程、语料变化自动同步（_sync_external，走不了增量时 _reload_from_disk）。
# 零依赖不破：http.server 是标准库。TLS 不在这做——这类前端不认自签证书
# （两家独立实测），公网仍然要域名 + 反代（Caddy）那条路，反代顺手把 TLS 管了。
#
# 规格面（刻意做小，都是规格允许的服务器侧选择）：
#   POST 单条 JSON-RPC 消息 → 按客户端 `Accept` 决定形态：默认 application/json
#     单条响应；客户端**明确只要** text/event-stream 时包成单事件 SSE；通知 → 202 空身；
#   GET（SSE 长流）→ 给一条**只发心跳、永不发消息**的空长流（规格允许服务器在这条流上
#     什么都不发）；客户端明确只要 JSON、或 --no-sse-stream 关掉时才回 405；
#   DELETE（会话终止）→ 200 空操作，本 server 无会话态、不发 Mcp-Session-Id；
#   JSON 数组（批量）→ 400（批量已从 2025-06 规格移除）。
#
# **为什么要看 `Accept`**（2026.08.07，`HTTP传输不看Accept` 那张卡）：
# 规格在这两处都把选择权留给服务器，而此前我们两处都按自己方便挑了一种、
# 并**默认客户端会配合**——GET 恒 405（赌它会自己改用 POST）、POST 恒回
# application/json（赌它认 JSON）。两个赌注**赢面大、输了完全静默**：
# 不回退的客户端卡在等长流上，只认 SSE 响应体的客户端拿到 JSON 直接接不上，
# 而后者是 2xx，`_deny` 够不着，**服务端日志上一个字都没有**。
# ⚠ 「客户端会回退」这条我们只在一家客户端上见过一次，**一次不构成通则**。
# 改法不是去猜哪个客户端会怎样，是**不再赌**：`Accept` 本来就是客户端用来说
# 「我认什么」的，照着它给。GET 那条长流对我们一条消息都不会走
# （没有服务器主动推送的场景），它存在的意义只是「不让等它的人白等」。

_HTTP_BODY_LIMIT = 10 * 1024 * 1024     # 单请求上限：正常一条 tools/call 远小于此
# 被拒的请求最多吞多少 body 来保住 keep-alive（见 _drain）。超过就作废连接——
# 声明了超大长度的客户端多半根本没打算发完，等它等于把线程挂死
_HTTP_DRAIN_LIMIT = 64 * 1024
_HTTP_DRAIN_TIMEOUT = 5.0
# 被拒请求留痕的刷屏防线（见 _make_deny_logger）：一个窗口里最多逐条打多少行、
# 窗口有多长。绑了 0.0.0.0 就会被扫，401/404 能刷满终端、撑爆重定向到的文件
_HTTP_DENY_LOG_MAX = 60
_HTTP_DENY_LOG_WINDOW = 60.0
# GET 空长流：心跳间隔与并发上限。
# ⚠ **心跳不是可选项**：手机运营商网络与反代（nginx `proxy_read_timeout` 默认 60s）
# 会把长时间没有字节的连接静默掐掉，而「被掐掉」跟「服务端没实现」在客户端那头
# 长得一模一样——正是这张卡在治的那种分不清。
# ⚠ **上限也不是可选项**：ThreadingHTTPServer 一条连接一个线程，手机切后台/回前台
# 反复重连会把线程堆起来，而这些线程各自都在 sleep，不会自己走
_HTTP_SSE_HEARTBEAT = 15.0
_HTTP_SSE_MAX_STREAMS = 4
# 长流线程的轮询粒度：盯 socket 用，跟心跳无关。取小是为了 shutdown() 别拖
_HTTP_SSE_POLL = 0.5
# 405 的三句补注（见 _log_deny 的 note 参数）。**同一个状态码现在有三种含义**，
# 不许再糊成一句：原来那句只在第一格是对的，另外两格照抄它就是把真故障说成不是故障
_NOTE_405_FALLBACK = "客户端通常会自动改用 POST，这不是错误"
_NOTE_405_OFF = ("SSE 长流被 --no-sse-stream 关掉了；"
                 "客户端若不自动改用 POST，去掉这个开关")
_NOTE_405_BUSY = f"SSE 长流已开满（上限 {_HTTP_SSE_MAX_STREAMS} 条），这一条没给"


def _accept_set(header):
    """把 `Accept` 头拆成 media type 集合（小写、去掉参数、`q=0` 的丢掉）。

    ⚠ **没带头返回 `None`，不是空集合**：「客户端没说」与「说了但不要」
    在 `do_GET` 里会走向**相反**的分支（没说 → 给长流，说了但不要 → 405），
    合并成空集合就分不出来了。"""
    if header is None:
        return None
    out = set()
    for part in header.split(","):
        bits = part.strip().split(";")
        mt = bits[0].strip().lower()
        if not mt:
            continue
        q = 1.0
        for p in bits[1:]:
            k, _, v = p.partition("=")
            if k.strip().lower() == "q":
                try:
                    q = float(v.strip())
                except ValueError:
                    q = 1.0
        if q > 0:
            out.add(mt)
    return out


def _accept_has(types, mime):
    """`_accept_set` 的结果里认不认这个 media type（含 `*/*` 与 `type/*`）。

    `types is None`（客户端没带 `Accept`）一律返回 False——**「没说」不算「要」**，
    要不要因此给它什么，由调用点自己判断。"""
    if not types:
        return False
    return (mime in types or "*/*" in types
            or f"{mime.split('/')[0]}/*" in types)


def _log_sanitize(s, limit):
    """要写进日志的那截字符串：不可打印字符换成 `?`，超长截断。

    客户端能塞进请求行的东西不受我们控制（路径里放 `\\r\\n` 就能伪造出一整行
    假日志，放几 KB 就能把终端顶满），而这行日志的用处正是让人一眼看清，
    所以进日志前一律过这道。"""
    s = "".join(ch if ch.isprintable() else "?" for ch in str(s))
    return s if len(s) <= limit else s[:limit] + "…"


def _make_deny_logger():
    """造一个「被拒请求留痕」的记录函数（每个 HTTP server 一份自己的计数器）。

    **为什么要有它**（2026.08.04 立卡）：八种拒绝（401/403/404/405/411/413/400/501）
    的原因 `_deny()` 每条都写得很清楚，但那句话只进**响应体**，而多数 MCP 客户端
    不显示响应体，用户看到的是「Transport disconnected」之类的通用失败；服务端这边
    `log_message` 整个静音，于是**两头都不说话，八种原因在用户那里长成同一个样子**。

    ⚠ **`log_message` 的静音不掀掉**：它静音的理由（个人部署逐请求刷屏是纯噪声）
    依然成立，这里只在它旁边开一个窄口子——**非 2xx 才留痕，正常请求照旧不打**。

    刷屏防线：一个窗口里最多逐条打 `_HTTP_DENY_LOG_MAX` 行，超出的压掉。
    ⚠ **压掉的条数必须说出来**——「压掉但不说」等于用一个新的静默去修一个旧的
    静默，那就白做了。所以窗口结束时补一行「过去一分钟另有 X 条被拒未逐条列出」，
    而且是**定时器兜底**：不能靠「下一个被拒请求来的时候顺手补」，那样一阵扫描
    打完就没下文了的话，那 X 条就真的没人说了。
    ⚠ ThreadingHTTPServer 是多线程的，计数器配自己的一把小锁（不复用 index 那把，
    那把锁的是整段检索，等它等于把留痕挂在业务后面）。"""
    lock = threading.Lock()
    st = {"t0": None, "n": 0, "dropped": 0, "timer": None}

    def _write(line):
        # 使用进程所在系统的带偏移时间，便于与客户端日志对齐；不跟随语料业务时区。
        # 逐条拒绝与两种溢出摘要共用出口，保留原行首供已有日志筛选使用。
        stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        print(f"{line} [time={stamp} pid={os.getpid()}]", file=sys.stderr)

    def _settle_locked():
        """窗口翻页：清计数，返回要补打的那行（没压掉东西就 None）。调用方持锁。"""
        if st["timer"] is not None:
            st["timer"].cancel()
            st["timer"] = None
        dropped, st["dropped"] = st["dropped"], 0
        st["t0"], st["n"] = None, 0
        return f"过去一分钟另有 {dropped} 条被拒未逐条列出" if dropped else None

    def _on_timeout():
        with lock:
            line = _settle_locked()
        if line:
            _write(line)

    def emit(line):
        out = []
        with lock:
            now = time.monotonic()
            if st["t0"] is None or now - st["t0"] >= _HTTP_DENY_LOG_WINDOW:
                closing = _settle_locked()
                if closing:
                    out.append(closing)
                st["t0"], st["n"] = now, 0
            if st["n"] < _HTTP_DENY_LOG_MAX:
                st["n"] += 1
                out.append(line)
            else:
                st["dropped"] += 1
                if st["timer"] is None:
                    t = threading.Timer(
                        max(0.0, st["t0"] + _HTTP_DENY_LOG_WINDOW - now), _on_timeout)
                    t.daemon = True      # 别让这只表拖住进程退出
                    st["timer"] = t
                    t.start()
        for x in out:
            _write(x)

    return emit


def _is_loopback(host):
    """绑定地址是不是回环。`localhost` 走名字判断，其余按 IP 解析；解析不了的
    （域名、空串）一律当非回环——**判不准时往严的那边倒**：那样守卫会要求 token、
    横幅会多打一行提醒，两个方向的错都是"多提醒一次"，不是"漏掉一次"。"""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in ("localhost",)


def timezone_default_notice(effective_timezone, detected_timezone):
    """没显式配置时区、且宿主探测值与固定默认值不同时给出的启动提醒。

    **只提醒，不自动采用探测值**：宿主机器在哪儿，不等于记忆所有者在哪儿；直接拿
    VPS 时区当用户时区，会把“固定但可能要改”的配置换成“迁机器就悄悄变”的配置。
    探测失败或名字一致时不吵。调用方负责只在 CLI／环境变量都没给时调用。"""
    if not detected_timezone or detected_timezone == effective_timezone:
        return None
    return (f"⚠ 没配 --timezone：宿主本地时区探测为 {detected_timezone}，"
            f"实际仍使用固定默认值 {effective_timezone}。宿主时区只供核对，不会自动"
            "替代记忆所有者时区；请按本人所在时区显式加 --timezone <IANA 时区名>。")


def http_tls_notice(host):
    """非回环绑定时该多打的那一行（回环返回 None）。纯函数，起动横幅那边调。

    **为什么要有这一行**（2026.08.04 外部实测促成）：`http_bind_guard` 挡的是
    "非回环裸跑不配 token"，**它不挡"没有 TLS"**——配了 token 就照常起动，于是
    用户走在一条裸 HTTP 暴露公网的路上，token 与 `latent_search` 返回的记忆内容
    全程明文，而**没有任何人提醒过他**。那位用户自己提的建议是"检测到 token 已配
    就提示绑定地址"，方向要反过来：token 已配说明他知道要鉴权，**真正没被提醒的
    是 TLS**。

    ⚠ **只提示，不拒绝起动**：拒绝会把"临时绑 `0.0.0.0` 验证一下"这条路堵死，
    而那正是他这次定位根因的办法（怀疑过 SSE 格式、怀疑过桥接残留，最后是改绑定
    地址才连上）。
    ⚠ **不看 token**：token 与 TLS 是两件事，配了 token 也照样提醒——做成"有 token
    就不提示"等于把唯一一次提醒的机会送给最不需要它的人。"""
    if _is_loopback(host):
        return None
    return (f"⚠ 绑的是非回环地址（{host}）：这条链路没有 TLS，token 与 "
            f"latent_search 返回的记忆内容在网上都是明文，拿到 token 的人既能读"
            f"全库、也能写进去。推荐绑 127.0.0.1、公网那一跳交给反向代理"
            f"（Caddy／nginx）管 TLS；只是临时验证的话，至少上防火墙限制来源，"
            f"并把这个 token 当已经泄露过来处理。")


def http_bind_guard(host, token):
    """起动前的两道守卫：token 必须是 ASCII；非回环地址必须有 token。都是拒绝起动。

    **token 非 ASCII 也拒绝**（2026.08.03 外部实测）：HTTP 头是 latin-1，中文口令
    客户端根本发不出去（`UnicodeEncodeError`），就算发出去 `hmac.compare_digest`
    对非 ASCII str 直接抛 `TypeError` → 500。而失败形态是**服务看起来起来了、
    横幅也打了，就是连不上**——用户拿中文当口令是很可能的事，这正是本项目最怕的
    静默形态，所以在起动这一步就拦掉，跟下面绑定守卫同一个待遇。

    supergateway 那条路的头号坑就是"先跑通再说"地对公网开无鉴权端口——跑通那一刻
    记忆库已经暴露。这里把它做成出不了门的形态（同 guidance_text 超长拒绝出货的
    思路：失败要响，不静默）。回环上裸跑放行——本机 proot／反代在前的形态，
    鉴权在外层。"""
    if token:
        try:
            token.encode("ascii")
        except UnicodeEncodeError:
            raise ValueError(
                "token 只能用 ASCII 字符（字母／数字／符号）：HTTP 头按 latin-1 编码，"
                "中文之类的口令客户端根本发不出去，而服务照样起得来——失败形态是"
                "「看起来起来了、就是连不上」。换一串英文数字口令再起。")
        return
    if not _is_loopback(host):
        raise ValueError(
            f"拒绝在非回环地址（{host}）上裸跑：没配 token 的 HTTP 端口等于把记忆库"
            f"公开成既可读又可写。加 --token（或环境变量 MEMORY_HTTP_TOKEN），"
            f"或绑回 127.0.0.1 由带鉴权的反向代理转发。")


def _corpus_signature(source_dirs):
    """全部读取根的文件级指纹（路径+mtime+大小）。只看 .md——sidecar（.weights.json
    每次检索都落盘）进指纹的话每个请求都会触发假重读。

    ⚠ glob 到 stat 之间文件可能已被删（并发整理语料），**漏掉它就行、不许抛**
    （2026.08.03 外部评审：这里抛 FileNotFoundError 会变成 500）——文件没了本身
    就是一次语料变化，指纹里少一条正好让下一次比较发现它。"""
    out = []
    for p in corpus_files(source_dirs):
        try:
            st = p.stat()
        except OSError:
            continue
        out.append((str(p), st.st_mtime_ns, st.st_size))
    return tuple(out)


# 外部语料变化的防抖（外部同步卡第三节第 5 条）：发现后先用当前索引照常回答，语料安静满
# 这么多秒再在下一个请求处理一次；从第一次发现算起最多压 3 倍这么久。60 秒取自一个自用部署
# 14 天的提交间隔（≤60 秒的 20 个间隔都能合并）
EXTERNAL_DEBOUNCE_SECONDS = 60


def make_http_server(server, host="127.0.0.1", port=8765, token=None,
                     sse_stream=True, hook_token=None,
                     external_debounce=EXTERNAL_DEBOUNCE_SECONDS, clock=time.monotonic,
                     admin=None, admin_token=None, ui_dir=None):
    """MemoryServer → 绑好端口的 ThreadingHTTPServer（不启动；.serve_forever() 是
    调用方的事——selftest 要拿着实例开线程、取真端口、shutdown）。

    `sse_stream`：GET 要不要给一条空长流（默认给，理由见上面那段注释）。
    关掉就退回「GET 恒 405」的旧行为，留给「长流反而碍事」的部署。

    `external_debounce`／`clock`：外部语料变化的防抖秒数与计时用的钟（自检注入假钟），
    见 EXTERNAL_DEBOUNCE_SECONDS。传 0 就是发现即处理。

    `hook_token`：只发给宿主 hook 的第二条凭证。配了它之后两条凭证都能过闸，
    但**只有它**看得见、调得动自动浮现宿主入口；`token` 与任何别的调用方拿到的
    是少一项的工具表，盲调也只得到「未知工具」。
    ⚠ **fail-closed**：不配 `hook_token` 不再是「所有凭证都
    看得见」的回滚态，而是隐藏入口对所有凭证关闭——回环裸跑、宿主 hook 自己都
    一样。漏配的后果从「全世界都能看见、永远没人发现」变成「宿主 hook 当场
    -32601、立刻发现」。因此它跟「部署必须配 --hook-token」是一套：要恢复得把
    凭证补上，不是把凭证拿掉。"""
    http_bind_guard(host, token or hook_token)
    if admin_token:
        http_bind_guard("127.0.0.1", admin_token)   # 只借它那道"钥匙必须 ASCII"的检查
    lock = threading.Lock()                  # index 的增删改建都不是线程安全的：串行化
    server.swap_lock = lock                  # 后台加载建好后换入索引，要排同一个队
    if admin is not None:
        admin.lock = lock                    # 页面口子读索引，跟工具调用排同一个队
    mimetypes.add_type("image/webp", ".webp")
    mimetypes.add_type("text/javascript", ".js")
    deny_log = _make_deny_logger()           # 被拒请求留痕（带刷屏上限，见那个函数）
    state = {"sig": _corpus_signature(server.source_dirs)
             if (server.source_dirs and server.loader) else None,
             "pending": None, "first": 0.0, "quiet_since": 0.0}
    # 开着的 GET 空长流：计数（配上限用）与「服务端要停了」的信号。
    # ⚠ **`closing` 不能省**：长流线程平时蹲在 `wait(心跳间隔)` 上，没有这个信号
    # 就得等一个心跳周期才发现服务停了——selftest 里 `shutdown()` 会跟着变慢，
    # 真部署里 Ctrl-C 之后终端要挂十几秒
    sse_lock = threading.Lock()
    sse_open = {"n": 0}
    closing = threading.Event()

    class _Server(http.server.ThreadingHTTPServer):
        def shutdown(self):
            closing.set()                    # 先叫长流线程收摊，再停 accept 循环
            super().shutdown()

        def handle_error(self, request, client_address):
            """客户端中途断开不许喷 traceback（跟 log_message 静音同一个理由）。

            实测（2026.08.03 外部评审复验时量的）：客户端发到一半就走人——手机 App
            切后台、断网的常态——socketserver 默认往 stderr 打完整 Traceback，
            约 41 行一次。而 --http 的起动横幅也走 stderr，运维盯着终端会以为
            服务崩了。断连类只吞掉；**真异常保留一行摘要**，不静默成"什么都没发生"。"""
            exc = sys.exc_info()[1]
            if isinstance(exc, (ConnectionError, TimeoutError)):
                return
            print(f"HTTP 请求处理异常（{client_address[0]}）："
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):           # 默认逐请求刷 stderr，个人部署只是噪声
            pass

        def _send(self, code, body=b"", ctype="application/json; charset=utf-8",
                  extra=()):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _drain(self):
            """把没读的请求体吞掉，返回是否吞干净了。

            **不吞就是下一个请求必坏**（2026.08.03 外部实测）：HTTP/1.1 默认
            keep-alive，401 直接返回时残留的 body 会被当成下一个请求的**请求行**
            解析，于是「先探一次拿 401 → 带 token 重试」这个再普通不过的姿势，
            第二发收到 400 + HTML 错误页。手机 App 复用连接是常态，而 selftest 里
            urllib 每次新连接、发 `Connection: close`——**这一格自检天然盖不住，
            判据必须走裸 socket**（见 18b）。

            ⚠ **吞不动的时候绝不能傻等**（第一版修法自己踩的坑）：413 那格客户端
            多半根本没打算发完那么多字节，`read(n)` 会把这个线程挂死；chunked、
            长度不合法同理。所以三种情况直接判连接作废：读不动、大到不值得读、
            读超时。作废走的是显式 `Connection: close` 响应头，不是只在服务端
            改个标志——客户端得知道这条连接不能再用了。"""
            te = self.headers.get("Transfer-Encoding")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if te or n < 0 or n > _HTTP_DRAIN_LIMIT:
                return False
            old = self.connection.gettimeout()
            try:
                self.connection.settimeout(_HTTP_DRAIN_TIMEOUT)
                while n > 0:
                    chunk = self.rfile.read(min(n, 8192))
                    if not chunk:
                        return False
                    n -= len(chunk)
            except OSError:                  # 超时／对端断了：连接作废，不挂线程
                return False
            finally:
                try:
                    self.connection.settimeout(old)
                except OSError:
                    pass
            return True

        def _log_deny(self, code, msg, note=None):
            """被拒的请求在 stderr 上留一行（八条拒绝全走 `_deny`，所以落点只有这一处）。

            行首形如：`被拒 404 GET /nope 来自 127.0.0.1：没有这个端点`。
            状态码、方法、**剥掉 query 的**路径、客户端 IP、原因短语；
            `_make_deny_logger` 统一在行尾补带时区时间和 PID，限流摘要也带。

            `note` 是**调用点写死的一句常量补注**，原样缀在行尾（不过原因短语那道
            截断）。⚠ **只许传常量，永远不许把客户端来的值塞进 `note`**——下面
            三条硬边界与「变量插值放分隔符之后」那条规矩对它同样作数，而 `note`
            恰恰绕过了截断这道保险。（服务端自己的配置常量算常量，
            `_NOTE_405_BUSY` 里那个上限数字就是这么来的。）
            目前唯一的调用点是 405（见 `do_GET`），但**同一个码有三种含义、
            三句补注**（`_NOTE_405_FALLBACK` / `_NOTE_405_OFF` / `_NOTE_405_BUSY`）
            ——只有第一种是「这不是错误」。

            ⚠ **三条硬边界（「为了让人能排查」而写进日志，正好是明文那张卡在防的
            事的另一个出口——日志会被重定向进文件、会被贴进 issue 找人帮看）**：

            1. **`Authorization` 的任何内容都不打**，一个字符都不打。401 只记
               「缺少或错误的 Bearer token」，不记收到的是什么——「只打前 4 位帮
               用户对一下」也不行。
            2. **不打请求体**。400「请求体不是合法的 UTF-8 JSON」时最想附上的就是
               那段 body，**恰恰最不能附**：那里面是 `latent_search` 的问句和
               `latent_append` 的正文，是用户最私密的记忆。413 同理。
            3. **路径剥掉 query string**：`_deny(404, ...)` 把整个 `self.path` 回给
               对方没问题（是他自己发的），但**写进日志就落盘了**，而有些客户端
               习惯把 token 塞 `?token=`。所以这里用 `urlsplit(self.path).path`，
               **不用 `self.path`**。

            原因短语取 `msg` 的**第一个分隔符之前**那截：各调用点把客户端来的值
            （路径、Origin、`Transfer-Encoding` 的值）都插在分隔符之后，切掉即可。
            ⚠ **以后新增 `_deny` 调用点，变量插值必须放在「：」「: 」「——」之后**，
            否则它会跟着原因短语进日志。"""
            reason = msg
            for sep in ("：", ": ", "——", "\n"):
                reason = reason.split(sep, 1)[0]
            path = urllib.parse.urlsplit(self.path).path
            ip = self.client_address[0] if self.client_address else "?"
            deny_log(f"被拒 {code} {_log_sanitize(self.command or '?', 16)} "
                     f"{_log_sanitize(path, 120)} 来自 {_log_sanitize(ip, 60)}："
                     f"{_log_sanitize(reason, 80)}"
                     + (f"（{note}）" if note else ""))

        def _deny(self, code, msg, extra=(), note=None):
            self._log_deny(code, msg, note=note)
            extra = list(extra)
            if not self._drain():
                self.close_connection = True
                extra.append(("Connection", "close"))
            self._send(code, json.dumps({"error": msg}, ensure_ascii=False)
                       .encode("utf-8"), extra=extra)

        def _gate(self):
            """路径 + 鉴权 + Origin 三道闸。过了返回 True。"""
            # 路径校验（2026.08.03 外部评审：文档教人填 /mcp，实际任何路径都收，
            # 无害但跟文档不一致）。放行根路径是给"填地址时漏了 /mcp"留的余地——
            # 那是最常见的手滑，收下比回 404 让人排查半天强
            if urllib.parse.urlsplit(self.path).path.rstrip("/") not in ("", "/mcp"):
                self._deny(404, f"没有这个端点：{self.path}——本 server 只在 /mcp 上收")
                return False
            # 凭证两条：token＝普通调用方，hook_token＝宿主 hook。
            # fail-closed：隐藏入口只对**核对通过的 hook_token** 开；没配
            # hook_token 时对所有凭证关闭——回环裸跑与宿主 hook 自己都一样。
            self.hidden_ok = False
            if token or hook_token:
                got = self.headers.get("Authorization") or ""
                is_hook = bool(hook_token) and hmac.compare_digest(
                    got, f"Bearer {hook_token}")
                is_plain = bool(token) and hmac.compare_digest(got, f"Bearer {token}")
                if not (is_hook or is_plain):
                    self._deny(401, "缺少或错误的 Bearer token",
                               extra=[("WWW-Authenticate", "Bearer")])
                    return False
                self.hidden_ok = is_hook
            # Origin 校验（规格的 DNS rebinding 防线）：App 客户端不发 Origin，
            # 发了且不是本机的只会是浏览器页面在拿本地端口当跳板
            origin = self.headers.get("Origin")
            if origin:
                h = (urllib.parse.urlsplit(origin).hostname or "").lower()
                if h not in ("localhost", "127.0.0.1", "::1"):
                    self._deny(403, f"Origin 不被信任：{origin}")
                    return False
            return True

        def _sse_idle_stream(self):
            """一条只发心跳、永不发消息的 SSE 长流，直到对端走人或服务端要停。

            **不带 Content-Length、也不 chunked**，所以这条连接是「读到关闭为止」
            的——必须显式 `close_connection`，否则 keep-alive 那套会跟它打架
            （HTTP/1.1 下没有长度又不关连接，客户端会一直等下一条响应的头）。

            **首字节 `: ok` 立刻发**：给客户端一个「流真的建起来了」的凭据。
            差这一下的话，「建好了但没消息」跟「还在连」在客户端那头分不出来，
            而分不出来正是这张卡在治的病。`:` 开头是 SSE 的注释行，
            任何合规的解析器都会安静地丢掉它，不会被当成一条消息。

            ⚠ **不能只蹲在「睡够一个心跳再写一次」上**（第一版就是那么写的）：
            对端断开之后，这条线程要等到下一次心跳写失败才发现，
            名额（`_HTTP_SSE_MAX_STREAMS`）跟着被占住一整个心跳周期。手机切后台／
            回前台反复重连时，客户端看到的就是**明明没人在用却回 405**。
            所以这里同时盯着三样：socket 可读（对端关了写端＝走人）、心跳到点、
            服务端要停——轮询粒度取心跳与 `_HTTP_SSE_POLL` 的较小者。"""
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            sock = self.connection
            try:
                self.wfile.write(b": ok\n\n")
                self.wfile.flush()
                last = time.monotonic()
                while not closing.is_set():
                    poll = min(_HTTP_SSE_POLL, _HTTP_SSE_HEARTBEAT)
                    ready, _, _ = select.select([sock], [], [], poll)
                    if ready:
                        # 空读＝对端关了写端，这条流没人要了，立刻把名额还回去。
                        # 读到东西反倒不算断开（不该有，但忽略掉比误判成断开安全）
                        if not sock.recv(4096):
                            break
                        continue
                    now = time.monotonic()
                    if now - last >= _HTTP_SSE_HEARTBEAT:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        last = now
            except OSError:
                pass          # 对端走了：正常收场，不是异常（同 handle_error 的理由）

        def _admin(self, path, post=False):
            """给人看的口子（记忆可视化）。单独一把钥匙；没配 --admin-token 就跟别的
            未知路径一样 404——不配的部署跟以前一模一样。GET 只读；POST 只有贴便条一条路
            （admin.handle_post 别的路径一律 404），改不了记忆本身。DELETE 等走 _gate。"""
            if admin is None or not admin_token:
                return self._deny(404, f"没有这个端点：{path}——本 server 只在 /mcp 上收")
            got = (self.headers.get("Authorization") or "").encode("latin-1", "replace")
            if not hmac.compare_digest(got, f"Bearer {admin_token}".encode("ascii")):
                return self._deny(401, "缺少或错误的 Bearer token",
                                  extra=[("WWW-Authenticate", "Bearer")])
            # 同源才回：页面跟接口是同一个 server 挂的（--ui），Origin 就是 Host；本机也放行
            origin = self.headers.get("Origin")
            if origin:
                o = urllib.parse.urlsplit(origin)
                local = (o.hostname or "").lower() in ("localhost", "127.0.0.1", "::1")
                if not (local or o.netloc == (self.headers.get("Host") or "")):
                    return self._deny(403, f"Origin 不被信任：{origin}")
            if post:
                try:
                    length = int(self.headers.get("Content-Length") or -1)
                except ValueError:
                    length = -1
                if length < 0:
                    return self._deny(411, "缺 Content-Length")
                if length > 16 * 1024:                 # 一张便条 500 字，16KB 绰绰有余
                    return self._deny(413, "请求体超限")
                try:
                    data = json.loads(self.rfile.read(length).decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    return self._deny(400, "请求体不是合法的 UTF-8 JSON")
                code, body = admin.handle_post(path[len("/admin/api"):], data)
                return self._send(code, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                  extra=[("Cache-Control", "no-store")])
            if server.loading:
                return self._send(503, json.dumps({"error": server.loading_notice()},
                                                  ensure_ascii=False).encode("utf-8"),
                                  extra=[("Cache-Control", "no-store")])
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            code, body = admin.handle(path[len("/admin/api"):], query)
            self._send(code, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                       extra=[("Cache-Control", "no-store")])

        def _static(self, path):
            """--ui 目录挂在 /hut/：页面里没有记忆，打开不用钥匙（数据走 /admin/api 要钥匙）。
            ⚠ 不许 ../ 走出目录。"""
            base = Path(ui_dir).resolve()
            rel = urllib.parse.unquote(path[len("/hut"):].lstrip("/")) or "prototype.html"
            f = (base / rel).resolve()
            if base not in f.parents or not f.is_file():
                return self._deny(404, f"没有这个文件：{path}")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith(("javascript", "json")):
                ctype += "; charset=utf-8"
            self._send(200, f.read_bytes(), ctype=ctype)

        def do_GET(self):
            path = urllib.parse.urlsplit(self.path).path
            if path.startswith("/admin/api/"):
                return self._admin(path)
            if ui_dir and (path == "/hut" or path.startswith("/hut/")):
                return self._static(path)
            if not self._gate():
                return
            deny = ("本 server 不提供 SSE 长流，请用 POST（Streamable HTTP）",
                    [("Allow", "POST, DELETE")])
            if not sse_stream:
                return self._deny(405, deny[0], extra=deny[1], note=_NOTE_405_OFF)
            # ⚠ 「没带 Accept」与「带了但不要 SSE」必须分开判，别图省事合并：
            # 前者是懒客户端，没说要什么、却多半正等着长流；
            # 后者明确说了只收 JSON，给它长流反而是把一条本来好的路弄坏。
            types = _accept_set(self.headers.get("Accept"))
            if not (types is None or _accept_has(types, "text/event-stream")):
                return self._deny(405, deny[0], extra=deny[1], note=_NOTE_405_FALLBACK)
            with sse_lock:
                if sse_open["n"] >= _HTTP_SSE_MAX_STREAMS:
                    return self._deny(405, "SSE 长流已开满，请用 POST（Streamable HTTP）",
                                      extra=deny[1], note=_NOTE_405_BUSY)
                sse_open["n"] += 1
            try:
                self._sse_idle_stream()
            finally:
                with sse_lock:
                    sse_open["n"] -= 1

        def do_DELETE(self):
            if not self._gate():
                return
            self._send(200)                  # 无会话态，终止是空操作

        def do_POST(self):
            path = urllib.parse.urlsplit(self.path).path
            if path.startswith("/admin/api/"):
                return self._admin(path, post=True)    # 页面口子唯一能写的：贴便条
            if not self._gate():
                return
            # chunked 明确不支持，**且报错要指对方向**（2026.08.03 外部实测）：
            # 原先不带 Content-Length 时 length 取 0、读到空串，报的是
            # 「请求体不是合法的 UTF-8 JSON」——把人往"我的 JSON 写错了"引，
            # 而真因是传输编码不匹配。这跟 supergateway 时代那个「默认 SSE 与
            # 客户端不匹配」是同形物：传输层没对上，报错还指错地方。
            # 501 是规格给这种情况的码（服务器不支持该功能）。
            if self.headers.get("Transfer-Encoding"):
                return self._deny(
                    501, f"不支持 Transfer-Encoding: "
                         f"{self.headers.get('Transfer-Encoding')}——本 server 只收带 "
                         f"Content-Length 的整条 JSON-RPC 消息。这是传输编码不匹配，"
                         f"不是你的 JSON 写错了；客户端若有「分块传输/流式上传」开关，"
                         f"关掉即可。")
            if self.headers.get("Content-Length") is None:
                return self._deny(411, "缺 Content-Length：本 server 只收带长度的整条消息")
            try:
                length = int(self.headers.get("Content-Length"))
                if length < 0:
                    raise ValueError
            except ValueError:
                return self._deny(400, "Content-Length 不合法")
            if length > _HTTP_BODY_LIMIT:
                return self._deny(413, "请求体超限")
            try:
                msg = json.loads(self.rfile.read(length).decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self._deny(400, "请求体不是合法的 UTF-8 JSON")
            if isinstance(msg, list):
                return self._deny(400, "不支持 JSON-RPC 批量（2025-06 规格已移除）")
            if not isinstance(msg, dict):
                return self._deny(400, "请求体要是一条 JSON-RPC 消息对象")
            with lock:
                # 常驻形态：语料目录文件级变化（手动上传/删除 md、git 同步）→ _sync_external。
                # ⚠ **指纹要在 handle 之后重算、而且只认自己写的那次变化**
                # （2026.08.03 外部评审指出的竞态）：原先 handle 后无条件刷新指纹，
                # 于是「一次 latent_append 与用户手动上传落在同一个请求窗口」时，
                # 那次上传会被自己的刷新永久吞掉、再也不触发重读——正好是这个特性
                # 要治的静默形态。改法：handle 前后各取一次，**只把 server 自己写回
                # 造成的差异并进基线**（after 与 before 的差集里属于自己写回的部分
                # 无从区分，所以退一步取更安全的一侧：若 handle 期间指纹又变了，
                # 保留 before，让下一个请求去发现并重读——宁可多重读一次，
                # 不可漏掉一次）。
                # 外部变化（推送器、云端经 git 同步落盘）先防抖、再按文件增量换块（外部同步卡）：
                # 窗口里照常用当前索引回答；索引是空的（#36 重建失败后）不防抖，立刻重建。
                # 后台还在建索引时不做外部变化同步：指纹是启动时取的，建好后第一个请求自然发现差异、
                # 走增量；这里要是照常判 `index is None` 会在加载中再整库重建一次（内存峰值叠加）。
                if state["sig"] is not None and not server.loading:
                    sig = _corpus_signature(server.source_dirs)
                    changed = frozenset(sig) ^ frozenset(state["sig"])
                    now = clock()
                    if changed != state["pending"]:
                        # 又来了新的变化：安静计时从头算；第一次发现的时刻留着封顶用
                        if not state["pending"]:
                            state["first"] = now
                        state["pending"], state["quiet_since"] = changed, now
                    due = changed and (now - state["quiet_since"] >= external_debounce
                                       or now - state["first"] >= 3 * external_debounce)
                    if due or server.index is None:
                        try:
                            if server.index is None:
                                server._reload_from_disk()
                            else:
                                server._sync_external({p for p, _, _ in changed})
                        except ToolError as exc:
                            body = json.dumps(server._err(msg.get("id"), -32603, str(exc)),
                                              ensure_ascii=False).encode("utf-8")
                            return self._send(503, body)
                        state["sig"], state["pending"] = sig, None
                resp = server.handle(msg, hidden_ok=getattr(self, "hidden_ok", False))
                if state["sig"] is not None and server.written_paths:
                    # **只折进 server 自己写的那几个文件**，其余差异留着让下一个
                    # 请求去发现——手动上传就落在"其余"里，不会被自己的刷新吞掉。
                    # 顺带：只读请求（latent_search 是绝大多数）written_paths 是空的，
                    # 这里整个跳过，不再每个请求 stat 全库两遍
                    base = {p: (m, s) for p, m, s in state["sig"]}
                    current = {p: (m, s) for p, m, s in _corpus_signature(server.source_dirs)}
                    for path in server.written_paths:
                        # 指纹走解析过的读取根，写回路径走原样的 corpus_dir（命令行 --corpus
                        # 可以是相对路径、带 `..` 或经软链接），先解析成同一种写法再比
                        path = str(Path(path).resolve())
                        if path in current:
                            base[path] = current[path]
                        else:
                            # latent_cleanup 会删除活动文件；旧基线也得去掉该路径，
                            # 否则之后的请求会把自己的删除误判成外部变化、多处理一遍。
                            base.pop(path, None)
                    state["sig"] = tuple(sorted((p, m, s) for p, (m, s) in base.items()))
                    server.written_paths = set()
            if resp is None:
                return self._send(202)       # 通知：202 空身（规格）
            body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            # 规格允许服务器对 POST 回 JSON 或回 SSE，二选一。默认 JSON，
            # **只在客户端明确只要 SSE 时**才包成单事件 SSE——有的客户端解析器
            # 只会拆 `event:/data:`，收到 application/json 就接不上，而这一格
            # 是 2xx，`_deny` 够不着，服务端日志上一个字都没有。
            # ⚠ **回归护栏**：`Accept` 里同时有 application/json（规格要求客户端
            # 两个都写）、或有 `*/*`、或压根没带头，一律照旧回 JSON。已经跑通的
            # 客户端一个都不许被这条带坏——判据 2、3 守着这句话。
            types = _accept_set(self.headers.get("Accept"))
            if (_accept_has(types, "text/event-stream")
                    and not _accept_has(types, "application/json")):
                # 单事件 SSE：发完这一条就把流收了（规格说响应发完即可关流），
                # 所以照旧带 Content-Length，keep-alive 不受影响
                self._send(200, b"event: message\ndata: " + body + b"\n\n",
                           ctype="text/event-stream; charset=utf-8",
                           extra=[("Cache-Control", "no-store")])
            else:
                self._send(200, body)

    return _Server((host, port), _Handler)


# ---------- 部署体检（任务卡"部署体检命令"） ----------
#
# 挂在 mcp_server.py 上、不另开脚本文件：配 MCP 的人手里已经有这个文件的绝对路径
# （`claude mcp add` 那行就是它），体检命令跟着它走，等于零新增路径要记。
#
# **只读是硬约束，不是习惯**：体检最可能被在"看起来没接通"的时候跑，那时候人对
# 目录状态的信任最脆弱；跑一次体检往语料目录里掉一个 `.weights.json`，等于在
# 排查故障的现场留下一个新变量。所以这里一个字节都不写盘——包括 sidecar，
# 包括 embed 档的块向量缓存。这条由 selftest 的目录快照断言守着（第 14 项）。

OK, WARN, FAIL = "ok", "warn", "fail"
_DOCTOR_ICON = {OK: "✓", WARN: "⚠", FAIL: "✗"}

# 不该出现在语料目录里的 md：它们是产出目录那一层的东西。撞见就说明 --corpus
# 多指了一层（指到了产出目录本身，而不是里面的记忆库）——人格文件会被当成记忆
# 吃进库里，检索结果里冒出自己的人格设定，但不报任何错
_NOT_CORPUS_MD = {"claude.md", "agents.md", "persona.md", "readme.md",
                  "注入契约.md", "index_readme.md"}
# mtime 兜底占比超过这条线就报警：时间戳全落 mtime 时换窗召回的新鲜度排序整个失效
_MTIME_WARN_RATIO = 0.2
# 「只有标题行、没有正文」的块占到这个比例就报警——兜的是"第三方导出把每句消息
# 前面加 `##`"那类输入（见《导出格式把每句话切成一块》任务卡）。`chunk_heading`
# 有上界没有下界，这种语料建库成功、块数报得出来、检索也跑得动，只是每个块都是
# 一句话，**静默地没有检索价值**，还顺带把图谱那条平方曲线推过 MCP 启动超时。
#
# 判据**刻意不选"块长中位数低于 N 字"**：那是要拿真实语料标定的经验值（同
# MILESTONE_BODY_LIMIT 的教训），手上只有"正常"和"病态"两个极端、中间没有样本，
# 定不出来。"标题行就是整个块"是结构判据，不用标定：按小节切出来的块本该有正文。
# 这条线取"过半"是语义边界不是调出来的数——本仓三份真实 md 语料量到 0% / 3.6%
# / 11.6%，每句 `##` 的导出形态是 100%，两边离这条线都远得很。
_HEADING_ONLY_WARN_RATIO = 0.5


def retrieval_dirs(corpus_dir, index_dir=None):
    """主语料与可选人工索引目录 → 绝对读取根。"""
    roots = [Path(corpus_dir).resolve()]
    if index_dir is not None:
        index_root = Path(index_dir).resolve()
        if not index_root.exists():
            raise FileNotFoundError(f"索引摘要目录不存在：{index_root}")
        if not index_root.is_dir():
            raise NotADirectoryError(f"索引摘要路径不是目录：{index_root}")
        roots.append(index_root)
    return tuple(dict.fromkeys(roots))


def make_corpus_loader(corpus_dir, index_dir=None, embed=False, provider=None):
    """构造双根只读 loader；缓存与所有写侧状态仍只落主语料。"""
    source_dirs = retrieval_dirs(corpus_dir, index_dir)
    cache_path = Path(corpus_dir) / ".embed_cache.json" if embed else None

    def loader():
        return load_corpus(source_dirs, embed=embed, provider=provider,
                           cache_path=cache_path)

    return source_dirs, loader


def diagnose(corpus_dir, threads_path=None, embed=False, time_context=None,
             index_dir=None, require_unresolved_review=False, write_dir=None):
    """体检语料目录与接线，返回 [{level,title,detail}, ...]。**纯读，不写盘。**

    检的是"配好了没有"，不是"检索好不好"——后者归回归集（regression_set.py）。
    每一条都对应一种**不报错的失败**：指错目录、人格文件混进语料、时间戳全落
    mtime、sidecar 哈希对不上、写回落点只读、thread 没落点。这些的共同点是
    服务照常起、握手照常成功、模型照常回话，只是回得不对。"""
    out = []
    def add(level, title, detail, **data):
        # data：给 --json 的数（UI 的状态页要四个大数），人读的报告只看 detail
        out.append({"level": level, "title": title, "detail": detail, **({"data": data} if data else {})})

    # **相对路径必须解析成绝对路径**（判据 1，也是这一单的来源）：`.mcp.json` 里写的
    # 是 `--corpus corpus` 这种相对值，跑体检的人心里的问题正是"它到底去哪儿读了"。
    # 把他自己写的那个词原样回显给他，等于一个字没答——报告里必须出现真实绝对路径。
    # ⚠ 别把 .resolve() 去掉（selftest 第 15 项走真进程守着这条）
    root = Path(corpus_dir).resolve()
    if not root.exists():
        add(FAIL, "语料目录", f"{root} 不存在。服务端认的是 --corpus 传进去的这个路径，"
                              "跟目录叫什么名字无关——先确认 MCP 配置里那行路径写对了没有。")
        return out
    if not root.is_dir():
        add(FAIL, "语料目录", f"{root} 不是目录。--corpus 要指向记忆库那一层目录，不是单个文件。")
        return out

    add(OK, "未解决复核策略",
        "严格模式：缺 unresolvedOps 时核心写盘前拒绝；操作／文件失败仍保证正文或 thread 必达。"
        if require_unresolved_review else
        "兼容模式：缺 unresolvedOps 时核心写入继续，清单回 unresolvedStatus=not_reviewed。")
    unresolved_path = root / UNRESOLVED_FILENAME
    unresolved_for_doctor = []
    if not unresolved_path.exists():
        add(OK, "未解决清单", f"{unresolved_path} 尚未生成（正常：第一次 open 时创建）",
            unresolved=0)
    else:
        try:
            unresolved, bad_lines = UnresolvedStore(unresolved_path).read(allow_partial=True)
            unresolved_for_doctor = unresolved
        except UnresolvedStoreError as exc:
            add(FAIL, "未解决清单", str(exc))
        else:
            total_chars = sum(len(item.summary) for item in unresolved)
            longest = max((len(item.summary) for item in unresolved), default=0)
            detail = (f"{unresolved_path}：有效 {len(unresolved)} 条，摘要共 {total_chars} 字，"
                      f"最长 {longest} 字")
            if bad_lines:
                add(FAIL, "未解决清单", detail + "；格式错误或重复 ID 行："
                    + "、".join(map(str, bad_lines)), unresolved=len(unresolved))
            else:
                add(OK, "未解决清单", detail, unresolved=len(unresolved))

    corpus_only_files = corpus_files(root)  # 递归，子目录里的 md 也算
    if not corpus_only_files:
        # 空目录可以是合法新库；邻目录有材料不能证明这里配错，更不能跳过后续配置检查。
        add(WARN, "语料文件", f"{root} 下还没有任何 .md 语料。没有历史材料的新库就是这样，"
            "服务可以正常起，之后写回的记忆会落在这里；如果你本来有语料，确认一下路径。")
    add(OK, "语料目录", f"{root}（{len(corpus_only_files)} 个 md 文件）",
        files=len(corpus_only_files))

    # 事实库：跟服务端认的是同一处（LATENT_PASSIVE_FACTS，没配就语料旁的「事实库/」）。
    # 只读一遍行数，不算向量、不建冷却目录。meta 不算——它不浮，也不进事实库检索。
    from passive_facts import FactIndex
    fact_path = Path(os.environ.get("LATENT_PASSIVE_FACTS") or root.parent / "事实库")
    if not fact_path.exists():
        add(OK, "事实库", f"{fact_path} 没有（正常：没开自动浮现的事实模式）", facts=0)
    else:
        try:
            n_facts = len(FactIndex(fact_path).rows)
        except (OSError, ValueError) as e:
            add(WARN, "事实库", f"{fact_path} 读不出来：{e}。自动浮现的事实模式会起不来。")
        else:
            add(OK, "事实库", f"{fact_path}：{n_facts} 条（不含 meta）", facts=n_facts)

    try:
        roots = retrieval_dirs(root, index_dir)
    except (FileNotFoundError, NotADirectoryError) as e:
        add(FAIL, "索引摘要目录", str(e) + "。检查 MCP 配置里的 --index-dir；"
            "不需要独立索引层时删掉这一对参数。")
        return out
    if index_dir is not None:
        add(OK, "索引摘要目录", f"{Path(index_dir).resolve()}（doctor 只读；latent_append 可写）")
    else:
        fallback_index = root / "index"
        add(WARN, "索引摘要目录",
            f"未配 --index-dir：latent_append 会把摘要写入兼容路径 {fallback_index}；"
            "检索会随 --corpus 递归读到它。新部署推荐显式配置独立 --index-dir。")
    files = corpus_files(roots)

    stray = [p.name for p in corpus_only_files if p.name.lower() in _NOT_CORPUS_MD]
    if stray:
        add(WARN, "混进来的文件",
            f"语料里有 {'、'.join(sorted(set(stray)))}——这些是产出目录那一层的文件，"
            "不是记忆。多半是 --corpus 多指了一层（应指向里面的记忆库目录）。"
            "它们会被当成记忆检索到，但不会报任何错。")

    index = load_corpus(roots)         # embed=False：这一档不写任何缓存文件
    if files and not index.chunks:
        # "有 md、但一块都切不出来"是上面那道 `not files` 关卡挡不住的一档：
        # 文件全是空行/只有空白的话，语料目录看着满满当当，库却是空的，
        # 服务照样起、每次检索都空手。这条要显著地说，别让它一路往下崩在除法上
        add(FAIL, "建库", f"{len(files)} 个 md 文件里一块内容都切不出来——"
                          "文件是空的或只有空白行。这样的库起得来但查不到任何东西，"
                          "每次检索都会空手。先确认语料是不是真写进去了。")
        return out
    n_index = sum(1 for m in index.meta if m.get("layer") == "index")
    referenced_records = source_record_ids(unresolved_for_doctor)
    if referenced_records:
        current_records = {_chunk_key(chunk) for chunk, meta in zip(index.chunks, index.meta)
                           if meta.get("layer", "timeline") == "timeline"}
        orphans = sorted(referenced_records - current_records)
        if orphans:
            add(WARN, "未解决来源",
                f"有 {len(orphans)} 个 timeline recordId 已找不到（"
                f"{'、'.join(orphans[:3])}{' 等' if len(orphans) > 3 else ''}）；"
                "事项仍会浮现，但来源无法核对，请人工 update 或 close。")
        else:
            add(OK, "未解决来源", f"{len(referenced_records)} 个 timeline recordId 均可核对")
    lens = sorted(len(c) for c in index.chunks)
    median_len = lens[len(lens) // 2] if lens else 0
    add(OK if lens else WARN, "建库", f"{len(index.chunks)} 块（索引层 {n_index} / 叙事层 "
                    f"{len(index.chunks) - n_index}），中位块长 {median_len} 字",
        chunks=len(index.chunks))

    # 切块成色：块数漂亮、分层漂亮，但每个块只有一句话——体检以前只报块数，
    # 报告里那个虚高一个数量级的数字**没有任何一行说它不正常**（首发用户就是这么
    # 错过它的）。只加诊断、不改切块行为
    # ⚠ 这里必须看**合并前**的形态。2026.08.03 切块下界落地后，无正文块在建库阶段
    # 就被向上合并掉了，拿 index.chunks 数永远是 0——**两条防线会互相吃掉**，
    # 而被吃掉的那条恰恰是唯一会告诉用户"你的导出有毛病"的那条。修法治的是症状，
    # 诊断仍要照直说病因：导出该改，不然每次建库都要靠合并兜。
    raw = []
    for f in files:
        try:
            t = Path(f).read_text(encoding="utf-8")
        except OSError:
            continue          # 实际不可达（load_corpus 在前面先读过一遍），防御性保留
        raw += chunk_heading(t, merge_bodyless=False)
    n_heading_only = sum(1 for c in raw if not _chunk_body(c))
    # 有文件读不出来时 raw 会比实际建库的块少，差值可能变负——报负数比不报更糊涂，
    # 钳到 0（合并只会让块变少，负数在语义上不存在）
    merged_n = max(0, len(raw) - len(index.chunks))
    if raw and n_heading_only > len(raw) * _HEADING_ONLY_WARN_RATIO:
        add(WARN, "切块", f"切块前 {n_heading_only}/{len(raw)} 块只有一行标题、没有正文"
            f"——已在建库时合并 {merged_n} 块，现在是 {len(index.chunks)} 块、"
            f"中位块长 {median_len} 字。**库是能用了，但语料本身该改**：去看一眼是不是"
            "**每句话前面都有 `##`**（有的第三方聊天导出插件这么干）。切块按 `## ` 认"
            "小节，所以一句话就成了一个块。合并只是兜底，导出后把这些消息前缀去掉再"
            "建库，块的边界才落在你真正的话题上。")

    # 时间范围（判据 3）：兜的是《快速上手》第 0 步那个坑的**部署侧版本**——
    # 旧导出包建出来的库，条数漂亮、块数漂亮、什么都不报错，只是**整份停在了
    # 过去某一天**。`memory_import.py --stats` 只在导入那一刻能发现它；导完之后，
    # 这里是唯一还会把这个数摆到人眼前的地方。只读 index.meta 里现成的 timestamp，
    # 不开任何文件句柄
    ts = [m["timestamp"] for m in index.meta if m.get("timestamp")]
    if ts:
        span = (f"{datetime.fromtimestamp(min(ts)):%Y-%m-%d} ~ "
                f"{datetime.fromtimestamp(max(ts)):%Y-%m-%d}")
        add(OK, "时间范围", f"{span}——盯住后面那个日期，问自己一句：跟 TA 最近一次"
                            "聊天真的是这天吗？对不上说明这份语料是旧快照，"
                            "重新导一份再建库（数字再健康也救不了停在过去的语料）。")
    else:
        add(WARN, "时间范围", "一块都没有时间戳，算不出时间范围——"
                              "换窗召回按时间新鲜度排序，这种情况下它没有任何排序依据。")
    if n_index == 0:
        add(WARN, "分层", "没有索引层（父目录名叫 index 的才算）。不算错，但命中率会低一档："
                          "索引层是每会话一条高密度摘要，专门喂检索。")

    # 文件复制会刷新 mtime，缺少内容日期仍须提示用户。
    srcs = {}
    for m in index.meta:
        srcs[m.get("timestamp_source")] = srcs.get(m.get("timestamp_source"), 0) + 1
    detail = "、".join(f"{k} {v} 块" for k, v in sorted(srcs.items(), key=lambda x: -x[1]))
    n_mtime = srcs.get("mtime", 0)
    ratio = n_mtime / len(index.chunks) if index.chunks else 0
    # 即使占比低，只要文件时间比所有内容日期都新，也提示检查日期来源。
    real_ts = [m["timestamp"] for m in index.meta
               if m.get("timestamp") is not None and m.get("timestamp_source") != "mtime"]
    mtime_ts = [m["timestamp"] for m in index.meta
                if m.get("timestamp") is not None and m.get("timestamp_source") == "mtime"]
    outranks = bool(real_ts) and bool(mtime_ts) and max(mtime_ts) > max(real_ts)
    if ratio > _MTIME_WARN_RATIO or outranks:
        bad = sorted({m["source"] for m in index.meta
                      if m.get("timestamp_source") == "mtime"})
        add(WARN, "时间戳来源",
            f"{detail}——{ratio:.0%} 的块只能退到文件修改时间。复制目录会刷新这个时间，"
            "无查询换窗对这些块不计新鲜度"
            + ("（本库的文件修改时间比所有已识别的内容日期都新）"
               if outranks else "")
            + "。修法是把日期写进文件名"
            f"（window_04_2026-06-17.md 这种）或标题行。落 mtime 的文件："
            f"{'、'.join(bad[:5])}{' 等' if len(bad) > 5 else ''}")
    else:
        add(OK, "时间戳来源", detail)
    if index.date_order:
        add(OK, "日期顺序", f"语料里的 m/d/y 型日期按 {index.date_order} 解析（有决定性证据）")

    # sidecar：三个都是可选的，**没有不是错**；有、但一块都对不上才是错——
    # 那说明语料被编辑过或换过目录，哈希对不上号，等于这份 sidecar 静默失效了
    entities_attached = False
    for name, loader, what in ((".retractions.json", index.load_retractions, "撤回账本"),
                               (".weights.json", index.load_weights, "命中权重"),
                               (".entities.json", index.load_entities, "实体标注")):
        p = root / name
        if not p.exists():
            add(OK, name, f"没有（正常：{what}第一次用到时才生成）")
            continue
        try:
            n = loader(p)
        except (ValueError, OSError) as e:
            add(FAIL, name, f"{what}读不出来：{e}")
            continue
        if n == 0:
            add(WARN, name, f"{what}在，但没有一条对得上当前语料——按内容哈希对号入座，"
                            "语料被编辑过或换了目录就会全部失效（文件还在，等于没有）。")
            continue
        entities_attached = entities_attached or name == ".entities.json"
        # 孤儿条目（2026.08.03 外部缺陷报告逼出来的一格）：账本条目对不上任何现存块
        # 就是死账——**部分孤儿比全孤儿隐蔽得多**：接上的那几条让上面那格报 OK，
        # 孤儿那条静默失效。撤回账本的孤儿尤其要命：撤回看着成功了、落盘了、
        # 体检全绿，重启后被撤回的旧说法照常召回。此前 append 手拼块文本与
        # 重启重切不一致就是这么漏网的（那个根因已修，这格防的是同形状的下一个）。
        cur_keys = {_chunk_key(c) for c in index.chunks}
        orphans = [k for k in json.loads(p.read_text(encoding="utf-8"))
                   if k not in cur_keys]
        if orphans:
            add(WARN, name, f"{what}接上 {n} 块，但有 {len(orphans)} 条孤儿条目"
                            f"对不上任何现存块（键：{'、'.join(orphans[:3])}"
                            f"{' 等' if len(orphans) > 3 else ''}）——这些账等于已静默"
                            f"失效；若是撤回账本，对应的旧记录会照常被召回。多半是"
                            f"块正文被编辑过、或旧版本手拼块文本留下的死账。")
        else:
            add(OK, name, f"{what}接上 {n} 块，无孤儿条目")
    supersessions = root / ".supersessions.json"
    if not supersessions.exists():
        add(OK, supersessions.name, "没有（正常：老数据全部按 status=current 读取）")
    else:
        try:
            n = index.load_supersessions(supersessions)
            timeline_ids = {rid for m in index.meta
                            if m.get("layer", "timeline") == "timeline"
                            for rid in m.get("record_id_aliases", [m.get("record_id")])}
            orphans = sorted(set(index.supersession_log) - timeline_ids)
            if orphans:
                add(WARN, supersessions.name,
                    f"事实变迁链有 {len(orphans)} 个 recordId 对不上 timeline："
                    f"{'、'.join(orphans[:3])}{' 等' if len(orphans) > 3 else ''}")
            else:
                add(OK, supersessions.name, f"{n} 个链节点双向一致且均可定位")
        except (ValueError, OSError, json.JSONDecodeError) as e:
            add(FAIL, supersessions.name, f"事实变迁账本读不出来：{e}")
    # 实体边在 build 时算，接上了才重建；条件与服务端另两处一致（issue #36）
    if entities_attached:
        index.build()

    # 写回落点：latent_append/latent_supersede/latent_correct 要往这里写。只用 os.access 判，
    # 不试写——试写就破了只读
    write_root = Path(write_dir).resolve() if write_dir is not None else root / "timeline"
    probe = write_root if write_root.is_dir() else write_root.parent
    outside = False
    if write_dir is not None:
        try:
            write_root.relative_to(root)
        except ValueError:
            outside = True
    if outside:
        # 不报错的失败里最贵的一种：写盘成功、回执正常，但 --corpus 递归读不到它，
        # 于是"记下了"之后永远检索不到自己刚写的东西
        add(FAIL, "写回落点", f"--write-dir {write_root} 不在 --corpus {root} 之内："
            "写得进去，但检索只按 --corpus 递归读，刚写的记忆一条都查不回来。")
    elif os.access(probe, os.W_OK):
        # 落点要报到层：写回只进这一个目录（append_record 构造上锁死的，调用方
        # 传不了路径），人格文件里「按需读取指针」必须盖住它——用户拿这行对自己的
        # 指针，指漏了的症状是"新长出来的记忆按需读不到"，而且不报错
        hint = "" if write_dir is not None else \
            "；未配 --write-dir，用的是缺省落点 <corpus>/timeline。" \
            "要把这支笔写的记录跟语料里别处（例如宿主客户端自动记的那一档）分开，" \
            "就显式配一个 --write-dir，它必须仍落在 --corpus 之内"
        add(OK, "写回落点", f"{write_root} 可写（latent_append 按窗口号+日期"
            f"往这里加文件；人格文件的「按需读取指针」要盖住这个目录）{hint}")
    else:
        add(FAIL, "写回落点", f"{probe} 不可写——模型会说“记下了”，但每一次写回都失败。")

    # thread 落点：没配 --threads 时 latent_thread_close 只活在内存里，进程一退就没了，
    # 下个会话的换窗召回接不上上一次聊到哪
    if not threads_path:
        add(WARN, "会话线索", "没配 --threads，会话收尾只在内存里、进程一退就没——"
                              "下个会话接不上“上次聊到哪”。MCP 配置里补一个 jsonl 路径。")
    else:
        tp = Path(threads_path)
        if not tp.exists():
            writable = tp.parent.exists() and os.access(tp.parent, os.W_OK)
            add(OK if writable else FAIL, "会话线索",
                f"{tp} 还没有（第一次 latent_thread_close 时创建）"
                + ("" if writable else "，但它的父目录不存在或不可写，创建会失败。"))
        else:
            try:
                threads = ThreadStore(tp).all()
            except (ValueError, OSError) as e:
                add(FAIL, "会话线索", f"{tp} 读不出来：{e}")
                threads = None
            if threads is not None:
                latest = max(threads, key=lambda t: (t.window, t.ended_at)) if threads else None
                add(OK, "会话线索", f"{tp}：{len(threads)} 条"
                                    + (f"，最新是第 {latest.window} 个窗口" if latest else ""))
                if latest and latest.open_loops:
                    add(WARN, "旧式未完线索",
                        f"最新 thread 仍有 {len(latest.open_loops)} 条 open_loops；"
                        "它们不再冒充当前未解决集合，请人工复核后显式 open。")

    if embed:
        # 明说不体检，而不是偷偷降级：embed 档下 load_corpus 会把块向量缓存
        # （.embed_cache.json）落在语料目录里，跑一次体检就落一个文件——跟只读冲突
        add(WARN, "检索路线", "体检只走零依赖档：embed 档建库会把块向量缓存"
                              "（.embed_cache.json）写进语料目录，跟“体检不落文件”冲突。"
                              "上面关于语料/时间戳/sidecar 的结论跟检索路线无关，照样作数；"
                              "embed 那一路通不通请直接起一次服务看。")

    # 时区：**没配的那一档必须报出来**（任务卡"写回时区与跨日归窗"）。它是这份报告里
    # 最典型的"不报错的失败"——服务照起、工具照返回成功，只是每天凌晨那几个小时写下的
    # 记忆被记成前一天，而错误日期会进文件名、H2、检索标签和重启后的排序信号。
    # ⚠ 报的是**实际在用的那个时区名**，不是"没配"三个字：用户要能一眼看出
    # 服务器认的是不是他自己那个时区（事故现场服务器认的是 Etc/UTC，用户在东八区）。
    # ⚠ **没配那一档仍然报 ⚠，哪怕默认值已经改成东八区**（2026.08.05 维护者拍板）：
    # 默认值对东八区以外的使用者就是错的，而且照样不报错——这一格是它唯一会露头的
    # 地方。⚠ 别把它降成 ✓：那等于让报告对着"可能不对的日期"打合格证。
    tc = time_context if time_context is not None else TimeContext.default()
    if tc.explicit:
        add(OK, "时区", f"{tc.name}——自然日按这个时区的 00:00～23:59 算，"
                        "写回、归窗、检索标签同一个口径")
    else:
        add(WARN, "时区", f"没配 --timezone，用的是默认值 {tc.name}（东八区）。"
                          "doctor 是独立进程，只看自己这条命令行上的 --timezone；"
                          "服务进程配过不算。"
                          "你就在东八区的话这条可以不管；**不在的话现在写下的记忆"
                          "日期是错的**，且不报错——文件名、记录标题、检索标签和重启后"
                          "的新鲜度信号会一起错。在 MCP 配置里补一行 "
                          "--timezone <你的 IANA 时区>（例如 Europe/Berlin）。")

    # 接线本身：握手 + 工具表 + 一次真检索。前面全绿也可能死在这一步，
    # 而这是唯一一处能证明"这份语料真能被查到"的检查
    srv = MemoryServer(index=index, thread_store=ThreadStore(threads_path), time_context=tc)
    #    ⚠ 故意不接 weights_path：接了的话下面这次检索会把权重落盘，体检就不再只读。
    #    要改这行之前先读 selftest 第 14 项——它就是守这个的。
    hs = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    tools = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    add(OK, "MCP 接线", f"握手 {hs['result']['protocolVersion']}，工具 {len(tools)} 个："
                        + "、".join(t["name"] for t in tools))

    invalid_schemas = []
    for tool in tools:
        schema = tool.get("inputSchema")
        reasons = []
        if not isinstance(schema, dict) or schema.get("type") != "object":
            reasons.append("inputSchema 顶层不是 type: object")
        if isinstance(schema, dict):
            combinators = [name for name in ("anyOf", "oneOf") if name in schema]
            if combinators:
                reasons.append("顶层出现 " + "／".join(combinators))
        if reasons:
            invalid_schemas.append(f"{tool.get('name', '<未命名>')}（{'；'.join(reasons)}）")
    if invalid_schemas:
        add(FAIL, "工具 schema", "；".join(invalid_schemas)
            + "。兼容层可能拒绝整张工具表或丢掉参数。")
    else:
        add(OK, "工具 schema", "全部工具的 inputSchema 顶层均为 type: object，且无 anyOf/oneOf")

    probe = _doctor_probe(index)
    if probe is None:
        add(WARN, "检索自查", "尚无可用的现行内容探针：可能没有活动记忆，或内容缺少区分性词面。"
            "未执行内容检索；配置、握手与工具表已分别检查。"
            "如有现行记忆，请另拿正文中的一句具体原话调用 latent_search。")
        return out
    res = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                      "params": {"name": "latent_search",
                                 "arguments": {"query": probe}}})["result"]
    level, detail = _doctor_probe_outcome(probe, res)
    add(level, "检索自查", detail)
    return out


def _doctor_probe(index):
    """从现行可见正文选择有区分性词面的探针；标题只作兜底，无可用探针返回 None。"""
    from memory_retrieval import tokenize

    excluded = index.hidden_indices() | index.retracted | index.superseded
    ranked = sorted((i for i, meta in enumerate(index.meta)
                     if i not in excluded and meta.get("status", "current") == "current"),
                    key=lambda i: index.meta[i].get("timestamp") or 0, reverse=True)
    # 不先跑 retrieve 来筛“能成功”的查询：探针靠候选资格独立选定，真检索若坏仍须报错。
    # 全文行不截断，避免区分性内容落在通用前缀之后时又退回通用词。
    for use_heading in (False, True):
        for i in ranked:
            candidates = ([index.meta[i].get("heading") or ""] if use_heading else
                          _chunk_body(index.chunks[i]).splitlines())
            for candidate in candidates:
                candidate = candidate.strip()
                if candidate and i in index.lexical_admit(tokenize(candidate)):
                    return candidate
    return None


def _doctor_probe_outcome(probe, result):
    """已用词面候选资格选定的探针，真检索失败仍须报错。"""
    if not result["isError"]:
        return OK, f"拿现行可见内容“{probe}”查得到"
    error = result["content"][0]["text"].splitlines()[0]
    return FAIL, f"拿现行可见内容“{probe}”去查，反而查不到：{error}"


def doctor_conclusion(checks):
    """结论一句话（不带"结论："）：人读报告的最后一行，也是 --json 的 conclusion。"""
    n_fail = sum(1 for c in checks if c["level"] == FAIL)
    n_warn = sum(1 for c in checks if c["level"] == WARN)
    if n_fail:
        return (f"{n_fail} 项过不去" + (f"、{n_warn} 项要注意" if n_warn else "")
                + "。上面标 ✗ 的先修，修完再起服务。")
    if n_warn:
        return (f"能用，{n_warn} 项要注意——标 ⚠ 的都是"
                "“不报错但会悄悄变差”的那类，值得看一眼。")
    return "全部通过。"


def format_doctor_report(checks):
    """体检结果 → 给人看的报告。结论一句话放最后，别让人自己数图标。"""
    lines = ["记忆库部署体检", ""]
    for c in checks:
        lines.append(f"{_DOCTOR_ICON[c['level']]} {c['title']}：{c['detail']}")
    lines += ["", "结论：" + doctor_conclusion(checks), "（体检只读，没有向语料目录写入任何文件。）"]
    return "\n".join(lines)


def doctor_json(checks):
    """体检结果 → 给程序读的形状（UI 状态页用）。status 取最重的一级；
    stats 是各项带的数（正文文件、块、事实、未解决），哪项没跑到就没有那个键。"""
    counts = {lv: sum(1 for c in checks if c["level"] == lv) for lv in (OK, WARN, FAIL)}
    stats = {}
    for c in checks:
        stats.update(c.get("data", {}))
    return {"schemaVersion": 1,
            "status": FAIL if counts[FAIL] else WARN if counts[WARN] else OK,
            "counts": counts, "stats": stats,
            "conclusion": doctor_conclusion(checks),
            "readOnly": True, "checks": checks}


# ---------- 启动失败：给人话、给出口、让用户真的看得见（任务卡"服务端起不来时全是裸堆栈"） ----------
#
# **病在哪**（2026.08.05 维护者本人走完一遍 Operit 接入，一条一条撞出来的）：
# `mcp_server.py` 起不来时全是裸 Python 堆栈，而 stdio 形态下**客户端只显示
# 「连接失败」四个字，那段堆栈用户根本看不到**——手上没有任何下一步。
# 跟《出货闸报错不带出口》是同一个病搬到启动层，而且更严重：出货闸至少把报错
# 打在用户眼前，这里连打都打不出来。
#
# **修法（2026.08.06 维护者拍板：协议降级壳 ＋ 文件留痕）**：
# 1. **协议降级壳**——stdio 档启动失败时不直接死，改起一个「只会说这一句话」的
#    最小 server（`StartupFailureServer`）：照常回 `initialize`，人话进 `instructions`；
#    任何 `tools/call` 一律 `isError=true` 回同一句话。这是**唯一不依赖客户端实现、
#    在 Operit 和 Claude Code 上都能进用户眼**的路径——stderr 那条路已经证明进不去。
# 2. **文件留痕**——同一句话连同完整堆栈写进 `startup_log_path()`，横幅与人话都指这条路。
#
# ⚠ **降级壳不是变相放宽检查**（任务卡第五节第一条）：它**一个真工具都不提供**，
# `tools/list` 只有 `memory_startup_error` 一个诊断工具，任何调用都失败。
# 检查该拒还是拒了，改的只是**拒绝怎么说话**。谁以后想往这个壳里塞一个"能用的"
# 工具当降级服务，那就是这张卡明确禁止的事。
#
# ⚠ **这一节管不到「用户真的看见了没有」**：那要拿真客户端故意造一次失败、看它
# 界面上出现了什么（任务卡靶心二）。**我们在终端里看到了不算**——终端是我们的
# 视角，不是用户的。

# 慢加载提示的两道门槛（秒）。第一道给"是不是卡死了"一个答复，第二道让久等的人
# 知道进程还活着。⚠ stdio 只提示，**不改加载时序**（任务卡靶心四：改成全异步/懒加载会
# 把可见的慢换成不可见的慢——握手秒回、第一次 latent_search 卡死，更糟）。
# **--http 例外**：先开端口、后台建索引，建好前工具回明说的“索引还在建”，
# 所以那条路上第一次 latent_search 不是卡死而是一句人话（任务卡「HTTP启动先握手后建索引」）；
# 本提示只留给 stdio。
_SLOW_LOAD_NOTICE_SECONDS = (5.0, 30.0)

# 启动失败报告落盘的目录，可用环境变量顶掉（容器里 HOME 可能不可写）
STARTUP_LOG_DIR_ENV = "MEMORY_MCP_LOG_DIR"


def startup_log_path():
    """启动失败报告写哪儿：`$MEMORY_MCP_LOG_DIR`／默认 `~/.memory-mcp`。

    ⚠ **刻意不落在 `--corpus` 目录下**：第 1 条（语料/模型加载失败）里那个目录
    本身就可能是出问题的一方，而且语料目录是**会被同步、会被贴给别人看**的地方，
    堆栈里带着本机路径。"""
    base = os.environ.get(STARTUP_LOG_DIR_ENV) or (Path.home() / ".memory-mcp")
    return Path(base) / "last-startup-error.log"


def _missing_embed_lib(exc):
    """embed 档要的库（fastembed／onnxruntime）没装在服务端所用的 Python 里。
    跟“没网”分开报：常见原因是装进了 venv、配置里却是 venv 外的解释器，联网解决不了。"""
    for e in (exc, exc.__cause__, exc.__context__):
        if isinstance(e, ImportError):
            return getattr(e, "name", None) or "fastembed"
    return None


def _looks_offline(exc):
    """这个异常是不是「拉不到模型」那一类（没网／下不动／库没装）。

    ⚠ **只在 embed 档的加载阶段问这句话**——分档主要靠**出错在哪个阶段**
    （加载 vs 绑端口），不靠翻异常文本，这样第 1 条与第 3 条不可能串。
    这里问的是加载阶段内部的第二层：是"拿不到模型"还是"语料本身有问题"。"""
    for e in (exc, exc.__cause__, exc.__context__):
        if e is None:
            continue
        if isinstance(e, (socket.gaierror, TimeoutError)):
            return True
        if isinstance(e, OSError) and e.errno in (
                errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ECONNREFUSED,
                errno.ETIMEDOUT, errno.ENETDOWN):
            return True
        name = type(e).__name__
        if name in ("ConnectError", "ConnectTimeout", "ReadTimeout", "ProxyError",
                    "RequestError", "TransportError", "SSLError", "HTTPError",
                    "ConnectionError", "MaxRetryError", "NewConnectionError",
                    "URLError"):
            return True
        text = str(e)
        for probe in ("Network is unreachable", "Temporary failure in name resolution",
                      "Max retries exceeded", "Failed to establish a new connection",
                      "getaddrinfo failed", "Name or service not known"):
            if probe in text:
                return True
    return False


def startup_failure_report(stage, exc, *, embed=False, http_bind=None, log_path=None):
    """把一次启动失败翻成「一句人话 ＋ 一条可照抄的出口」。

    `stage` 有三个值，对应任务卡那张表里仍然作数的失败路径，外加 `args` 解析阶段：
      - `"config"` → `args` 解析之后、建索引之前的配置失败（`--raw-dir` 位置不对，或 `--timezone`
                     认不出 IANA 名，多见于没装 tzdata 的 Windows。2026.08.22
                     「stdio 档启动失败无出口」把它接进这条出口）
      - `"load"`  → 建索引/加载语料这一段（第 1 条在这里）
      - `"bind"`  → `--http` 绑端口这一段（第 3 条在这里）
    （表里第 4 条「语料很大时像卡死」不是失败，走 `slow_load_notice`；
    ⚠ **编号按任务卡那张表，故意不重排**——②虽已划掉也不把③④提上来，
    重排会让别处对「②」的引用悄悄指向另一条。）

    返回一段多行文本，第一行是人话、第二行是出口，末行指向落盘的完整堆栈。"""
    bind_unavailable = (
        stage == "bind" and isinstance(exc, OSError) and
        (exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) == 10013)
    )
    if bind_unavailable:
        why = (f"要监听的地址已经被别的进程占着，或被 Windows 保留，"
               f"起不来（{http_bind}）。")
        how = ("出口：换一个端口重起（例如 --http 127.0.0.1:8766），"
               "或者先把占着这个端口的进程停掉再重起"
               "（Linux/macOS：lsof -i :<端口>；Windows：netstat -ano | findstr :<端口>）。")
    elif stage == "load" and embed and _missing_embed_lib(exc):
        missing = _missing_embed_lib(exc)
        why = (f"embed 档要用的库 {missing} 在服务端所用的 Python 里没装"
               f"（当前解释器：{sys.executable}）。")
        how = ("出口：二选一——①用这个解释器装上：<解释器> -m pip install fastembed"
               "（用 venv 的话，MCP 配置里的 command 要指向 venv 里的 python）；"
               "②不想装就重跑 python memory_init.py --step route --route zero-dep，"
               "让它重新生成客户端配置。")
    elif stage == "load" and embed and _looks_offline(exc):
        why = "这台机器上没有现成的 embedding 模型，而现在也下不下来（没网或下载被挡）。"
        how = ("出口：二选一——①连上网再起一次，让它把模型下完（只需一次，之后离线可用）；"
               "②不想下模型就重跑 python memory_init.py --step route --route zero-dep，"
               "让它重新生成客户端配置。"
               "⚠ 不要自己把配置里的 --embed 删掉：--embed 必须跟 init_state 记的检索路线一致，"
               "手删参数是隐患，正确出口是重跑 --step route。")
    elif stage == "config":
        # exc（TimeContext 抛的 ValueError）自己就写着完整人话＋出口
        # （pip install tzdata／固定偏移 UTC+08:00），已过内测判据。直接拿来用，
        # ⚠ **不在这里另写一句"更好的"措辞**——那会造出第二份口径（CLAUDE.md 第 11 条）。
        why = str(exc)
        how = None
    elif stage == "load":
        why = "加载阶段失败了；只凭这次异常无法判断是配置、依赖还是语料出了问题。"
        how = ("出口：先把同一行参数里的 --http/--threads 都留着、"
               "把命令换成 python mcp_server.py --doctor --corpus <同一个目录> 跑一次；"
               "体检只读不写盘。若体检没指出问题，再看随后落盘的完整报错，"
               "按里面的异常类型排查配置值、依赖或模型服务。")
    else:
        why = "服务端在启动阶段失败了。"
        how = ("出口：python mcp_server.py --doctor --corpus <同一个目录> 跑一次体检，"
               "再看下面那份完整报错。")
    # config 档 how 为 None（人话全在 why=str(exc) 里，不另造出口）；其余档 how 恒是字符串
    lines = [ln for ln in ("记忆协议服务端没能起来。",
                           f"原因：{why}",
                           how,
                           f"（技术细节：{type(exc).__name__}: {exc}）") if ln]
    if log_path is not None:
        lines.append(f"完整报错已经写进 {log_path}，排查时把那个文件贴出来即可。")
    return "\n".join(lines)


def write_startup_log(report, exc, path=None):
    """把人话和完整堆栈一起落盘，返回落点；写不进去就返回 None（**不许因此再崩一次**）。

    ⚠ 写失败必须吞掉：这段代码只在"已经失败了"的路径上跑，让它自己抛异常
    等于把用户仅剩的那句人话也弄丢——正是这张卡在治的形状。"""
    path = Path(path) if path is not None else startup_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(_dt_tz.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# 记忆协议 MCP server 启动失败（{stamp}）\n\n{report}\n\n")
            f.write("--- 完整堆栈（给排查用，上面那几行才是给你看的）---\n")
            f.write("".join(traceback.format_exception(
                type(exc), exc, exc.__traceback__)))
        return path
    except OSError:
        return None


class StderrTee:
    """把 stderr 原样转发到终端，同时追加落盘一份。`--log-file` 的全部实现。

    治的是 issue #20 那个形状：stdio 传输下 stderr 由客户端接管，而**客户端
    经常直接丢弃**（本文件另一处注释早就写了这件事）。于是子进程崩没崩、什么时候重启的、
    堆栈是什么，全都没有落点——报告人只能靠回头翻 token 账单发现某段前缀被重复计费，
    倒推"是不是重启过"。那是成本层面的事后取证，定位不到任何东西。

    ⚠ 选择"换掉 `sys.stderr`"而不是改几十个 `print(..., file=sys.stderr)` 调用点：
    `print` 每次调用都现取 `sys.stderr`，换掉全局引用就等于全部接管，且解释器抛
    未捕获异常时也走同一个口子（堆栈一起落盘）。改调用点则必漏——本文件里光是
    `print(..., file=sys.stderr)` 就散在启动、拒绝、异常、横幅四类路径上。

    ⚠ 写盘失败一律吞掉、退回纯终端输出：这东西是排查用的旁路，绝不许因为日志写不进去
    反过来把服务弄崩（同 write_startup_log 那条约束）。"""

    def __init__(self, stream, handle):
        self._stream = stream
        self._handle = handle

    def write(self, text):
        written = self._stream.write(text)
        try:
            self._handle.write(text)
            self._handle.flush()      # 崩溃前最后几行不许留在缓冲区里
        except (ValueError, OSError):
            pass
        return written

    def flush(self):
        try:
            self._stream.flush()
        except (ValueError, OSError):
            pass
        try:
            self._handle.flush()
        except (ValueError, OSError):
            pass

    def isatty(self):
        try:
            return self._stream.isatty()
        except (ValueError, OSError):
            return False


def install_stderr_tee(path, stream=None, now=None):
    """按 `--log-file` 接上 tee，返回接好的流；接不上就原样返回、只抱怨一句。

    每次进程起来都先写一行带 pid 和时间的横幅——**这一行本身就是 issue #20 要的证据**：
    同一个 `--log-file` 里出现第二条横幅，就说明子进程确实重启过一次，不必再靠
    token 账单倒推。"""
    stream = stream or sys.stderr
    stamp = (now or datetime.now(_dt_tz.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        p = Path(path)
        if p.parent != Path(""):
            p.parent.mkdir(parents=True, exist_ok=True)
        handle = open(p, "a", encoding="utf-8")
        handle.write(f"\n===== 进程启动 pid={os.getpid()} {stamp} =====\n")
        handle.flush()
    except OSError as e:
        print(f"⚠ --log-file 写不进去（{type(e).__name__}: {e}），"
              f"这次只往终端打；服务照常起。", file=stream)
        return stream
    return StderrTee(stream, handle)


def slow_load_notice(stream=None, thresholds=_SLOW_LOAD_NOTICE_SECONDS):
    """加载慢过门槛就说一句话，返回一个「加载完了叫我」的取消函数。

    治的是任务卡那张表**第 4 条**：语料很大时握手前要先把全库读完建索引，
    这段时间里进程一声不吭，看起来跟卡死一模一样，客户端只会超时。

    ⚠ **这一轮只做到「慢的时候有话说」**（靶心四，防过度纠正）：
    **stdio** 不把加载改成全异步/懒加载——那样握手秒回、第一次 `latent_search` 卡死，
    是把可见的慢换成不可见的慢。（**--http 已另开卡改了**：先握手、后台建索引，建好前工具
    明说“索引还在建”，不卡死；见任务卡「HTTP启动先握手后建索引」。stdio 握手走 stdout，不适用。）

    ⚠ **这句话走 stderr，因此在 stdio 形态下用户多半看不到**——这跟降级壳
    （失败路径）不是一回事：第 4 条最终是"加载完了、能起来"，协议流那时才开始，
    没有一个既不撒谎又能提前说话的口子。别把这条读成"第 4 条也解决了可见性"。"""
    stream = stream or sys.stderr
    timers = []

    def say(text):
        print(text, file=stream)
        try:
            stream.flush()
        except (ValueError, OSError):
            pass

    first, second = thresholds
    timers.append(threading.Timer(first, say, args=(
        "正在读语料建索引……语料多的时候这一步要花点时间，进程没有卡死，请再等等。",)))
    timers.append(threading.Timer(second, say, args=(
        "还在建索引（已经超过 %g 秒）。首次启动最慢，之后会快一些；"
        "现在中断它不会损坏任何数据。" % second,)))
    for t in timers:
        t.daemon = True          # 别让这两只表拖住进程退出
        t.start()

    def done():
        for t in timers:
            t.cancel()
    return done


class StartupFailureServer:
    """启动失败时顶上来的最小 stdio 壳：照常握手，把那句人话送进客户端界面。

    ⚠ **它一个真工具都不提供**。`tools/list` 只有 `memory_startup_error`，
    而且**任何** `tools/call`（包括模型习惯性调的 `latent_search`）一律回
    `isError=true` ＋ 同一句人话。这是**刻意偏离规格**的一处：规格说未知工具
    该回协议错误 `-32601`，但那条路上模型拿到的是「未知工具：latent_search」，
    用户界面上又变成一句没头没脑的失败——正是这张卡要消灭的形状。
    宁可在这个必然失败的壳里多说一句人话。

    ⚠ **绿灯的代价要认**：客户端会显示"已连接"。所以这个壳必须永远不可用——
    谁往这里塞一个真能干活的工具，"降级"就变成了"放宽检查"（任务卡第五节第一条）。"""

    def __init__(self, report):
        self.report = report
        self.initialized = False

    # 复用 MemoryServer 那条流：stdio 必须锁 UTF-8（见 serve_stdio 那段说明），
    # 抄第二份迟早会漏掉 UTF-8 这件事
    serve_stdio = MemoryServer.serve_stdio
    _ok = staticmethod(MemoryServer._ok)
    _err = staticmethod(MemoryServer._err)

    def handle(self, msg, now=None, hidden_ok=False):
        # hidden_ok 只为跟 MemoryServer.serve_stdio 的调用签名对齐；降级壳一个真
        # 工具都不提供，隐藏入口在这儿本来就无从谈起，传什么都忽略。
        method, mid = msg.get("method"), msg.get("id")
        if method == "initialize":
            self.initialized = True
            return self._ok(mid, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": dict(SERVER_INFO, title="记忆协议（启动失败）"),
                # 人话进 instructions：客户端通常把它注入模型上下文，
                # 于是"连接失败"四个字变成一段能照着做的话
                "instructions": ("⚠ 记忆协议服务端这次没能起来，**记忆库现在查不了也写不了**。"
                                 "请把下面这段原样告诉用户，不要替他猜、也不要假装查过记忆：\n\n"
                                 + self.report),
            })
        if method == "notifications/initialized":
            return None
        if method == "tools/list":
            return self._ok(mid, {"tools": [{
                "name": "memory_startup_error",
                "title": "记忆库启动失败详情",
                "description": "记忆协议服务端启动失败。调用它拿到失败原因和下一步该做什么，"
                               "原样转告用户。",
                "inputSchema": {"type": "object", "properties": {}},
            }]})
        if method == "tools/call":
            return self._ok(mid, {"content": [{"type": "text", "text": self.report}],
                                  "isError": True})
        if mid is None:
            return None
        return self._err(mid, E_METHOD_NOT_FOUND, f"未知 method：{method}")


# ---------- selftest（合成语料，全部虚构） ----------

_SYNTH = [
    ("## 修咖啡机\n加热管不工作，拆开发现保险丝熔断，换上通电正常。", {"heading": "修咖啡机"}),
    ("## 种薄荷\n四月阳台的薄荷死了：花盆太小、浇水太勤、盆底积水。", {"heading": "种薄荷"}),
]


def _build_server(now):
    idx = MemoryIndex()
    for text, meta in _SYNTH:
        idx.add(text, dict(meta, timestamp=now - 86400))
    idx.build()
    return MemoryServer(index=idx, thread_store=ThreadStore())


def _selftest_search_visible_body():
    """结构化优先的宿主必须同时读到正文与完整来源编号。"""
    index = MemoryIndex()
    texts = ["青铜齿轮样品甲，检验标记为占位甲。", "青铜齿轮样品乙，检验标记为占位乙。"]
    for number, text in enumerate(texts):
        index.add(text, {"source": f"neutral-{number}.md", "chunk_index": number})
    index.build()
    srv = MemoryServer(index=index, enable_passive_recall=True)
    result = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": "latent_search", "arguments": {
                             "query": "青铜齿轮", "topN": 2}}})["result"]
    structured = result["structuredContent"]
    assert structured.get("text") == result["content"][0]["text"], \
        "云端结构化返回必须包含与 content 相同的正文"
    assert "占位甲" in structured["text"] and "占位乙" in structured["text"], \
        "正文必须包含检索到的中性样品原文，不能只有编号"
    visible_ids = set(re.findall(r"\b[0-9a-f]{16}\b", json.dumps(structured)))
    evidence = structured["passiveRecall"]["evidence"]
    assert len(evidence) == 2 and all(
        re.fullmatch(r"[0-9a-f]{16}", row["recordId"])
        and row["recordId"] in visible_ids for row in evidence), \
        "每条原始 recordId 必须被宿主 JSON dump 正则完整提取"
    print("selftest 搜索正文可见：通过（中性双记录、正文与来源编号）")


def _selftest_structured_text_every_tool(now=1_800_000_000.0):
    """issue #33：开自动浮现后，每个模型可见工具的 structuredContent 都要带与 content 相同的正文。

    判据（先写后跑）：从 tools/list（普通凭证，不含隐藏入口）逐个工具各调一次“正常”与一次
    “空参数”；凡结果带 structuredContent，其 `text` 必须与 content[0].text 逐字相同。
    session_start、append、fact_backfill 三个正常调用必须真的带了 structuredContent，
    否则这条判据没咬到 issue 里那几个工具（夹具没开自动浮现时会静默全绿）。
    采集条件：stdlib 服务端、临时双层语料、零依赖检索、不配 --embed。"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        corpus, index_dir = Path(td) / "corpus", Path(td) / "index"
        corpus.mkdir()
        index_dir.mkdir()
        source_dirs, loader = make_corpus_loader(corpus, index_dir)
        srv = MemoryServer(index=loader(), thread_store=ThreadStore(), corpus_dir=corpus,
                           index_dir=index_dir, source_dirs=source_dirs, loader=loader,
                           retractions_path=corpus / ".retractions.json",
                           supersessions_path=corpus / ".supersessions.json",
                           enable_passive_recall=True)
        def call(name, args):
            return srv.handle({"jsonrpc": "2.0", "id": 33, "method": "tools/call",
                               "params": {"name": name, "arguments": args}}, now=now)["result"]
        appended = call("latent_append", {
            "text": "结构化验证用的灯罩是橙色的。", "current_state": "虚构验证数据",
            "indexEvidence": [{"type": "state", "quote": "结构化验证用的灯罩是橙色的"}]})
        record_id = re.search(r"recordId=([0-9a-f]{16})", appended["content"][0]["text"]).group(1)
        normal = {
            "latent_search": {"query": "灯罩是什么颜色"},
            "latent_session_start": {},
            "latent_append": {"text": "结构化验证用的台灯放在窗边。",
                              "current_state": "虚构验证数据"},
            "latent_supersede": {"supersedes": record_id, "text": "结构化验证用的灯罩换成了白色。",
                                 "current_state": "虚构验证数据", "mode": "preflight"},
            "latent_correct": {"quote": "结构化验证用的台灯放在窗边", "reason": "虚构验证"},
            "latent_cleanup": {"recordId": record_id, "action": "preview"},
            "latent_unresolved": {"action": "none"},
            "latent_thread_close": {"summary": "结构化验证收尾。", "current_state": "虚构验证数据"},
            FACT_BACKFILL_TOOL: {"action": "status"},
        }
        tools = [t["name"] for t in srv.handle(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]]
        assert PASSIVE_RECALL_TOOL not in tools and FACT_BACKFILL_TOOL in tools, tools
        assert set(tools) == set(normal), f"新增工具要补进这条判据：{sorted(set(tools) ^ set(normal))}"
        must_carry = {"latent_session_start", "latent_append", FACT_BACKFILL_TOOL}
        carried = set()
        for name in tools:
            for is_normal, args in ((True, normal[name]), (False, {})):
                result = call(name, args)
                structured = result.get("structuredContent")
                if structured is None:
                    continue
                assert structured.get("text") == result["content"][0]["text"], \
                    f"{name} 的 structuredContent 缺正文或与 content 不一致：{structured}"
                if is_normal and not result["isError"]:
                    carried.add(name)
        assert must_carry <= carried, \
            f"夹具没咬到 issue #33 点名的工具（正常调用未带 structuredContent）：{must_carry - carried}"
    print("selftest 结构化正文：通过（每个模型可见工具 structuredContent.text 与 content 一致）")


def _selftest_duplicate_records(now=1_800_000_000.0):
    """issue #67：一字不差的重复写入不能把 correct／cleanup 卡成死锁。

    判据：① 写回目录里有不带 ## 节的导入文件时，cleanup 照样能定位别的文件里的记录；
    ② 同一文件里两节一字不差（同一 recordId）时，correct 的报错列出 recordId 并指向 cleanup；
    cleanup preview 说明有 2 份、delete 只删最后一份，正文还剩一份可检索；
    ③ 10 分钟内同一段正文重复 append 不再落第二份，回执给出已有 recordId；
    ④ 正文不同但都含同一段 quote 时，报错列出两个候选，带 recordId 只撤指定那条；
    ⑤ quote 只差全半角／引号时，correct 照样定位。采集条件：stdlib 服务端、临时语料、零依赖检索。"""
    import tempfile
    tc = TimeContext.default()
    with tempfile.TemporaryDirectory() as td:
        corpus = Path(td) / "corpus"
        timeline = corpus / "timeline"
        timeline.mkdir(parents=True)
        # 导入语料：没有 ## 节，文件名照样是 window_*.md
        (timeline / "window_01_2026-01-01.md").write_text(
            "# 导入的旧窗口\n\n普通导入正文，没有记录节。\n", encoding="utf-8")
        dup = (f"## 2027-01-15 记\n{record_time_marker(now - 3600, tc)}\n"
               "虚构验证：阳台的绣球开成了蓝色。\n当下状态：虚构验证数据")
        (timeline / "window_02_2027-01-15.md").write_text(
            "# 第2个窗口 · 2027-01-15\n\n"
            f"## 2027-01-15 记\n{record_time_marker(now - 7200, tc)}\n"
            "虚构验证：楼下新开了一家修鞋铺。\n当下状态：虚构验证数据\n\n"
            + dup + "\n\n" + dup + "\n", encoding="utf-8")
        loader = lambda: load_corpus(corpus)
        mk = lambda: MemoryServer(index=loader(), thread_store=ThreadStore(), corpus_dir=corpus,
                                  loader=loader, retractions_path=corpus / ".retractions.json")
        srv = mk()
        def call(name, args, at):
            return srv.handle({"jsonrpc": "2.0", "id": 67, "method": "tools/call",
                               "params": {"name": name, "arguments": args}}, now=at)["result"]
        text = lambda r: r["content"][0]["text"]

        r = call("latent_correct", {"quote": "阳台的绣球开成了蓝色", "reason": "虚构验证"}, now)
        assert r["isError"] is True and "一字不差的重复写入" in text(r), text(r)
        rid = re.search(r"recordId=([0-9a-f]{16})", text(r)).group(1)
        assert "latent_cleanup" in text(r), text(r)

        preview = call("latent_cleanup", {"action": "preview", "recordId": rid}, now + 1)
        assert preview["isError"] is False and "2 份" in text(preview), text(preview)
        token = re.search(r"确认令牌：(DELETE-[0-9a-f]{16}-[0-9a-f]{16})", text(preview)).group(1)
        r = call("latent_cleanup", {"action": "delete", "recordId": rid, "confirmation": token,
                                    "reason": "虚构验证：重复写入"}, now + 2)
        assert r["isError"] is False and "保留 1 份" in text(r), text(r)
        body = (timeline / "window_02_2027-01-15.md").read_text(encoding="utf-8")
        assert body.count("绣球开成了蓝色") == 1 and "修鞋铺" in body, body
        assert (timeline / "window_01_2026-01-01.md").exists(), "导入文件不受影响"
        found = call("latent_search", {"query": "阳台绣球蓝色"}, now + 3)
        assert "绣球开成了蓝色" in text(found), text(found)

        # ③ 重试连写
        first = call("latent_append", {"text": "虚构验证：洗衣机换了进水管。",
                                       "current_state": "虚构验证数据"}, now + 10)
        assert first["isError"] is False, text(first)
        first_id = re.search(r"recordId=([0-9a-f]{16})", text(first)).group(1)
        again = call("latent_append", {"text": "虚构验证：洗衣机换了进水管。",
                                       "current_state": "虚构验证数据"}, now + 11)
        assert again["isError"] is False and "bodyStatus=duplicate" in text(again) \
            and first_id in text(again), text(again)
        # 按 recordId 读全文：普通写回长记录展示开头，带 recordId 要回整条、不截断
        long_tail = "虚构验证长记录结尾在这里"
        long_rec = call("latent_append", {"text": "虚构验证：长记录开头。" + "铺垫的话。" * 150 + long_tail,
                                          "current_state": "虚构验证数据"}, now + 12)
        long_id = re.search(r"recordId=([0-9a-f]{16})", text(long_rec)).group(1)
        clipped = text(call("latent_search", {"query": "虚构验证长记录开头"}, now + 13))
        assert long_tail not in clipped and "带上这条的 recordId" in clipped, clipped
        whole = call("latent_search", {"query": "长记录", "recordId": long_id}, now + 14)
        assert whole["isError"] is False and long_tail in text(whole) \
            and "【记录全文】" in text(whole) and "已截断" not in text(whole), text(whole)
        assert call("latent_search", {"query": "x", "recordId": "0" * 16}, now + 15)["isError"] is True
        assert call("latent_search", {"query": "x", "recordId": "不是编号"}, now + 15)["isError"] is True
        written = "".join(p.read_text(encoding="utf-8") for p in timeline.glob("window_*.md"))
        assert written.count("洗衣机换了进水管") == 1, written
        later = call("latent_append", {"text": "虚构验证：洗衣机换了进水管。",
                                       "current_state": "虚构验证数据"}, now + 11 + 3600)
        assert "bodyStatus=duplicate" not in text(later), "超过 10 分钟的同一句话照常写"

        # ④ 不同正文共享同一段 quote
        for n, body_text in enumerate(("虚构验证：周六去看了蓝鲸展，排队很久。",
                                       "虚构验证：周日又去看了蓝鲸展，人少多了。")):
            assert call("latent_append", {"text": body_text, "current_state": "虚构验证数据"},
                        now + 20 + n)["isError"] is False
        r = call("latent_correct", {"quote": "去看了蓝鲸展", "reason": "虚构验证"}, now + 30)
        ids = re.findall(r"recordId=([0-9a-f]{16})", text(r))
        assert r["isError"] is True and len(set(ids)) == 2 and "候选" in text(r), text(r)
        sunday = [i for i in srv.index.chunks if "周日又去" in i][0]
        r = call("latent_correct", {"quote": "去看了蓝鲸展", "reason": "虚构验证",
                                    "recordId": _chunk_key(sunday)}, now + 31)
        assert r["isError"] is False, text(r)
        found = text(call("latent_search", {"query": "蓝鲸展"}, now + 32))
        assert "排队很久" in found and "人少多了" not in found, found

        # ⑤ 全半角／引号差异
        call("latent_append", {"text": "虚构验证：她说“下次带伞”，结果还是忘了。",
                               "current_state": "虚构验证数据"}, now + 40)
        r = call("latent_correct", {"quote": '她说"下次带伞"，结果还是忘了', "reason": "虚构验证"},
                 now + 41)
        assert r["isError"] is False and "已撤回" in text(r), text(r)
    print("selftest 重复记录：通过（导入文件不挡 cleanup；一字不差的副本 correct 指路、cleanup 只删多余一份；"
          "10 分钟内重复 append 不落第二份；多命中列候选并可按 recordId 指定；引号形态差异可定位）")


def _selftest_retract_index_followers(now=1_800_000_000.0):
    """issue #39：latent_correct 撤回某条记录时，它自己的推荐索引摘要也要退出检索。

    判据（先写后跑，按 issue 复现原样）：A 带 indexEvidence 写入 → correct 撤回 A 并写更正 B →
    ① latent_search 不再返回 A 的正文、index 摘要或 recordId；② 回执如实说出摘要条数；
    ③ 换窗召回（recall_recent）与 session_start 不再端出 A；④ 重启（从盘上重建并接回撤回账本）
    后同样成立；⑤ 只含摘要原句（不带句号、正文与摘要同时命中）的 quote 不算“多条歧义”；
    ⑥ B 可以按 recordId 补自己的索引并被检索到。采集条件：stdlib 服务端、临时双层语料、零依赖检索。"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        corpus, index_dir = Path(td) / "corpus", Path(td) / "index"
        corpus.mkdir()
        index_dir.mkdir()
        source_dirs, loader = make_corpus_loader(corpus, index_dir)
        mk = lambda: MemoryServer(index=loader(), thread_store=ThreadStore(), corpus_dir=corpus,
                                  index_dir=index_dir, source_dirs=source_dirs, loader=loader,
                                  retractions_path=corpus / ".retractions.json",
                                  supersessions_path=corpus / ".supersessions.json")
        srv = mk()
        def call(server, name, args, at):
            return server.handle({"jsonrpc": "2.0", "id": 39, "method": "tools/call",
                                  "params": {"name": name, "arguments": args}}, now=at)["result"]
        # 无关填充：区分性词面上限是 max(3, N//5) 块（撤回块仍计入 df），A、A 摘要、B、
        # B 摘要四块都含“帐篷”，库太小时它不算区分性词面、检索整体留空，
        # 下面“不再返回 A”就成了空转判据。16 条填充让 N≥20。
        for filler in ("周末去河边公园散步，看见两只白鹭。", "阁楼那台天文镜换了目镜。",
                       "厨房的咖啡机换了保险丝。", "阳台的薄荷又发了新芽。",
                       "楼下面包店周三休息。", "自行车后胎补过一次。", "书架第二层放旧杂志。",
                       "冰箱里的酸奶下周过期。", "邻居家的狗叫豆豆。", "雨伞落在了地铁上。",
                       "台灯的灯泡换成了暖光。", "楼道的感应灯坏了。", "网球拍重新穿了线。",
                       "花瓶里插了几枝桂花。", "电饭煲的内胆有划痕。", "钥匙扣是一只小鲸鱼。"):
            call(srv, "latent_append", {"text": filler, "current_state": "虚构填充"}, now - 100)
        appended = call(srv, "latent_append", {
            "text": "验证用帐篷是蓝色的。", "current_state": "虚构验证数据",
            "indexEvidence": [{"type": "state", "quote": "验证用帐篷是蓝色的"}]}, now)
        text_a = appended["content"][0]["text"]
        assert "indexStatus=indexed" in text_a, text_a
        id_a = re.search(r"recordId=([0-9a-f]{16})", text_a).group(1)
        assert list(index_dir.rglob(f"*_record_{id_a}_item_01.md")), "夹具：A 的索引摘要应已落盘"
        corrected = call(srv, "latent_correct", {
            "quote": "验证用帐篷是蓝色的。", "reason": "虚构验证：颜色记错了",
            "correction": "验证用帐篷其实是绿色的。", "current_state": "虚构验证数据"}, now + 10)
        receipt = corrected["content"][0]["text"]
        assert corrected["isError"] is False and "retractionStatus=applied" in receipt, receipt
        assert "1 条索引摘要也一并退出检索" in receipt, f"回执要如实报出跟着退出的摘要条数：{receipt}"
        id_b = re.search(r"新 recordId=([0-9a-f]{16})", receipt).group(1)

        def assert_gone(server, label):
            res = call(server, "latent_search", {"query": "验证用帐篷是什么颜色", "topN": 8}, now + 20)
            body = res["content"][0]["text"]
            assert res["isError"] is False and id_b in body, f"{label}：检索应照常返回更正 B：{body}"
            assert "蓝色" not in body and id_a not in body, f"{label}：检索仍返回被撤回的 A：{body}"
            recent = server.index.recall_recent(topN=20, now=now + 20)
            assert all(r["meta"].get("record_id") != id_a and "蓝色" not in r["text"]
                       for r in recent), f"{label}：换窗召回仍端出 A 的块"
            opening = call(server, "latent_session_start", {}, now + 20)["content"][0]["text"]
            assert "蓝色" not in opening, f"{label}：session_start 仍端出 A：{opening}"
        assert_gone(srv, "撤回当场")
        assert_gone(mk(), "重启后")

        backfill = call(srv, "latent_append", {
            "recordId": id_b,
            "indexEvidence": [{"type": "event", "quote": "验证用帐篷其实是绿色的"}]}, now + 30)
        assert backfill["isError"] is False and "indexStatus=indexed" in backfill["content"][0]["text"], \
            f"更正 B 必须能按 recordId 补自己的索引：{backfill}"
        found_b = call(srv, "latent_search", {"query": "验证用帐篷是什么颜色", "topN": 8}, now + 31)
        body_b = found_b["content"][0]["text"]
        assert "绿色" in body_b and f"_record_{id_b}_item_01" in body_b and "蓝色" not in body_b, body_b

    # ⑤ 摘要是从正文逐字摘的：quote 同时命中正文和它自己的摘要，按一条记录撤回
    idx = MemoryIndex()
    idx.add("## 记录\n验证用水壶是黄色的。", {"layer": "timeline"})
    rid = idx.meta[0]["record_id"]
    idx.add("**2026.10.01** · 原文证据索引\n状态：验证用水壶是黄色的",
            {"layer": "index", "record_id": rid, "record_id_aliases": [rid]})
    idx.add("## 别的记录\n验证用水杯是白色的。", {"layer": "timeline"})
    idx.build()
    hit, _ = idx.retract("验证用水壶是黄色的", "虚构验证")
    assert hit == 0 and idx.retracted == {0, 1}, f"正文与它自己的摘要要一起撤、且不算歧义：{idx.retracted}"
    print("selftest 撤回带走索引摘要：通过（检索、换窗召回、session_start、重启、补更正索引）")


def _selftest_status_ops_no_rebuild(now=1_800_000_000.0):
    """增量构建卡 A 步：撤回、取代、隐藏这三类状态操作不触发全量重建，三个检索入口的结果
    与“从盘上重新建一次”逐位一致；#39（撤回带走自身索引摘要）在不重建时仍成立；
    latent_unresolved 不重建、不改语料指纹。判据与实测表见任务卡第四之二节。
    变异：retract() 里加一次 build() → 计数断言红；撤回不带走摘要 → #39 那条红。"""
    import tempfile
    from memory_retrieval import register_hidden_hook, _HIDDEN_HOOKS
    counts = {"build": 0, "reload": 0}
    real_build, real_reload = MemoryIndex.build, MemoryServer._reload_from_disk
    def counting_build(self):
        counts["build"] += 1
        return real_build(self)
    def counting_reload(self):
        counts["reload"] += 1
        return real_reload(self)
    lock_on = [False]
    def test_hidden(index, at):
        return [i for i, c in enumerate(index.chunks) if "锁住的信" in c] if lock_on[0] else ()
    register_hidden_hook(test_hidden)
    MemoryIndex.build, MemoryServer._reload_from_disk = counting_build, counting_reload
    try:
        with tempfile.TemporaryDirectory() as td:
            corpus, index_dir = Path(td) / "corpus", Path(td) / "index"
            corpus.mkdir()
            index_dir.mkdir()
            source_dirs, loader = make_corpus_loader(corpus, index_dir)
            mk = lambda: MemoryServer(index=loader(), thread_store=ThreadStore(), corpus_dir=corpus,
                                      index_dir=index_dir, source_dirs=source_dirs, loader=loader,
                                      retractions_path=corpus / ".retractions.json",
                                      supersessions_path=corpus / ".supersessions.json",
                                      enable_passive_recall=True)
            srv = mk()
            def call(server, name, args, at):
                return server.handle({"jsonrpc": "2.0", "id": 36, "method": "tools/call",
                                      "params": {"name": name, "arguments": args}},
                                     now=at, hidden_ok=True)["result"]
            # 填充让区分性词面有意义（同 #39 自检的理由：库太小时检索整体留空，判据空转）
            for filler in ("周末去河边公园散步，看见两只白鹭。", "阁楼那台天文镜换了目镜。",
                           "厨房的咖啡机换了保险丝。", "阳台的薄荷又发了新芽。",
                           "楼下面包店周三休息。", "自行车后胎补过一次。", "书架第二层放旧杂志。",
                           "冰箱里的酸奶下周过期。", "邻居家的狗叫豆豆。", "雨伞落在了地铁上。",
                           "台灯的灯泡换成了暖光。", "楼道的感应灯坏了。", "网球拍重新穿了线。",
                           "花瓶里插了几枝桂花。", "电饭煲的内胆有划痕。", "钥匙扣是一只小鲸鱼。"):
                call(srv, "latent_append", {"text": filler, "current_state": "虚构填充"}, now - 100)
            appended = call(srv, "latent_append", {
                "text": "验证用帐篷是蓝色的。", "current_state": "虚构验证数据",
                "indexEvidence": [{"type": "state", "quote": "验证用帐篷是蓝色的"}]}, now)
            text_a = appended["content"][0]["text"]
            id_a = re.search(r"recordId=([0-9a-f]{16})", text_a).group(1)
            assert "indexStatus=indexed" in text_a and \
                list(index_dir.rglob(f"*_record_{id_a}_item_01.md")), "夹具：A 的索引摘要应已落盘"
            old_p = call(srv, "latent_append", {"text": "猫的疫苗安排在六月打。",
                                                "current_state": "虚构验证数据"}, now)
            id_p = re.search(r"recordId=([0-9a-f]{16})", old_p["content"][0]["text"]).group(1)
            call(srv, "latent_append", {"text": "锁住的信写给明年的自己。",
                                        "current_state": "虚构验证数据"}, now)

            # 判据 1：取代恰好一次从盘重读（来自新正文），没有额外 build
            counts.update(build=0, reload=0)
            sup = call(srv, "latent_supersede", {"supersedes": id_p, "text": "猫的疫苗改到七月打。",
                                                 "current_state": "虚构验证数据"}, now + 5)
            assert sup["isError"] is False, sup
            assert counts == {"build": 1, "reload": 1}, f"取代应只有新正文那一次重读：{counts}"
            # 之后全是状态操作与只读检索：一次 build、一次重读都不许有
            counts.update(build=0, reload=0)
            sig0 = _corpus_signature(srv.source_dirs)
            r = call(srv, "latent_unresolved", {"action": "open", "summary": "猫下个月复查"}, now + 6)
            assert r["isError"] is False and _corpus_signature(srv.source_dirs) == sig0, \
                "latent_unresolved 不能改语料指纹，否则常驻 HTTP 会把它当成外部语料变化去处理"
            r = call(srv, "latent_correct", {"quote": "验证用帐篷是蓝色的。",
                                             "reason": "虚构验证：颜色记错了"}, now + 7)
            assert r["isError"] is False and "1 条索引摘要也一并退出检索" in r["content"][0]["text"], r
            lock_on[0] = True

            queries = ("验证用帐篷是什么颜色", "猫的疫苗什么时候打", "锁住的信", "咖啡机保险丝",
                       "阳台薄荷", "楼道感应灯")
            at = now + 20
            def row(index, r):
                return (_chunk_key(r["text"]), repr(r.get("score")), repr(r.get("relevance")),
                        repr(r.get("weight")))
            def snapshot(server):
                index = server.index
                out = {"candidates": [[row(index, r) for r in index.retrieve_candidates(
                           q, topN=8, with_relevance=True)] for q in queries],
                       "recall": [row(index, r) for r in index.recall_recent(topN=20, now=at)],
                       "session_start": call(server, "latent_session_start", {}, at)}
                if JIEBA_AVAILABLE:
                    out["passive"] = [call(server, PASSIVE_RECALL_TOOL, {"userInput": q, "turn": {
                        "sessionId": "s36", "turnId": f"t{i}", "deliveryId": f"d{i}"}},
                        at).get("structuredContent") for i, q in enumerate(queries)]
                out["search"] = [call(server, "latent_search", {"query": q, "topN": 8}, at)
                                 for q in queries]
                return out
            live = snapshot(srv)
            assert counts == {"build": 0, "reload": 0}, \
                f"撤回、隐藏、未解决清单与随后的检索都不该触发重建：{counts}"
            # 判据 3、4：显式过滤（防两边一起漏过滤）。主动检索有一个设计内例外（自检 9b）：
            # 同一显式变迁链被可靠词面命中两个以上 recordId 时整链补齐，旧节点带
            # status=superseded 标注出现——所以那一路只要求含“六月”的条目都带这个标注。
            texts = [r["text"] for q in queries for r in srv.index.retrieve_candidates(q, topN=8)] \
                + [r["text"] for r in srv.index.recall_recent(topN=20, now=at)] \
                + [live["session_start"]["content"][0]["text"]]
            searched = [r["content"][0]["text"] for r in live["search"]]
            leaked = [g for g in ("蓝色", "六月", "锁住的信") if any(g in t for t in texts)] \
                + [g for g in ("蓝色", "锁住的信") if any(g in t for t in searched)]
            assert not leaked, f"被撤回／取代／隐藏的内容仍从检索入口出来：{leaked}"
            unlabeled = [item for t in searched for item in t.split("\n- [")
                         if "六月" in item and "status=superseded" not in item]
            assert not unlabeled, f"主动检索端出被取代的旧记录却没标 status=superseded：{unlabeled}"
            assert all(id_a not in t for t in texts + searched), "#39：被撤回记录的 recordId 仍被返回"
            # 判据 2：与“从盘上重新建一次”逐位一致（两边隐藏钩子状态相同）。
            # 先确认比的不是两份空结果：候选、换窗召回有内容，新事实当场查得到
            assert sum(map(len, live["candidates"])) >= len(queries) and live["recall"] \
                and any("七月" in t for t in searched), "夹具：比较对象不能是空结果"
            fresh = snapshot(mk())
            for key in live:
                assert live[key] == fresh[key], f"{key}：不重建的结果与重建后不一致"
    finally:
        MemoryIndex.build, MemoryServer._reload_from_disk = real_build, real_reload
        _HIDDEN_HOOKS.remove(test_hidden)
    print("selftest 状态操作不重建：通过（取代只因新正文重读一次；撤回、隐藏、未解决清单零重建；"
          "候选／换窗召回／session_start／主动检索与重建后逐位一致；#39 仍成立）")


def _selftest_incremental_writes(now=1_800_000_000.0):
    """增量构建卡 C 步（判据见卡第四之四节）：写入只把新块增量挂上，不到阈值 0 次 build、
    0 次重读，写后当场可查；到阈值那一次恰好一次整库校准、计数清零，之后四个入口与重启
    逐位一致；增量途中出错退回整库校准；cleanup 一律当场校准。
    夹具 120 块，比例线 2.5% 约 3 块，三次增量写入（append、supersede、correct 带更正）
    之后第四次到阈值。变异：_refresh_after_write 里去掉阈值判断（永不校准）→ 第四次那条红；
    _index_changed_files 不调 load_supersessions → supersede 那条红。"""
    import tempfile
    from memory_retrieval import CALIBRATE_RATIO
    counts = {"build": 0, "reload": 0}
    real_build, real_reload = MemoryIndex.build, MemoryServer._reload_from_disk
    def counting_build(self):
        counts["build"] += 1
        return real_build(self)
    def counting_reload(self):
        counts["reload"] += 1
        return real_reload(self)
    verbs = ("修", "买", "洗", "擦", "种", "煮", "读", "写", "补", "晒", "叠", "刷")
    objs = ("单车", "窗户", "绿豆", "灯泡", "小说", "衣裳", "花草", "袜子", "被褥", "院落", "蛋糕", "油漆")
    MemoryIndex.build, MemoryServer._reload_from_disk = counting_build, counting_reload
    try:
        with tempfile.TemporaryDirectory() as td:
            corpus, index_dir = Path(td) / "corpus", Path(td) / "index"
            (corpus / "timeline").mkdir(parents=True)
            index_dir.mkdir()
            (corpus / "timeline" / "window_01_2026-06-01.md").write_text("\n\n".join(
                f"## 杂记{n:03d}\n今天{verbs[n % 12]}了{objs[n // 12]}，顺手记一笔。"
                for n in range(120)) + "\n", encoding="utf-8")
            source_dirs, loader = make_corpus_loader(corpus, index_dir)
            mk = lambda: MemoryServer(index=loader(), thread_store=ThreadStore(), corpus_dir=corpus,
                                      index_dir=index_dir, source_dirs=source_dirs, loader=loader,
                                      retractions_path=corpus / ".retractions.json",
                                      supersessions_path=corpus / ".supersessions.json",
                                      enable_passive_recall=True)
            srv = mk()
            assert len(srv.index.chunks) == 120 and srv.index.pending_new == 0, "夹具：盘上 120 块"
            def call(server, name, args, at):
                return server.handle({"jsonrpc": "2.0", "id": 31, "method": "tools/call",
                                      "params": {"name": name, "arguments": args}},
                                     now=at, hidden_ok=True)["result"]
            def search(server, query, at):
                return call(server, "latent_search", {"query": query, "topN": 8}, at)["content"][0]["text"]
            def rid_of(server, needle):
                return next(m["record_id"] for c, m in zip(server.index.chunks, server.index.meta)
                            if needle in c)

            # 判据 3、4：阈值前的三类写入都走增量，0 次 build、0 次重读，写后当场可查
            counts.update(build=0, reload=0)
            r = call(srv, "latent_append", {"text": "阁楼那台天文镜换了新目镜。",
                                            "current_state": "虚构验证数据"}, now)
            assert r["isError"] is False and counts == {"build": 0, "reload": 0}, (r, counts)
            assert "天文镜" in search(srv, "天文镜目镜", now + 1), "append 后当场查得到"
            r = call(srv, "latent_supersede", {"supersedes": rid_of(srv, "今天修了单车"),
                                               "text": "单车其实送去车行修了，没自己修。",
                                               "current_state": "虚构验证数据"}, now + 2)
            assert r["isError"] is False and counts == {"build": 0, "reload": 0}, (r, counts)
            body = search(srv, "单车车行", now + 3)
            # 旧记录只能带 status=superseded 标注出现（自检 9b 的同链多节点整链补齐，同 A 步判据 4）
            assert "车行" in body and all("status=superseded" in item for item in body.split("\n- [")
                                          if "今天修了单车" in item), \
                f"supersede 后新事实当场可查、旧记录只能以 superseded 标注出现：{body}"
            r = call(srv, "latent_correct", {"quote": "今天买了单车", "reason": "虚构验证：记错了",
                                             "correction": "单车是朋友送的，不是买的。",
                                             "current_state": "虚构验证数据"}, now + 4)
            assert r["isError"] is False and "已撤回" in r["content"][0]["text"] \
                and counts == {"build": 0, "reload": 0}, (r, counts)
            body = search(srv, "朋友送的单车", now + 5)
            assert "朋友送的" in body and "今天买了单车" not in body, f"更正当场可查、旧记录退出：{body}"
            assert srv.index.pending_new == 3 and not srv.index.needs_calibration(), \
                f"三次增量写入后计数 3、未到阈值（{CALIBRATE_RATIO:.1%} × {len(srv.index.chunks)}）"

            # 判据 3：到阈值那一次写入恰好一次整库校准、计数清零，之后与重启逐位一致
            r = call(srv, "latent_append", {"text": "楼下面包店改成周三休息。",
                                            "current_state": "虚构验证数据"}, now + 6)
            assert r["isError"] is False and counts == {"build": 1, "reload": 1} \
                and srv.index.pending_new == 0, f"第四次写入到阈值，应恰好校准一次：{counts}"
            queries = ("天文镜目镜", "单车车行", "朋友送的单车", "面包店", "今天洗了窗户", "绿豆")
            at = now + 20
            def row(r):
                return (_chunk_key(r["text"]), repr(r.get("score")), repr(r.get("relevance")),
                        repr(r.get("weight")))
            def snapshot(server):
                index = server.index
                return {"candidates": [[row(r) for r in index.retrieve_candidates(
                            q, topN=8, with_relevance=True)] for q in queries],
                        "recall": [row(r) for r in index.recall_recent(topN=20, now=at)],
                        "session_start": call(server, "latent_session_start", {}, at),
                        "search": [call(server, "latent_search", {"query": q, "topN": 8}, at)
                                   for q in queries]}
            live, fresh = snapshot(srv), snapshot(mk())
            for key in live:
                assert live[key] == fresh[key], f"校准后 {key} 与重启不一致"

            # 判据 7：增量途中抛错，退回整库校准，结果与重启一致
            # 拦生产代码实际调用的那个方法（外部改动的增量写入也走 replace_chunks）
            real_replace = MemoryIndex.replace_chunks
            def broken_replace(self, retire, items):
                raise RuntimeError("模拟增量写入中途出错")
            MemoryIndex.replace_chunks = broken_replace
            counts.update(build=0, reload=0)
            try:
                r = call(srv, "latent_append", {"text": "台灯的灯泡换成了暖光。",
                                                "current_state": "虚构验证数据"}, now + 30)
            finally:
                MemoryIndex.replace_chunks = real_replace
            assert r["isError"] is False and counts == {"build": 1, "reload": 1}, \
                f"增量出错要退回整库校准：{counts}"
            # 先比再查：主动检索会给命中块加权，查在前面两边就不是同一状态了
            live, fresh = snapshot(srv), snapshot(mk())
            for key in live:
                assert live[key] == fresh[key], f"退回校准后 {key} 与重启不一致"
            assert "暖光" in search(srv, "台灯暖光", now + 31), "退回校准后新记录照样可查"

            # 判据 6：cleanup 当场整库校准、计数清零；重启一律全量、计数为 0
            r = call(srv, "latent_append", {"text": "雨伞落在了地铁上。",
                                            "current_state": "虚构验证数据"}, now + 40)
            assert r["isError"] is False and srv.index.pending_new == 1, srv.index.pending_new
            rid = re.search(r"recordId=([0-9a-f]{16})", r["content"][0]["text"]).group(1)
            preview = call(srv, "latent_cleanup", {"action": "preview", "recordId": rid}, now + 41)
            token = re.search(r"确认令牌：(DELETE-[0-9a-f]{16}-[0-9a-f]{16})",
                              preview["content"][0]["text"]).group(1)
            counts.update(build=0, reload=0)
            r = call(srv, "latent_cleanup", {"action": "delete", "recordId": rid,
                                             "confirmation": token, "reason": "虚构验证"}, now + 42)
            assert r["isError"] is False and counts["reload"] == 1 and srv.index.pending_new == 0, \
                f"cleanup 要当场整库校准、计数清零：{r}，{counts}"
            assert mk().index.pending_new == 0, "重启后计数为 0"
    finally:
        MemoryIndex.build, MemoryServer._reload_from_disk = real_build, real_reload
    print("selftest 增量写入：通过（阈值前 append／supersede／correct 零重建且当场可查；到阈值恰好校准一次、"
          "四个入口与重启逐位一致；增量出错退回校准；cleanup 当场校准）")


def _memory_retrieval_hidden_hooks():
    import memory_retrieval
    return memory_retrieval._HIDDEN_HOOKS


def _selftest_http_deferred_load(now=1_800_000_000.0):
    """HTTP 启动先握手、后建索引（任务卡「HTTP启动先握手后建索引」第五节，判据 1～9）。

    夹具：进程内、真端口；假 loader 读完语料后停在 `threading.Event` 上，由测试手动放行，
    所以“加载中”是确定的状态，不靠时长。语料 3 个小 md＋假向量提供方（--embed 档）。
    采集条件：假 loader 靠 Event 控制、不睡眠；Python 版本与平台见下面最后一行输出。
    判据 1 握手不等索引（initialize＋tools/list；`ping` 服务端本来就没实现、回未知 method，见卡里第五节注）；2 读工具明说；3 写工具拒绝且零写入；4 放行后恢复；5 只建一份；
    6 加载中改语料不丢；7 事实提供方构造期就有、与主索引一致；8 加载失败（MemoryServer 层）；
    9 页面口子回“还在建”。判据 8 的进程层、判据 10 不退化由既有自检守着。
    变异：后台加载改回同步 → 1 红；去掉 loading 时的拒绝 → 2、3 红；loader 放进锁里 → 1 红；
    事实提供方仍取自主索引 → 7 红。"""
    import platform
    import tempfile
    import urllib.error
    import urllib.request
    from embedding_provider import EmbeddingProvider

    class FakeProvider(EmbeddingProvider):
        kind = "fake"

        def __init__(self):
            super().__init__("selftest-8d")

        def _embed_raw(self, texts):
            return [[(hashlib.sha1(f"{t}|{i}".encode()).digest()[0] / 255.0) + 0.01
                     for i in range(8)] for t in texts]

        def describe(self):
            return "selftest"

    sec = lambda title, body: f"## {title}\n{body}\n"
    env_keys = ("LATENT_PASSIVE_FACTS", "LATENT_PASSIVE_FACT_STATE_DIR")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "timeline"
            corpus.mkdir()
            (corpus / "2026-10-01.md").write_text(
                sec("阳台", "茉莉冒出三个花苞。") + sec("面包店", "楼下面包店周三休息。")
                + sec("天文镜", "阁楼的天文镜修好了。"), encoding="utf-8")
            (root / "事实库").mkdir()
            os.environ["LATENT_PASSIVE_FACTS"] = str(root / "事实库")
            os.environ["LATENT_PASSIVE_FACT_STATE_DIR"] = str(root / "state")
            provider = FakeProvider()
            source_dirs, real_loader = make_corpus_loader(corpus, embed=True, provider=provider)
            gate, calls = threading.Event(), {"loader": 0, "reload": 0}
            read_done = threading.Event()

            def loader():
                calls["loader"] += 1
                index = real_loader()        # 先读完语料，再停在闸门上：判据 6 要“读完之后才改”
                read_done.set()
                assert gate.wait(60), "自检夹具：闸门 60 秒没放行"
                return index

            real_reload = MemoryServer._reload_from_disk

            def counting_reload(self):
                calls["reload"] += 1
                return real_reload(self)
            MemoryServer._reload_from_disk = counting_reload
            srv = MemoryServer(index=None, defer_index=True, fact_provider=provider,
                               thread_store=ThreadStore(), corpus_dir=corpus,
                               source_dirs=source_dirs, loader=loader,
                               retractions_path=corpus / ".retractions.json",
                               supersessions_path=corpus / ".supersessions.json",
                               weights_path=corpus / ".weights.json",
                               entities_path=corpus / ".entities.json",
                               enable_passive_recall=True)
            # 判据 7（加载中）：构造期事实索引就带着提供方，不靠主索引
            assert srv.passive.fact_index is not None and srv.passive.fact_index.provider is provider, \
                "判据 7：加载中事实索引的提供方必须已经是 fake，不是 None"
            from admin_api import AdminAPI
            admin = AdminAPI(srv, fact_path=root / "事实库")
            httpd = make_http_server(srv, host="127.0.0.1", port=0, external_debounce=0,
                                     admin=admin, admin_token="adm-token")
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
            hook = {"Authorization": "Bearer adm-token"}

            def rpc(method, params=None, mid=1):
                body = json.dumps({"jsonrpc": "2.0", "id": mid, "method": method,
                                   "params": params or {}}).encode("utf-8")
                rq = urllib.request.Request(base_url + "/mcp", data=body, headers={
                    "Content-Type": "application/json", "Accept": "application/json"})
                started = time.monotonic()
                with urllib.request.urlopen(rq, timeout=10) as r:
                    return r.status, json.loads(r.read().decode("utf-8")), time.monotonic() - started

            def call(name, args):
                return rpc("tools/call", {"name": name, "arguments": args})

            def files():
                return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                              if p.is_file() and ".embed_cache" not in p.name)
            try:
                srv.start_background_load()
                assert read_done.wait(30), "自检夹具：后台线程没去读语料"
                assert srv.loading, "夹具：loader 卡住时应处在加载中"
                # 判据 1
                for method in ("initialize", "tools/list"):
                    code, resp, took = rpc(method, {"protocolVersion": PROTOCOL_VERSION,
                                                    "capabilities": {}, "clientInfo": {"name": "t"}}
                                           if method == "initialize" else None)
                    assert code == 200 and "error" not in resp and took < 2, (method, code, resp, took)
                loading_tools = sorted(t["name"] for t in rpc("tools/list")[1]["result"]["tools"])
                # 判据 2、3
                for name, args in (("latent_search", {"query": "天文镜"}),
                                   ("latent_session_start", {}),
                                   ("latent_append", {"text": "加载中不该写进去的一句话"})):
                    code, resp, took = call(name, args)
                    result = resp["result"]
                    assert code == 200 and result["isError"] is True and took < 2 \
                        and "索引还在建" in result["content"][0]["text"], (name, code, resp, took)
                code, resp, _ = call(PASSIVE_RECALL_TOOL, {})
                assert code == 200 and resp.get("error", {}).get("code") == E_METHOD_NOT_FOUND, \
                    "没带宿主凭证的普通调用仍是“未知工具”，加载中也不许露出入口存在"
                before = files()
                call("latent_append", {"text": "加载中不该写进去的一句话"})
                assert files() == before, f"判据 3：加载中写工具拒绝后盘上不许有新文件：{before} → {files()}"
                # 判据 9
                try:
                    urllib.request.urlopen(urllib.request.Request(
                        base_url + "/admin/api/days", headers=hook), timeout=10)
                    raise AssertionError("判据 9：加载中页面口子应回 503")
                except urllib.error.HTTPError as e:
                    assert e.code == 503 and "索引还在建" in json.loads(e.read().decode("utf-8"))["error"]
                # 判据 6：读完之后新写一个文件
                (corpus / "2026-10-02.md").write_text(sec("鱼缸", "新养的孔雀鱼产了第一窝。"),
                                                      encoding="utf-8")
                # 判据 5：放行前（整个加载期间）loader 只被调过 1 次、没有任何整库重读
                assert calls == {"loader": 1, "reload": 0}, f"判据 5：加载中只许建一份：{calls}"
                gate.set()
                deadline = time.monotonic() + 10
                while srv.loading and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert not srv.loading, "判据 4：放行后 10 秒内 loading 应放下"
                # 判据 4、6
                code, resp, _ = call("latent_search", {"query": "天文镜修好了", "topN": 3})
                result = resp["result"]
                assert not result.get("isError") and "天文镜" in result["content"][0]["text"], resp
                code, resp, _ = call("latent_search", {"query": "孔雀鱼产了第一窝", "topN": 3})
                assert "孔雀鱼" in resp["result"]["content"][0]["text"], \
                    "判据 6：加载中改的语料，放行后下一个请求必须能搜到"
                assert sorted(t["name"] for t in rpc("tools/list")[1]["result"]["tools"]) == loading_tools, \
                    "判据 1：tools/list 加载中与加载后必须逐项相同"
                # 判据 5、7（放行后）
                # 放行后那条新文件走既有的外部同步：3 块的小夹具上新增 1 块就过校准阈值、会整库重读一次，
                # 这是既有行为（外部同步卡），不是后台加载引起的；每次重读恰好带一次 loader。
                assert calls["loader"] == 1 + calls["reload"] and calls["reload"] <= 1, \
                    f"判据 5：放行后 loader 次数只能来自既有的校准重读：{calls}"
                assert srv.index.provider.id == provider.id \
                    and srv.passive.fact_index.provider.id == srv.index.provider.id, \
                    "判据 7：事实索引提供方应与主索引一致"
                # 判据 8（MemoryServer 层）：假 loader 抛异常
                srv2 = MemoryServer(index=None, defer_index=True, thread_store=ThreadStore(),
                                    corpus_dir=corpus, source_dirs=source_dirs,
                                    loader=lambda: (_ for _ in ()).throw(OSError("selftest 假故障")))
                seen = []
                srv2.start_background_load(on_error=seen.append).join(10)
                assert not srv2.loading and srv2.index is None and len(seen) == 1 \
                    and isinstance(seen[0], OSError), "判据 8：失败后 loading 放下、index 置空、on_error 恰好一次"
            finally:
                httpd.shutdown()
                MemoryServer._reload_from_disk = real_reload
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    print("selftest HTTP 先握手后建索引：通过（loader 卡住时 initialize／tools/list 各 <2 秒回 200 且工具表与加载后逐项相同；"
          "读写工具回 isError「索引还在建」、写后盘上零新文件、宿主入口对普通凭证仍是未知工具；页面口子 503；"
          "放行后可查、加载中改的语料可查、加载期间 loader 恰好 1 次、重读 0 次；事实提供方加载中已就位且与主索引一致；"
          f"加载失败 loading 放下 index 置空。采集条件：Event 闸门、假 8 维向量、Python {platform.python_version()} {platform.system()}）")


def _selftest_external_changes(now=1_800_000_000.0):
    """外部同步卡（判据见卡第四节）：常驻 HTTP 发现外部改了语料（推送器、云端经 git 同步），
    按文件比对切块结果增量换块，不整库重读。
    判据 1：五类外部变化各改一次，与重启逐位一致（块与 meta、每块 BM25 与余弦分数、全库换窗召回
    分数、撤回／取代／隐藏、权重），只有图谱邻居表允许不同；判据 2：搬家的块不计、新块计，到阈值
    恰好一次整库重读，之后四个入口与重启逐位一致；判据 3：防抖（假钟，不真等）；判据 4：增量出错
    退回整库重读，重读也失败回 503、下一个请求不防抖立刻重建。
    变异：replace_chunks 退场不减 df → 判据 1 红；搬家也计入 pending_new → 判据 2 红；
    make_http_server 里 due 恒真（去掉防抖）→ 判据 3 红。"""
    import shutil
    import tempfile
    import urllib.error
    import urllib.request
    from collections import Counter
    from memory_retrieval import tokenize
    counts = {"sync": 0, "reload": 0}
    real_sync, real_reload = MemoryServer._sync_external, MemoryServer._reload_from_disk
    def counting_sync(self, paths):
        counts["sync"] += 1
        return real_sync(self, paths)
    def counting_reload(self):
        counts["reload"] += 1
        return real_reload(self)
    verbs = ("修", "买", "洗", "擦", "种", "煮", "读", "写", "补", "晒", "叠", "刷")
    objs = ("单车", "窗户", "绿豆", "灯泡", "小说", "衣裳", "花草", "袜子", "被褥", "院落",
            "蛋糕", "油漆", "风筝", "茶壶", "围巾", "相框", "台灯", "雨伞", "钥匙", "鞋柜",
            "米缸", "砧板", "扫帚", "挂钟", "书架", "镜子", "抽屉", "毯子", "水壶", "花盆",
            "竹席", "门帘", "瓷碗", "铁锅")
    sec = lambda title, body: f"## {title}\n{body}\n"
    base = {
        "timeline/window_01_2026-06-01.md": "\n".join(
            sec(f"杂记{n:03d}", f"今天{verbs[n % 12]}了{objs[n // 12]}，顺手记一笔。")
            for n in range(400)),
        "cloud/index/window_05.md": "窗口五的摘要：阳台的茉莉开了第一朵，浇水改成隔天。\n",
        "cloud/timeline/window_05_2026-09-20.md": "# 第5个窗口 · 2026-09-20\n\n" + "\n".join((
            sec("2026-09-20 阳台", "茉莉冒出三个花苞。"), sec("浇水", "浇水改成隔天一次。"),
            sec("换盆", "旧盆裂了，换成陶土盆。"), sec("收尾", "当下状态：茉莉长势好。"))),
        "diary/2026-10-01.md": sec("2026-10-01 日记", "去河边看了白鹭。") + "\n"
                               + sec("晚上", "煮了一锅绿豆汤。"),
        "vps/index/2026-10-01.md": "十月一日摘要：修好了阁楼的天文镜。\n",
        "vps/timeline/2026-10-01.md": "\n".join((
            sec("2026-10-01 上午", "阁楼的天文镜修好了。"), sec("中午", "楼下面包店周三休息。"),
            sec("下午", "单车的链条掉了，自己装回去。"), sec("傍晚", "记错的一条：说过要搬家。"),
            sec("晚上", "当下状态：天文镜能用。"))),
        "vps/timeline/2026-10-02.md": sec("2026-10-02 给你的信",
                                          "<!-- sealed_until: 2099-01-01 -->\n这封信等那天再拆。")
                                      + "\n" + sec("白天", "整理了旧照片。"),
    }
    def write(root, rel, text):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path
    def mk(root):
        corpus, index_dir = root / "timeline", root / "index"
        source_dirs, loader = make_corpus_loader(corpus, index_dir)
        return MemoryServer(index=loader(), thread_store=ThreadStore(), corpus_dir=corpus,
                            index_dir=index_dir, source_dirs=source_dirs, loader=loader,
                            retractions_path=corpus / ".retractions.json",
                            supersessions_path=corpus / ".supersessions.json",
                            weights_path=corpus / ".weights.json",
                            entities_path=corpus / ".entities.json",   # 同命令行入口：配了、文件不在
                            enable_passive_recall=True)
    def call(server, name, args, at):
        return server.handle({"jsonrpc": "2.0", "id": 41, "method": "tools/call",
                              "params": {"name": name, "arguments": args}},
                             now=at, hidden_ok=True)["result"]
    queries = ("阳台茉莉", "天文镜", "单车链条", "信", "今天洗了窗户", "绿豆汤", "陶土盆", "白鹭")
    at = now + 100
    def exact(server):
        ix = server.index
        keys = [_chunk_key(c) for c in ix.chunks]
        out = {"chunks": sorted((k, json.dumps(m, ensure_ascii=False, sort_keys=True, default=str))
                                for k, m in zip(keys, ix.meta)),
               "weights": sorted(zip(keys, map(repr, ix.weights))),
               # 全库都排进来再比，免得 topN 截在同分处、按下标挑人（增量块下标在末尾）
               "recall": sorted((_chunk_key(r["text"]), repr(r["score"]))
                                for r in ix.recall_recent(topN=len(keys), now=at))}
        for q in queries:
            out["bm25", q] = sorted(zip(keys, map(repr, ix._bm25.scores(tokenize(q)))))
            out["cos", q] = sorted(zip(keys, map(repr, ix._vector_scores(q))))
        for name, idx in (("retracted", ix.retracted), ("superseded", ix.superseded),
                          ("hidden", ix.hidden_indices(at))):
            out[name] = sorted(keys[i] for i in idx)
        if ix.embed:                    # 向量档（外部同步卡第七节重跑）：块向量逐字节比
            out["vec"] = sorted((k, v.tobytes()) for k, v in zip(keys, ix._cvecs))
        return out
    def graph_drift(a, b):
        def table(ix):
            keys = [_chunk_key(c) for c in ix.chunks]
            return Counter((keys[i], tuple(keys[j] for j in ix.graph_neighbors(i)))
                           for i in range(len(keys)))
        return sum((table(a.index) - table(b.index)).values())

    MemoryServer._sync_external, MemoryServer._reload_from_disk = counting_sync, counting_reload
    try:
        with tempfile.TemporaryDirectory() as td:
            seed = Path(td) / "seed"
            for rel, text in base.items():
                write(seed / "timeline", rel, text)
            (seed / "index").mkdir()
            # 账本先落盘：纯撤回一条、取代一条、检索加一次权重（都在会被外部改动的文件里）
            srv = mk(seed)
            assert call(srv, "latent_correct", {"quote": "说过要搬家", "reason": "虚构验证：记错了"},
                        now)["isError"] is False
            old_rid = next(m["record_id"] for c, m in zip(srv.index.chunks, srv.index.meta)
                           if "周三休息" in c)
            assert call(srv, "latent_supersede", {"supersedes": old_rid,
                        "text": "面包店改成周一休息了。", "current_state": "虚构验证数据"},
                        now + 1)["isError"] is False
            assert "天文镜" in call(srv, "latent_search", {"query": "天文镜", "topN": 3},
                                    now + 2)["content"][0]["text"]
            assert srv.index.retracted and srv.index.superseded, "夹具：撤回、取代账本都在"
            seed_keys = [_chunk_key(c) for c in srv.index.chunks]

            # 判据 1：五类外部变化，各在一份新副本上改一次
            vps1 = "vps/timeline/2026-10-01.md"
            win5 = "cloud/timeline/window_05_2026-09-20.md"
            def drop_diary(r):
                (r / "diary/2026-10-01.md").unlink()
                return r / "diary/2026-10-01.md"
            cases = {
                "新增文件": (2, lambda r: [write(r, "cloud/timeline/window_07_2026-10-03.md",
                    sec("2026-10-03 新窗口", "茉莉谢了两朵。") + "\n" + sec("收尾", "当下状态：在等新花苞。"))]),
                "只新增块": (1, lambda r: [write(r, vps1, (r / vps1).read_text(encoding="utf-8")
                                                 + "\n" + sec("深夜", "又调了一次天文镜的焦距。"))]),
                "索引摘要覆盖": (1, lambda r: [write(r, "cloud/index/window_05.md",
                    "窗口五的摘要：茉莉开了三朵，换了陶土盆。\n")]),
                "末块重写＋追加": (2, lambda r: [write(r, win5, (r / win5).read_text(encoding="utf-8")
                    .replace("当下状态：茉莉长势好。", "茉莉开了。") + "\n"
                    + sec("补记", "当下状态：茉莉开了三朵。"))]),
                "中间块改／删＋删文件": (1, lambda r: [
                    write(r, vps1, (r / vps1).read_text(encoding="utf-8")
                          .replace("单车的链条掉了，自己装回去。", "单车链条掉了，送去车行。")
                          .replace("## 晚上\n当下状态：天文镜能用。\n", "")),
                    drop_diary(r)]),
            }
            for n, (name, (new_blocks, change)) in enumerate(cases.items()):
                root = Path(td) / f"case{n}"
                shutil.copytree(seed, root)
                srv = mk(root)
                before = srv.index.pending_new
                paths = change(root / "timeline")
                counts.update(sync=0, reload=0)
                srv._sync_external({str(p) for p in paths})
                assert counts == {"sync": 1, "reload": 0}, f"{name}：要走增量、不整库重读：{counts}"
                assert srv.index.pending_new - before == new_blocks, \
                    f"{name}：校准计数只加新块 {new_blocks}，实际 {srv.index.pending_new - before}"
                live, fresh = exact(srv), exact(mk(root))
                for key in fresh:
                    assert live[key] == fresh[key], f"{name}：{key} 与重启不一致"
                assert live["retracted"] and live["superseded"], f"{name}：不是两份空集合在比"
                if srv.index.embed:
                    # 新块的向量就是缓存里存的那份（舍到 6 位的 float32），重启读回的也是它
                    from embedding_provider import VectorCache
                    cache = VectorCache(srv.index.cache_path, srv.index.provider.id)
                    fresh_keys = set(seed_keys)
                    new_vecs = [(c, v) for c, v in zip(srv.index.chunks, srv.index._cvecs)
                                if _chunk_key(c) not in fresh_keys]
                    assert len(new_vecs) >= new_blocks and all(
                        v.tobytes() == cache.get(c).tobytes() for c, v in new_vecs), \
                        f"{name}：新块向量不是缓存里那份"
                # 装了时间锁插件时，那封信在被退场挪动下标的块之后，锁要跟着挪
                assert live["hidden"] or not _memory_retrieval_hidden_hooks(), f"{name}：隐藏集合是空的"
                print(f"  外部变化「{name}」：与重启逐位一致，图谱邻居表不同 {graph_drift(srv, mk(root))} 块")

            # 判据 2：大文件中间改一块，400 块搬家只计 1；再加一个文件到阈值，恰好一次整库重读
            root = Path(td) / "calibrate"
            shutil.copytree(seed, root)
            srv = mk(root)
            big = root / "timeline" / "timeline/window_01_2026-06-01.md"
            big.write_text(big.read_text(encoding="utf-8").replace("今天读了窗户", "今天读了窗户上的字"),
                           encoding="utf-8")
            counts.update(sync=0, reload=0)
            srv._sync_external({str(big)})
            assert counts["reload"] == 0 and srv.index.pending_new == 1, \
                f"搬家的块不计数：{counts}，pending_new={srv.index.pending_new}"
            assert not srv.index.needs_calibration()
            extra = write(root / "timeline", "cloud/timeline/window_08_2026-10-04.md", "\n".join(
                sec(f"2026-10-04 清单{n}", f"第{n}件：{objs[n]}要{verbs[n]}一下。") for n in range(12)))
            counts.update(sync=0, reload=0)
            srv._sync_external({str(extra)})
            assert counts == {"sync": 1, "reload": 1} and srv.index.pending_new == 0, \
                f"到阈值恰好一次整库重读、计数清零：{counts}"
            snap_queries = ("天文镜", "茉莉", "单车", "清单", "今天洗了窗户")
            def snapshot(server):
                row = lambda r: (_chunk_key(r["text"]), repr(r.get("score")),
                                 repr(r.get("relevance")), repr(r.get("weight")))
                return {"candidates": [[row(r) for r in server.index.retrieve_candidates(
                            q, topN=8, with_relevance=True)] for q in snap_queries],
                        "recall": [row(r) for r in server.index.recall_recent(topN=20, now=at)],
                        "session_start": call(server, "latent_session_start", {}, at),
                        "search": [call(server, "latent_search", {"query": q, "topN": 8}, at)
                                   for q in snap_queries]}
            # 重启那份先建好再比：主动检索会加权并落盘，后建就接到了这边刚加的权重
            restarted = mk(root)
            live, fresh = snapshot(srv), snapshot(restarted)
            for key in live:
                assert live[key] == fresh[key], f"校准后 {key} 与重启不一致"

            # 判据 4（前半）：增量途中出错，退回整库重读，结果与重启一致
            real_replace = MemoryIndex.replace_chunks
            def broken_replace(self, retire, items):
                raise RuntimeError("模拟增量换块中途出错")
            path = write(root / "timeline", "diary/2026-10-05.md", sec("2026-10-05", "风筝挂在树上了。"))
            MemoryIndex.replace_chunks = broken_replace
            counts.update(sync=0, reload=0)
            try:
                srv._sync_external({str(path)})
            finally:
                MemoryIndex.replace_chunks = real_replace
            assert counts == {"sync": 1, "reload": 1}, f"增量出错要退回整库重读：{counts}"
            live, fresh = exact(srv), exact(mk(root))
            for key in fresh:
                assert live[key] == fresh[key], f"退回整库重读后 {key} 与重启不一致"

            # 判据 3：防抖。真端口、假钟：60 秒内三次外部变化合成一次处理
            root = Path(td) / "debounce"
            shutil.copytree(seed, root)
            srv = mk(root)
            clock = [0.0]
            httpd = make_http_server(srv, host="127.0.0.1", port=0, clock=lambda: clock[0])
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{httpd.server_address[1]}/mcp"
            def post(name, args, t):
                clock[0] = t
                body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                                   "params": {"name": name, "arguments": args}},
                                  ensure_ascii=False).encode("utf-8")
                rq = urllib.request.Request(url, data=body, headers={
                    "Content-Type": "application/json", "Accept": "application/json"})
                try:
                    with urllib.request.urlopen(rq, timeout=30) as r:
                        return r.status, json.loads(r.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    return e.code, None
            def found(word, t):
                code, resp = post("latent_search", {"query": word, "topN": 5}, t)
                assert code == 200, code
                return word in resp["result"]["content"][0]["text"]
            try:
                assert not found("风筝线", 0)
                tl = root / "timeline"
                counts.update(sync=0, reload=0)
                write(tl, "diary/2026-10-06.md", sec("2026-10-06", "买了新的风筝线。"))
                assert not found("风筝线", 1), "窗口里照常用当前索引回答，不处理"
                write(tl, "diary/2026-10-07.md", sec("2026-10-07", "竹蜻蜓飞上了屋顶。"))
                assert not found("竹蜻蜓", 21)
                write(tl, "diary/2026-10-08.md", sec("2026-10-08", "纸飞机落进了邻居院子。"))
                assert not found("纸飞机", 50) and counts == {"sync": 0, "reload": 0}, counts
                # latent 自己的写入不受防抖影响：写后立即可查
                code, resp = post("latent_append", {"text": "防抖窗口里写的：茶壶盖子磕了个口。",
                                                    "current_state": "虚构验证数据"}, 55)
                assert code == 200 and resp["result"]["isError"] is False, resp
                assert found("茶壶盖子", 56) and counts == {"sync": 0, "reload": 0}, counts
                assert not found("纸飞机", 109), "最后一次外部变化 50 秒时才被发现，安静不到 60 秒"
                assert found("纸飞机", 110) and counts == {"sync": 1, "reload": 0}, \
                    f"安静满 60 秒后的请求恰好处理一次：{counts}"
                assert found("风筝线", 111) and found("竹蜻蜓", 112) and counts["sync"] == 1, counts
                # 一直有变化：从第一次发现起满 180 秒照样处理
                for n, t in enumerate((200, 250, 300, 350)):
                    write(tl, f"diary/2026-10-1{n}.md", sec(f"2026-10-1{n}", f"连续提交第{n}次：{objs[n]}。"))
                    assert not found(f"连续提交第{n}次", t)
                assert counts["sync"] == 1, counts
                assert not found("连续提交第3次", 379) and found("连续提交第3次", 380), \
                    "从第一次发现（200 秒）满 180 秒要处理"
                assert counts["sync"] == 2, counts
                # 判据 4（后半）：整库重读也失败 → 503、索引置空；下一个请求不防抖、立刻重建
                real_loader = srv.loader
                def broken_loader():
                    raise OSError("模拟盘读失败")
                srv.loader = broken_loader
                MemoryIndex.replace_chunks = broken_replace
                try:
                    write(tl, "diary/2026-10-20.md", sec("2026-10-20", "晾衣架被风吹歪了。"))
                    assert not found("晾衣架", 400)
                    code, _ = post("latent_search", {"query": "晾衣架"}, 461)
                    assert code == 503 and srv.index is None, f"重读失败要回 503、索引置空：{code}"
                finally:
                    MemoryIndex.replace_chunks = real_replace
                    srv.loader = real_loader
                assert found("晾衣架", 461.5), "索引是空的不防抖，下一个请求立刻从盘上重建"
            finally:
                httpd.shutdown()

            # 判据 5（语料路径没规范化卡）：语料目录写成带 `..` 或经软链接时，自己写的文件
            # 也要折进指纹基线（指纹走解析过的读取根，写回路径走原样的 corpus_dir）。
            # 折不进去的话，下一个请求把它当外部变化，安静满 60 秒再空跑一次同步。
            # 反向变异：HTTP 层折基线前不做 resolve() → 这条红
            real = Path(td) / "pathcase"
            shutil.copytree(seed, real)
            (Path(td) / "绕").mkdir()
            forms = [Path(td) / "绕" / ".." / "pathcase"]
            try:
                (Path(td) / "链").symlink_to(real, target_is_directory=True)
                forms.append(Path(td) / "链")
            except (OSError, NotImplementedError):
                pass        # Windows 没开开发者模式建不了软链接，只跑 `..` 那种写法
            for n, form in enumerate(forms):
                srv = mk(form)
                httpd = make_http_server(srv, host="127.0.0.1", port=0, clock=lambda: clock[0])
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
                url = f"http://127.0.0.1:{httpd.server_address[1]}/mcp"
                try:
                    counts.update(sync=0, reload=0)
                    code, resp = post("latent_append", {"text": f"路径写法{n}：窗台的仙人掌开花了。",
                                                        "current_state": "虚构验证数据"}, 1000)
                    assert code == 200 and resp["result"]["isError"] is False, resp
                    assert found(f"路径写法{n}", 1001) and found(f"路径写法{n}", 1100) \
                        and counts == {"sync": 0, "reload": 0}, \
                        f"语料路径写成 {form} 时，自己写的文件被当成了外部变化：{counts}"
                finally:
                    httpd.shutdown()
    finally:
        MemoryServer._sync_external, MemoryServer._reload_from_disk = real_sync, real_reload
    print("selftest 外部同步增量：通过（五类外部变化与重启逐位一致、漂移只在图谱；搬家不计数、到阈值恰好"
          "重读一次；60 秒防抖合并三次变化、180 秒封顶、自己写入不受影响；语料路径带 .. 或经软链接时自己写入照样不算外部变化；出错退回重读，重读失败 503 后立刻重建）")


def _selftest_no_hit_wording(now=1_800_000_000.0):
    """《检索无可靠命中报错区分问法太泛》第三节判据。夹具照《写入后立即短问法检索无可靠命中》
    补充组 B：40 块虚构日记，两字话题词 T 恰好出现在 max(3, N//5)＝8 块里；写入一条同时含 T
    和独有词的记录（正文块＋索引块各 1），T 的 df 到 10、上限仍是 8，单用 T 查就被候选闸挡下。
    - 写前单用 T 查照常命中（放行边界没动）；
    - 写后单用 T 查：仍是“没有可靠命中”开头（下游按这个前缀认空手），但说成“问法太泛”，
      不再说“记忆库里没有……相关的记录”；带上一个库里没有的 queryVariant 也一样，并叫停检索；
    - 库里完全没有的词：原文案逐字不变；
    - 常见词＋库里没有的细节（编造题的典型形态，“今天去冰岛骑马”）：原文案逐字不变。
    变异：把“问法太泛”的判断去掉（总走原文案）→ 写后那条红；条件放宽成“库里出现过的词
    全都超上限”（不管有没有库里没有的词）→ 编造题那条红。"""
    import tempfile
    topic, absent = "阿橘", "量子对撞机"
    old = "没有可靠命中：记忆库里没有与这个说法词面或语义相关的记录。"
    places = ("菜市场", "公园", "图书馆", "地铁站", "河边")
    acts = ("散步", "买菜", "加班", "看书", "跑步", "做饭", "浇花")
    with tempfile.TemporaryDirectory() as td:
        corpus, index_dir = Path(td) / "corpus", Path(td) / "index"
        (corpus / "timeline").mkdir(parents=True)
        index_dir.mkdir()
        (corpus / "timeline" / "window_01_2026-06-01.md").write_text("\n\n".join(
            f"## 2026-06-{1 + n % 28:02d} {places[n % 5]}\n今天去{places[n % 5]}{acts[n % 7]}，"
            f"顺手记一笔。" + (f"{topic}在窗台上睡觉。" if n < 8 else "")
            for n in range(40)) + "\n", encoding="utf-8")
        source_dirs, loader = make_corpus_loader(corpus, index_dir)
        srv = MemoryServer(index=loader(), thread_store=ThreadStore(), corpus_dir=corpus,
                           index_dir=index_dir, source_dirs=source_dirs, loader=loader)
        df = srv.index._bm25.df
        assert srv.index._bm25.N == 40 and df[topic] == 8 == srv.index._distinctive_df(), \
            "夹具：40 块，话题词 df 恰在上限"
        def search(args, at):
            return srv.handle({"jsonrpc": "2.0", "id": 51, "method": "tools/call",
                               "params": {"name": "latent_search", "arguments": args}},
                              now=at)["result"]
        r = search({"query": topic}, now)
        assert r["isError"] is False and topic in r["content"][0]["text"], f"写前单用 T 照常命中：{r}"
        quote = f"{topic}把桌上的珊瑚陀螺推到了地上"
        r = srv.handle({"jsonrpc": "2.0", "id": 52, "method": "tools/call", "params": {
            "name": "latent_append", "arguments": {
                "text": f"{quote}，没摔坏。", "current_state": "陀螺收进抽屉了。",
                "indexEvidence": [{"type": "event", "quote": quote}]}}}, now=now + 1)["result"]
        assert r["isError"] is False, r
        assert df[topic] == 10 and srv.index._distinctive_df() == 8, "写后 T 的 df 过了上限"
        first, second = (search(args, now + 2) for args in (
            {"query": topic}, {"query": topic, "queryVariant": absent}))
        for r in (first, second):
            text = r["content"][0]["text"]
            assert r["isError"] is True and text.startswith("没有可靠命中：问法太泛"), \
                f"只剩超上限常见词被挡下，要说成问法太泛：{text}"
            assert "没有与这个说法" not in text and "没有相关" not in text, \
                f"库里有含这个词的记录，不能说没有相关记录：{text}"
        assert "queryVariant" in first["content"][0]["text"], "第一次查：提示带 queryVariant 补具体的词"
        assert "停止检索" in second["content"][0]["text"], "已经带过 queryVariant：叫停，不循环"
        r = search({"query": absent}, now + 3)
        assert r["isError"] is True and r["content"][0]["text"].startswith(old), \
            f"库里确实没有：原文案不变：{r}"
        # 编造题的典型形态：常见词（“今天”每块都有）＋库里从没出现过的细节。只要有一个词面
        # 库里从没出现过，就仍说“没有相关记录”——不能因为“今天”太常见就说成问法太泛、暗示库里可能有。
        r = search({"query": "今天去冰岛骑马"}, now + 4)
        assert r["isError"] is True and r["content"][0]["text"].startswith(old), \
            f"常见词＋库里没有的细节（编造题）：原文案不变：{r}"
    print("selftest 无可靠命中文案：通过（问法里的词库里都有、全都超上限时说“问法太泛”，带不带 "
          "queryVariant 都是；库里确实没有、或常见词＋库里没有的细节时原文案不变；写前同一问法照常命中）")


def _selftest_doctor_empty():
    """空库不冒充故障，且不能遮掉后续真实配置错误。"""
    import subprocess

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        corpus, index_dir, sessions = [root / name for name in ("corpus", "index", "sessions")]
        for path in (corpus, index_dir, sessions, root / "neighbor"):
            path.mkdir()
        (root / "neighbor" / "2026-10-26.md").write_text("虚构邻目录材料。", encoding="utf-8")
        tc = TimeContext("UTC+08:00")
        kwargs = dict(index_dir=index_dir, threads_path=sessions / "threads.jsonl", time_context=tc)
        before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        checks = diagnose(corpus, **kwargs)
        assert not any(c["level"] == FAIL for c in checks), checks
        titles = {c["title"] for c in checks}
        assert {"写回落点", "会话线索", "MCP 接线", "工具 schema", "检索自查"} <= titles, checks
        assert doctor_json(checks)["stats"]["files"] == 0, checks
        assert doctor_json(checks)["stats"]["chunks"] == 0, checks

        # 空库仍需发现缺失索引根、错误写回根、不能创建 thread 的父目录与损坏账本。
        bad_index = diagnose(corpus, **dict(kwargs, index_dir=root / "missing-index"))
        assert any(c["title"] == "索引摘要目录" and c["level"] == FAIL for c in bad_index), bad_index
        bad_write = diagnose(corpus, **kwargs, write_dir=root / "outside")
        assert any(c["title"] == "写回落点" and c["level"] == FAIL for c in bad_write), bad_write
        bad_threads = diagnose(corpus, **dict(kwargs, threads_path=root / "missing" / "threads.jsonl"))
        assert any(c["title"] == "会话线索" and c["level"] == FAIL for c in bad_threads), bad_threads
        (corpus / ".supersessions.json").write_text("{", encoding="utf-8")
        bad_ledger = diagnose(corpus, **kwargs)
        assert any(c["title"] == ".supersessions.json" and c["level"] == FAIL for c in bad_ledger), bad_ledger
        (corpus / ".supersessions.json").unlink()

        # 真 CLI 的人读／JSON 输出同样成功，并检查两个读取根都没有被写入。
        args = [sys.executable, str(Path(__file__).resolve()), "--doctor", "--corpus", str(corpus),
                "--index-dir", str(index_dir), "--threads", str(kwargs["threads_path"]),
                "--timezone", tc.name]
        for extra in ([], ["--json"]):
            result = subprocess.run(args + extra, capture_output=True, text=True, encoding="utf-8")
            assert result.returncode == 0, result.stdout + result.stderr
            if extra:
                report = json.loads(result.stdout)
                assert report["status"] == WARN and report["readOnly"], report
                assert report["stats"]["files"] == report["stats"]["chunks"] == 0, report
            else:
                assert "✗" not in result.stdout and "还没有任何 .md 语料" in result.stdout, result.stdout
        after = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        assert after == before, "空库 doctor 不许创建或改写任何数据文件"
    print("selftest doctor 空库：通过（邻目录有材料也不失败，继续配置与接线检查，CLI 只读）")


def _selftest_doctor_current_probes():
    """通用标题不能遮掉正文，撤回／过时／隐藏记录不能成为探针。"""
    import memory_retrieval as retrieval

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        corpus, index_dir = root / "corpus", root / "index"
        corpus.mkdir()
        index_dir.mkdir()
        bodies = ["纸月探险队的联络暗号是琥珀风铃。", "松果剧场的开演信号是银色贝壳。",
                  "彩虹邮局的收信地点是玻璃灯塔。", "蓝莓车站的候车标记是白瓷小鹿。",
                  "星砂花园的浇水时刻是午后钟响。", "橘云书屋的借阅凭证是铜叶书签。"]
        for i, body in enumerate(bodies):
            (corpus / f"record_{i}_2026-10-26.md").write_text(
                f"## **2026.10.26** · 原文证据索引\n{body}\n", encoding="utf-8")
        ix = load_corpus(corpus)
        probe = _doctor_probe(ix)
        assert probe in bodies, probe
        before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        kwargs = dict(index_dir=index_dir, time_context=TimeContext("UTC+08:00"))
        checks = diagnose(corpus, **kwargs)
        assert any(c["title"] == "检索自查" and c["level"] == OK for c in checks), checks
        # 真撤回、落盘、重载：不能再用已撤回内容造强探针。
        for body in bodies:
            ix.retract(body, "虚构验收结束", now=1_800_000_000.0)
        ix.save_retractions(corpus / ".retractions.json")
        retracted_snapshot = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        assert _doctor_probe(ix) is None, "所有内容撤回后应无探针"
        retracted_checks = diagnose(corpus, **kwargs)
        assert not any(c["level"] == FAIL for c in retracted_checks), retracted_checks
        assert any(c["title"] == "检索自查" and c["level"] == WARN for c in retracted_checks), retracted_checks
        assert {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()} == retracted_snapshot
        (corpus / ".retractions.json").unlink()
        assert {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before

    ix = MemoryIndex()
    ix.add("## 旧标题\n旧飞艇口令。", {"status": "superseded"})
    ix.build()
    ix.superseded.add(0)
    assert _doctor_probe(ix) is None, "被取代的旧记录不能用来验证默认现行检索"

    # 使用插件公开扩展槽检验隐藏过滤，不依赖某个部署私有插件。
    hook = lambda index, now: {0}
    retrieval._HIDDEN_HOOKS.append(hook)
    try:
        hidden_ix = MemoryIndex()
        hidden_ix.add("## 隐藏标题\n隐藏飞艇口令。")
        hidden_ix.build()
        assert _doctor_probe(hidden_ix) is None, "隐藏记录不能泄露到 doctor 探针"
    finally:
        retrieval._HIDDEN_HOOKS.remove(hook)

    common_ix = MemoryIndex()
    for _ in range(6):
        common_ix.add("## 原文证据索引\n相同的通用正文。")
    common_ix.build()
    assert _doctor_probe(common_ix) is None, "没有区分性词面时应标记探针不可用，不能冒充检索故障"
    print("selftest doctor 内容探针：通过（通用标题改查正文，排除撤回／过时／隐藏内容，无区分性词面不误报）")


def _selftest():
    _selftest_doctor_current_probes()
    _selftest_doctor_empty()
    _selftest_search_visible_body()
    _selftest_structured_text_every_tool()
    _selftest_retract_index_followers()
    _selftest_duplicate_records()
    _selftest_status_ops_no_rebuild()
    _selftest_incremental_writes()
    _selftest_external_changes()
    _selftest_http_deferred_load()
    _selftest_no_hit_wording()
    now = 1_800_000_000.0
    srv = _build_server(now)

    def _append_args(text, state, moment=now, time_context=None):
        tc = time_context or TimeContext.default()
        day = tc.local_date(moment).replace("-", ".")
        return {"text": text, "current_state": state, "indexSummaries": [{
            "summary": f"**{day}**：{text}。\n{text}。**当下：{state}。**",
            "evidenceTerms": [text, state],
        }]}

    # 摘要闸的核心靶心：缺失、越界、每段无锚点、多条合法。
    try:
        validate_index_summaries([], "灯塔那晚很着急", "约定仍成立", "2026-08-20")
        assert False, "缺摘要不能进入索引层"
    except ValueError as exc:
        assert "不写索引摘要" in str(exc)
    try:
        validate_index_summaries(
            [{"summary": "只有一行", "evidenceTerms": ["只有一行"]}],
            "只有一行", "仍在处理", "2026-08-20")
        assert False, "形状错误必须拒绝"
    except ValueError as exc:
        assert "第 1 段（A）" in str(exc) and INDEX_SUMMARY_TEMPLATE in str(exc) \
            and INDEX_SUMMARY_EXAMPLE in str(exc), \
            "格式错误必须定位 A 段，并把同一模板与合法样例交还给调用方"
    malformed_segments = (
        ("**2026.08.20**：第一段。\n缺少当下标签", "第 2 段（B）"),
        ("**2026.08.20**：第一段。\n第二段。**当下：缺少结尾", "第 3 段（C）"),
    )
    for malformed, expected_segment in malformed_segments:
        try:
            validate_index_summaries(
                [{"summary": malformed, "evidenceTerms": ["第一段"]}],
                "第一段和第二段", "缺少结尾", "2026-08-20")
            assert False, f"{expected_segment} 形状错误必须拒绝"
        except ValueError as exc:
            assert expected_segment in str(exc) and "期望" in str(exc), \
                f"格式错误必须定位到 {expected_segment} 并说明期望形状：{exc}"
    valid_summary = "**2026.08.20**：灯塔那晚约定轮流做饭。\n一直拖而着急。**当下：约定仍成立。**"
    valid_terms = ["灯塔那晚", "约定", "轮流做饭", "一直拖", "着急", "仍成立"]
    base_text = "灯塔那晚约定轮流做饭，一直拖让人着急。"
    assert len(validate_index_summaries(
        [{"summary": valid_summary, "evidenceTerms": valid_terms}] * 2,
        base_text, "约定仍成立", "2026-08-20")) == 2
    try:
        validate_index_summaries(
            [{"summary": valid_summary.replace("2026.08.20", "2026.08.19"),
              "evidenceTerms": valid_terms}],
            base_text, "约定仍成立", "2026-08-20")
        assert False, "摘要日期不是服务端本地当天时必须拒绝"
    except ValueError as exc:
        assert "日期应为 2026.08.20" in str(exc)
    for terms, expected in ((valid_terms + ["安全感"], "越界词"),
                            (["灯塔那晚", "约定", "轮流做饭", "仍成立"], "未锚定段")):
        try:
            validate_index_summaries([{"summary": valid_summary, "evidenceTerms": terms}],
                                     base_text, "约定仍成立", "2026-08-20")
            assert False, "越界词或无证据锚点的摘要段必须拒绝"
        except ValueError as exc:
            assert expected in str(exc)
    try:
        validate_index_summaries(
            [{"summary": valid_summary, "evidenceTerms": valid_terms + ["旅行社"]}],
            base_text + "旅行社已确认。", "约定仍成立", "2026-08-20")
        assert False, "只在 text 中、没进 summary 的证据词必须拒绝"
    except ValueError as exc:
        assert "旅行社（缺在 summary）" in str(exc) and "两边缺任一处都算越界" in str(exc), \
            f"越界文案必须点明词缺在 summary：{exc}"
    try:
        validate_index_summaries(
            [{"summary": valid_summary.replace("一直拖", "旅行社一直拖"),
              "evidenceTerms": valid_terms + ["旅行社"]}],
            base_text, "约定仍成立", "2026-08-20")
        assert False, "只在 summary 中、没进 text/current_state 的证据词必须拒绝"
    except ValueError as exc:
        assert "旅行社（缺在 text/current_state）" in str(exc), \
            f"越界文案必须点明词缺在 text/current_state：{exc}"
    normalized_evidence = validate_index_evidence(
        [{"type": "event", "quote": '代号是 "LT-3289"'},
         {"type": "state", "quote": "测试　仍在进行"}],
        ['临时测试代号是“LT-3289”。', "测试 仍在进行"])
    assert normalized_evidence == [
        {"type": "event", "quote": "代号是“LT-3289”"},
        {"type": "state", "quote": "测试 仍在进行"},
    ], "只容忍排版差异，落索引的必须是重新定位到的原文"
    try:
        validate_index_evidence([{"type": "feeling", "quote": "心情很差"}], ["她有点失落"])
        assert False, "同义改写不得冒充原文证据"
    except ValueError as exc:
        assert "无法映射回原文" in str(exc)
    try:
        validate_index_evidence([{"type": "event", "quote": "代号是 LT-9999"}],
                                ['临时测试代号是“LT-3289”。'])
        assert False, "改写过的编号不得冒充原文证据"
    except ValueError as exc:
        assert "原文里最接近的一段是" in str(exc) and "LT-3289" in str(exc), (
            f"定位失败要回最接近的原文片段，模型才不用重拉原文：{exc}")
    with tempfile.TemporaryDirectory() as td_summary:
        root_summary = Path(td_summary)
        timeline_summary = root_summary / "timeline"
        index_summary = root_summary / "index"
        timeline_summary.mkdir()
        index_summary.mkdir()
        old_path = timeline_summary / "window_01_2026-08-20.md"
        old_path.write_text("旧内容\n", encoding="utf-8")
        plans = [{"path": old_path, "content": "新内容\n"}] + plan_index_records(
            index_summary, [valid_summary, valid_summary], 1, "2026-08-20")
        assert [plan["path"].name for plan in plans[1:]] == [
            "window_01_2026-08-20_item_01.md", "window_01_2026-08-20_item_02.md"]
        calls = []
        def _fail_second(source, target):
            calls.append(Path(target))
            if len(calls) == 2:
                raise OSError("故障注入：第二个 replace 失败")
            os.replace(source, target)
        try:
            commit_memory_files(plans, replace_func=_fail_second)
            assert False, "第二个 replace 失败必须报错"
        except OSError as exc:
            assert "故障注入" in str(exc)
        assert old_path.read_text(encoding="utf-8") == "旧内容\n"
        assert not list(index_summary.glob("*.md")), "新建摘要目标在失败后必须清掉"
        if os.name == "posix":
            # 替换写不许把原文件权限换成 mkstemp 的 0600：靠组权限／ACL 只读语料的进程会读不到
            old_path.chmod(0o640)
            commit_memory_files([{"path": old_path, "content": "再改一次\n"}])
            assert old_path.stat().st_mode & 0o777 == 0o640, "改写已有文件要沿用它原来的权限"
            fresh = timeline_summary / "window_02_2026-08-21.md"
            commit_memory_files([{"path": fresh, "content": "新文件\n"}])
            assert fresh.stat().st_mode & 0o777 == 0o666 & ~_UMASK, "新文件按 umask 给权限，同 open()"
            _atomic_write_bytes(old_path, b"bytes\n")
            assert old_path.stat().st_mode & 0o777 == 0o640, "清理写回同样沿用原权限"

    # 1. 握手：字段名与协议版本照规格（protocolVersion/capabilities/serverInfo）
    r = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"protocolVersion": PROTOCOL_VERSION, "clientInfo": {"name": "x"}}})
    assert r["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert set(r["result"]) == {"protocolVersion", "capabilities", "serverInfo", "instructions"}, \
        f"握手必须带 instructions（主动性靠它），实际字段 {sorted(r['result'])}"
    assert "tools" in r["result"]["capabilities"], "声明 tools capability，否则客户端不会列工具"
    #    【变异靶心：instructions】主动性靠它——2026.07.31 真机第一次主动性测试完败，
    #    模型把"之前说好的事"理解成本次会话记录、答"我没有记录"，转头查了宿主自带的
    #    记忆功能。规格 lifecycle 一节留了 instructions 这个口，客户端会注入进模型
    #    上下文，当初漏填了。两条必须在里面：说清是跨会话的长期库、堵死"我没有记录"
    instr = r["result"]["instructions"]
    assert "长期" in instr and "不是本次对话" in instr, "必须说清这是跨会话的长期记忆库"
    assert "我没有相关记录" in instr, "必须直接堵死“我没有记录”这句默认话术"
    assert "queryVariant" in instr and "最多再查一次" in instr and "第二次仍对不上就停" in instr, \
        "instructions 必须把单次改述的入口与停止边界一起交给宿主"
    assert all(x in instr for x in ("单值事实", "latent_supersede", "不要 correct 掉历史",
                                    "从未真实过", "喜欢的电影",
                                    "不得为了写新项而 correct 旧项", "不要预先给每句话分类")), \
        "instructions 必须区分事实变迁、从未真实过的纠错与并列事实"
    assert all(x in instr for x in ("latent_unresolved", "open", "update", "close", "none",
                                    "不要按关键词", "历史快照")), \
        "instructions 必须交代未解决清单的四种判断、主观触发边界及 thread 历史定位"

    # 2b. 工具描述要写成触发条件，不是功能陈述——同样是真机反馈
    d = {t["name"]: t["description"] for t in
         srv.handle({"jsonrpc": "2.0", "id": 21, "method": "tools/list"})["result"]["tools"]}
    assert "不是本次对话" in d["latent_search"] and "我不记得" in d["latent_search"], \
        "latent_search 描述要说清记忆类型并堵死默认话术"
    assert "queryVariant" in d["latent_search"] and "最多重试一次" in d["latent_search"], \
        "latent_search 描述必须告诉宿主怎么触发受控改述融合"
    assert "latent_supersede" in d["latent_append"] and \
        "不得撤旧项" in d["latent_append"], \
        "latent_append 描述不能把单值冲突与并列新项都引向纯 append"
    assert "当时真实" in d["latent_supersede"] and "latent_correct" in d["latent_supersede"], \
        "latent_supersede 必须说清与纯纠错的边界"
    assert "主动" in d["latent_session_start"] and "主动" in d["latent_thread_close"], \
        "两个生命周期工具要写明主动调用，不用等对方要求"
    #    initialized 是通知，不能回响应（回了客户端会当成野生响应）
    assert srv.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None, \
        "initialized 是通知，回响应会让客户端收到一条没人等的野生响应"

    # 2. tools/list：八个工具，schema 字段名照规格（name/inputSchema）
    tools = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    assert [t["name"] for t in tools] == ["latent_search", "latent_session_start",
                                          "latent_append", "latent_supersede", "latent_correct",
                                          "latent_cleanup",
                                          "latent_unresolved",
                                          "latent_thread_close"]
    for t in tools:
        assert set(t) >= {"name", "description", "inputSchema"} \
            and t["inputSchema"]["type"] == "object" \
            and not {"anyOf", "oneOf"}.intersection(t["inputSchema"]), \
            f"{t['name']} 的 inputSchema 顶层必须是 object，且不得出现 anyOf/oneOf"

    # 2a-W1.【宿主入口必须显式开启；纯候选不加权，主动结果补结构化来源】
    passive_index = _build_server(now).index
    passive_srv = MemoryServer(index=passive_index, thread_store=ThreadStore(),
                               enable_passive_recall=True)
    passive_tools = passive_srv.handle(
        {"jsonrpc": "2.0", "id": 201, "method": "tools/list"},
        hidden_ok=True)["result"]["tools"]
    assert [tool["name"] for tool in passive_tools[:-2]] == [tool["name"] for tool in tools] \
        and [tool["name"] for tool in passive_tools[-2:]] == [FACT_BACKFILL_TOOL, PASSIVE_RECALL_TOOL], \
        "W1：显式启用只能在默认工具后增加回填工具与宿主入口；默认工具表必须逐项不变"
    # P4（#43 第 2 步）：来源字段是可选的平面字段，必填项不变，根级不用组合器
    hidden_schema = PASSIVE_RECALL_TOOL_SCHEMA["inputSchema"]
    assert hidden_schema["properties"]["origin"]["enum"] == ["main", "derived"] \
        and hidden_schema["required"] == ["userInput", "turn"] \
        and not {"anyOf", "oneOf", "allOf"}.intersection(hidden_schema), \
        "隐藏入口的 origin 必须是可选平面字段，只收 main／derived"
    passive_before = list(passive_index.weights)
    hidden = passive_srv.handle({"jsonrpc": "2.0", "id": 202, "method": "tools/call",
                                 "params": {"name": PASSIVE_RECALL_TOOL, "arguments": {
                                     "userInput": "咖啡机保险丝", "turn": {
                                         "sessionId": "s1", "turnId": "t1",
                                         "deliveryId": "d1"}}}},
                                hidden_ok=True)["result"]
    #    fail-closed 的反面判据：同一条请求不传 hidden_ok 必须回「未知工具」，
    #    而不是靠调用方自觉。变异：把 handle 的默认改回 True → 这条红。
    closed = passive_srv.handle({"jsonrpc": "2.0", "id": 204, "method": "tools/call",
                                 "params": {"name": PASSIVE_RECALL_TOOL}})
    assert closed["error"]["code"] == E_METHOD_NOT_FOUND \
        and "未知工具" in closed["error"]["message"], \
        f"fail-closed：漏传 hidden_ok 必须当未知工具挡掉，实际 {closed}"
    assert PASSIVE_RECALL_TOOL not in {
        t["name"] for t in passive_srv.handle(
            {"jsonrpc": "2.0", "id": 205, "method": "tools/list"})["result"]["tools"]}, \
        "fail-closed：漏传 hidden_ok 的 tools/list 不许列出隐藏入口"
    if JIEBA_AVAILABLE:     # 没装 jieba（这里也没有热词表）时被动一律留空，下面两条判据无从成立（主动检索另有自检）
        assert hidden["structuredContent"]["status"] == "ready" \
            and hidden["structuredContent"]["deliveryId"] == "d1" \
            and passive_index.weights == passive_before, \
            "W1～W4：宿主入口返回已组装 ready，不能让自动命中污染权重"
        active = passive_srv.handle({"jsonrpc": "2.0", "id": 203, "method": "tools/call",
                                     "params": {"name": "latent_search", "arguments": {
                                         "query": "咖啡机保险丝", "topN": 1}}})["result"]
        active_state = active["structuredContent"]["passiveRecall"]
        assert active["isError"] is False and active_state["evidence"] \
            and "d1" in active_state["coveredDeliveryIds"] \
            and passive_index.weights != passive_before, \
            "W1：主动 search 文本照常返回并加权，同时给出可核验来源覆盖元数据"
    # 2c.【工具 annotations】变异靶心：任一工具漏字段、把检索冒充只读、
    #     把更正冒充纯追加，或把本地记忆库误标成 open world，这张逐字表都会红。
    expected_annotations = {
        "latent_search": {"readOnlyHint": False, "destructiveHint": False,
                          "idempotentHint": False, "openWorldHint": False},
        "latent_session_start": {"readOnlyHint": True, "destructiveHint": False,
                                 "idempotentHint": True, "openWorldHint": False},
        "latent_append": {"readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": False},
        "latent_supersede": {"readOnlyHint": False, "destructiveHint": False,
                              "idempotentHint": False, "openWorldHint": False},
        "latent_correct": {"readOnlyHint": False, "destructiveHint": True,
                           "idempotentHint": False, "openWorldHint": False},
        "latent_cleanup": {"readOnlyHint": False, "destructiveHint": True,
                           "idempotentHint": False, "openWorldHint": False},
        "latent_unresolved": {"readOnlyHint": False, "destructiveHint": True,
                              "idempotentHint": False, "openWorldHint": False},
        "latent_thread_close": {"readOnlyHint": False, "destructiveHint": False,
                                "idempotentHint": False, "openWorldHint": False},
    }
    assert {t["name"]: t.get("annotations") for t in tools} == expected_annotations, \
        "八个工具的 annotations 必须按真实副作用逐项声明"
    by_name = {tool["name"]: tool for tool in tools}
    assert by_name["latent_thread_close"]["inputSchema"]["required"] == ["window", "current_state"], "当下状态必填要写进 schema"
    assert by_name["latent_correct"]["inputSchema"]["required"] == ["quote", "reason"], \
        "更正工具必填 quote+reason——没有原因的撤回不可追溯"
    append_tool = tools[2]
    append_schema = append_tool["inputSchema"]
    append_fields = {"mode", "text", "current_state", "window", "recordId", "indexEvidence",
                     "unresolvedOps"}
    root_combinators = {"anyOf", "oneOf", "allOf"}
    assert append_schema["type"] == "object" \
        and append_fields <= set(append_schema["properties"]) \
        and not root_combinators.intersection(append_schema), \
        "latent_append 必须发布无根级组合器的平面对象 schema，并保留现行字段与可选预检模式"
    assert append_schema["properties"]["mode"]["enum"] == ["write", "preflight"] \
        and "mode=preflight" in append_tool["description"] \
        and append_tool["annotations"]["readOnlyHint"] is False, \
        "预检必须留在现有写工具的平面 schema；工具整体不能冒充只读"
    assert "unresolvedOps" not in append_schema.get("required", []), \
        "兼容模式下 unresolvedOps 不得成为 latent_append 的 schema 必填字段"
    # T2（#45 第 2 步）：只补链不带 text，schema 只把 supersedes 列为必填；text／current_state 与 by
    # 二选一的条件必填在服务端校验，不靠根级 anyOf（Kelivo 清洗见下面 2b）。
    supersede_schema = by_name["latent_supersede"]["inputSchema"]
    assert supersede_schema["required"] == ["supersedes"] \
        and {"by", "text", "current_state"} <= set(supersede_schema["properties"]) \
        and not root_combinators.intersection(supersede_schema), \
        "latent_supersede 必须是平面 schema：只有 supersedes 必填，by／text／current_state 都在"
    assert by_name["latent_cleanup"]["inputSchema"]["required"] == ["action", "recordId"] \
        and by_name["latent_cleanup"]["annotations"]["destructiveHint"] is True, \
        "latent_cleanup 必须暴露两阶段精确清理 schema，并明确标为破坏性工具"
    assert "unresolvedOps" in by_name["latent_thread_close"]["inputSchema"]["properties"] \
        and "unresolvedOps" not in by_name["latent_thread_close"]["inputSchema"].get("required", []), \
        "latent_thread_close 也要暴露可选 unresolvedOps，不能截断旧客户端"

    # 2b.【Kelivo PC schema 兼容】复刻 Kelivo
    # Chevey339/kelivo@04664e2d6d483c60e2f01e60e601956db81a2cd8 的
    # `_sanitizeNode()`：根级组合器会展开第一支，并先删掉原节点的 type／properties／items。
    # 这里只保留与当前工具 schema 有关的递归和白名单，判据同时覆盖三类 provider 的公共子集。
    def kelivo_sanitize_node(node):
        if isinstance(node, list):
            return [kelivo_sanitize_node(item) for item in node]
        if not isinstance(node, dict):
            return node
        sanitized = dict(node)
        sanitized.pop("$schema", None)
        for key in ("anyOf", "oneOf", "allOf", "any_of", "one_of", "all_of"):
            variants = sanitized.get(key)
            if isinstance(variants, list) and variants:
                flattened = kelivo_sanitize_node(variants[0])
                sanitized.pop(key, None)
                if isinstance(flattened, dict):
                    for replaced in ("type", "properties", "items"):
                        sanitized.pop(replaced, None)
                    sanitized.update(flattened)
        if isinstance(sanitized.get("items"), dict):
            sanitized["items"] = kelivo_sanitize_node(sanitized["items"])
        if isinstance(sanitized.get("properties"), dict):
            sanitized["properties"] = {
                key: kelivo_sanitize_node(value)
                for key, value in sanitized["properties"].items()
            }
        allowed = {"type", "description", "properties", "required", "items", "enum",
                   "additionalProperties"}
        return {key: value for key, value in sanitized.items() if key in allowed}

    def assert_kelivo_append_schema(schema):
        forwarded = kelivo_sanitize_node(schema)
        assert forwarded.get("type") == "object" \
            and append_fields <= set(forwarded.get("properties", {})), \
            "Kelivo 清洗后必须保留 latent_append 的对象类型与六个现行字段"

    assert_kelivo_append_schema(append_schema)
    forwarded_supersede = kelivo_sanitize_node(supersede_schema)
    assert forwarded_supersede.get("type") == "object" \
        and {"supersedes", "by", "text", "current_state"} <= set(forwarded_supersede.get("properties", {})), \
        "Kelivo 清洗后 latent_supersede 仍要是对象，supersedes／by／text／current_state 都在"
    mutated_schema = json.loads(json.dumps(append_schema))
    mutated_schema["anyOf"] = [
        {"required": ["text", "current_state"]},
        {"required": ["recordId", "indexEvidence"]},
    ]
    try:
        assert_kelivo_append_schema(mutated_schema)
    except AssertionError:
        pass
    else:
        raise AssertionError("变异失败：重新加回根级 anyOf 后，Kelivo 兼容断言必须转红")
    assert "recordId＋indexEvidence" in append_tool["description"] and \
        "旧 indexSummaries 仅兼容" in append_tool["description"], \
        "latent_append 必须告诉调用方如何在不重复正文的前提下补索引"
    assert INDEX_SUMMARY_FORMAT_GUIDE == append_tool["inputSchema"]["properties"][
        "indexSummaries"]["items"]["properties"]["summary"]["description"], \
        "summary 参数说明必须复用同一份格式契约"
    quickstart = (Path(__file__).resolve().parent.parent / "docs" / "工具参考.md").read_text(
        encoding="utf-8")
    quickstart_section = quickstart.split("## 写回：`latent_append`", 1)[1]
    quickstart_json = re.search(r"```json\n(.*?)\n```", quickstart_section, re.S)
    assert quickstart_json, "《工具参考》缺 latent_append 完整 JSON 样例"
    quickstart_args = json.loads(quickstart_json.group(1))
    quickstart_evidence = validate_index_evidence(
        quickstart_args["indexEvidence"],
        [quickstart_args["text"], quickstart_args["current_state"]])
    assert "企鹅漫步" in render_index_evidence(quickstart_evidence, "2026-08-23"), \
        "《工具参考》的结构化证据样例必须通过当前校验器并由服务端渲染"
    search_schema = tools[0]["inputSchema"]
    assert search_schema["required"] == ["query"] \
        and search_schema["properties"]["queryVariant"]["type"] == "string", \
        "queryVariant 必须是可选单字符串；原 query 仍是唯一必填项"

    # 3. tools/call 正常往返：结果结构照规格（content 数组 + type:text + isError）
    def call(name, args=None, mid=9):
        return srv.handle({"jsonrpc": "2.0", "id": mid, "method": "tools/call",
                           "params": {"name": name, "arguments": args or {}}}, now=now)
    res = call("latent_search", {"query": "咖啡机坏了"})["result"]
    assert res["isError"] is False and res["content"][0]["type"] == "text"
    assert "保险丝熔断" in res["content"][0]["text"]

    # 3b.【单次改述融合真 tools/call】原问法没有共享 bigram，改述补记录用词后命中。
    #     这条同时钉住 schema 背后的生产接线；只测 MemoryIndex 不足以证明 MCP 能用。
    variant_srv = MemoryServer(index=MemoryIndex(), thread_store=ThreadStore())
    variant_srv.index.add("阁楼那台天文镜最后换了目镜，配件已经齐了。", {"heading": "旧器材"})
    variant_srv.index.add("周末去河边公园散步，看见两只白鹭。", {"heading": "散步"})
    variant_srv.index.build()
    variant_call = variant_srv.handle({
        "jsonrpc": "2.0", "id": 31, "method": "tools/call",
        "params": {"name": "latent_search", "arguments": {
            "query": "看星星的设备后来弄好了吗",
            "queryVariant": "阁楼天文镜目镜配件",
        }}}, now=now)["result"]
    assert variant_call["isError"] is False and "配件已经齐了" in variant_call["content"][0]["text"], \
        f"queryVariant 必须穿过 MCP 并把词面错位的块带回来：{variant_call}"

    #     第二次仍空手就明确停；没传改述时只给一次出口。坏类型不能静默转字符串。
    empty_search_srv = MemoryServer(index=MemoryIndex().build(), thread_store=ThreadStore())

    def empty_search(args):
        return empty_search_srv.handle({
            "jsonrpc": "2.0", "id": 32, "method": "tools/call",
            "params": {"name": "latent_search", "arguments": args}}, now=now)["result"]

    first_empty = empty_search({"query": "不存在的旧事"})
    second_empty = empty_search({"query": "不存在的旧事", "queryVariant": "具体名字地点"})
    bad_variant = empty_search({"query": "不存在的旧事", "queryVariant": 7})
    assert first_empty["isError"] and "最多再试一次" in first_empty["content"][0]["text"], \
        "第一次空手要给唯一一次改述出口"
    assert second_empty["isError"] and "第二次仍没找到" in second_empty["content"][0]["text"] \
        and "停止检索" in second_empty["content"][0]["text"], \
        "带改述仍空手必须明确停止，不能诱导循环"
    assert bad_variant["isError"] and "非空字符串" in bad_variant["content"][0]["text"], \
        "queryVariant 类型错了要指名报参数错误"

    # 4.【变异靶心·薄适配层】外壳输出必须逐字等于底层库返回——谁在适配层里重新
    #    实现格式化，这条立刻红。这正是"分得清是接口问题还是底层库问题"的保证
    idx2 = _build_server(now).index
    expected_search = annotate_block(
        format_recall_block(idx2.retrieve("咖啡机坏了", topN=5)),
        query_miss_rate(idx2, "咖啡机坏了"))
    #    2026.08.01 随缺失率标注放宽了一格，但**纪律没放松**：比对的仍是"底层库
    #    函数的组合结果"（annotate_block(format_recall_block(...), 缺失率)），
    #    外壳只要自己拼一个字都会红
    assert call("latent_search", {"query": "咖啡机坏了"}, mid=10)["result"]["content"][0]["text"] \
        == expected_search, "latent_search 必须原样返回底层库函数的组合结果，外壳不许自拼"
    srv2 = _build_server(now)
    expected_start = srv2.recall.on_session_start(now=now)
    assert srv2.handle({"jsonrpc": "2.0", "id": 11, "method": "tools/call",
                        "params": {"name": "latent_session_start"}}, now=now
                       )["result"]["content"][0]["text"] == expected_start, \
        "latent_session_start 必须原样返回 on_session_start 的结果"

    # 5.【变异靶心·错误分层】未知工具→协议错误；工具内部失败→isError 结果
    unknown = call("no_such_tool")
    assert "error" in unknown and "result" not in unknown, \
        f"未知工具是协议错误、不是 isError 结果：{unknown}"
    assert unknown["error"]["code"] == E_METHOD_NOT_FOUND
    empty_srv = MemoryServer(index=MemoryIndex().build())
    # 没配 --corpus 的写回必然失败（拒写而不是写进内存假装成功），拿它当“工具内部失败”
    r5 = empty_srv.handle({"jsonrpc": "2.0", "id": 12, "method": "tools/call",
                           "params": {"name": "latent_append", "arguments": {
                               "text": "测试写回", "current_state": "测试"}}}, now=now)
    assert "result" in r5 and r5["result"]["isError"] is True, \
        f"工具执行失败该回 isError 结果而不是协议错误——模型要看得到失败原因：{r5}"
    # 5b.【Kelivo 偶发空结果·读取异常只重试一次】生产变异：删掉
    #     `_tool_session_start` 的重试分支 → 这条会拿不到响应；把次数改成 0 或 2，
    #     calls 断言会红。替身只代替现场拿不到的短暂文件读取异常，协议包装与
    #     MemoryServer 都走真实实现。
    class FlakyRecall:
        def __init__(self):
            self.calls = 0

        def on_session_start(self, now=None):
            self.calls += 1
            if self.calls == 1:
                raise OSError("合成的短暂读取失败")
            return "【合成召回】第二次读取成功"

    retry_srv = MemoryServer(index=MemoryIndex().build())
    retry_srv.recall = FlakyRecall()
    try:
        retry_res = retry_srv.handle(
            {"jsonrpc": "2.0", "id": 120, "method": "tools/call",
             "params": {"name": "latent_session_start"}}, now=now)
    except OSError:
        retry_res = None
    assert retry_res is not None and retry_res["result"]["isError"] is False, \
        "session_start 第一次读取异常后该自动重试，不该让客户端拿到空响应"
    assert retry_res["result"]["content"][0]["text"] == "【合成召回】第二次读取成功", \
        "重试成功仍须逐字返回底层结果"
    assert retry_srv.recall.calls == 2, "读取异常只自动重试一次"

    # 5c.【重试仍失败必须有明确错误】生产变异：第二次异常不转 ToolError →
    #     这条拿不到协议响应；重试超过一次则 calls 断言红。
    class SequenceRecall:
        def __init__(self, outcomes):
            self.outcomes = list(outcomes)
            self.calls = 0

        def on_session_start(self, now=None):
            outcome = self.outcomes[self.calls]
            self.calls += 1
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    twice_srv = MemoryServer(index=MemoryIndex().build())
    twice_srv.recall = SequenceRecall([OSError("第一次"), OSError("第二次")])
    try:
        twice_response = twice_srv.handle(
            {"jsonrpc": "2.0", "id": 121, "method": "tools/call",
             "params": {"name": "latent_session_start"}}, now=now)
    except OSError:
        twice_response = None
    assert twice_response is not None, "连续两次读取异常也必须返回协议响应，不能空着断开"
    twice = twice_response["result"]
    assert twice["isError"] is True and twice["content"][0]["text"], \
        "重试仍失败要回非空 isError"
    assert "session_start" in twice["content"][0]["text"]
    assert "自动重试 1 次" in twice["content"][0]["text"]
    assert "OSError" in twice["content"][0]["text"] and twice_srv.recall.calls == 2

    # 5d.【错误要指对方向】JSONL 解析失败不能笼统说成路径问题。生产变异：
    #     删掉 JSONDecodeError 分类 → “不是合法 JSON”断言红。
    decode_srv = MemoryServer(index=MemoryIndex().build())
    decode_srv.recall = SequenceRecall([
        json.JSONDecodeError("合成 JSON 错误", "{", 1),
        json.JSONDecodeError("合成 JSON 错误", "{", 1),
    ])
    decoded = decode_srv.handle(
        {"jsonrpc": "2.0", "id": 122, "method": "tools/call",
         "params": {"name": "latent_session_start"}}, now=now)["result"]
    assert decoded["isError"] is True and "不是合法 JSON" in decoded["content"][0]["text"], \
        "会话线索 JSON 坏了就直说解析失败，别把人引去查限流或空库"

    # 5e. 路径不存在与权限不足分开说；两者都是用户能直接排查的文件问题。
    for exc_type, want in ((FileNotFoundError, "路径错误"), (PermissionError, "权限不足")):
        classified_srv = MemoryServer(index=MemoryIndex().build())
        classified_srv.recall = SequenceRecall([exc_type("第一次"), exc_type("第二次")])
        classified = classified_srv.handle(
            {"jsonrpc": "2.0", "id": 123, "method": "tools/call",
             "params": {"name": "latent_session_start"}}, now=now)["result"]
        assert classified["isError"] is True and want in classified["content"][0]["text"], \
            f"{exc_type.__name__} 应明确提示 {want}，实际：{classified}"

    encoding_srv = MemoryServer(index=MemoryIndex().build())
    encoding_srv.recall = SequenceRecall([
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "合成"),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "合成"),
    ])
    encoding_result = encoding_srv.handle(
        {"jsonrpc": "2.0", "id": 124, "method": "tools/call",
         "params": {"name": "latent_session_start"}}, now=now)["result"]
    assert encoding_result["isError"] is True and \
        "编码读取失败" in encoding_result["content"][0]["text"], \
        "文件编码错误要与普通读取失败分开说"

    # 5f. 真空库是确定的业务结果，不是偶发读取失败：一次就说库是空的，不重试，也不回 isError
    #     （新用户第一场会话就会走到这里，不该先看见一个报错）。
    none_srv = MemoryServer(index=MemoryIndex().build())
    none_srv.recall = SequenceRecall([None, "不该调用第二次"])
    none_result = none_srv.handle(
        {"jsonrpc": "2.0", "id": 125, "method": "tools/call",
         "params": {"name": "latent_session_start"}}, now=now)["result"]
    assert none_result["isError"] is False and "记忆库还是空的" in none_result["content"][0]["text"], \
        f"空库是新库的正常状态，不许回 isError：{none_result}"
    assert none_srv.recall.calls == 1, "真空库不该自动重试"

    # 5g.【最终错误边界】不在预期列表里的异常也不能冲破 HTTP/stdio，让客户端
    #     只看见空白。生产变异：删掉 `_call_tool` 的最终 except → 这条拿不到响应。
    unexpected_srv = MemoryServer(index=MemoryIndex().build())
    unexpected_calls = {"n": 0}

    def boom(args, now=None):
        unexpected_calls["n"] += 1
        raise RuntimeError("合成敏感正文不应外泄")

    unexpected_srv._handlers = lambda: {"latent_session_start": boom}
    try:
        unexpected = unexpected_srv.handle(
            {"jsonrpc": "2.0", "id": 126, "method": "tools/call",
             "params": {"name": "latent_session_start"}}, now=now)
    except RuntimeError:
        unexpected = None
    assert unexpected is not None and unexpected["result"]["isError"] is True, \
        "未预料异常也必须回 isError，不能断开成空响应"
    unexpected_text = unexpected["result"]["content"][0]["text"]
    assert unexpected_text and "session_start" in unexpected_text and "RuntimeError" in unexpected_text
    assert "合成敏感正文" not in unexpected_text and unexpected_calls["n"] == 1, \
        "异常正文不外泄，handler 也不自动重放"

    # 5h.【防过度重试】写工具第一次可能已经落盘，只是回响应时失败；最终兜底
    #     可以把错误说出来，但绝不能为了“自动恢复”再调用一次。
    write_srv = MemoryServer(index=MemoryIndex().build())
    write_calls = {"n": 0}

    def write_boom(args, now=None):
        write_calls["n"] += 1
        raise RuntimeError("合成的写后失败")

    write_srv._handlers = lambda: {"latent_append": write_boom}
    write_failed = write_srv.handle(
        {"jsonrpc": "2.0", "id": 127, "method": "tools/call",
         "params": {"name": "latent_append", "arguments": {"text": "合成"}}},
        now=now)["result"]
    assert write_failed["isError"] is True and write_failed["content"][0]["text"]
    assert write_calls["n"] == 1, "写工具失败只报错，不自动重放"
    #    参数非法（缺 query）同样走 isError，不是崩
    assert call("latent_search", {})["result"]["isError"] is True
    #    arguments 不是对象 → 协议错误
    bad = srv.handle({"jsonrpc": "2.0", "id": 13, "method": "tools/call",
                      "params": {"name": "latent_search", "arguments": "字符串"}})
    assert bad["error"]["code"] == E_INVALID_PARAMS

    # 6. latent_thread_close 真写进 store，且下一次 latent_session_start 能带回来（一条完整链路）
    ok = call("latent_thread_close", {"window": 7, "current_state": "花买好了，周末的事没定。",
                               "topics": ["阳台的花"], "open_loops": ["周末去哪还没定"],
                               "started_at": now - 3600})
    assert ok["result"]["isError"] is False and "第 7 个窗口" in ok["result"]["content"][0]["text"]
    assert srv.thread_store.latest().window == 7
    started = call("latent_session_start")["result"]["content"][0]["text"]
    assert started.startswith("【上次会话】") and "花买好了" in started, \
        "latent_thread_close 的历史快照该被下一次 latent_session_start 带回来"
    assert "周末去哪还没定" not in started, "旧 open_loops 不再冒充当前未解决集合"
    #    当下状态为空 → 业务校验拦下，走 isError（病灶迁移纪律穿透到协议层）
    assert call("latent_thread_close", {"window": 8, "current_state": "  "})["result"]["isError"] is True

    # 6b.【未解决兼容与严格复合场景】旧 payload 不截胡；严格只卡缺字段；
    #     参数错／清单坏都让正文必达，并给不同失败类型。
    def unresolved_call(server, name, arguments, mid=61):
        return server.handle({"jsonrpc": "2.0", "id": mid, "method": "tools/call",
                              "params": {"name": name, "arguments": arguments}}, now=now)["result"]
    def append_args(text, ops_marker=False):
        result = {"text": text, "current_state": "仍在处理。",
                  "indexEvidence": [{"type": "event", "quote": text}]}
        if ops_marker is not False:
            result["unresolvedOps"] = ops_marker
        return result
    with tempfile.TemporaryDirectory() as td_u:
        soft = MemoryServer(index=MemoryIndex().build(), thread_store=ThreadStore(),
                            corpus_dir=td_u)
        old = unresolved_call(soft, "latent_append", append_args("旧客户端正文仍能写。"))
        assert old["isError"] is False and "unresolvedStatus=not_reviewed" in old["content"][0]["text"]
        assert list((Path(td_u) / "timeline").glob("*.md")), "旧调用的正文必须必达"

    with tempfile.TemporaryDirectory() as td_u:
        strict = MemoryServer(index=MemoryIndex().build(), thread_store=ThreadStore(),
                              corpus_dir=td_u, require_unresolved_review=True)
        missing = unresolved_call(strict, "latent_append", append_args("缺字段该被严格模式拦下。"))
        assert missing["isError"] is True and not (Path(td_u) / "timeline").exists()
        opened = unresolved_call(strict, "latent_append", append_args(
            "住宿还没有确认。", [{"action": "open", "summary": "住宿还没有确认"}]))
        assert opened["isError"] is False and "unresolvedStatus=updated" in opened["content"][0]["text"]
        opening = unresolved_call(strict, "latent_session_start", {})["content"][0]["text"]
        assert opening.startswith("【当前未解决】") \
            and "【由你自己选择合适的时机提起】" in opening \
            and "住宿还没有确认" in opening
        (Path(td_u) / UNRESOLVED_FILENAME).write_text("# 未解决\n坏行\n", encoding="utf-8")
        damaged = unresolved_call(strict, "latent_append", append_args(
            "清单坏了正文也必须写。", [{"action": "none"}]))
        assert damaged["isError"] is False and "失败类型=store_unavailable" in damaged["content"][0]["text"]
        assert "清单坏了正文也必须写" in next((Path(td_u) / "timeline").glob("*.md")).read_text(encoding="utf-8")
        (Path(td_u) / UNRESOLVED_FILENAME).write_text(
            "# 未解决\n\n<!-- 一行一条；关闭时删除整行，不写已完成记录。 -->\n", encoding="utf-8")
        invalid = unresolved_call(strict, "latent_append", append_args(
            "错 ID 也不能吞正文。", [{"action": "close", "id": "U-0000000000000000"}]))
        assert invalid["isError"] is False and "失败类型=request_invalid" in invalid["content"][0]["text"]

    # 7. 未知 method 走协议错误；未知通知（无 id）静默忽略，不回野生错误
    assert srv.handle({"jsonrpc": "2.0", "id": 14, "method": "resources/list"}
                      )["error"]["code"] == E_METHOD_NOT_FOUND
    assert srv.handle({"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None

    # 8. stdio 传输往返：坏行跳过不崩，好行逐条回
    import io
    srv3 = _build_server(now)
    inp = io.StringIO('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n'
                      '这不是 json\n'
                      '\n'
                      '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
                      '{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n')
    out = io.StringIO()
    srv3.serve_stdio(stdin=inp, stdout=out)
    lines = [json.loads(x) for x in out.getvalue().splitlines() if x.strip()]
    assert [m["id"] for m in lines] == [1, 2], f"坏行该跳过、通知不回响应：{lines}"

    # 9.【变异靶心：stdio 必须按 UTF-8 收发】2026.07.31 真机实测出来的 bug——
    #    Windows 上 sys.stdin 按系统区域编码（简中 cp936）解码，中文 query 变乱码，
    #    分词匹配不上 → 分数全平 → 检索退化成"按加载顺序返回前几块"，不报错不崩，
    #    看起来像检索质量差，实际上根本没查。这里用真实 UTF-8 字节流走一遍全程
    assert _utf8_text_stream(io.BytesIO(b"")).encoding == "utf-8", "stdio 必须锁死 UTF-8"
    srv4 = _build_server(now)
    payload = ('{"jsonrpc":"2.0","id":1,"method":"tools/call","params":'
               '{"name":"latent_search","arguments":{"query":"薄荷"}}}\n')
    out4 = io.BytesIO()
    #    两个包装流都要留引用：被 GC 掉时 TextIOWrapper 会顺手关掉底层 BytesIO
    in_s = _utf8_text_stream(io.BytesIO(payload.encode("utf-8")))
    out_s = _utf8_text_stream(out4, write=True)
    srv4.serve_stdio(stdin=in_s, stdout=out_s)
    out_s.flush()
    got = json.loads(out4.getvalue().decode("utf-8"))
    assert got["result"]["isError"] is False and "薄荷" in got["result"]["content"][0]["text"], \
        f"中文 query 该原样穿过 stdio 并命中，实际 {got}"

    # 9.【变异靶心：写回当场可查 + 没落点明确拒写】latent_append 是记忆库自己
    #    生长的那半支笔（thread 是会话状态层，这是正文层）
    from pathlib import Path as _P
    call = lambda s, name, a, n: s.handle(
        {"jsonrpc": "2.0", "id": 77, "method": "tools/call",
         "params": {"name": name, "arguments": a}}, now=n)["result"]
    #    没配语料目录：明确 isError，不静默写进内存了事（内存态的"记住了"会随
    #    进程一起死，那是"失败得像成功"）
    r9 = call(srv, "latent_append",
              {"text": "x", "current_state": "y"}, now)
    assert r9["isError"] is True and "语料目录" in r9["content"][0]["text"]
    with tempfile.TemporaryDirectory() as td:
        fallback_root9 = _P(td) / "index"
        fallback_root9.mkdir()
        manual9 = fallback_root9 / "topic_旧主题_2026-06-01.md"
        manual9.write_text("已有人工摘要，不迁移不改写。\n", encoding="utf-8")
        prior_auto9 = fallback_root9 / "window_01_2027-01-15_item_07.md"
        prior_auto9.write_text("已有自动摘要，顺号不重排。\n", encoding="utf-8")
        existing_index9 = {p.name: p.read_bytes() for p in fallback_root9.iterdir()}
        srv9 = MemoryServer(index=MemoryIndex().build(), thread_store=ThreadStore(),
                            corpus_dir=td, weights_path=_P(td) / ".weights.json")
        #    schema 展平后两种组合仍由服务端守门：空参数必须明确失败，且不落文件。
        before_empty_append = {p.relative_to(td): p.read_bytes()
                               for p in _P(td).rglob("*") if p.is_file()}
        empty_append = call(srv9, "latent_append", {}, now)
        assert empty_append["isError"] is True and empty_append["content"][0]["text"], \
            "平面 schema 不等于放弃校验：空参数必须得到明确 isError"
        assert ({p.relative_to(td): p.read_bytes()
                 for p in _P(td).rglob("*") if p.is_file()} == before_empty_append), \
            "空参数被拒后不得新增或改动文件"
        #    缺当下状态 → isError（病灶迁移在写入口强制），且没有文件落盘
        before_missing_state = {p.relative_to(td): p.read_bytes()
                                for p in _P(td).rglob("*") if p.is_file()}
        bad = call(srv9, "latent_append", {"text": "她说了件事"}, now)
        assert bad["isError"] is True and "当下状态" in bad["content"][0]["text"]
        assert ({p.relative_to(td): p.read_bytes()
                 for p in _P(td).rglob("*") if p.is_file()} == before_missing_state), \
            "被拒的写回不该新增或改动文件"
        #    正常写回 → 落盘 + 本会话立刻可查（不重建索引就查不到）
        args9 = _append_args("约好周末去看鲸头鹳，她念叨了一个月。",
                             "约定成立，票还没买。")
        args9["window"] = 1
        ok9 = call(srv9, "latent_append", args9, now)
        assert ok9["isError"] is False and "第 1 个窗口" in ok9["content"][0]["text"]
        assert "兼容路径" in ok9["content"][0]["text"] and "--index-dir" in ok9["content"][0]["text"]
        fallback_files = list((_P(td) / "index").glob("*.md"))
        assert len(fallback_files) == 3, "未配 --index-dir 时应在 <corpus>/index/ 只新增一份"
        assert (fallback_root9 / "window_01_2027-01-15_item_08.md").is_file(), \
            "已有自动摘要要从最大顺号后新增，不重排"
        assert all((fallback_root9 / name).read_bytes() == content
                   for name, content in existing_index9.items()), \
            "兼容落点不得迁移、覆盖或重排已有 corpus/index/ 文件"
        hit = call(srv9, "latent_search", {"query": "鲸头鹳"}, now)
        assert hit["isError"] is False and "约定成立" in hit["content"][0]["text"], \
            "写回之后当场就要能查到——不然模型刚说'记下了'转头就'没有记录'"
        before_bad_index = {p.relative_to(fallback_root9): p.read_bytes()
                            for p in fallback_root9.rglob("*") if p.is_file()}
        bad_format = _append_args("她说今天想早点回家。", "还没决定几点走。")
        bad_format["indexSummaries"][0]["summary"] = "只有一行"
        format_deferred = call(srv9, "latent_append", bad_format, now)
        after_bad_index = {p.relative_to(fallback_root9): p.read_bytes()
                           for p in fallback_root9.rglob("*") if p.is_file()}
        assert format_deferred["isError"] is False and "indexStatus=pending" in format_deferred["content"][0]["text"], \
            "格式失败时必须保留正文，并明确没有写入索引层"
        assert after_bad_index == before_bad_index, "格式失败不得把未验证摘要写进索引层"
        assert call(srv9, "latent_search", {"query": "早点回家"}, now)["isError"] is False, \
            "摘要格式失败后，原始正文仍须当场可检索"
        bad_evidence = _append_args("她说今天很难过。", "现在已经缓和。")
        bad_evidence["indexSummaries"][0]["evidenceTerms"].append("安全感")
        deferred_evidence = call(srv9, "latent_append", bad_evidence, now)
        assert deferred_evidence["isError"] is False and "越界词：安全感" in deferred_evidence["content"][0]["text"], \
            "证据越界时必须拒绝索引摘要而不丢正文"
        no_summary = call(srv9, "latent_append",
                          {"text": "她说下周要去复查。", "current_state": "日期还没定。"}, now)
        assert no_summary["isError"] is False and "未提供 indexEvidence" in no_summary["content"][0]["text"] \
            and "indexStatus=pending" in no_summary["content"][0]["text"], \
            "未提供索引证据时，正文写回必须成功且说明降级原因"
        pending_id = re.search(r"recordId=([0-9a-f]{16})", no_summary["content"][0]["text"])
        assert pending_id, "pending 回执必须给稳定 recordId"
        timeline_before_repair = {p.relative_to(td): p.read_bytes()
                                  for p in (_P(td) / "timeline").rglob("*") if p.is_file()}
        index_before_missing_evidence = {p.relative_to(td): p.read_bytes()
                                         for p in fallback_root9.rglob("*") if p.is_file()}
        missing_evidence = call(srv9, "latent_append", {"recordId": pending_id.group(1)}, now)
        assert missing_evidence["isError"] is True \
            and "indexEvidence 必须是非空数组" in missing_evidence["content"][0]["text"], \
            "只传 recordId 必须明确要求补 indexEvidence"
        assert ({p.relative_to(td): p.read_bytes()
                 for p in fallback_root9.rglob("*") if p.is_file()} == index_before_missing_evidence), \
            "缺 indexEvidence 的补索引请求不得写入文件"
        repair = call(srv9, "latent_append", {
            "recordId": pending_id.group(1),
            "indexEvidence": [
                {"type": "event", "quote": "她说下周要去复查"},
                {"type": "state", "quote": "日期还没定"},
            ],
        }, now)
        timeline_after_repair = {p.relative_to(td): p.read_bytes()
                                 for p in (_P(td) / "timeline").rglob("*") if p.is_file()}
        assert repair["isError"] is False and "indexStatus=indexed" in repair["content"][0]["text"]
        assert timeline_after_repair == timeline_before_repair, \
            "按 recordId 补索引不得重复或改写正文"
        repaired_index = list(fallback_root9.glob(f"*_record_{pending_id.group(1)}_item_*.md"))
        assert repaired_index, \
            "补索引必须留下可由 recordId 识别的索引文件"
        index_before_repeat = {p.name: p.read_bytes() for p in repaired_index}
        repeated_repair = call(srv9, "latent_append", {
            "recordId": pending_id.group(1),
            "indexEvidence": [{"type": "event", "quote": "她说下周要去复查"}],
        }, now)
        index_after_repeat = {p.name: p.read_bytes() for p in
                              fallback_root9.glob(f"*_record_{pending_id.group(1)}_item_*.md")}
        assert repeated_repair["isError"] is False and "已有索引" in repeated_repair["content"][0]["text"]
        assert index_after_repeat == index_before_repeat, "重复补索引必须幂等，不能追加第二份"

    # 9w.【--write-dir 真接线：正文搬家、检索照读、清理跟着搬】
    #     判据（先写下来再数）：配了 write_dir 之后 ① <corpus>/timeline 逐字节零变化，
    #     ② 正文只出现在 write_dir 下且窗口号仍按整个语料续排，③ 同一条 latent_search
    #     查得回来（落点在 --corpus 之内，检索范围不变），④ latent_cleanup preview 认得
    #     出它。采集条件：stdlib only、无 embedding、固定 now、临时目录。
    #     变异：删掉 MemoryServer 对 plan_append_record 的 write_dir 透传 → ①② 转红；
    #     把 _tool_memory_cleanup 的 timeline_root 改回写死 <corpus>/timeline → ④ 转红。
    with tempfile.TemporaryDirectory() as td:
        corpusw = _P(td) / "corpus"
        notebook = corpusw / "vps" / "notebook" / "timeline"
        indexw = corpusw / "vps" / "notebook" / "index"
        host_timeline = corpusw / "timeline"
        host_timeline.mkdir(parents=True)
        (host_timeline / "window_01_2026-06-17.md").write_text(
            "# 第1个窗口 · 2026-06-17\n\n## 2026-06-17 记\n"
            "宿主客户端自动记的那一档。\n当下状态：还在记。\n", encoding="utf-8")
        notebook.mkdir(parents=True)
        indexw.mkdir(parents=True)
        source_dirsw, loaderw = make_corpus_loader(corpusw, indexw)
        srvw = MemoryServer(index=loaderw(), thread_store=ThreadStore(),
                            corpus_dir=corpusw, index_dir=indexw, write_dir=notebook,
                            source_dirs=source_dirsw, loader=loaderw)
        host_before = {p.name: p.read_bytes() for p in host_timeline.rglob("*") if p.is_file()}
        okw = call(srvw, "latent_append",
                   _append_args("她把电子琴修好了，说周末弹给我听。", "约定成立，还没弹。"),
                   now)
        assert okw["isError"] is False, f"配了 write_dir 的正常写回不该失败：{okw}"
        assert {p.name: p.read_bytes() for p in host_timeline.rglob("*") if p.is_file()} \
            == host_before, "配了 write_dir 之后，正文一个字节都不该再落进 <corpus>/timeline"
        written = sorted(notebook.glob("*.md"))
        assert len(written) == 1 and written[0].name.startswith("window_02_"), \
            f"正文该只落在 write_dir 下、窗口号按整个语料续排：{[p.name for p in written]}"
        hitw = call(srvw, "latent_search", {"query": "电子琴"}, now)
        assert hitw["isError"] is False and "电子琴" in hitw["content"][0]["text"], \
            f"搬走的正文仍在 --corpus 之内，检索必须照读得到：{hitw}"
        record_idw = re.search(r"recordId=([0-9a-f]{16})", okw["content"][0]["text"])
        assert record_idw, f"回执里要有 recordId：{okw['content'][0]['text']}"
        previeww = call(srvw, "latent_cleanup",
                        {"recordId": record_idw.group(1), "action": "preview"}, now)
        assert previeww["isError"] is False, \
            f"清理根没跟着 write_dir 搬时这里会说“不在 timeline 目录”：{previeww}"

    # 9a.【latent_append 预检与可修复报错】判据与采集条件：Windows 11、Python
    #     3.12.10、main@29a1b094 起分支、stdlib only。通过＝预检复用真写计划，
    #     timeline/index/未解决 sidecar/内存索引/written_paths 零变化；参数错误同时给
    #     写错与写对；把预检误接 commit 或 unresolved apply 时本段立即红。
    with tempfile.TemporaryDirectory() as td:
        root9a = _P(td)
        corpus9a, index9a = root9a / "corpus", root9a / "index"
        corpus9a.mkdir()
        index9a.mkdir()
        source_dirs9a, loader9a = make_corpus_loader(corpus9a, index9a)
        s9a = MemoryServer(
            index=loader9a(), thread_store=ThreadStore(), corpus_dir=corpus9a,
            index_dir=index9a, source_dirs=source_dirs9a, loader=loader9a)

        def snapshot9a():
            return {p.relative_to(root9a): p.read_bytes()
                    for p in root9a.rglob("*") if p.is_file()}

        before_files9a = snapshot9a()
        before_chunks9a = list(s9a.index.chunks)
        before_meta9a = [dict(row) for row in s9a.index.meta]
        before_written9a = set(s9a.written_paths)
        original_commit9a = globals()["commit_memory_files"]
        original_apply9a = s9a.unresolved_store.apply

        def forbidden_commit9a(*_args, **_kwargs):
            raise AssertionError("预检误调用 commit_memory_files")

        def forbidden_apply9a(*_args, **_kwargs):
            raise AssertionError("预检误调用 UnresolvedStore.apply")

        globals()["commit_memory_files"] = forbidden_commit9a
        s9a.unresolved_store.apply = forbidden_apply9a
        indexed_args9a = {
            "mode": "preflight",
            "text": "她说下周要去复查。",
            "current_state": "日期还没定。",
            "indexEvidence": [
                {"type": "event", "quote": "她说下周要去复查"},
                {"type": "state", "quote": "日期还没定"},
            ],
            "unresolvedOps": [{"action": "none"}],
        }
        try:
            ready9a = call(s9a, "latent_append", indexed_args9a, now)
        finally:
            globals()["commit_memory_files"] = original_commit9a
            s9a.unresolved_store.apply = original_apply9a
        ready_text9a = ready9a["content"][0]["text"]
        assert ready9a["isError"] is False and "preflightStatus=ready" in ready_text9a \
            and "indexStatus=indexed" in ready_text9a and "本次零写入" in ready_text9a
        ready_id9a = re.search(r"recordId=([0-9a-f]{16})", ready_text9a).group(1)
        assert snapshot9a() == before_files9a \
            and s9a.index.chunks == before_chunks9a and s9a.index.meta == before_meta9a \
            and s9a.written_paths == before_written9a, \
            "预检必须连临时文件、未解决清单、内存索引与 written_paths 都不改"

        write_args9a = dict(indexed_args9a)
        write_args9a.pop("mode")
        written9a = call(s9a, "latent_append", write_args9a, now)
        assert written9a["isError"] is False and f"recordId={ready_id9a}" in written9a["content"][0]["text"], \
            "同参数的预检与真写必须共用计划，预计 recordId 不能漂"

        pending_args9a = {
            "mode": "preflight", "text": "她改约到星期五。",
            "current_state": "对方还没回复。", "unresolvedOps": [{"action": "none"}],
        }
        before_pending_preflight9a = snapshot9a()
        pending_preview9a = call(s9a, "latent_append", pending_args9a, now + 1)
        assert pending_preview9a["isError"] is False \
            and "indexStatus=pending" in pending_preview9a["content"][0]["text"] \
            and "补索引" in pending_preview9a["content"][0]["text"]
        assert snapshot9a() == before_pending_preflight9a, "pending 预检也必须零写入"
        pending_write_args9a = dict(pending_args9a)
        pending_write_args9a.pop("mode")
        pending_written9a = call(s9a, "latent_append", pending_write_args9a, now + 1)
        pending_id9a = re.search(
            r"recordId=([0-9a-f]{16})", pending_written9a["content"][0]["text"]).group(1)

        repair_args9a = {
            "mode": "preflight", "recordId": pending_id9a,
            "indexEvidence": [{"type": "event", "quote": "她改约到星期五"}],
        }
        before_repair_preflight9a = snapshot9a()
        repair_preview9a = call(s9a, "latent_append", repair_args9a, now + 1)
        assert repair_preview9a["isError"] is False \
            and "补索引" in repair_preview9a["content"][0]["text"] \
            and "preflightStatus=ready" in repair_preview9a["content"][0]["text"]
        assert snapshot9a() == before_repair_preflight9a, "补索引预检不得写 index"
        unknown_preview9a = call(s9a, "latent_append", {
            "mode": "preflight", "recordId": "0000000000000000",
            "indexEvidence": [{"type": "event", "quote": "不存在"}]}, now + 1)
        assert unknown_preview9a["isError"] is True \
            and all(label in unknown_preview9a["content"][0]["text"]
                    for label in ("没有找到", "写错：", "写对："))
        repair_write_args9a = dict(repair_args9a)
        repair_write_args9a.pop("mode")
        assert call(s9a, "latent_append", repair_write_args9a, now + 1)["isError"] is False
        indexed_preview9a = call(s9a, "latent_append", repair_args9a, now + 1)
        assert indexed_preview9a["isError"] is False \
            and "已有索引" in indexed_preview9a["content"][0]["text"] \
            and "无需重复" in indexed_preview9a["content"][0]["text"]

        bad_calls9a = [
            {"mode": "preflight", "text": "缺状态"},
            {"mode": "preflight", "text": "她说下周要去复查。",
             "current_state": "日期还没定。",
             "indexEvidence": [{"type": "event", "quote": "她计划下周复查"}]},
            {"mode": "preflight", "text": "只有一行", "current_state": "仍在处理",
             "indexSummaries": [{"summary": "只有一行", "evidenceTerms": ["只有一行"]}]},
            {"mode": "preflight", "text": "原文", "current_state": "有效",
             "indexEvidence": [{"type": "event", "quote": "原文"}],
             "indexSummaries": [{"summary": "旧摘要", "evidenceTerms": ["原文"]}]},
        ]
        before_bad_calls9a = snapshot9a()
        for bad_args9a in bad_calls9a:
            bad_result9a = call(s9a, "latent_append", bad_args9a, now + 2)
            bad_text9a = bad_result9a["content"][0]["text"]
            assert bad_result9a["isError"] is True \
                and "写错：" in bad_text9a and "写对：" in bad_text9a, bad_text9a
        strict9a = MemoryServer(
            index=loader9a(), thread_store=ThreadStore(), corpus_dir=corpus9a,
            index_dir=index9a, source_dirs=source_dirs9a, loader=loader9a,
            require_unresolved_review=True)
        strict_bad9a = call(strict9a, "latent_append", {
            "mode": "preflight", "text": "严格模式", "current_state": "待复核"}, now + 2)
        assert strict_bad9a["isError"] is True \
            and all(label in strict_bad9a["content"][0]["text"]
                    for label in ("unresolvedOps", "写错：", "写对："))
        assert snapshot9a() == before_bad_calls9a, "所有参数错误都必须在零写入状态返回"

    # 9b.【事实变迁链】判据先写：A→B→C 后，默认精确查询只出 current C；带“以前／
    #     变迁”的查询按登记时间返回 A、B、C，且旧 index 摘要不能从默认检索漏出；重启后
    #     双向链接仍在。correct 反例另写一条从未真实过的外貌，仍进 retractions、任何历史
    #     查询都不返回。采集条件：Windows 11、CPython 3.12、stdlib、零依赖检索、临时语料。
    with tempfile.TemporaryDirectory() as td:
        corpus9s = _P(td) / "corpus"
        index9s = _P(td) / "index"
        corpus9s.mkdir()
        index9s.mkdir()
        source_dirs9s, loader9s = make_corpus_loader(corpus9s, index9s)
        supersessions9s = corpus9s / ".supersessions.json"
        retractions9s = corpus9s / ".retractions.json"
        mk9s = lambda: MemoryServer(
            index=loader9s(), thread_store=ThreadStore(), corpus_dir=corpus9s,
            index_dir=index9s, source_dirs=source_dirs9s, loader=loader9s,
            supersessions_path=supersessions9s, retractions_path=retractions9s)
        s9s = mk9s()
        def fact_args(text, state):
            return {"text": text, "current_state": state, "indexEvidence": [
                {"type": "event", "quote": text}, {"type": "state", "quote": state}]}
        old9s = call(s9s, "latent_append",
                     fact_args("她的居住地是云港东湾。", "当前住在云港东湾。"), now)
        old_id9s = re.search(r"recordId=([0-9a-f]{16})", old9s["content"][0]["text"]).group(1)
        before_preflight9s = {p.relative_to(td): p.read_bytes()
                              for p in _P(td).rglob("*") if p.is_file()}
        preview9s = call(s9s, "latent_supersede", {
            "mode": "preflight", "supersedes": old_id9s,
            **fact_args("她的居住地现在是临川南坡。", "当前住在临川南坡。")}, now + 10)
        assert preview9s["isError"] is False and "本次零写入" in preview9s["content"][0]["text"]
        assert before_preflight9s == {p.relative_to(td): p.read_bytes()
                                      for p in _P(td).rglob("*") if p.is_file()}, \
            "supersede 预检不得写正文、索引或账本"
        middle9s = call(s9s, "latent_supersede", {
            "supersedes": old_id9s,
            **fact_args("她的居住地现在是临川南坡。", "当前住在临川南坡。")}, now + 10)
        middle_id9s = re.search(r"recordId=([0-9a-f]{16})", middle9s["content"][0]["text"]).group(1)
        newest9s = call(s9s, "latent_supersede", {
            "supersedes": middle_id9s,
            **fact_args("她的居住地现在是白石北岸。", "当前住在白石北岸。")}, now + 20)
        newest_id9s = re.search(r"recordId=([0-9a-f]{16})", newest9s["content"][0]["text"]).group(1)
        ledger9s = json.loads(supersessions9s.read_text(encoding="utf-8"))["records"]
        assert ledger9s[old_id9s]["superseded_by"] == middle_id9s \
            and ledger9s[middle_id9s]["supersedes"] == old_id9s \
            and ledger9s[middle_id9s]["superseded_by"] == newest_id9s \
            and ledger9s[newest_id9s]["supersedes"] == middle_id9s, \
            "A→B→C 必须逐段保存 supersedes／superseded_by 双向链接"
        current9s = call(s9s, "latent_search", {"query": "白石北岸", "topN": 5}, now + 21)
        current_text9s = current9s["content"][0]["text"]
        assert "白石北岸" in current_text9s and "她的居住地是云港东湾" not in current_text9s \
            and "她的居住地现在是临川南坡" not in current_text9s \
            and "status=superseded" not in current_text9s \
            and set(re.findall(r"recordId=([0-9a-f]{16})", current_text9s)) == {newest_id9s}, \
            "默认检索只能返回 current，新旧 timeline 与旧 index 摘要都必须隐藏"
        history9s = call(s9s, "latent_search", {"query": "她的居住地以前从云港怎么变迁", "topN": 2}, now + 22)
        history_text9s = history9s["content"][0]["text"]
        assert all(place in history_text9s for place in ("云港东湾", "临川南坡", "白石北岸")), \
            f"历史意图没有补齐三段：{history_text9s}"
        positions9s = [history_text9s.index(place) for place in ("云港东湾", "临川南坡", "白石北岸")]
        assert positions9s == sorted(positions9s) and history_text9s.count("recordId=") >= 3 \
            and "status=superseded" in history_text9s \
            and f"superseded_by={middle_id9s}" in history_text9s \
            and f"supersedes={middle_id9s}" in history_text9s, \
            "历史意图必须突破 topN 补齐整链，按登记时间正序并展示双向关系"
        same_field9s = call(s9s, "latent_search", {"query": "云港东湾临川南坡", "topN": 2}, now + 23)
        same_field_text9s = same_field9s["content"][0]["text"]
        assert all(place in same_field_text9s
                   for place in ("云港东湾", "临川南坡", "白石北岸")) \
            and same_field_text9s.count("recordId=") >= 3, \
            f"无历史意图词时，同一显式链有多个节点命中也必须突破 topN 展开整链：{same_field_text9s}"
        # issue #58：明确问“现在／当前”且无历史词，同链多节点词面命中也只给 current
        for q9s in ("云港东湾临川南坡白石北岸现在", "她现在住在云港东湾还是临川南坡还是白石北岸"):
            cur_q9s = call(s9s, "latent_search", {"query": q9s, "topN": 5}, now + 24)["content"][0]["text"]
            assert set(re.findall(r"recordId=([0-9a-f]{16})", cur_q9s)) == {newest_id9s} \
                and "status=superseded" not in cur_q9s, \
                f"明确问“现在”时只许返回 current 节点：{cur_q9s}"
        both9s = call(s9s, "latent_search", {"query": "她现在住白石北岸，以前住云港东湾还是临川南坡", "topN": 2},
                      now + 25)["content"][0]["text"]
        assert all(place in both9s for place in ("云港东湾", "临川南坡", "白石北岸")), \
            f"同句带历史词时历史意图优先、仍要展开整链：{both9s}"
        restarted9s = mk9s()
        assert restarted9s.index.chain_record_ids(middle_id9s) == [old_id9s, middle_id9s, newest_id9s], \
            "重启后必须从 .supersessions.json 恢复完整链"
        recent_ids9s = {r["meta"].get("record_id") for r in restarted9s.index.recall_recent(topN=20)}
        assert newest_id9s in recent_ids9s and old_id9s not in recent_ids9s \
            and middle_id9s not in recent_ids9s, \
            "自动会话召回也必须默认硬过滤 superseded，只注入 current"
        false9s = call(restarted9s, "latent_append", {
            "text": "她的眼睛是绿色。", "current_state": "该外貌记录等待核对。"}, now + 30)
        assert false9s["isError"] is False
        corrected9s = call(restarted9s, "latent_correct", {
            "quote": "她的眼睛是绿色", "reason": "从未真实过，实际是棕色",
            "correction": "她的眼睛是棕色。", "current_state": "外貌事实已纠正。"}, now + 31)
        assert corrected9s["isError"] is False and retractions9s.exists(), \
            "纯纠错仍必须走既有 retractions 路径"
        wrong_history9s = call(restarted9s, "latent_search",
                               {"query": "她以前的绿色眼睛", "topN": 5}, now + 32)
        assert wrong_history9s["isError"] is True or "眼睛是绿色" not in wrong_history9s["content"][0]["text"], \
            "correct 撤回的从未真实记录即使带历史意图也不得返回"

    # 9c.【工具级精准清理】判据与采集条件：stdlib 服务端、临时双层语料，先用当前
    #     latent_append 在同一窗口写两条（目标有 recordId 关联索引、相邻记录保留），
    #     再覆盖 preview 零写入、旧令牌失效、未解决引用阻断、sidecar 去键、隔离备份
    #     不回灌，以及无索引 pending 记录也能按 ID 精确清理。通过＝每条断言均成立。
    with tempfile.TemporaryDirectory() as td:
        corpus9b = _P(td) / "corpus"
        index9b = _P(td) / "index"
        corpus9b.mkdir()
        index9b.mkdir()
        source_dirs9b, loader9b = make_corpus_loader(corpus9b, index9b)
        weights9b = corpus9b / ".weights.json"
        retractions9b = corpus9b / ".retractions.json"
        entities9b = corpus9b / ".entities.json"
        s9b = MemoryServer(
            index=loader9b(), thread_store=ThreadStore(), corpus_dir=corpus9b,
            index_dir=index9b, source_dirs=source_dirs9b, loader=loader9b,
            weights_path=weights9b, retractions_path=retractions9b,
            entities_path=entities9b)
        first9b = call(s9b, "latent_append", {
            "text": "误写：把蓝色雨伞记成了绿色雨伞。", "current_state": "刚写入，等待核对。",
            "indexEvidence": [
                {"type": "event", "quote": "把蓝色雨伞记成了绿色雨伞"},
                {"type": "state", "quote": "刚写入，等待核对"},
            ]}, now)
        second9b = call(s9b, "latent_append", {
            "text": "相邻正确记录：门票放在书桌抽屉。", "current_state": "仍然有效。",
            "indexEvidence": [
                {"type": "event", "quote": "门票放在书桌抽屉"},
                {"type": "state", "quote": "仍然有效"},
            ]}, now + 1)
        rid9b = re.search(r"recordId=([0-9a-f]{16})", first9b["content"][0]["text"]).group(1)
        keep9b = re.search(r"recordId=([0-9a-f]{16})", second9b["content"][0]["text"]).group(1)
        target_path9b = next((corpus9b / "timeline").glob("*.md"))
        target_section9b = _record_section_plan(target_path9b, rid9b)
        target_hash9b = next(iter(target_section9b["hashes"]))
        weights9b.write_text(json.dumps({target_hash9b: 2.5}, ensure_ascii=False), encoding="utf-8")
        retractions9b.write_text(json.dumps({target_hash9b: {"reason": "测试"}}, ensure_ascii=False),
                                 encoding="utf-8")
        entities9b.write_text(json.dumps({target_hash9b: ["雨伞"]}, ensure_ascii=False),
                              encoding="utf-8")

        before_preview9b = {p.relative_to(td): p.read_bytes()
                            for p in _P(td).rglob("*") if p.is_file()}
        preview9b = call(s9b, "latent_cleanup", {"action": "preview", "recordId": rid9b}, now)
        after_preview9b = {p.relative_to(td): p.read_bytes()
                           for p in _P(td).rglob("*") if p.is_file()}
        assert preview9b["isError"] is False and "绿色雨伞" in preview9b["content"][0]["text"]
        assert before_preview9b == after_preview9b, "preview 必须纯读，连隔离目录都不能提前创建"
        token9b = re.search(r"确认令牌：(DELETE-[0-9a-f]{16}-[0-9a-f]{16})",
                            preview9b["content"][0]["text"]).group(1)
        wrong_token9b = call(s9b, "latent_cleanup", {
            "action": "delete", "recordId": rid9b, "confirmation": "DELETE-wrong",
            "reason": "清理误写"}, now)
        unknown9b = call(s9b, "latent_cleanup", {
            "action": "preview", "recordId": "0000000000000000"}, now)
        assert wrong_token9b["isError"] is True and "confirmation 不匹配" in wrong_token9b["content"][0]["text"] \
            and unknown9b["isError"] is True and "没有找到" in unknown9b["content"][0]["text"], \
            "错误确认令牌与未知 recordId 都必须明确失败"
        assert not (corpus9b / ".cleanup-trash").exists(), \
            "确认失败不得提前创建隔离目录或改动活动文件"
        no_reason9b = call(s9b, "latent_cleanup", {
            "action": "delete", "recordId": rid9b, "confirmation": token9b}, now)
        assert no_reason9b["isError"] is True and "reason 必填" in no_reason9b["content"][0]["text"]

        # 外部手工改动发生在 preview 与 delete 之间：即使改的只是文件尾，旧令牌也失效。
        timeline_before_touch9b = target_path9b.read_bytes()
        target_path9b.write_bytes(timeline_before_touch9b + b"\n")
        stale9b = call(s9b, "latent_cleanup", {
            "action": "delete", "recordId": rid9b, "confirmation": token9b,
            "reason": "清理误写"}, now)
        assert stale9b["isError"] is True and "重新 preview" in stale9b["content"][0]["text"], \
            "preview 后文件变化必须令旧 confirmation 失效"
        target_path9b.write_bytes(timeline_before_touch9b)

        _, opened9b = s9b.unresolved_store.apply(
            [{"action": "open", "summary": "先确认雨伞颜色"}],
            f"timeline/{target_path9b.name}#record={rid9b}")
        blocked_preview9b = call(s9b, "latent_cleanup",
                                 {"action": "preview", "recordId": rid9b}, now)
        blocked_token9b = re.search(r"确认令牌：(DELETE-[0-9a-f]{16}-[0-9a-f]{16})",
                                    blocked_preview9b["content"][0]["text"]).group(1)
        blocked9b = call(s9b, "latent_cleanup", {
            "action": "delete", "recordId": rid9b, "confirmation": blocked_token9b,
            "reason": "清理误写"}, now)
        assert blocked9b["isError"] is True and opened9b[0] in blocked9b["content"][0]["text"], \
            "未解决事项仍引用 recordId 时必须点名阻断，不能自动关单"
        s9b.unresolved_store.apply([{"action": "close", "id": opened9b[0]}], "manual")
        ready9b = call(s9b, "latent_cleanup", {"action": "preview", "recordId": rid9b}, now)
        ready_token9b = re.search(r"确认令牌：(DELETE-[0-9a-f]{16}-[0-9a-f]{16})",
                                  ready9b["content"][0]["text"]).group(1)
        deleted9b = call(s9b, "latent_cleanup", {
            "action": "delete", "recordId": rid9b, "confirmation": ready_token9b,
            "reason": "颜色属于误写"}, now)
        assert deleted9b["isError"] is False, deleted9b
        active_text9b = target_path9b.read_text(encoding="utf-8")
        assert "绿色雨伞" not in active_text9b and "门票放在书桌抽屉" in active_text9b, \
            "只移除目标 H2 记录节，相邻记录必须逐字保留"
        assert not list(index9b.glob(f"*_record_{rid9b}_item_*.md")) \
            and list(index9b.glob(f"*_record_{keep9b}_item_*.md")), \
            "只移除目标 recordId 的关联索引"
        for sidecar9b in (weights9b, retractions9b, entities9b):
            assert target_hash9b not in json.loads(sidecar9b.read_text(encoding="utf-8")), \
                f"{sidecar9b.name} 必须同步去掉被清记录的内容哈希"
        trash9b = corpus9b / ".cleanup-trash"
        backup_dirs9b = [p for p in trash9b.iterdir() if p.is_dir()]
        assert len(backup_dirs9b) == 1 and (backup_dirs9b[0] / "manifest.json").is_file()
        assert list(backup_dirs9b[0].glob("*.bak")) and not list(backup_dirs9b[0].glob("*.md")), \
            "隔离副本必须可恢复，但扩展名不能被 Markdown 语料扫描器重新载入"
        reloaded9b = load_corpus(source_dirs9b)
        assert all("绿色雨伞" not in chunk for chunk in reloaded9b.chunks) \
            and any("门票放在书桌抽屉" in chunk for chunk in reloaded9b.chunks), \
            "重载后误写不能从隔离备份回灌，相邻正确记录仍可检索"

        # 同一窗口先删靠前记录后，后续记录会从第二节变成首节、继承 H1 前导文本；
        # 旧 recordId 仍必须能定位到它，不能只剩检索可见、cleanup 却失效。
        keep_preview9b = call(s9b, "latent_cleanup", {"action": "preview", "recordId": keep9b}, now + 1)
        assert keep_preview9b["isError"] is False and "门票放在书桌抽屉" in keep_preview9b["content"][0]["text"], \
            "先删同窗口前一条后，后续记录的旧 recordId 仍必须能 preview"
        keep_token9b = re.search(r"确认令牌：(DELETE-[0-9a-f]{16}-[0-9a-f]{16})",
                                 keep_preview9b["content"][0]["text"]).group(1)
        keep_deleted9b = call(s9b, "latent_cleanup", {
            "action": "delete", "recordId": keep9b, "confirmation": keep_token9b,
            "reason": "相邻记录也需清理"}, now + 1)
        assert keep_deleted9b["isError"] is False and not target_path9b.exists(), \
            "后续记录按旧 recordId 清理后，空窗口文件应一并移除"

        pending9b = call(s9b, "latent_append", {
            "text": "另一条误写：会议被记到了星期二。", "current_state": "等待清理。"}, now + 2)
        pending_rid9b = re.search(r"recordId=([0-9a-f]{16})", pending9b["content"][0]["text"]).group(1)
        assert "indexStatus=pending" in pending9b["content"][0]["text"] \
            and not list(index9b.glob(f"*_record_{pending_rid9b}_item_*.md"))
        pending_preview9b = call(s9b, "latent_cleanup", {
            "action": "preview", "recordId": pending_rid9b}, now + 2)
        pending_token9b = re.search(r"确认令牌：(DELETE-[0-9a-f]{16}-[0-9a-f]{16})",
                                    pending_preview9b["content"][0]["text"]).group(1)
        pending_delete9b = call(s9b, "latent_cleanup", {
            "action": "delete", "recordId": pending_rid9b, "confirmation": pending_token9b,
            "reason": "星期写错"}, now + 2)
        assert pending_delete9b["isError"] is False and "关联索引 0 个" in pending_delete9b["content"][0]["text"], \
            "没有索引的 pending 正文也必须能按稳定 recordId 清理"

    with tempfile.TemporaryDirectory() as td:
        rollback_a9b, rollback_b9b = _P(td) / "a.md", _P(td) / "b.md"
        rollback_a9b.write_bytes(b"A-before")
        rollback_b9b.write_bytes(b"B-before")
        try:
            commit_cleanup_changes({rollback_a9b: None, rollback_b9b: None}, fail_after=1)
            assert False, "故障注入必须触发"
        except OSError:
            pass
        assert rollback_a9b.read_bytes() == b"A-before" \
            and rollback_b9b.read_bytes() == b"B-before", \
            "多目标清理中途失败必须恢复全部调用前字节"

    # 10.【变异靶心：用进撑过重启】权重持久化接线——同一份语料+权重文件，
    #     新起一个 server（模拟客户端重启 stdio 进程），命中过的块权重仍在
    with tempfile.TemporaryDirectory() as td:
        wp = _P(td) / ".weights.json"
        mk = lambda: MemoryServer(index=_build_server(now).index,
                                  thread_store=ThreadStore(),
                                  corpus_dir=td, weights_path=wp)
        s_a = mk()
        call(s_a, "latent_search", {"query": "薄荷"}, now)     # 命中 → 权重落盘
        s_b = mk()                                             # "重启"
        i = next(i for i, c in enumerate(s_b.index.chunks) if "薄荷" in c)
        assert s_b.index.weights[i] > 1.0, \
            "重启后命中过的块权重该还在——不落盘的话用进废退在生产形态下等于没有"

    # 11.【可靠命中门槛】零信号 query → isError + 明确"没有可靠命中"，且文案要
    #     解锁如实回答（instructions 堵的是"没查就说没记录"，查过之后的"没有"
    #     是诚实——两句话必须能共存，不然模型会在两条指令之间僵住）
    miss = call(_build_server(now), "latent_search", {"query": "量子对撞机的运行日志"}, now)
    assert miss["isError"] is True and "没有可靠命中" in miss["content"][0]["text"]
    assert "如实" in miss["content"][0]["text"], "没找到时要明确解锁'如实说没有'"

    # 12.【错误记忆治理闭环：撤回→更正→重启仍生效】
    with tempfile.TemporaryDirectory() as td:
        rp = _P(td) / ".retractions.json"
        mk12 = lambda extra: MemoryServer(
            index=extra, thread_store=ThreadStore(),
            corpus_dir=td, weights_path=_P(td) / ".weights.json",
            retractions_path=rp)
        s12 = mk12(_build_server(now).index)
        #    写 correction 但缺当下状态 → 拒（病灶迁移，更正也不豁免）
        bad12 = call(s12, "latent_correct",
                     {"quote": "保险丝熔断", "reason": "x", "correction": "y"}, now)
        assert bad12["isError"] is True and "当下状态" in bad12["content"][0]["text"]
        #    quote 定位不到 → 明确报错，不猜
        miss12 = call(s12, "latent_correct", {"quote": "烤箱", "reason": "x"}, now)
        assert miss12["isError"] is True
        #    正常更正：撤回旧记录 + 写入更正 → 旧的查不到、新的当场可查
        ok12 = call(s12, "latent_correct",
                    {"quote": "保险丝熔断", "reason": "维修方案已过时",
                     "correction": "咖啡机上月整机换新了，旧机的维修记录不再适用。",
                     "current_state": "新机运行正常。"}, now)
        assert ok12["isError"] is False and "已撤回" in ok12["content"][0]["text"]
        #    【撤回粒度提醒·0 命中 = 文本不变 + 变异靶心（坑 1）】薄荷块与咖啡机块
        #    不共享任何区分性词面 → 没有别的块与它共享词面，提示一个字都不该冒出来。
        #    ⚠ 变异：把 same_claim_survivors 里的 exclude 去掉，更正块正文含"咖啡机"
        #    会命中自己 → 提示恒真 → 这条断言转红。这就是"恒真的提示等于没提示"。
        assert "共享词面" not in ok12["content"][0]["text"], \
            "无其它块共享词面时不该有提醒（变异靶心：去掉 exclude 更正块自命中→此条转红）"
        after = call(s12, "latent_search", {"query": "咖啡机"}, now)
        assert after["isError"] is False
        assert "保险丝熔断" not in after["content"][0]["text"] and \
               "整机换新" in after["content"][0]["text"], "旧的退出检索、更正当场可查"
        #    【变异靶心：撤回落盘】"重启"（语料从盘上重读 + 账本重载）后撤回仍生效
        s12b = mk12(load_corpus(td))     # 更正记录在盘上；合成旧块不在盘上没关系
        assert s12b.index.retraction_log, "重启后撤回账本该从盘上回来"
        assert json.loads(rp.read_text(encoding="utf-8")), "账本文件要真在盘上（可追溯）"

    # 12d.【撤回粒度提醒·命中多块：撤回是块级、事实是跨块的】旧名散在 3 块，用户只
    #      逐字摘了其中一块 → 撤回成功后，返回文本要点出"库里还有 N 块与它共享词面"。
    #      采集条件（写在断言旁）：合成 20 块 → 更正后 21 块，_distinctive_df()=
    #      max(3,21//5)=4；旧名的区分性 token 命中 4 块（3 史 + 1 更正块），df=4≤4 才算
    #      区分性——⚠ 块数不够会掉进常数支 3、旧名被判成"太常见"而漏报（实施计划坑 2/
    #      自检节点名）。⚠ 更正块含旧名，靠 exclude 排除，不排会命中自己（坑 1）。
    #      ⚠ 夹具落盘（2026.10.04 增量构建 C 步）：带 correction 的写入在小库上必到校准阈值，
    #      校准从盘上整库重建；只活在内存里的合成块会被换掉，所以这 20 块写成盘上一个文件。
    with tempfile.TemporaryDirectory() as td12d:
        _tails12d = ["买了牛奶", "修好单车", "看场电影", "种盆多肉", "写封书信", "擦净窗户",
                     "煮锅绿豆", "换个灯泡", "读本小说", "叠好衣裳", "浇透花草", "补几只袜",
                     "晒晒被褥", "扫净院落", "炖排骨汤", "烤个蛋糕", "刷完油漆"]              # 灌到 N=20，功能词 df 拉高
        (_P(td12d) / "timeline").mkdir()
        (_P(td12d) / "timeline" / "window_01_2026-06-01.md").write_text("\n\n".join(
            ["## 遛狗\n那只边牧旺财今天在公园撒欢跑了一下午。",                               # 0
             "## 体检\n旺财上周体检结果一切合格。",                                           # 1
             "## 喂食\n旺财这几天胃口特别好。"]                                               # 2
            + [f"## 杂记·{tail}\n今天顺手记一笔，{tail}。" for tail in _tails12d]) + "\n",
            encoding="utf-8")
        loader12d = lambda: load_corpus(td12d)
        s12d = MemoryServer(index=loader12d(), thread_store=ThreadStore(), loader=loader12d,
                            corpus_dir=td12d, retractions_path=_P(td12d) / ".retractions.json")
        assert len(s12d.index.chunks) == 20, f"夹具：盘上 20 块，实得 {len(s12d.index.chunks)}"
        ok12d = call(s12d, "latent_correct",
                     {"quote": "旺财今天在公园撒欢", "reason": "记错了名字",
                      "correction": "其实那只边牧现在叫来福，不叫旺财了。",
                      "current_state": "现在统一叫来福。"}, now)
        assert ok12d["isError"] is False, ok12d
        t12d = ok12d["content"][0]["text"]
        # 【第 1 档·不触发降级】先算后验：更正后 N=21、survivors=2 ⇒ 2/21≈9.5% ≤ 20%，
        # 所以走"报精确数字"这一档。⚠ 这一格是任务卡 16.5 第 3 条，算在前、验在后。
        assert len(s12d.index.chunks) == 21, ("降级门槛的分母：这份夹具更正后必须是 21 块，"
                                              f"变了就得重算占比，实得 {len(s12d.index.chunks)}")
        assert "已撤回" in t12d and "还有 2 块与它共享词面" in t12d, \
            f"撤一块后要点出另外两块仍共享词面（块级撤回、事实跨块），实得：{t12d}"
        # 口径已松开（任务卡 16.3）：旧措辞与那条走不通的出路要整句消失。
        # ⚠ 与卡里 16.5 第 1 条的字面有一处冲突：16.3 定的新文案本身就含"逐条撤"三个字
        # （"不必、也不该逐条撤"），所以这里判的是**祈使句消失、否定句在场**，
        # 不是"逐条撤"三个字不出现。冲突按 16.3 的替换文案为准。
        for _gone in ("同一说法", "才算干净", "才干净", "逐条撤掉"):
            assert _gone not in t12d, f"旧口径残留：{_gone}（实得：{t12d}）"
        assert "不必、也不该逐条撤" in t12d, "新口径要明说不必逐条撤"
        assert "体检" in t12d and "喂食" in t12d, "提示要给出定位（最近若干条 heading）"
        assert "只提示" in t12d and "自动撤" in t12d, "边界要写进返回：只提示、绝不自动撤（坑 3）"

    # 12e.【撤回粒度提醒·超比例降级：共享词面的块多到没有定位价值】（任务卡 16.1/16.5）
    #      外部报告在 19566 块真实语料上量到：撤一块后 survivors=6672＝全库 34.1%，
    #      而正确答案是 0——**纯假阳性**。报一个精确的"还有 6672 块"只会假装它有定位
    #      价值。门槛复用 _distinctive_df() 的同一个 20%（见 _SURVIVOR_RATIO_DEN 注释）。
    #      采集条件（写在断言旁）：N=10 块、不写 correction（省略 ⇒ 不新增块，分母仍是 10），
    #      chunk0 的三个区分性词面各自散在两块里 ⇒ survivors 是并集 6 块 ⇒ 60% > 20%。
    #      ⚠ 并集是关键：单个词面 df ≤ max(3, N//5) 天然就 ≤20%，**只有并集能过线**，
    #      这也正是报告方那 34.1% 的成因。
    with tempfile.TemporaryDirectory() as td12e:
        idx12e = MemoryIndex()
        idx12e.add("## 遛狗\n那只边牧旺财今天在公园撒欢跑了一下午。",
                   {"heading": "遛狗", "timestamp": now - 600})                                     # 0 待撤
        idx12e.add("## 体检\n旺财上周体检结果一切合格。", {"heading": "体检", "timestamp": now - 500})   # 1 旺财
        idx12e.add("## 喂食\n旺财这几天胃口特别好。", {"heading": "喂食", "timestamp": now - 400})       # 2 旺财
        idx12e.add("## 郊游\n周末去公园放了风筝。", {"heading": "郊游", "timestamp": now - 300})         # 3 公园
        idx12e.add("## 晨练\n每天绕着公园走两圈。", {"heading": "晨练", "timestamp": now - 200})         # 4 公园
        idx12e.add("## 犬展\n那场展会上边牧最多。", {"heading": "犬展", "timestamp": now - 100})         # 5 边牧
        idx12e.add("## 领养\n朋友也想养只边牧。", {"heading": "领养", "timestamp": now - 50})            # 6 边牧
        for _t in ("买了牛奶", "修好单车", "煮锅绿豆"):
            idx12e.add(f"## 杂记·{_t}\n顺手记一笔，{_t}。",
                       {"heading": f"杂记·{_t}", "timestamp": now - 1000})                          # 7~9 无关
        idx12e.build()
        s12e = MemoryServer(index=idx12e, thread_store=ThreadStore(),
                            corpus_dir=td12e, retractions_path=_P(td12e) / ".retractions.json")
        ok12e = call(s12e, "latent_correct",
                     {"quote": "旺财今天在公园撒欢", "reason": "记错了名字"}, now)   # 省略 correction
        assert ok12e["isError"] is False, ok12e
        t12e = ok12e["content"][0]["text"]
        # 先把这一格的占比钉死：省略 correction ⇒ 不新增块，分母就是这 10 块
        assert len(s12e.index.chunks) == 10, f"分母必须是 10 块，实得 {len(s12e.index.chunks)}"
        surv12e = s12e.index.same_claim_survivors(0)
        assert len(surv12e) * _SURVIVOR_RATIO_DEN > 10, \
            f"这份夹具要跨过 20% 才测得到降级档，实得 survivors={len(surv12e)}/10"
        # 【变异靶心·降级档不许印数字】判据写死成正则，不靠人眼看措辞：
        # ⚠ 变异①把 _SURVIVOR_RATIO_DEN 改成 1（等于降级永不触发）、②给降级档也印上
        # len(survivors)，这条都必红。
        assert re.search(r"还有\s*\d+\s*块", t12e) is None, \
            f"超比例时不许报精确条数（变异靶心：门槛改 1 或降级档印数字→此条转红），实得：{t12e}"
        assert "共享词面" in t12e and "没有定位价值" in t12e, \
            f"降级档仍要报、要说清为什么不给数（冻结方案要求「要报」），实得：{t12e}"
        assert "领养" in t12e and "犬展" in t12e and "晨练" in t12e, \
            f"降级档仍列 _SURVIVOR_PREVIEW 条定位（按 timestamp 倒序＝最近三条），实得：{t12e}"
        assert "未列出" not in t12e, "降级档连「另有 N 条未列出」也不给，否则精确规模从后门漏回去"
        for _gone in ("同一说法", "才算干净", "才干净", "逐条撤掉"):
            assert _gone not in t12e, f"旧口径残留：{_gone}（实得：{t12e}）"

    # 12c.【同会话 append→撤回，重启仍生效·变异靶心】（2026.08.03 外部缺陷报告，
    #      真机 7232 块语料上抓到）：新建窗口文件的首块，手拼返回值与重启重切的
    #      文件态块不一致（H1 被向下并进首块），撤回账本键成孤儿，「已撤回」只活
    #      一个进程——触发的恰是最自然的用法：刚记完当场改。上面第 12 项盖不到
    #      这一格：它的旧块是合成的、不在盘上，只验账本回来了、验不了**重新对上号**。
    #      变异：append_record 改回手拼 chunk_text → 这段红
    with tempfile.TemporaryDirectory() as td:
        rp = _P(td) / ".retractions.json"
        index12c = _P(td) / "index"
        index12c.mkdir()
        mk12c = lambda: MemoryServer(index=load_corpus((td, index12c)), thread_store=ThreadStore(),
                                     corpus_dir=td, retractions_path=rp, index_dir=index12c,
                                     source_dirs=(td, index12c))
        s_a12c = mk12c()
        call(s_a12c, "latent_append",
             _append_args("她想去的展览在下周三，先记着。", "还没买票。"), now)
        ok12c = call(s_a12c, "latent_correct",
                     {"quote": "# 第1个窗口", "reason": "记错了，是下周四"}, now)
        assert ok12c["isError"] is False and "已撤回" in ok12c["content"][0]["text"]
        s_b12c = mk12c()                               # 重启：语料与账本都从盘上回来
        assert s_b12c.index.retracted, \
            "重启后撤回必须重新对上号（此前这里是空集：账本键是手拼块文本的孤儿）"
        # 本卡冻结边界不包含 latent_correct 同步撤回索引摘要；
        # 这里只保留原靶心：timeline 块的撤回账本重启后仍能对上。

    # 12b.【缺失率标注接线：两条路径都要带上】高缺失率查询无论"查到了"还是
    #      "没查到"，都该把那句可核对的话交给模型——空结果那条尤其重要，它是
    #      模型决定"如实说没找到"还是"拿沾边的记录去圆"的分水岭
    from memory_retrieval import query_miss_rate as _qmr0, MISS_RATE_FLAG as _F0
    srv12b = _build_server(now)
    hit12b = call(srv12b, "latent_search", {"query": "咖啡机 保险丝 熔断 通电"}, now)
    miss12b = call(srv12b, "latent_search", {"query": "量子对撞机的运行日志"}, now)
    assert miss12b["isError"] is True and "核对提示" in miss12b["content"][0]["text"], \
        "空结果那条必须带缺失率标注——它是'如实说没找到'与'拿沾边记录去圆'的分水岭"
    #      **最要紧的一条：高缺失率不许硬拒**。这是本信号定性（专名缺席检测器，
    #      不是事件存在性检测器）直接推出来的纪律——它的误杀全部落在"抽象归纳式
    #      提问"那一档，而那是陪伴场景最有价值的一类问题。有人把标注改成拒绝返回，
    #      行为上是"专门惩罚最该被答好的提问"，而在此之前没有任何断言守着这件事
    #      （变异检查抓出来的缺口）
    mixed = "咖啡机 量子对撞机 报税"          # 高缺失率，但确实有真命中
    assert _qmr0(srv12b.index, mixed) >= _F0, "测试前提：这条要真的触发标注"
    r_mixed = call(srv12b, "latent_search", {"query": mixed}, now)
    assert r_mixed["isError"] is False, \
        "高缺失率查询**不许硬拒**——它只该带标注，判断权留给读得到内容的模型"
    assert "保险丝" in r_mixed["content"][0]["text"], "真命中必须照常返回"
    assert "核对提示" in r_mixed["content"][0]["text"], "同时要带上那句可核对的标注"

    #      有结果时按缺失率决定带不带，不硬加噪声
    from memory_retrieval import query_miss_rate as _qmr, MISS_RATE_FLAG as _F
    if _qmr(srv12b.index, "咖啡机 保险丝 熔断 通电") < _F:
        assert "核对提示" not in hit12b["content"][0]["text"], "低缺失率不该加标注"

    # 13.【图谱实体可插拔·接线靶心（变异：__init__ 不接 entities_path 必红）】
    #     语料目录下有 .entities.json 时 server 要接上并重建——换了说法的关联块
    #     经图谱进结果
    from memory_retrieval import _chunk_key
    def mk13():
        i = MemoryIndex()
        i.add("## 山顶的约定\n那晚在山顶聊到以后，说好要买一台能看土星的家伙。")
        i.add("## 到货\n快递终于送来了，装在阳台，晚上迫不及待试了试。")
        return i.build()
    with tempfile.TemporaryDirectory() as td:
        ep = _P(td) / ".entities.json"
        idx13 = mk13()
        ep.write_text(json.dumps({_chunk_key(idx13.chunks[0]): ["望远镜"],
                                  _chunk_key(idx13.chunks[1]): ["望远镜"]},
                                 ensure_ascii=False), encoding="utf-8")
        s13 = MemoryServer(index=mk13(), thread_store=ThreadStore(), entities_path=ep)
        r13 = call(s13, "latent_search", {"query": "山顶 土星"}, now)
        assert r13["isError"] is False and "阳台" in r13["content"][0]["text"], \
            "server 接上 .entities.json 后，换了说法的关联块该被图谱带回"

    # 13b.【原地二次 build·issue #36】体检只在接上实体时重建；接实体后的重建
    #     中途抛错，四处原地 build 的调用方都不能拿半成品结构接着出结果。
    #     变异靶心：去掉 build() 里失败时的置空，(a) 与 (e) 转红——旧图谱邻接表还挂着，
    #     检索照常返回；体检恢复无条件重建，build 计数那条转红。
    _real_graph = MemoryIndex._build_graph
    def _graph_boom(self):
        if self._entities:
            raise MemoryError("模拟接实体后重建图谱时内存不够")
        return _real_graph(self)
    _real_build, builds13b = MemoryIndex.build, []
    with tempfile.TemporaryDirectory() as td:
        c13b = _P(td)
        (c13b / "timeline").mkdir()
        (c13b / "timeline" / "window_04_2026-06-17.md").write_text(
            "## 山顶的约定\n说好要买一台能看土星的家伙。\n\n## 到货\n快递送来了，装在阳台。\n",
            encoding="utf-8")
        MemoryIndex.build = lambda self: (builds13b.append(1), _real_build(self))[1]
        try:
            diagnose(c13b)
            assert len(builds13b) == 1, "没有实体文件时体检只该建一次库"
            ep13b = c13b / ".entities.json"
            ep13b.write_text(json.dumps({_chunk_key(c): ["望远镜"]
                                         for c in load_corpus(c13b).chunks},
                                        ensure_ascii=False), encoding="utf-8")
            builds13b.clear()
            diagnose(c13b)
            assert len(builds13b) == 2, "接上实体后体检要重建一次，实体边才生效"
        finally:
            MemoryIndex.build = _real_build
        mk13b = lambda: MemoryServer(index=load_corpus(c13b), thread_store=ThreadStore(),
                                     corpus_dir=c13b, entities_path=ep13b,
                                     retractions_path=c13b / ".retractions.json",
                                     loader=lambda: load_corpus(c13b))
        s13b_reload, s13b_correct = mk13b(), mk13b()
        MemoryIndex._build_graph = _graph_boom
        try:
            # (a) build() 本身：失败后不留半新半旧
            idx13b = load_corpus(c13b)
            idx13b.load_entities(ep13b)
            try:
                idx13b.build()
                assert False, "模拟的建图谱失败没有抛出来"
            except MemoryError:
                pass
            assert (idx13b._bm25, idx13b._ccounts, idx13b._cvecs, idx13b._neighbors,
                    idx13b._df_cache) == (None, None, None, {}, {}), "失败后结构必须全部置空"
            # (b) --doctor：抛错，不出体检报告
            try:
                diagnose(c13b)
                assert False, "体检重建失败不能照常出报告"
            except MemoryError:
                pass
            # (c) 服务启动：抛错，不产出服务对象
            try:
                mk13b()
                assert False, "启动时重建失败不能产出服务对象"
            except MemoryError:
                pass
            # (d) 常驻重读：ToolError，索引与消费者全部断开
            try:
                s13b_reload._reload_from_disk()
                assert False, "重读时重建失败要报 ToolError"
            except ToolError:
                pass
            assert s13b_reload.index is None and s13b_reload.recall.index is None, \
                "重读失败后索引与换窗召回都不能还挂着库"
            # (e) latent_correct 写更正后就地重建：失败后检索报错，不拿半成品出结果
            old13b = _chunk_key(s13b_correct.index.chunks[
                next(i for i, c in enumerate(s13b_correct.index.chunks) if "装在阳台" in c)])
            r13b = call(s13b_correct, "latent_correct",
                        {"quote": "装在阳台", "reason": "x",
                         "correction": "其实放在书房。", "current_state": "在书房。"}, now)
            assert r13b["isError"] is True and "bodyStatus=saved" in r13b["content"][0]["text"],                 "更正已落盘要如实说，免得模型重复 correction"
            r13b = call(s13b_correct, "latent_search", {"query": "山顶 土星"}, now)
            assert r13b["isError"] is True, "重建失败后检索必须报错，不能返回结果"
        finally:
            MemoryIndex._build_graph = _real_graph
        # (f) 故障消失后紧接着再查一次：要像常驻重读那条路一样自己恢复——从盘上重建，
        #     更正查得到，撤回账本也跟着回来（重建前没落盘的话，旧记录会被重读带回）
        r13b = call(s13b_correct, "latent_search", {"query": "书房"}, now)
        assert r13b["isError"] is False and "书房" in r13b["content"][0]["text"],             "就地重建失败后，下一次请求要能自己从盘上重建并正常返回"
        assert old13b in s13b_correct.index.retraction_log, "恢复后撤回仍要生效"

    # 14.【部署体检·靶心是"只读"】体检最常在"看起来没接通"的时候跑，那时候往
    #     语料目录里掉一个文件，等于在排查现场留下新变量。跑前跑后整棵目录树的
    #     快照（相对路径 + 大小 + mtime_ns）必须逐字相等——**顺手接一条
    #     weights_path 进 diagnose 里的 server，这条立刻红**，那是最容易被写出来的
    #     sidecar（检索命中就落盘）。
    #     靶子目录**故意叫 corpus/、不叫 memory/**：外层目录名是自由的，服务端认的
    #     是 --corpus 指向哪儿；判定必须靠目录内容，一旦有人拿名字做判断，这里就红
    def _snapshot(root):
        return {str(p.relative_to(root)): (p.is_dir(), p.stat().st_size if p.is_file() else 0,
                                           p.stat().st_mtime_ns)
                for p in sorted(_P(root).rglob("*"))}

    with tempfile.TemporaryDirectory() as td:
        corpus = _P(td) / "corpus"
        (corpus / "timeline").mkdir(parents=True)
        (corpus / "index").mkdir(parents=True)
        (corpus / "timeline" / "window_04_2026-06-17.md").write_text(
            "## 修咖啡机\n加热管不工作，拆开发现保险丝熔断，换上通电正常。\n",
            encoding="utf-8")
        (corpus / "index" / "window_04.md").write_text(
            "## 第4窗摘要\n修好了咖啡机。\n", encoding="utf-8")
        (corpus / UNRESOLVED_FILENAME).write_text(
            "# 未解决\n\n<!-- 一行一条；关闭时删除整行，不写已完成记录。 -->\n",
            encoding="utf-8")
        before = _snapshot(corpus)
        checks = diagnose(corpus, threads_path=_P(td) / "threads.jsonl")
        report = format_doctor_report(checks)
        assert _snapshot(corpus) == before, \
            "体检必须只读：跑完语料目录里多/少/改了东西（最常见的是 .weights.json）"
        assert not list(corpus.rglob(".*")), \
            f"体检不许留 sidecar：{[p.name for p in corpus.rglob('.*')]}"
        assert all(c["level"] != FAIL for c in checks), f"这份语料该全过：{checks}"
        by_title = {c["title"]: c for c in checks}
        assert "兼容模式" in by_title["未解决复核策略"]["detail"]
        assert "有效 0 条" in by_title["未解决清单"]["detail"]
        assert all(UNRESOLVED_FILENAME not in meta.get("source", "")
                   for meta in load_corpus(corpus).meta), "未解决.md 不得混进语料"
        strict_checks = diagnose(corpus, threads_path=_P(td) / "threads.jsonl",
                                 require_unresolved_review=True)
        assert "严格模式" in {c["title"]: c for c in strict_checks}["未解决复核策略"]["detail"]
        by = {c["title"]: c for c in checks}
        assert (by["索引摘要目录"]["level"] == WARN
                and str((corpus / "index").resolve()) in by["索引摘要目录"]["detail"]
                and "推荐" in by["索引摘要目录"]["detail"]), \
            "doctor 未配 --index-dir 时要说清兼容落点与推荐形态"
        assert "索引层 1" in by["建库"]["detail"], "index/ 那层要被认出来"
        assert by["时间戳来源"]["level"] == OK and "mtime" not in by["时间戳来源"]["detail"], \
            "文件名带日期 + 邻层继承，不该有块落 mtime"
        assert by["检索自查"]["level"] == OK, "拿现行可见内容应能查得到"
        assert "没有向语料目录写入任何文件" in report

        # 14b.【独立索引目录·README 不冒充索引】外部 --corpus 不许被出货改写，
        #      所以人工摘要要从第二个只读根接进来。README 故意用 .txt：只有它时
        #      仍该报警；放入真实摘要 .md 后才算有索引层。
        corpus_no_index = _P(td) / "corpus-no-index"
        (corpus_no_index / "timeline").mkdir(parents=True)
        (corpus_no_index / "timeline" / "window_04_2026-06-17.md").write_text(
            "## 修咖啡机\n加热管不工作，拆开发现保险丝熔断，换上通电正常。\n",
            encoding="utf-8")
        index_dir = _P(td) / "bundle" / "memory" / "index"
        index_dir.mkdir(parents=True)
        (index_dir / "README.txt").write_text(
            "这只是写法说明，不是索引摘要。\n", encoding="utf-8")
        before_corpus = _snapshot(corpus_no_index)
        before_index = _snapshot(index_dir)
        without_summary = diagnose(
            corpus_no_index, threads_path=_P(td) / "threads.jsonl", index_dir=index_dir)
        assert _snapshot(corpus_no_index) == before_corpus and \
            _snapshot(index_dir) == before_index, \
            "体检必须同时只读主语料与独立索引目录"
        assert any(c["title"] == "分层" and c["level"] == WARN
                   for c in without_summary), "README.txt 不许冒充索引层"

        (index_dir / "window_04_2026-06-17.md").write_text(
            "## 第4窗摘要\n咖啡机保险丝已经换好。\n", encoding="utf-8")
        with_summary = diagnose(
            corpus_no_index, threads_path=_P(td) / "threads.jsonl", index_dir=index_dir)
        by_with_index = {c["title"]: c for c in with_summary}
        assert "索引层 1" in by_with_index["建库"]["detail"], \
            f"第二根里的摘要没有被认成索引层：{with_summary}"
        assert not any(c["title"] == "分层" and c["level"] == WARN
                       for c in with_summary), "真实摘要进第二根后应消除缺层警告"

        assert retrieval_dirs(corpus_no_index, corpus_no_index) == \
            (corpus_no_index.resolve(),), "同一个目录传两次不许重复建块"
        missing_index = (_P(td) / "missing-index").resolve()
        bad_index = diagnose(corpus_no_index, index_dir=missing_index)
        assert bad_index[-1]["level"] == FAIL and \
            bad_index[-1]["title"] == "索引摘要目录" and \
            str(missing_index) in bad_index[-1]["detail"], \
            f"显式 --index-dir 不存在时必须指名绝对路径：{bad_index}"
        index_file = _P(td) / "not-a-directory.txt"
        index_file.write_text("不是目录。\n", encoding="utf-8")
        bad_index_file = diagnose(corpus_no_index, index_dir=index_file)
        assert bad_index_file[-1]["level"] == FAIL and \
            "不是目录" in bad_index_file[-1]["detail"], \
            f"显式 --index-dir 指向文件时必须说清：{bad_index_file}"

        captured_loader = {}
        original_load_corpus = globals()["load_corpus"]

        def capture_load_corpus(paths, **kwargs):
            captured_loader["paths"] = tuple(paths)
            captured_loader.update(kwargs)
            return "合成索引"

        globals()["load_corpus"] = capture_load_corpus
        try:
            source_dirs, loader14b = make_corpus_loader(
                corpus_no_index, index_dir=index_dir, embed=True,
                provider="合成 embedding 提供方")
            assert loader14b() == "合成索引"
        finally:
            globals()["load_corpus"] = original_load_corpus
        assert source_dirs == (corpus_no_index.resolve(), index_dir.resolve())
        assert captured_loader["cache_path"] == \
            corpus_no_index / ".embed_cache.json", \
            f"双根加载不能让 embedding 缓存漂到索引目录：{captured_loader}"
        assert captured_loader["provider"] == "合成 embedding 提供方"

        #    指错目录的三种典型都要给出**能照着改**的话，不是"失败"两个字
        gone = diagnose(_P(td) / "根本没有这个目录")
        assert gone[0]["level"] == FAIL and "--corpus" in gone[0]["detail"]
        #    空目录可能是新库；即使同级 corpus/ 有材料，也只提示核对路径，不能擅判失败。
        (_P(td) / "src").mkdir()
        astray = diagnose(_P(td) / "src")
        assert not any(c["level"] == FAIL for c in astray), astray
        assert any(c["title"] == "语料文件" and c["level"] == WARN for c in astray), astray
        #    指到了产出目录本身：人格文件被当成记忆吃进库，不报任何错——这条只能靠体检
        (corpus / "CLAUDE.md").write_text("# 人格文件\n你是……\n", encoding="utf-8")
        stray = {c["title"]: c for c in diagnose(corpus)}
        assert stray["混进来的文件"]["level"] == WARN and \
            "CLAUDE.md" in stray["混进来的文件"]["detail"], "人格文件混进语料要报出来"

    #     mtime 兜底的报警：文件名与正文都不带日期时，整批块拿到同一个假时间
    with tempfile.TemporaryDirectory() as td:
        c2 = _P(td) / "corpus"
        c2.mkdir()
        (c2 / "随手记.md").write_text("## 没写日期\n聊了点别的。\n", encoding="utf-8")
        m = {c["title"]: c for c in diagnose(c2)}
        assert m["时间戳来源"]["level"] == WARN and "mtime" in m["时间戳来源"]["detail"]
        assert m["会话线索"]["level"] == WARN, "没配 --threads 要提醒收尾不过夜"
        #     sidecar 在、但一块都对不上 = 静默失效（换过目录/改过语料），要报出来
        (c2 / ".weights.json").write_text('{"deadbeef": 2.0}', encoding="utf-8")
        w = {c["title"]: c for c in diagnose(c2)}
        assert w[".weights.json"]["level"] == WARN and "对得上" in w[".weights.json"]["detail"]
        #     部分孤儿比全孤儿隐蔽得多（2026.08.03 外部缺陷报告逼出来的一格）：
        #     接上的那几条让这格报 OK，孤儿那条静默失效——若是撤回账本，被撤回的
        #     旧说法照常召回。变异：把孤儿检查删掉（n>0 直接报 OK）→ 这条红
        from memory_retrieval import _chunk_key as _ck14
        good_key = _ck14(load_corpus(c2).chunks[0])
        (c2 / ".weights.json").write_text(
            json.dumps({good_key: 2.0, "deadbeef00000000": 3.0}), encoding="utf-8")
        o14 = {c["title"]: c for c in diagnose(c2)}
        assert o14[".weights.json"]["level"] == WARN and "孤儿" in o14[".weights.json"]["detail"], \
            "账本部分对得上时，孤儿条目必须点名报出来——OK 不许挡住死账"

    # 15.【部署体检·走真进程，从相对路径 cwd 起】上面第 14 项全是函数级断言，
    #     它有两个够不着的地方，而返工的三条缺陷恰好都藏在那里：
    #       ① 函数级断言喂的是 tempfile 给的**绝对**路径，于是"相对路径有没有被
    #          解析开"永远测不到——而 `.mcp.json` 里写的正是 `--corpus corpus`
    #          这种相对值，这一单的来源就是它；
    #       ② `__main__` 那段分派（缺 --corpus 的报错、按 FAIL 决定的退出码）
    #          一条断言都盖不到，全在裸奔。
    #     所以这一项起真进程、传相对值、断言 stdout 与退出码。
    #     **断的是 str(corpus.resolve()) 在不在输出里，不是字符串 "corpus" 在不在**
    #     ——后者用户本来就知道，回显给他等于一个字没答。
    #     变异：去掉 diagnose 里的 .resolve() / 把块数写死 / 空库跳过接线检查 → 各自红
    import subprocess
    here = _P(__file__).resolve().parent

    def run_doctor(cwd, *argv):
        p = subprocess.run([sys.executable, str(here / "mcp_server.py"), "--doctor", *argv],
                           cwd=str(cwd), capture_output=True, text=True, encoding="utf-8")
        return p.returncode, p.stdout + p.stderr

    with tempfile.TemporaryDirectory() as td:
        corpus = _P(td) / "corpus"
        (corpus / "timeline").mkdir(parents=True)
        (corpus / "index").mkdir(parents=True)
        (corpus / "timeline" / "window_04_2026-06-17.md").write_text(
            "## 修咖啡机\n加热管不工作，拆开发现保险丝熔断。\n", encoding="utf-8")
        (corpus / "index" / "window_04.md").write_text(
            "## 第4窗摘要\n修好了咖啡机。\n", encoding="utf-8")
        before = _snapshot(corpus)
        #    从父目录起、传相对值——**照 .mcp.json 里那行的形态跑**
        code, out = run_doctor(td, "--corpus", "corpus")
        assert code == 0, f"这份语料该全过，退出码 {code}：{out}"
        assert str(corpus.resolve()) in out, \
            f"报告里必须出现真实绝对路径（相对路径要解析开），实际输出：{out}"
        assert "建库：2 块" in out and "索引层 1" in out, f"块数与分层计数要在输出里：{out}"
        assert "✓ 工具 schema" in out and "无 anyOf/oneOf" in out, \
            f"doctor 必须逐工具检查 schema 顶层形状：{out}"
        #    断在“建库：”那一行上，别只断“2 块”——时间戳来源那行也带块数，
        #    松着断的话把块数写死成常量的变异会从那儿溜过去（实测溜过一次）
        #    块数要真的数出来：**同一次 selftest 里再跑一份块数不同的语料**，
        #    不然把它写死成常量的变异测不出来（第一份恰好就是那个常量）
        bigger = _P(td) / "另一份"
        bigger.mkdir()
        (bigger / "window_05_2026-06-20.md").write_text(
            "## 换纱窗\n阳台的纱窗破了个洞，量好尺寸重新装了一扇。\n\n"
            "## 修水龙头\n厨房水龙头滴水，换掉里面的胶垫就好了。\n\n"
            "## 装晾衣杆\n阳台加了一根晾衣杆，位置挑在采光最好的一侧。\n",
            encoding="utf-8")
        code2, out2 = run_doctor(td, "--corpus", "另一份")
        assert code2 == 0 and "建库：3 块" in out2, f"块数要真数出来，不是写死的：{out2}"
        #    正文优先，不再用标题长得像内容词来判断探针强弱。
        probe_index = MemoryIndex()
        probe_index.add("## 修咖啡机\n换掉保险丝。",
                        {"heading": "修咖啡机", "timestamp": 1})
        probe_index.add("## 2026-08-29 记\n那天整理了房间。",
                        {"heading": "2026-08-29 记", "timestamp": 2})
        probe_index.build()
        assert _doctor_probe(probe_index) == "那天整理了房间。", \
            "doctor 应从最新可见正文中选择有区分性词面的探针"
        date_probe_index = MemoryIndex()
        date_probe_index.add("## 2026-08-29 记\n那天整理了房间。",
                             {"heading": "2026-08-29 记", "timestamp": 2})
        date_probe_index.build()
        assert _doctor_probe(date_probe_index) == "那天整理了房间。", \
            "标题只有日期时仍应优先用具体正文，不能把有内容的记录当弱探针"
        failed_probe = {"isError": True, "content": [{"text": "没有可靠命中\n请换个问法"}]}
        strong_level, strong_detail = _doctor_probe_outcome(
            "修咖啡机", failed_probe)
        assert strong_level == FAIL and "反而查不到" in strong_detail, \
            "含内容词的强探针失败仍必须判 FAIL"
        assert "时间范围" in out and "2026-06-17" in out, \
            f"时间范围（最早/最晚）要在输出里——旧快照那个坑靠它：{out}"
        assert "filename" in out, f"时间戳来源分布要在输出里：{out}"
        assert _snapshot(corpus) == before, "真进程跑一遍同样不许写盘"

        #    真 CLI 接第二根：两边都只读，且参数必须真的进 doctor，不是只在函数层可用。
        independent_index = _P(td) / "bundle" / "memory" / "index"
        independent_index.mkdir(parents=True)
        (independent_index / "window_04_2026-06-17.md").write_text(
            "## 第4窗摘要\n咖啡机保险丝已经换好。\n", encoding="utf-8")
        before_main = _snapshot(corpus)
        before_independent = _snapshot(independent_index)
        code_index, out_index = run_doctor(
            td, "--corpus", "corpus", "--index-dir", str(independent_index))
        assert code_index == 0 and "索引摘要目录" in out_index and \
            "索引层 2" in out_index, \
            f"真 CLI 没把独立索引目录接进 doctor：{code_index} / {out_index}"
        assert _snapshot(corpus) == before_main and \
            _snapshot(independent_index) == before_independent, \
            "真 CLI doctor 必须同时只读主语料与独立索引目录"

        #    --json：同一份体检给程序读（UI 状态页）——状态、四个大数、结论与人读报告同源；
        #    语料旁的事实库也要数进来，meta 不算，而且同样只读
        facts_dir = _P(td) / "事实库" / "增量"
        facts_dir.mkdir(parents=True)
        (facts_dir / "2026-06-17.jsonl").write_text(
            '{"fact": "咖啡机的保险丝熔断了。", "tag": "life"}\n'
            '{"fact": "保险丝换好了。", "tag": "life"}\n'
            '{"fact": "这一条是 meta，不浮也不算。", "tag": "meta"}\n', encoding="utf-8")
        before_facts = _snapshot(facts_dir.parent)
        env_json = {k: v for k, v in os.environ.items() if k != "LATENT_PASSIVE_FACTS"}
        pj = subprocess.run([sys.executable, str(here / "mcp_server.py"), "--doctor", "--json",
                             "--corpus", "corpus"], cwd=td, capture_output=True, text=True,
                            encoding="utf-8", env=env_json)
        rep_json = json.loads(pj.stdout)
        assert pj.returncode == 0 and rep_json["status"] in (OK, WARN) and rep_json["readOnly"], pj.stdout
        assert set(rep_json["stats"]) == {"files", "chunks", "facts", "unresolved"}, rep_json["stats"]
        assert rep_json["stats"]["files"] == 2 and rep_json["stats"]["facts"] == 2 \
            and rep_json["stats"]["unresolved"] == 0 and rep_json["stats"]["chunks"] >= 2, rep_json["stats"]
        assert sum(rep_json["counts"].values()) == len(rep_json["checks"])
        assert "结论：" + rep_json["conclusion"] in format_doctor_report(rep_json["checks"])
        assert _snapshot(corpus) == before_main and _snapshot(facts_dir.parent) == before_facts, \
            "--json 体检同样只读，事实库也不许被动"

        #    空目录：显著提示尚无材料，邻目录是否有语料不改变这个结论。
        empty = _P(td) / "空目录"
        empty.mkdir()
        code, out = run_doctor(td, "--corpus", "空目录")
        assert code == 0, f"合法空目录不应判故障，实际 {code}：{out}"
        assert "✗" not in out and "还没有任何 .md 语料" in out and "MCP 接线" in out, f"提示要显著且继续检查：{out}"
        assert str(empty.resolve()) in out, "空库路径同样要回答“读的是哪儿”"
        #    零素材新库：空目录、旁边也没有语料 → ⚠ 不是 ✗，退出码 0（服务本来就能起）
        with tempfile.TemporaryDirectory() as fresh_td:
            (_P(fresh_td) / "新库").mkdir()
            code_new, out_new = run_doctor(fresh_td, "--corpus", "新库")
            assert code_new == 0 and "✗" not in out_new and "还没有任何 .md 语料" in out_new, \
                f"零素材新库不该被体检判成故障：{code_new} / {out_new}"

        #    有 md、但切不出块（全空行）：不许崩成 traceback——正在排查故障的人
        #    要的是一句看得懂的话。旧版在这里 ZeroDivisionError
        blank = _P(td) / "空白语料"
        blank.mkdir()
        (blank / "a.md").write_text("\n   \n\n", encoding="utf-8")
        code, out = run_doctor(td, "--corpus", "空白语料")
        assert code != 0, f"切不出块的语料要非零退出，实际 {code}：{out}"
        assert "Traceback" not in out, f"不许崩，要出话：{out}"
        assert "一块内容都切不出来" in out and "✗" in out, f"要显著地说“一块都没有”：{out}"

        #    切块成色：正常语料不许报警，"每句一个 `##`"的导出必须报警。
        #    两个方向都断——只断报警那一半的话，"永远报警"的变异测不出来
        assert "中位块长" in out2 and "⚠ 切块" not in out2, \
            f"正常语料要报中位块长、且不该报切块警告：{out2}"
        每句一块 = _P(td) / "每句一块"
        每句一块.mkdir()
        (每句一块 / "chat_2026-06-21.md").write_text(
            "\n\n".join(["## 好的，我看一下", "## 这个改完了吗", "## 嗯",
                         "## 明天上午十点开会", "## 收到"]), encoding="utf-8")
        code, out3 = run_doctor(td, "--corpus", "每句一块")
        assert "⚠ 切块" in out3 and "只有一行标题" in out3, \
            f"每句话一个 `##` 的导出要被体检拦下来吭一声：{out3}"
        assert "`##`" in out3, f"要告诉人去看哪儿（语料里的 `##`）：{out3}"
        #    变异：去掉 _chunk_body 的首行判断（整块都当正文）/ 把阈值放到 1.0
        #    / 只报块数不报块长 → 各自红

        # 四块有日期、一块只有 mtime，比例恰好未超过阈值，仍应提示文件时间晚于内容日期。
        混合 = _P(td) / "混合"
        混合.mkdir()
        for d in ("2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"):
            (混合 / f"window_01_{d}.md").write_text(
                f"# 窗口 · {d}\n\n那天做了些事，记一笔留着以后看。", encoding="utf-8")
        (混合 / "没有日期的备忘.md").write_text(
            "这条没有任何日期依据，落盘时间就是刚刚。", encoding="utf-8")
        code, out_mix = run_doctor(td, "--corpus", "混合")
        assert "⚠ 时间戳来源" in out_mix, \
            f"少数几块落 mtime 却比所有真日期都新时必须报警（比例判据够不着这一格）：{out_mix}"
        assert "无查询换窗对这些块不计新鲜度" in out_mix, out_mix
        #    变异：把 outranks 那一支删掉（只留比例判据）→ 这条红

        #    缺 --corpus：argparse 拦下，同样是真进程才盖得到的一格
        code, out = run_doctor(td)
        assert code != 0 and "--corpus" in out, f"缺 --corpus 要被拦下：{code} {out}"

    # ⚠ 下面 18 系列会**故意**撞出四种拒绝，而被拒请求 2026.08.04 起会在服务端留一行
    #    （18g 那张卡），于是这些行会跑到跑自检的人眼前。**先说一句它们不是出错**——
    #    否则用户看到一屏「被拒 …」根本分不清自检过没过（真机第一次跑就被这样问了）。
    #    ⚠ **刻意不做成「自检期间把它们吞掉」**：这张卡治的就是「压掉但不说」，
    #    在它自己的自检里加一个静默开关是反过来走；而且真有一天拒绝在不该触发时触发了，
    #    看得见比看不见强。所以是加一句说明，不是加一道闸。
    print("⚠ 下面几行「被拒 …」是自检故意撞出来的（18 系列要挨个验四种拒绝该不该挡住），"
          "不是出错——以最后一行 selftest ok 为准。", file=sys.stderr)

    # 18.【HTTP 传输·真端口往返】（2026.08.03「连不上 MCP 只好上 supergateway」
    #     那单）：supergateway 的四个实测坑逐个变成这里的一格——无鉴权（→401 两格
    #     ＋非回环裸跑拒绝）、传输不匹配（→握手/工具表/UTF-8 真 HTTP 往返）、
    #     常驻不重读语料（→手动放 md 下一个请求就查到）；外加 Origin 防线、
    #     通知 202、GET 405、批量 400 三条规格面。
    import urllib.request
    import urllib.error
    try:
        http_bind_guard("0.0.0.0", None)
        assert False, "非回环 + 无 token 必须拒绝起动——跑通的那一刻记忆库就暴露了"
    except ValueError as e18:
        assert "token" in str(e18), "拒绝的报错要指向修法（--token / 绑回环）"
    http_bind_guard("127.0.0.1", None)       # 回环裸跑放行：反代在前的形态
    http_bind_guard("0.0.0.0", "s3cret")     # 配了 token 的公开绑定放行
    with tempfile.TemporaryDirectory() as td:
        (_P(td) / "timeline").mkdir()
        (_P(td) / "timeline" / "window_01_2026-08-01.md").write_text(
            "# 第1个窗口 · 2026-08-01\n\n## 2026-08-01 记\n试养了一盆绿萝。\n"
            "当下状态：长势正常。\n", encoding="utf-8")
        index18 = _P(td) / "index"
        index18.mkdir()
        loader18 = lambda: load_corpus((td, index18))
        srv18 = MemoryServer(index=loader18(), thread_store=ThreadStore(),
                             corpus_dir=td,
                             retractions_path=_P(td) / ".retractions.json",
                             loader=loader18, index_dir=index18,
                             source_dirs=(td, index18))
        # 防抖设 0：18 系列测的是“发现外部变化”，防抖另见 _selftest_external_changes
        httpd = make_http_server(srv18, host="127.0.0.1", port=0, token="s3cret",
                                external_debounce=0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base18 = f"http://127.0.0.1:{httpd.server_address[1]}/mcp"

        def post18(payload, tok="s3cret", origin=None, method="POST", accept=None):
            req = urllib.request.Request(
                base18, data=(json.dumps(payload, ensure_ascii=False).encode("utf-8")
                              if payload is not None else None), method=method)
            if tok:
                req.add_header("Authorization", f"Bearer {tok}")
            if origin:
                req.add_header("Origin", origin)
            if accept:
                req.add_header("Accept", accept)
            req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, r.read().decode("utf-8")
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode("utf-8")

        lst18 = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        #     鉴权两格（变异：把 _gate 的 token 检查删掉 → 这两条红）
        assert post18(lst18, tok=None)[0] == 401, "无 token 必须 401"
        assert post18(lst18, tok="wrong")[0] == 401, "错 token 必须 401"
        #     Origin 防线（DNS rebinding：浏览器页面拿本地端口当跳板）
        assert post18(lst18, origin="https://evil.example")[0] == 403
        #     握手 → 工具表 → 通知 202
        code18, body18 = post18({"jsonrpc": "2.0", "id": 2, "method": "initialize",
                                 "params": {}})
        assert code18 == 200 and "protocolVersion" in body18
        code18, body18 = post18(lst18)
        assert code18 == 200 and "latent_search" in body18
        code18, body18 = post18({"jsonrpc": "2.0",
                                 "method": "notifications/initialized"})
        assert code18 == 202 and not body18, "通知回 202 空身，不回 JSON-RPC 响应"
        #     中文 UTF-8 真 HTTP 往返：写回 → 当场检索命中（同 stdio 第 9 项的病灶）
        code18, body18 = post18({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                 "params": {"name": "latent_append",
                                            "arguments": _append_args("绿萝换了大一号的盆。",
                                                                      "适应中。",
                                                                      moment=time.time())}})
        assert code18 == 200 and "已写进" in body18
        code18, body18 = post18({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                 "params": {"name": "latent_search",
                                            "arguments": {"query": "绿萝换盆"}}})
        assert code18 == 200 and "大一号的盆" in body18, \
            f"中文该原样穿过 HTTP 并命中：{body18}"
        #     本轮新增错误边界也要走真 HTTP，不拿进程内 handle 代替传输结果：
        #     未预料异常仍回 200 JSON-RPC，content 非空且 isError=true。
        handlers18 = srv18._handlers

        def http_boom18(args, now=None):
            raise RuntimeError("合成敏感正文不应外泄")

        srv18._handlers = lambda: {"latent_session_start": http_boom18}
        try:
            code18, body18 = post18(
                {"jsonrpc": "2.0", "id": 41, "method": "tools/call",
                 "params": {"name": "latent_session_start"}})
        finally:
            srv18._handlers = handlers18
        error18 = json.loads(body18)["result"]
        assert code18 == 200 and error18["isError"] is True, \
            f"工具异常要穿过真 HTTP 变成 isError：{body18}"
        assert error18["content"][0]["text"] and "RuntimeError" in error18["content"][0]["text"]
        assert "合成敏感正文" not in body18, "异常正文不许经 HTTP 泄露"
        #     常驻自动重读（变异：把 do_POST 里的指纹检查删掉 → 这条红）：
        #     手动上传 md 是 supergateway 时代实测过的静默坑——常驻只在启动读一次，
        #     新语料一条都查不到且不报错
        (_P(td) / "timeline" / "window_09_2026-08-02.md").write_text(
            "# 第9个窗口 · 2026-08-02\n\n## 2026-08-02 记\n手动上传：入手了一台"
            "折叠望远镜。\n当下状态：还没开箱。\n", encoding="utf-8")
        code18, body18 = post18({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                 "params": {"name": "latent_search",
                                            "arguments": {"query": "望远镜"}}})
        assert code18 == 200 and "折叠望远镜" in body18, \
            "语料目录手动加的 md 必须下一个请求就查得到——不重读是静默的"
        #     规格面三格：GET／DELETE 空操作／批量已移除
        #     ⚠ GET 那格 2026.08.07 从「恒 405」改成「按 Accept 分流」，判据跟着换：
        #     **明确只要 JSON** 才 405（判据 7）；要 SSE、或压根没带 Accept 的
        #     给一条空长流——那半在 18h，**不能在这儿用 urllib 验**，
        #     `r.read()` 会一直读到流关闭，等于把自检挂死
        assert post18(None, method="GET", accept="application/json")[0] == 405
        assert post18(None, method="DELETE")[0] == 200
        code18, body18 = post18([lst18])
        assert code18 == 400 and "批量" in body18
        #     路径：文档教人填 /mcp，别的端点要明确 404（根路径放行是手滑余地）
        assert post18(lst18)[0] == 200
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{httpd.server_address[1]}/nope",
            data=json.dumps(lst18).encode(), method="POST")
        req_bad.add_header("Authorization", "Bearer s3cret")
        try:
            urllib.request.urlopen(req_bad, timeout=10)
            assert False, "未知端点要 404"
        except urllib.error.HTTPError as e:
            assert e.code == 404

        # 18b.【keep-alive 下被拒的请求必须吞掉 body·变异靶心】（2026.08.03 外部实测）
        #     ⚠ **这一格只能走裸 socket**：上面 urllib 每次新连接、发 Connection: close，
        #     所以它天然盖不住——而手机 App 复用连接是常态，「先探一次拿 401 →
        #     带 token 重试」这个最普通的姿势就撞这个坑。不吞 body 的话残留会被
        #     当成下一个请求的**请求行**，第二发收到 400 + HTML 错误页。
        #     变异：把 _deny 里的 _drain() 去掉 → 这条红
        import socket as _socket
        raw = json.dumps(lst18).encode()

        def _recv_http(sock):
            """收完整一条响应——**必须按 Content-Length 收满**：单发 recv 常常只
            拿到头部，body 还在路上，据此断言等于随机红绿。"""
            buf = b""
            while b"\r\n\r\n" not in buf:
                d = sock.recv(65536)
                if not d:
                    return buf.decode("utf-8", "replace")
                buf += d
            head, _, body = buf.partition(b"\r\n\r\n")
            want = 0
            for ln in head.decode("latin-1").split("\r\n")[1:]:
                if ln.lower().startswith("content-length:"):
                    want = int(ln.split(":", 1)[1])
            while len(body) < want:
                d = sock.recv(65536)
                if not d:
                    break
                body += d
            return (head + b"\r\n\r\n" + body).decode("utf-8", "replace")

        def _raw_post(sock, tok=None, extra_hdr=""):
            h = (f"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(raw)}\r\n")
            if tok:
                h += f"Authorization: Bearer {tok}\r\n"
            sock.sendall((h + extra_hdr + "\r\n").encode() + raw)
            return _recv_http(sock)

        sk = _socket.create_connection(("127.0.0.1", httpd.server_address[1]))
        sk.settimeout(10)
        first = _raw_post(sk)                       # 无 token → 401
        assert "401" in first.split("\r\n")[0], first.split("\r\n")[0]
        second = _raw_post(sk, tok="s3cret")        # 同一条连接重试 → 必须是 200
        assert "200" in second.split("\r\n")[0], \
            f"401 之后同连接重试必须正常——被拒的请求没吞掉 body：{second.splitlines()[0]}"
        assert "latent_search" in second, "重试那发要真的拿到工具表"
        sk.close()
        #     413 分支同形（超限也要吞）：谎报一个超大 Content-Length 但不发那么多，
        #     server 该在读之前就拒掉，且连接不许被污染
        sk = _socket.create_connection(("127.0.0.1", httpd.server_address[1]))
        sk.settimeout(10)
        sk.sendall((f"POST /mcp HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret\r\n"
                    f"Content-Length: {_HTTP_BODY_LIMIT + 1}\r\n\r\n").encode())
        #     ⚠ 收响应一律走 `_recv_http`，不许 `sk.recv()` 一发了事——理由见 18c
        assert "413" in _recv_http(sk).split("\r\n")[0]
        sk.close()

        # 18c.【chunked 明确不支持，且报错指对方向·变异靶心】（2026.08.03 外部实测）
        #     原先走到"请求体不是合法的 UTF-8 JSON"，把人往「我 JSON 写错了」引，
        #     真因是传输编码不匹配——跟 supergateway 时代「默认 SSE 与客户端不匹配」
        #     同形物。变异：把 Transfer-Encoding 那一支删掉 → 这条红
        #     ⚠ **必须走 `_recv_http` 按 Content-Length 收满**（2026.08.04「自检偶发红」
        #     那单的根因）：`_send` 先冲响应头、再写 body 是两段，单发 `recv` 常常只
        #     拿到头——于是查状态行的断言恒绿、查 body 的那条随机红，看起来就是
        #     「偶发红、复跑即绿、与本轮改动无关」。同日撞了四次都记成噪音。
        #     ⚠ 这条规矩 18b 的 `_recv_http` docstring 里早写着，这里当时没照着用。
        sk = _socket.create_connection(("127.0.0.1", httpd.server_address[1]))
        sk.settimeout(10)
        sk.sendall((f"POST /mcp HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret\r\n"
                    f"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
                    ).encode() + f"{len(raw):x}\r\n".encode() + raw + b"\r\n0\r\n\r\n")
        ck = _recv_http(sk)
        assert "501" in ck.split("\r\n")[0], f"chunked 要回 501 不是 400：{ck.splitlines()[0]}"
        assert "Transfer-Encoding" in ck and "JSON 写错" in ck, \
            "报错必须指向传输编码，并明说不是 JSON 的问题——指错方向就是这条的病灶"
        sk.close()
        httpd.shutdown()

    # 18d.【非 ASCII token 拒绝起动·变异靶心】（2026.08.03 外部实测）：中文口令
    #     server 起得来、横幅照打，但 HTTP 头是 latin-1，客户端发不出去；
    #     compare_digest 对非 ASCII str 直接抛 TypeError → 500。失败形态是
    #     「看起来起来了、就是连不上」，所以在起动这一步拦。
    #     变异：把 token.encode("ascii") 那一支删掉 → 这条红
    try:
        http_bind_guard("127.0.0.1", "口令abc")
        assert False, "非 ASCII token 必须拒绝起动——不然失败形态是静默的"
    except ValueError as e18b:
        assert "ASCII" in str(e18b), "报错要说清是 ASCII 的问题并给修法"
    http_bind_guard("127.0.0.1", "s3cret-2026")     # ASCII 照常放行

    # 18f.【非回环绑定多打一行 TLS 提醒·真进程，两个绑法都跑】（2026.08.04 外部实测
    #     促成）：`http_bind_guard` 挡的是"非回环裸跑不配 token"，**不挡"没有 TLS"**，
    #     于是配了 token 的用户走在裸 HTTP 暴露公网的路上、全程没人提醒过他。
    #     ⚠ **必须起真进程**：提醒是在 `__main__` 里打的，只断纯函数就是"函数绿、
    #     生产路径死"那张脸——把 `__main__` 里那两行删掉，纯函数断言一条都不会红。
    #     ⚠ **两个绑法都要跑**：只跑非回环那次证明不了"回环时不吵"。
    #     ⚠ **非回环那次带着 token 跑**：提醒不许看 token（token 与 TLS 是两件事），
    #     做成"有 token 就不提示"这一格要红。
    #     ⚠ 两次都断"横幅在"：否则进程压根没起来也能让"不含 TLS"那条恒真（假绿）。
    #     变异：删掉 `__main__` 里打 notice 那两行 / 让 http_tls_notice 恒返回 None /
    #           改成 token 已配就不打 → 各自红
    def run_banner(corpus_dir, bind, *extra):
        """起真进程跑 `--http`，收横幅那几行，然后掐掉。返回 stderr 文本。"""
        proc = subprocess.Popen(
            [sys.executable, str(here / "mcp_server.py"), "--corpus", str(corpus_dir),
             "--http", bind, *extra],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        got = []
        pump = threading.Thread(target=lambda: got.extend(proc.stderr), daemon=True)
        pump.start()
        deadline = time.time() + 20
        while time.time() < deadline and not any("语料变化自动重读" in x for x in got):
            time.sleep(0.05)
        time.sleep(0.5)          # 提醒行紧跟在横幅后面，给它落地的时间
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        pump.join(timeout=5)
        return "".join(got)

    with tempfile.TemporaryDirectory() as td:
        (_P(td) / "timeline").mkdir()
        (_P(td) / "timeline" / "window_01_2026-08-01.md").write_text(
            "# 第1个窗口 · 2026-08-01\n\n## 2026-08-01 记\n试养了一盆绿萝。\n"
            "当下状态：长势正常。\n", encoding="utf-8")
        out_pub = run_banner(td, "0.0.0.0:0", "--token", "s3cret-2026")
        assert "Streamable HTTP 服务在" in out_pub, \
            f"非回环 + token 必须照常起动（只提示、不拒绝）：{out_pub}"
        assert "TLS" in out_pub, \
            f"绑非回环要多打一行 TLS 提醒——配了 token 也照打：{out_pub}"
        assert "127.0.0.1" in out_pub and "反向代理" in out_pub, \
            f"提醒里要给出修法（绑回环 + 反代管 TLS），不能只说一句「有风险」：{out_pub}"
        out_lo = run_banner(td, "127.0.0.1:0")
        assert "Streamable HTTP 服务在" in out_lo, \
            f"回环裸跑照常起动（反代在前的形态）：{out_lo}"
        assert "TLS" not in out_lo, f"回环上不许吵这一句：{out_lo}"

    # 18i.【独立索引目录也要触发 HTTP 自动重读】主语料没有变化，只往第二根放入
    #      摘要；下一次请求必须重建并命中。只测 loader 能读两根不够：旧指纹仍只盯
    #      corpus 时，服务会安静地永远看不见这次更新。
    with tempfile.TemporaryDirectory() as td18i:
        root18i = _P(td18i)
        corpus18i = root18i / "corpus"
        index18i = root18i / "bundle" / "memory" / "index"
        (corpus18i / "timeline").mkdir(parents=True)
        index18i.mkdir(parents=True)
        (corpus18i / "timeline" / "window_01_2026-08-01.md").write_text(
            "## 咖啡机旧记录\n一开始怀疑加热管。\n", encoding="utf-8")
        source18i, loader18i = make_corpus_loader(corpus18i, index_dir=index18i)
        srv18i = MemoryServer(index=loader18i(), thread_store=ThreadStore(),
                              corpus_dir=corpus18i, source_dirs=source18i,
                              loader=loader18i)
        httpd18i = make_http_server(srv18i, host="127.0.0.1", port=0,
                                external_debounce=0)
        threading.Thread(target=httpd18i.serve_forever, daemon=True).start()

        def call18i(query):
            payload = json.dumps({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "latent_search", "arguments": {"query": query}},
            }, ensure_ascii=False).encode("utf-8")
            request = urllib.request.Request(
                f"http://127.0.0.1:{httpd18i.server_address[1]}/mcp",
                data=payload, headers={"Content-Type": "application/json",
                                       "Accept": "application/json"})
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.read().decode("utf-8")

        before18i = call18i("咖啡机 加热管 保险丝")
        assert "不是加热管" not in before18i, "摘要还没落盘前不许凭空命中"
        (index18i / "topic_咖啡机_2026-08-09.md").write_text(
            "## 咖啡机主题线\n最后确认故障是保险丝，不是加热管。\n",
            encoding="utf-8")
        after18i = call18i("咖啡机 加热管 保险丝")
        assert "不是加热管" in after18i, \
            f"第二根变化后下一请求必须自动重读：{after18i}"
        httpd18i.shutdown()

    # 18e.【自动重读不许吞掉同窗口的手动上传·变异靶心】（2026.08.03 外部评审的竞态）：
    #     原先 handle 之后无条件重算指纹，于是一次 latent_append 与用户手动上传
    #     落在同一个请求窗口时，那次上传被自己的刷新吞掉、**再也不触发重读**——
    #     正好是这个特性要治的静默形态。改法是只把 server 自己写过的路径折进基线。
    #     变异：把 written_paths 那套换回 state["sig"] = _corpus_signature(...) → 这条红
    with tempfile.TemporaryDirectory() as td:
        (_P(td) / "timeline").mkdir()
        (_P(td) / "timeline" / "window_01_2026-08-01.md").write_text(
            "# 第1个窗口 · 2026-08-01\n\n## 2026-08-01 记\n养了绿萝。\n"
            "当下状态：正常。\n", encoding="utf-8")
        loader18e = lambda: load_corpus(td)
        srv18e = MemoryServer(index=loader18e(), thread_store=ThreadStore(),
                              corpus_dir=td, loader=loader18e)
        httpd18e = make_http_server(srv18e, host="127.0.0.1", port=0, token="s3cret",
                                external_debounce=0)
        threading.Thread(target=httpd18e.serve_forever, daemon=True).start()
        b18e = f"http://127.0.0.1:{httpd18e.server_address[1]}/mcp"

        def call18e(payload):
            rq = urllib.request.Request(b18e, data=json.dumps(payload).encode(),
                                        method="POST")
            rq.add_header("Authorization", "Bearer s3cret")
            with urllib.request.urlopen(rq, timeout=10) as r:
                return r.read().decode("utf-8")

        # ⚠ **上传必须落在 handle 期间**，这才是竞态窗口：写在请求之前的话，
        #   do_POST 的前置指纹检查当场就逮住它，反而测不到这一格（第一版夹具
        #   就这么造错了，变异不红——夹具错了跟钉子失效长得一模一样）。
        real_handle, done18e = srv18e.handle, []

        def handle_then_upload(msg, now=None, hidden_ok=False):
            r = real_handle(msg, now=now, hidden_ok=hidden_ok)
            if not done18e:                  # 只插一次
                done18e.append(1)
                (_P(td) / "timeline" / "window_09_2026-08-02.md").write_text(
                    "# 第9个窗口 · 2026-08-02\n\n## 2026-08-02 记\n"
                    "手动上传：买了折叠望远镜。\n当下状态：还没开箱。\n",
                    encoding="utf-8")
            return r

        srv18e.handle = handle_then_upload
        call18e({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                 "params": {"name": "latent_append",
                            "arguments": {"text": "顺手记一条别的。",
                                          "current_state": "无。"}}})
        srv18e.handle = real_handle
        got18e = call18e({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                          "params": {"name": "latent_search",
                                     "arguments": {"query": "望远镜"}}})
        assert "折叠望远镜" in got18e, \
            "同窗口里的手动上传不许被自己的写回吞掉——吞掉就再也不重读了（静默）"
        httpd18e.shutdown()

    # 18g.【被拒的请求在服务端要留一行·四个靶心】（2026.08.04 立卡）：八种拒绝的
    #     原因 `_deny` 每条都写清楚了，但那句话只进**响应体**，多数 MCP 客户端不显示；
    #     服务端 `log_message` 整个静音，于是**两头都不说话**，八种原因在用户那里
    #     长成同一个样子（「连不上」）。落点只有 `_deny` 一处（八条全走它）。
    #     ⚠ **靶心二必须跟靶心一一起跑**：只跑靶心一的话，「正确实现」与「把
    #     `log_message` 的静音整个掀掉」在证据上长得一模一样。
    #     ⚠ 取证靠把 `sys.stderr` 换成 StringIO（`print(..., file=sys.stderr)` 每次
    #     现查属性，替换全局有效）。这一格在进程内起 server，**不走起动横幅**，
    #     所以捕到的行就是请求行本身；靶心二据此断"一行都没有"。
    #     变异：① 删掉 `_deny` 里那行 `self._log_deny(...)` → 靶心一红；
    #           ② 把 `_log_deny` 里的 `urlsplit(...).path` 换回 `self.path` → 靶心三红；
    #           ③ 删掉 `_settle_locked` 里返回「另有 X 条」那一行（只保留上限压制）
    #              → 靶心四红。
    import socket as _socket18g
    with tempfile.TemporaryDirectory() as td:
        (_P(td) / "timeline").mkdir()
        (_P(td) / "timeline" / "window_01_2026-08-01.md").write_text(
            "# 第1个窗口 · 2026-08-01\n\n## 2026-08-01 记\n试养了一盆绿萝。\n"
            "当下状态：长势正常。\n", encoding="utf-8")
        loader18g = lambda: load_corpus(td)
        srv18g = MemoryServer(index=loader18g(), thread_store=ThreadStore(),
                              corpus_dir=td,
                              retractions_path=_P(td) / ".retractions.json",
                              loader=loader18g)
        httpd18g = make_http_server(srv18g, host="127.0.0.1", port=0, token="s3cret",
                                external_debounce=0)
        threading.Thread(target=httpd18g.serve_forever, daemon=True).start()
        port18g = httpd18g.server_address[1]
        b18g = f"http://127.0.0.1:{port18g}"

        def hit18g(path="/mcp", tok="s3cret", origin=None, method="POST", body=None,
                   accept=None):
            req = urllib.request.Request(b18g + path, data=body, method=method)
            if tok:
                req.add_header("Authorization", f"Bearer {tok}")
            if origin:
                req.add_header("Origin", origin)
            if accept:
                req.add_header("Accept", accept)
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                e.read()
                return e.code

        def cap18g(fn):
            """跑一段，返回它在 stderr 上留下的全部文本。"""
            buf, old = io.StringIO(), sys.stderr
            sys.stderr = buf
            try:
                fn()
            finally:
                sys.stderr = old
            return buf.getvalue()

        good18g = json.dumps({"jsonrpc": "2.0", "id": 1,
                              "method": "tools/list"}).encode("utf-8")

        #     靶心一（要说话）：401/403/404/405 各发一次 → **各出现一行**，
        #     且那行同时含状态码、方法、路径、客户端 IP。
        #     ⚠ 判的是四条各自出现，不是"stderr 非空"。
        def _four():
            assert hit18g(tok="wrong", body=good18g) == 401
            assert hit18g(origin="https://evil.example", body=good18g) == 403
            assert hit18g(path="/nope", method="GET") == 404
            # ⚠ 要 405 就得**明确说只收 JSON**：不带 Accept 的 GET 现在拿到的是
            # 一条空长流（2026.08.07 起），urllib 会挂在那儿读到天荒地老
            assert hit18g(method="GET", accept="application/json") == 405

        out18g = cap18g(_four)
        for code18g, meth18g, path18g in (("401", "POST", "/mcp"), ("403", "POST", "/mcp"),
                                          ("404", "GET", "/nope"), ("405", "GET", "/mcp")):
            hits = [ln for ln in out18g.splitlines()
                    if ln.startswith(f"被拒 {code18g} ")]
            assert len(hits) == 1, f"{code18g} 要在 stderr 上留且只留一行：{out18g!r}"
            assert meth18g in hits[0] and f" {path18g} " in hits[0] \
                and "127.0.0.1" in hits[0], \
                f"那一行要同时含方法、路径、客户端 IP：{hits[0]!r}"

        #     靶心二（不许多说）：一次正常往返 → stderr 上**不出现任何请求行**。
        #     断的是"一个字符都没有"：`log_message` 的静音一旦被掀掉，
        #     这里会冒出 `"POST /mcp HTTP/1.1" 200 -` 那种访问日志。
        def _ok():
            assert hit18g(body=json.dumps(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                 "params": {"name": "latent_search",
                            "arguments": {"query": "绿萝"}}}).encode("utf-8")) == 200, \
                "正常的 tools/call 该 200——它不 200 的话下面那条恒真（假绿）"

        ok18g = cap18g(_ok)
        assert ok18g == "", \
            f"正常请求不许留痕——`log_message` 的静音不许被掀掉：{ok18g!r}"

        #     靶心三（不许说漏嘴）：三条硬边界各钉一枚哨兵。
        def _leak():
            assert hit18g(tok="wrong-SENTINELA", body=good18g) == 401
            assert hit18g(path="/nope?token=SENTINELB", method="GET") == 404
            assert hit18g(body=b"{not json SENTINELC") == 400

        leak18g = cap18g(_leak)
        assert "SENTINELA" not in leak18g, f"Authorization 一个字符都不许进日志：{leak18g!r}"
        assert "SENTINELB" not in leak18g, \
            f"路径要剥掉 query（有客户端把 token 塞 ?token=）：{leak18g!r}"
        assert "SENTINELC" not in leak18g, \
            f"请求体不许进日志（里面是 latent_search 的问句／latent_append 的正文）：{leak18g!r}"
        n404 = [ln for ln in leak18g.splitlines() if ln.startswith("被拒 404 ")]
        assert len(n404) == 1 and " /nope " in n404[0], \
            f"剥完 query 那行的路径要正好是 /nope：{n404!r}"

        #     靶心四（上限不静默）：一个窗口内连发 200 条被拒 → 逐条行 ≤ 60，
        #     **且出现「另有 140 条」那一行**（数目对得上）。压掉不说等于用一个
        #     新的静默去修一个旧的静默。
        #     ⚠ 窗口临时缩短到 5 秒，否则要等一分钟；同时**断这 200 发确实落在
        #     一个窗口里**——夹具太慢导致窗口翻页，跟"上限失效"长得一样。
        old_win = _HTTP_DENY_LOG_WINDOW
        globals()["_HTTP_DENY_LOG_WINDOW"] = 5.0
        try:
            buf18g, old_err = io.StringIO(), sys.stderr
            sys.stderr = buf18g
            try:
                t018g = time.monotonic()

                def burst_one():
                    """一条 keep-alive 连接上连发 20 个 404。
                    ⚠ **10 条连接并发发**：单连接串行跑 200 发要 8 秒多
                    （每发都吃一次 delayed-ACK，回环上实测 ~43ms），会跨出窗口。"""
                    sk = _socket18g.create_connection(("127.0.0.1", port18g))
                    sk.settimeout(10)
                    for _ in range(20):
                        sk.sendall(b"GET /nope HTTP/1.1\r\nHost: x\r\n\r\n")
                        _recv_http(sk)    # 按 Content-Length 收满，理由见 18b
                    sk.close()

                ths18g = [threading.Thread(target=burst_one) for _ in range(10)]
                for t in ths18g:
                    t.start()
                for t in ths18g:
                    t.join(timeout=20)
                burst18g = time.monotonic() - t018g
                # 溢出那行由定时器在窗口末尾补打，等它
                dead18g = time.monotonic() + 12
                while time.monotonic() < dead18g and "另有" not in buf18g.getvalue():
                    time.sleep(0.05)
            finally:
                sys.stderr = old_err
            burst_out = buf18g.getvalue()
        finally:
            globals()["_HTTP_DENY_LOG_WINDOW"] = old_win
        assert burst18g < 4.0, \
            f"夹具太慢：这 200 发没落在同一个 5 秒窗口里（用了 {burst18g:.1f}s），" \
            f"下面的 60／140 不作数——先修夹具，别当成上限失效"
        each18g = [ln for ln in burst_out.splitlines() if ln.startswith("被拒 ")]
        assert len(each18g) == _HTTP_DENY_LOG_MAX, \
            f"逐条行要正好压到上限 {_HTTP_DENY_LOG_MAX} 行，实得 {len(each18g)}"
        assert f"过去一分钟另有 {200 - _HTTP_DENY_LOG_MAX} 条被拒未逐条列出" in burst_out, \
            f"压掉的条数必须说出来，且数目对得上：{burst_out!r}"
        httpd18g.shutdown()

    # 18h.【客户端拿 405 不回退就卡死 → 按 Accept 给它要的形态】（2026.08.07 立卡）。
    #      两条独立的卡点，此前**在用户那头长成同一个样子**（「连不上」）：
    #      ① GET 建长流、收到 405 却不改用 POST 的客户端会一直等；② 只认 SSE 响应体的客户端
    #      收到 application/json 接不上——而 ② 是 2xx，`_deny` 够不着，
    #      **服务端日志上一个字都没有**，比 ① 还阴。
    #      ⚠ **这一格全程不许用 urllib**：长流没有 Content-Length，`r.read()`
    #      会一直读到流关闭，自检当场挂死。走 http.client 并按字节数读。
    #      ⚠ **真机那半量不到**：手上没有那个卡死的客户端，也没有 Kelivo／Operit
    #      环境。这十条绿只证明**服务端形态已具备**，不证明「哪个客户端接上了」。
    #      变异：① 把 do_POST 的 Accept 分支删掉 → 判据 1 红；
    #            ② 把那个分支改成「只要有 text/event-stream 就回 SSE」→ 判据 2 红
    #               （这是最容易写出来的错版本，它会把已经跑通的客户端带坏）；
    #            ③ 把 do_GET 里「没带 Accept 也给流」那一支删掉 → 判据 5 红；
    #            ④ 把 _HTTP_SSE_MAX_STREAMS 那道闸删掉 → 判据 8 红。
    import http.client as _httpc18h
    with tempfile.TemporaryDirectory() as td18h:
        c18h = _P(td18h)
        (c18h / "a.md").write_text("## 一\n试养了一盆绿萝。\n", encoding="utf-8")
        loader18h = lambda: load_corpus(c18h)

        def _mk18h(sse_stream=True):
            srv = MemoryServer(index=loader18h(), thread_store=ThreadStore(),
                               corpus_dir=c18h, loader=loader18h)
            httpd = make_http_server(srv, host="127.0.0.1", port=0,
                                     sse_stream=sse_stream)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            return httpd, httpd.server_address[1]

        def _conn18h(port, method, accept, body=None, path="/mcp"):
            """发一发、把响应对象原样交出去（**不读 body**，长流要按字节读）。"""
            conn = _httpc18h.HTTPConnection("127.0.0.1", port, timeout=10)
            headers = {"Content-Type": "application/json"}
            if accept is not None:
                headers["Accept"] = accept
            conn.request(method, path, body=body, headers=headers)
            return conn, conn.getresponse()

        httpd18h, port18h = _mk18h()
        lst18h = json.dumps({"jsonrpc": "2.0", "id": 1,
                             "method": "tools/list"}).encode("utf-8")
        try:
            # 判据 1：只要 SSE 的 POST → 单事件 SSE，且**能解回原来那条响应**
            #         （只断 Content-Type 不够：包错格式一样是接不上）
            cn, r = _conn18h(port18h, "POST", "text/event-stream", body=lst18h)
            assert r.status == 200 and \
                r.getheader("Content-Type", "").startswith("text/event-stream"), \
                f"只要 SSE 的 POST 得回 SSE：{r.status} {r.getheader('Content-Type')}"
            raw18h = r.read().decode("utf-8")
            cn.close()
            assert raw18h.startswith("event: message\ndata: ") and raw18h.endswith("\n\n"), \
                f"SSE 帧形状不对：{raw18h!r}"
            assert "latent_search" in json.dumps(
                json.loads(raw18h.split("data: ", 1)[1].strip()), ensure_ascii=False), \
                f"data: 那行要是原样那条 JSON-RPC 响应：{raw18h!r}"

            # 判据 2（回归护栏，**这一条比 1 重要**）：规格要求客户端两个都写，
            #         那种客户端**现在是跑通的**，不许被上面那条带坏
            for acc18h in ("application/json, text/event-stream",
                           "text/event-stream, application/json;q=0.9",
                           "*/*"):
                cn, r = _conn18h(port18h, "POST", acc18h, body=lst18h)
                got18h = r.getheader("Content-Type", "")
                r.read()
                cn.close()
                assert got18h.startswith("application/json"), \
                    f"Accept={acc18h!r} 时必须照旧回 JSON，实得 {got18h!r}"
            # 判据 3：压根没带 Accept → 照旧回 JSON
            cn, r = _conn18h(port18h, "POST", None, body=lst18h)
            got18h = r.getheader("Content-Type", "")
            r.read()
            cn.close()
            assert got18h.startswith("application/json"), \
                f"没带 Accept 的 POST 照旧回 JSON，实得 {got18h!r}"

            # 判据 4／5：GET 空长流——要 SSE 的、以及**没带 Accept 的懒客户端**
            for acc18h in ("text/event-stream", None):
                cn, r = _conn18h(port18h, "GET", acc18h)
                assert r.status == 200 and \
                    r.getheader("Content-Type", "").startswith("text/event-stream"), \
                    f"Accept={acc18h!r} 的 GET 要给长流：{r.status}"
                assert r.read(6) == b": ok\n\n", "首字节要立刻给「流建起来了」的凭据"
                cn.close()

            # 判据 6：心跳真的发（把间隔临时调小；handler 每轮现读全局，所以生效）。
            # ⚠ **必须 finally 还原**：漏还原的话后面几条会跟着变慢，且没人会红
            old_hb18h = _HTTP_SSE_HEARTBEAT
            globals()["_HTTP_SSE_HEARTBEAT"] = 0.2
            try:
                cn, r = _conn18h(port18h, "GET", "text/event-stream")
                assert r.read(6) == b": ok\n\n"
                assert r.read(13) == b": keepalive\n\n", \
                    "没有心跳的话，反代和运营商网络会把这条流静默掐掉"
                cn.close()
            finally:
                globals()["_HTTP_SSE_HEARTBEAT"] = old_hb18h

            # 判据 8：开满之后第 N+1 条要 405，不许无限堆线程。
            # ⚠ **响应对象也得攥住，不能只留 conn**（写第一版时在这儿栽了一次，
            # 而且症状看着像产品缺陷）：`Connection: close` 的响应 `will_close`
            # 为真，上一轮那个 HTTPResponse 一被 GC 就把 socket 关了，服务端当场
            # 把名额还回去 → 第 5 条拿到 200，看起来像"闸没生效"。
            # 顺带这也**正面证明了名额是即时释放的**（select 那半在干活）。
            held18h = []
            try:
                for _ in range(_HTTP_SSE_MAX_STREAMS):
                    cn, r = _conn18h(port18h, "GET", "text/event-stream")
                    assert r.read(6) == b": ok\n\n"
                    held18h.append((cn, r))
                cn, r = _conn18h(port18h, "GET", "text/event-stream")
                assert r.status == 405, f"长流开满之后要回 405，实得 {r.status}"
                r.read()
                cn.close()
            finally:
                for cn, _r18h in held18h:
                    cn.close()
        finally:
            httpd18h.shutdown()

        # 判据 9：--no-sse-stream 起的 server 退回旧行为（恒 405）
        httpd18h2, port18h2 = _mk18h(sse_stream=False)
        try:
            cn, r = _conn18h(port18h2, "GET", "text/event-stream")
            assert r.status == 405, f"--no-sse-stream 下 GET 恒 405，实得 {r.status}"
            r.read()
            cn.close()
        finally:
            httpd18h2.shutdown()

    # 19. CLI 入口必须把 stdout 锁成 UTF-8（`--doctor` 打的是中文报告）。第 8 项
    #     锁的是 stdio 传输那条流（serve_stdio 自己包 UTF-8），管不到 `print`。
    #     ⚠ **在 Linux／默认 UTF-8 的机器上这条恒真，在那儿跑不算验过**：变异要在
    #     `PYTHONIOENCODING=gbk` 下跑——删掉 `__main__` 里的
    #     `sys.stdout.reconfigure(...)` 必须转红，加回去复绿。
    assert (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") == "utf8", \
        f"CLI 入口没把 stdout 锁成 UTF-8（当前 {sys.stdout.encoding}）：" \
        "中文 Windows（cp936）下 --doctor 遇到 emoji 会 UnicodeEncodeError"

    # 20.【时区穿到进程级·靶心】（2026.08.04 手机 Connector 真机事故，任务卡
    #     「写回时区与跨日归窗」）。**前面 memory_retrieval／session_recall 的断言
    #     喂的都是直接构造的 TimeContext，够不着"CLI 那个值有没有真的接上"**——
    #     而事故现场坏的正是接线那一层（服务器压根没有这个概念）。所以这一项走
    #     真进程，从 `--timezone` 一路断到写出来的文件名、H2 与召回标签。
    #     四格矩阵：UTC 宿主／东八区用户 × 当场／重启。
    from time_context import tzdb_available as _tzdb
    east8_20 = "Asia/Shanghai" if _tzdb() else "UTC+08:00"    # 采集条件见 time_context
    epoch20 = datetime(2026, 8, 3, 18, 5, 0, tzinfo=_dt_tz.utc).timestamp()   # 东八区 08-04 02:05
    with tempfile.TemporaryDirectory() as td20:
        corpus20 = _P(td20) / "corpus"
        (corpus20 / "timeline").mkdir(parents=True)
        index20 = _P(td20) / "index"
        index20.mkdir()
        srv20 = MemoryServer(index=MemoryIndex().build(), thread_store=ThreadStore(),
                             corpus_dir=corpus20, time_context=TimeContext(east8_20),
                             index_dir=index20, source_dirs=(corpus20, index20))
        r20 = srv20.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                            "params": {"name": "latent_append",
                                       "arguments": _append_args("凌晨两点记下的一件事。",
                                                                 "记完了。", epoch20,
                                                                 TimeContext(east8_20))}},
                           now=epoch20)
        assert not r20["result"]["isError"], r20
        assert "2026-08-04" in r20["result"]["content"][0]["text"], \
            f"回执里的文件名该是用户自然日：{r20['result']['content'][0]['text']}"
        #    a) 当场：latent_search 标的日期就是用户自然日（宿主在 UTC 也一样）
        s20 = srv20.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                            "params": {"name": "latent_search",
                                       "arguments": {"query": "凌晨两点记下的"}}})
        assert "[2026.08.04" in s20["result"]["content"][0]["text"], \
            f"当场检索的标签该是 08-04：{s20['result']['content'][0]['text']}"
        #    b) 重启：换个新进程态的 server 从盘上重建，四处日期仍要一致
        srv20b = MemoryServer(index=load_corpus((corpus20, index20)), thread_store=ThreadStore(),
                              corpus_dir=corpus20, time_context=TimeContext(east8_20),
                              index_dir=index20, source_dirs=(corpus20, index20))
        b20 = srv20b.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                             "params": {"name": "latent_session_start", "arguments": {}}})
        assert "[2026.08.04" in b20["result"]["content"][0]["text"], \
            f"重启后的换窗召回该还是 08-04：{b20['result']['content'][0]['text']}"
        #    c) 走真进程：--timezone 非法值必须非零退出，不许静默退 UTC
        code20, out20 = run_doctor(td20, "--corpus", "corpus", "--timezone", "Asia/Shenzhen")
        assert code20 != 0 and "Asia/Shenzhen" in out20, \
            f"非法时区该报错退出（静默退 UTC 就是把这张卡的缺陷留回去）：{code20} / {out20}"
        #    d) 走真进程：没配 --timezone 时 --doctor 必须报 ⚠ 并打出实际在用的时区
        code20b, out20b = run_doctor(td20, "--corpus", "corpus")
        assert "⚠ 时区" in out20b and "没配 --timezone" in out20b, \
            f"没配时区要报 ⚠，这是那次事故唯一会露头的地方：{out20b}"
        assert "doctor 是独立进程" in out20b and "服务进程配过不算" in out20b, \
            f"时区 WARN 必须说明 doctor 只看自己命令行：{out20b}"
        #    ⚠ 默认值改成东八区之后（2026.08.05 拍板），这一格**不许降成 ✓**：
        #    对东八区以外的使用者它就是错的，降成 ✓ 等于给可能错的日期发合格证
        assert "Asia/Shanghai" in out20b or "UTC+08:00" in out20b, \
            f"没配时也要打出实际在用的默认时区，不能只说「没配」：{out20b}"
        assert code20b == 0, "⚠ 不算失败（能用，只是会悄悄变差），退出码仍该是 0"
        #    e) 配了就该是 ✓ 且报出名字——用户要能一眼认出服务器认的是不是他那个时区
        code20c, out20c = run_doctor(td20, "--corpus", "corpus", "--timezone", east8_20)
        assert f"✓ 时区：{east8_20}" in out20c and code20c == 0, \
            f"配了时区该报 ✓ 并写出名字：{out20c}"

        #    f) 没显式配置且宿主探测值不同：两边的值必须同时露头；同值／探测失败不吵。
        #       stdio 常丢 stderr，所以同一句还必须进入 initialize instructions。
        tz_notice20 = timezone_default_notice("Asia/Shanghai", "UTC")
        assert tz_notice20 and "UTC" in tz_notice20 and "Asia/Shanghai" in tz_notice20, \
            f"时区差异提醒要把探测值与生效值都打出来：{tz_notice20!r}"
        assert timezone_default_notice("Asia/Shanghai", "Asia/Shanghai") is None
        assert timezone_default_notice("Asia/Shanghai", None) is None
        srv20c = MemoryServer(index=MemoryIndex().build(), startup_notice=tz_notice20)
        init20c = srv20c.handle({"jsonrpc": "2.0", "id": 4, "method": "initialize",
                                 "params": {}})
        assert tz_notice20 in init20c["result"]["instructions"], \
            "stdio 客户端看不到 stderr 时，时区提醒仍要随 initialize instructions 送进去"

    # 21.【启动失败要给人话、给出口，stdio 那条路上还要从协议里说得出来】
    #     （2026.08.06，任务卡「服务端起不来时全是裸堆栈」）。
    #     ⚠ **必须起真进程**：这几条全在 `__main__` 的分派里，纯函数断言盖不到——
    #     把 `__main__` 里的 try/except 拆掉，只断 `startup_failure_report` 照样全绿，
    #     那正是"函数绿、生产路径死"那张脸（同 18f 的理由）。
    #     ⚠ **三条失败各造一次且互不串**：每一格既断"自己那句话在"，也断
    #     "另外两条的话不在"——只断前者的话，一个把三条都印一遍的实现也是绿的。
    #     ⚠ **这一项验的是「协议里说得出来」，不是「用户界面上看得见」**：
    #     靶心二那半要拿真客户端（Operit／Claude Code）故意造一次失败、看它界面上
    #     出现了什么，**我们在终端里看到了不算**。别把这一项读成靶心二已经验过。
    #     变异：删掉 __main__ 里的 try/except（回到裸堆栈）/ 让 _startup_failed 直接
    #           sys.exit 不起降级壳 / 三条话术合并成一句 → 各自红
    #     【本轮补的未知加载异常靶心】`_looks_offline()` 认不出的异常不能再被
    #     自信地说成「语料／--corpus 有问题」。2026.08.06 真机夹具用中文 API key
    #     撞出 UnicodeEncodeError，语料完全没坏，旧兜底却把人引去查语料。
    #     缺 fastembed 不许说成“没网”：装进 venv、配置却指向 venv 外的解释器时，联网解决不了。
    #     变异：把 ImportError 并回 _looks_offline → 这条红。
    missing21 = startup_failure_report("load", ImportError("no fastembed", name="fastembed"), embed=True)
    assert "没装" in missing21 and "fastembed" in missing21 and "没网" not in missing21, \
        f"缺库要直说缺库，不许引去查网络：{missing21!r}"
    unknown_load21 = startup_failure_report(
        "load", UnicodeEncodeError("latin-1", "中", 0, 1, "合成配置编码错误"),
        embed=True)
    assert "语料读不进来" not in unknown_load21 and "--corpus 指的目录不对" not in unknown_load21, \
        f"未知加载异常不许再冒充已确诊的语料错误：{unknown_load21!r}"
    assert "无法判断" in unknown_load21 and "配置" in unknown_load21 and \
        "依赖" in unknown_load21 and "语料" in unknown_load21, \
        f"未知加载异常要如实列出未决方向，不许只剩一句空泛失败：{unknown_load21!r}"
    assert "--doctor" in unknown_load21 and "完整报错" in unknown_load21, \
        f"中性提示仍要给可行动出口：先体检，再看完整报错：{unknown_load21!r}"

    _MARK21 = {                       # 三条各自的指纹（判据先写下来，再开始数）
        1: "embedding 模型",          # 表里第 1 条：--embed 档，模型没下过 ＋ 没网
        3: "被别的进程占着",           # 表里第 3 条：--http 端口被占
        4: "正在读语料建索引",         # 表里第 4 条：语料大、加载慢（不是失败，只要求有话说）
    }
    # ⚠ 编号照任务卡那张表，**故意不重排**（②已划掉也不把③④提上来）：
    # 重排会让别处对「②」的引用悄悄指向另一条。

    def _only21(text, want):
        """断言 `want` 那条的指纹在、另外两条的不在。"""
        assert _MARK21[want] in text, f"第 {want} 条要说出自己那句人话：{text!r}"
        for other, mark in _MARK21.items():
            if other != want:
                assert mark not in text, \
                    f"第 {want} 条串出了第 {other} 条的话（「{mark}」）：{text!r}"

    import socket as _socket21
    with tempfile.TemporaryDirectory() as td21:
        corpus21 = _P(td21) / "corpus"
        (corpus21 / "timeline").mkdir(parents=True)
        (corpus21 / "timeline" / "window_01_2026-06-01.md").write_text(
            "## 起不来的那天\n服务端一句话都不说，只有一段堆栈。\n", encoding="utf-8")
        logdir21 = _P(td21) / "logs"

        def run_startup21(*argv, stdin_text=None, env_extra=None, timeout=90):
            """起真进程，返回 (退出码, stdout, stderr)。"""
            env21 = dict(os.environ, MEMORY_MCP_LOG_DIR=str(logdir21))
            env21.update(env_extra or {})
            p21 = subprocess.run(
                [sys.executable, str(here / "mcp_server.py"),
                 "--corpus", str(corpus21), *argv],
                input=stdin_text, capture_output=True, text=True,
                encoding="utf-8", env=env21, timeout=timeout)
            return p21.returncode, p21.stdout, p21.stderr

        #    a) 表里第 3 条：`--http` 端口被占。**真占一个端口**，不是模拟异常。
        squat21 = _socket21.socket()
        # ⚠ 不许给占位 socket 开 SO_REUSEADDR：Windows 会允许
        # ThreadingHTTPServer 再绑同一端口，子进程真启动后卡在 serve_forever，
        # 夹具最终只会报 90 秒超时，根本没走到「端口被占」错误出口。
        squat21.bind(("127.0.0.1", 0))
        squat21.listen(1)
        busy_port21 = squat21.getsockname()[1]
        try:
            code21a, _, err21a = run_startup21("--http", f"127.0.0.1:{busy_port21}")
        finally:
            squat21.close()
        assert code21a != 0, "端口被占该非零退出（能起来才是问题）"
        assert "Traceback" not in err21a, \
            f"第 3 条不许再出现裸堆栈——这正是本卡要消灭的东西：{err21a!r}"
        _only21(err21a, 3)
        assert "lsof" in err21a and "--http 127.0.0.1:8766" in err21a, \
            f"第 3 条的出口要可照抄（换端口／查占用进程）：{err21a!r}"

        #    b) 表里第 1 条：`--embed` 拿不到模型。**用一个真的连不上的 endpoint**
        #       （刚关掉的本机端口 → ECONNREFUSED），不看这台机器装没装 fastembed——
        #       靠"本机恰好没装某个包"的夹具，等哪天装上了就会静默变绿。
        dead21 = _socket21.socket()
        dead21.bind(("127.0.0.1", 0))
        dead_port21 = dead21.getsockname()[1]
        dead21.close()
        embed_env21 = {"MEMORY_EMBED_ENDPOINT": f"http://127.0.0.1:{dead_port21}/v1/embeddings",
                       "MEMORY_EMBED_API_KEY": "x-selftest-not-a-real-key"}
        code21b, _, err21b = run_startup21(
            "--embed", "--embed-provider", "cloud:selftest-model",
            "--http", "127.0.0.1:0", env_extra=embed_env21)
        assert code21b != 0, "拿不到模型该非零退出（不许悄悄降级成不带向量那档）"
        assert "Traceback" not in err21b, f"第 1 条不许再出现裸堆栈：{err21b!r}"
        _only21(err21b, 1)
        assert "--step route --route zero-dep" in err21b, \
            f"第 1 条的出口要写清正确出口是重跑 --step route：{err21b!r}"
        assert "不要自己把配置里的 --embed 删掉" in err21b, \
            f"第 1 条必须挡住「手删 --embed」那条隐患（配置要与 init_state 记的路线一致）：{err21b!r}"

        #    c) 落盘：同一句话连完整堆栈写进 MEMORY_MCP_LOG_DIR 指的文件
        log21 = logdir21 / "last-startup-error.log"
        assert log21.exists(), f"启动失败要留一份可贴出来的报告：{logdir21}"
        text21 = log21.read_text(encoding="utf-8")
        assert "记忆协议服务端没能起来。" in text21 and "Traceback" in text21, \
            f"报告里人话与完整堆栈都要有（人话给用户，堆栈给排查）：{text21[:400]!r}"

        #    d) 【靶心二·代码那半】stdio 档失败时**不是死掉，而是起降级壳**，
        #       那段人话从协议里回出去（instructions ＋ 任何 tools/call 的 isError）。
        #       ⚠ 这只证明"协议里说得出来"；"用户界面上看得见"要真机验。
        req21 = "\n".join(json.dumps(m, ensure_ascii=False) for m in (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": PROTOCOL_VERSION, "clientInfo": {"name": "x"}}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "latent_search", "arguments": {"query": "随便查点什么"}}},
        )) + "\n"
        code21d, out21d, _ = run_startup21(
            "--embed", "--embed-provider", "cloud:selftest-model",
            stdin_text=req21, env_extra=embed_env21)
        resp21 = [json.loads(x) for x in out21d.splitlines() if x.strip()]
        assert len(resp21) == 3, \
            f"降级壳也要照常按协议逐条回（否则客户端还是只有「连接失败」四个字）：{out21d!r}"
        init21, list21, call21 = resp21
        assert init21["result"]["protocolVersion"] == PROTOCOL_VERSION, init21
        _only21(init21["result"]["instructions"], 1)
        assert "--step route --route zero-dep" in init21["result"]["instructions"], \
            "人话要进 instructions——客户端把它注入模型上下文，用户才看得到下一步"
        names21 = [t["name"] for t in list21["result"]["tools"]]
        assert names21 == ["memory_startup_error"], \
            f"⚠ 降级壳一个真工具都不许提供（提供了就是变相放宽检查）：{names21}"
        #       ⚠ 模型习惯性调 latent_search：那也必须回人话，不是「未知工具」
        assert call21["result"]["isError"] is True, \
            f"降级壳里任何调用都必须失败：{call21}"
        _only21(call21["result"]["content"][0]["text"], 1)
        assert code21d != 0, "壳退出时仍要非零——它不是一个能干活的服务"

        #    e) 表里第 4 条：慢的时候有话说（靶心四：stdio **只提示，不动加载时序**；--http 另见
        #       `_selftest_http_deferred_load`）。
        #       ⚠ 这条走函数级夹具而不是真进程：真造一份"大到会慢"的语料，
        #       跑一次要按分钟计，且多大会咬本来就没量过（任务卡第一节末那条）。
        buf21, old21 = io.StringIO(), sys.stderr
        sys.stderr = buf21
        try:
            done21 = slow_load_notice(thresholds=(0.05, 0.15))
            time.sleep(0.4)
            done21()
        finally:
            sys.stderr = old21
        _only21(buf21.getvalue(), 4)
        assert "没有卡死" in buf21.getvalue(), \
            f"第 4 条要正面答「不是卡死」——客户端那头看到的就是像卡死：{buf21.getvalue()!r}"
        #       不慢就不许出声（一进门就刷一行提示，是拿噪声冒充修好了）
        buf21b, old21b = io.StringIO(), sys.stderr
        sys.stderr = buf21b
        try:
            slow_load_notice(stream=buf21b, thresholds=(5.0, 30.0))()
            time.sleep(0.2)
        finally:
            sys.stderr = old21b
        assert buf21b.getvalue() == "", \
            f"加载够快时一个字都不许打：{buf21b.getvalue()!r}"

    # 22.【`被拒 405 GET` 那行要说清它到底是不是故障·三句补注各归各位】
    #     （2026.08.06 立，2026.08.07 按 `HTTP传输不看Accept` 那张卡扩成三句）。
    #     起因：Operit 连 Streamable HTTP 时先发 GET 建 SSE、收 405 后自动回退到 POST，
    #     **连接其实是成功的**，但日志上那行跟真失败长得一模一样——实测里差一点
    #     把一条通的路判成不通，所以在那行后面补了一句「这不是错误」。
    #     ⚠ **2026.08.07 起那句话不能单独存在了**：GET 默认给空长流之后，还会 405
    #     的只剩三种情形，而**只有第一种**是「不是错误」——
    #       ① 客户端明确只要 JSON（它本来就没想建长流）→ `_NOTE_405_FALLBACK`；
    #       ② `--no-sse-stream` 关着 → `_NOTE_405_OFF`（客户端若不回退就真的卡死）；
    #       ③ 长流开满 → `_NOTE_405_BUSY`。
    #     照抄第一句到②③上，就是**拿一个近似的东西冒充判据**（CLAUDE.md 第 10 条）：
    #     把真故障说成不是故障，而且不会报错。
    #     ⚠ **补注只准缀在 405 那一行**：401/403/404/411/413 那几条已经各说各的
    #     原因、工作正常，不许被这句话糊上（所以下面同时断 404 那行三句都没有）。
    #     变异：把 note 去掉 / 把它挂到 _log_deny 所有行上 / 三格共用同一句 → 各自红
    import http.client as _httpc22
    _ALL22 = (_NOTE_405_FALLBACK, _NOTE_405_OFF, _NOTE_405_BUSY)

    def _cap22(fn):
        """跑一段，返回它在 stderr 上留下的全部文本（同 18g 的取证手法）。"""
        buf, old = io.StringIO(), sys.stderr
        sys.stderr = buf
        try:
            fn()
            time.sleep(0.3)
        finally:
            sys.stderr = old
        return buf.getvalue()

    def _get22(port, path="/mcp", accept="application/json", read=True):
        c = _httpc22.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", path, headers={"Accept": accept} if accept else {})
        r = c.getresponse()
        if read:
            r.read()
            c.close()
            return None
        return c, r

    def _lines22(text, code):
        return [ln for ln in text.splitlines() if ln.startswith(f"被拒 {code} ")]

    with tempfile.TemporaryDirectory() as td22:
        corpus22 = _P(td22)
        (corpus22 / "a.md").write_text("## 一\n随便一段话。\n", encoding="utf-8")
        loader22 = lambda: load_corpus(corpus22)

        def _mk22(sse_stream=True):
            srv = MemoryServer(index=loader22(), thread_store=ThreadStore(),
                               corpus_dir=corpus22, loader=loader22)
            httpd = make_http_server(srv, host="127.0.0.1", port=0,
                                     sse_stream=sse_stream)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            return httpd, httpd.server_address[1]

        # ① 客户端明确只要 JSON：这一格「不是错误」是对的；404 那行不许被糊上
        httpd22, port22 = _mk22()
        try:
            out22 = _cap22(lambda: (_get22(port22), _get22(port22, path="/nope")))
        finally:
            httpd22.shutdown()
        got405, got404 = _lines22(out22, 405), _lines22(out22, 404)
        assert len(got405) == 1 and _NOTE_405_FALLBACK in got405[0], \
            f"客户端只要 JSON 那格，405 要说「这不是错误」：{got405!r}"
        assert len(got404) == 1 and not any(n in got404[0] for n in _ALL22), \
            f"这三句只属于 405，别糊到别的被拒行上（404 是真的没这个端点）：{got404!r}"

        # ② --no-sse-stream 关着：**不许再说「这不是错误」**，要说出口
        httpd22b, port22b = _mk22(sse_stream=False)
        try:
            out22b = _cap22(lambda: _get22(port22b, accept="text/event-stream"))
        finally:
            httpd22b.shutdown()
        got405b = _lines22(out22b, 405)
        assert len(got405b) == 1 and _NOTE_405_OFF in got405b[0], \
            f"关掉长流那格要指向出口（去掉开关）：{got405b!r}"
        assert _NOTE_405_FALLBACK not in got405b[0], \
            f"这一格照抄「这不是错误」就是把真卡死说成不是故障：{got405b!r}"

        # ③ 长流开满：同样不许说「这不是错误」
        httpd22c, port22c = _mk22()
        held22 = []
        try:
            for _ in range(_HTTP_SSE_MAX_STREAMS):
                c22, r22 = _get22(port22c, accept="text/event-stream", read=False)
                assert r22.read(6) == b": ok\n\n"
                held22.append((c22, r22))   # ⚠ 响应也要攥住，理由见 18h 判据 8
            out22c = _cap22(lambda: _get22(port22c, accept="text/event-stream"))
        finally:
            for c22, _r22 in held22:
                c22.close()
            httpd22c.shutdown()
        got405c = _lines22(out22c, 405)
        assert len(got405c) == 1 and _NOTE_405_BUSY in got405c[0], \
            f"开满那格要说清是开满了：{got405c!r}"
        assert _NOTE_405_FALLBACK not in got405c[0], \
            f"这一格照抄「这不是错误」同样是冒充判据：{got405c!r}"

    # 23.【config 档失败（当前是 --timezone 认不出）也要走那条降级壳·真进程】
    #     （2026.08.22，任务卡「Windows缺tzdata时stdio档启动无出口」）。
    #     缺口（第二节第 3b 条实测）：`--timezone` 解析在 `elif args.corpus:` **之前**，
    #     从前失败走 ap.error → stderr → stdio 客户端把它丢掉，stdout 全空、
    #     last-startup-error.log 也没写——三样保命机制一样没走到。修法是把
    #     `_startup_failed` 提到 args 解析之后，让 config 失败跟 load／bind 同一条出口。
    #     ⚠ **必须起真进程**：这条同 21，全在 __main__ 分派里，纯函数断言盖不到。
    #     ⚠ 采集条件：无 tzdata 的机器上直接用真靶心 Asia/Shanghai；装了 tzdata 的机器
    #        上这个名认得出、判据恒真，改用一个必然认不出的名 Asia/Nowhere 走**同一条
    #        ZoneInfoNotFound → ValueError → _startup_failed("config")** 分支
    #        （照 time_context 自检里 east8 那处同款写法）——结论一个字不变，两种机器都真走过。
    #     变异（判据第 2 条，维护者点名要留）：把 `_startup_failed("config", e)` 改回
    #        `ap.error(str(e))` → 下面 a) 必须转红（stdout 变空）。不转红等于没测。
    #     反向约束：同样的失败加上 --http 不许走 stdio 壳（b)：stdout 仍空、非零退出）。
    bad_tz23 = "Asia/Shanghai" if not tzdb_available() else "Asia/Nowhere"
    with tempfile.TemporaryDirectory() as td23:
        corpus23 = _P(td23) / "corpus"
        (corpus23 / "timeline").mkdir(parents=True)
        (corpus23 / "timeline" / "window_01_2026-06-01.md").write_text(
            "## 起不来的那天\n配错了时区，服务端从前一个字都不说。\n", encoding="utf-8")
        logdir23 = _P(td23) / "logs"

        def run_cfg23(*argv, stdin_text=None):
            """起真进程：--corpus <上面那个> --timezone <认不出的名> ＋ 可选 argv。"""
            env23 = dict(os.environ, MEMORY_MCP_LOG_DIR=str(logdir23))
            p23 = subprocess.run(
                [sys.executable, str(here / "mcp_server.py"),
                 "--corpus", str(corpus23), "--timezone", bad_tz23, *argv],
                input=stdin_text, capture_output=True, text=True,
                encoding="utf-8", env=env23, timeout=90)
            return p23.returncode, p23.stdout, p23.stderr

        init23 = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": PROTOCOL_VERSION,
                        "clientInfo": {"name": "x"}}}, ensure_ascii=False) + "\n"

        #    a) stdio 档（靶心）：喂一条 initialize，stdout 必须从协议里回出人话
        code23a, out23a, _ = run_cfg23(stdin_text=init23)
        resp23 = [json.loads(x) for x in out23a.splitlines() if x.strip()]
        assert len(resp23) == 1 and resp23[0].get("result", {}).get("instructions"), \
            f"config 失败的 stdio 档也要按协议回、把人话塞进 instructions：{out23a!r}"
        instr23 = resp23[0]["result"]["instructions"]
        assert "记忆协议服务端没能起来" in instr23 and "tzdata" in instr23, \
            f"人话要带上 exc 自己那段出口（pip install tzdata），不另造措辞：{instr23!r}"
        assert code23a != 0, "降级壳退出仍要非零——它不是能干活的服务"
        log23 = logdir23 / "last-startup-error.log"
        assert log23.exists(), f"config 失败也要落盘 last-startup-error.log：{logdir23}"

        #    b) 反向：同一个失败加 --http → 不许走 stdio 壳，stdout 空、stderr 给人话、非零
        code23b, out23b, err23b = run_cfg23("--http", "127.0.0.1:0", stdin_text=init23)
        assert out23b.strip() == "", \
            f"--http 档 stdout 不许出协议流（这档 stdout 是给人读的横幅，套壳会破坏它）：{out23b!r}"
        assert code23b != 0 and "记忆协议服务端没能起来" in err23b, \
            f"--http 档失败要在 stderr 给人话并非零退出：{err23b!r}"

    # 24.【--log-file：stderr 那条路要留得下痕，且重启看得出来】
    #     （2026.09.03，issue #20）。缺口：stdio 形态下 stderr 由客户端接管、
    #     经常被直接丢弃，子进程崩没崩／何时重启没有任何落点，报告人只能靠回头翻
    #     token 账单发现某段前缀被重复计费、倒推"是不是重启过"。
    #     ⚠ **必须起真进程**：tee 装在 `__main__` 的 args 解析之后，纯函数断言盖不到。
    #     ⚠ 判据分两条，b) 才是这张卡真正要的东西：
    #        a) 配了 --log-file，本该只走 stderr 的诊断（这里借启动失败那段人话）落进文件；
    #        b) **同一个文件跑第二次 → 两条进程横幅**，即"重启过"可以被直接读出来。
    #     变异（照 23 的规矩留）：把 `sys.stderr = install_stderr_tee(...)` 那行删掉
    #        → a) 必转红（文件里只剩横幅、没有那段人话）。不转红等于没测。
    with tempfile.TemporaryDirectory() as td24:
        corpus24 = _P(td24) / "corpus"
        (corpus24 / "timeline").mkdir(parents=True)
        (corpus24 / "timeline" / "window_01_2026-06-01.md").write_text(
            "## 留痕那天\n从前 stderr 掉进黑洞，这次要落盘。\n", encoding="utf-8")
        log24 = _P(td24) / "logs" / "mcp.log"      # 父目录故意不存在：顺带验它会自建

        def run_log24():
            """起真进程，走一条必然失败的启动（认不出的时区），看它往日志里留了什么。"""
            p24 = subprocess.run(
                [sys.executable, str(here / "mcp_server.py"),
                 "--corpus", str(corpus24), "--timezone", "Asia/Nowhere",
                 "--log-file", str(log24), "--http", "127.0.0.1:0"],
                capture_output=True, text=True, encoding="utf-8",
                env=dict(os.environ, MEMORY_MCP_LOG_DIR=str(_P(td24) / "startuplog")),
                timeout=90)
            return p24.returncode

        run_log24()
        assert log24.exists(), f"配了 --log-file 就要把文件建出来（父目录也要自建）：{log24}"
        body24a = log24.read_text(encoding="utf-8")
        #    a) 靶心：本该只走 stderr 的那段人话，确实落进了文件
        assert "记忆协议服务端没能起来" in body24a, \
            f"stderr 上的诊断要同时落盘，不能只留横幅：{body24a!r}"
        assert "进程启动 pid=" in body24a, f"每次启动要写一行带 pid 的横幅：{body24a!r}"

        #    b) 靶心（issue #20 真正要的）：再跑一次 → 同一个文件里两条横幅＝重启看得出来
        run_log24()
        body24b = log24.read_text(encoding="utf-8")
        assert body24b.count("进程启动 pid=") == 2, \
            ("同一个 --log-file 跑两次要留下两条横幅（这正是“子进程重启过”的直接证据），"
             f"实际 {body24b.count('进程启动 pid=')} 条")
        assert body24b.startswith(body24a), "追加写：第二次不许把第一次的内容截掉"

    # 25.【隐藏入口按凭证隔离】走真 HTTP，不拿进程内 handle 代替传输结果。
    #    病灶：服务端过去对所有凭证都全列工具（含隐藏入口）、schema 完整，隔离只在客户端的
    #    permissions.deny 上——不读那份配置的宿主（自建前端、桌面 App）就是全开，
    #    模型可直接调 latent_passive_recall 绕过预算账本／去重／闸门。
    #    判据三条，逐条对应下面三段。
    #    变异：① 删掉 handle 里 tools/list 的过滤 → 判据 1 红；
    #          ② 把 _call_tool 的 handlers.pop 挪到参数校验之后 → 判据 2 红；
    #          ③ _gate 里把 hidden_ok 恒置 True → 判据 1、2 同时红；
    #          ④ `_gate` 写回旧版的 `is_hook or not hook_token`
    #             → fail-closed 那段红（没配 hook_token 时又全开了）。
    with tempfile.TemporaryDirectory() as td25:
        (_P(td25) / "timeline").mkdir()
        (_P(td25) / "timeline" / "window_01_2026-09-01.md").write_text(
            "# 第1个窗口 · 2026-09-01\n\n## 2026-09-01 记\n咖啡机的保险丝烧了。\n"
            "当下状态：等配件。\n", encoding="utf-8")
        index25 = _P(td25) / "index"
        index25.mkdir()
        loader25 = lambda: load_corpus((td25, index25))
        srv25 = MemoryServer(index=loader25(), thread_store=ThreadStore(),
                             corpus_dir=td25, loader=loader25, index_dir=index25,
                             source_dirs=(td25, index25), enable_passive_recall=True)
        httpd25 = make_http_server(srv25, host="127.0.0.1", port=0,
                                   token="plain-2026", hook_token="hook-2026")
        threading.Thread(target=httpd25.serve_forever, daemon=True).start()
        base25 = f"http://127.0.0.1:{httpd25.server_address[1]}/mcp"

        def post25(payload, tok):
            req = urllib.request.Request(
                base25, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                method="POST")
            req.add_header("Authorization", f"Bearer {tok}")
            req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                return json.loads(e.read().decode("utf-8"))

        list25 = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        hook_tools25 = post25(list25, "hook-2026")["result"]["tools"]
        plain_tools25 = post25(list25, "plain-2026")["result"]["tools"]
        #    判据 3 前半 ＋ 判据 1：开自动浮现时宿主 10 项（八个公开工具＋回填＋隐藏入口）、
        #    普通 9 项，且那九项逐字不变
        assert len(hook_tools25) == 10 \
            and hook_tools25[-1]["name"] == PASSIVE_RECALL_TOOL, \
            f"宿主凭证要照旧看见 10 项（含隐藏入口）：{[t['name'] for t in hook_tools25]}"
        assert len(plain_tools25) == 9 \
            and PASSIVE_RECALL_TOOL not in {t["name"] for t in plain_tools25} \
            and FACT_BACKFILL_TOOL in {t["name"] for t in plain_tools25}, \
            f"普通凭证恰 9 项、含回填、不含隐藏入口：{[t['name'] for t in plain_tools25]}"
        assert plain_tools25 == hook_tools25[:9], \
            "只准少掉隐藏入口：其余九项的 name／description／inputSchema 要逐字不变"
        #    判据 2：普通凭证盲调，参数故意留空 → 必须是「未知工具」而不是参数校验错
        #    （回参数错等于承认这里有个东西、还把形状一起告诉了对方）
        blind25 = post25({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                          "params": {"name": PASSIVE_RECALL_TOOL}}, "plain-2026")
        assert "error" in blind25, \
            f"普通凭证盲调不许走到工具里去：{blind25}"
        assert blind25["error"]["code"] == E_METHOD_NOT_FOUND \
            and "未知工具" in blind25["error"]["message"], \
            f"普通凭证盲调要回方法不存在类错误：{blind25}"
        assert "userInput" not in json.dumps(blind25, ensure_ascii=False), \
            f"错误文案不许泄漏入口的参数形状（凭证判断必须早于参数校验）：{blind25}"
        #    判据 3 后半：宿主凭证一次完整调用，返回结构与三个 version 字段照旧
        full25 = post25({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                         "params": {"name": PASSIVE_RECALL_TOOL, "arguments": {
                             "userInput": "咖啡机保险丝", "turn": {
                                 "sessionId": "s25", "turnId": "t25",
                                 "deliveryId": "d25"},
                             "previousAnchors": [], "contextEvidence": [],
                             "capability": {}}}}, "hook-2026")["result"]
        structured25 = full25["structuredContent"]
        assert structured25["deliveryId"] == "d25" \
            and structured25["wireVersion"] == WIRE_VERSION \
            and structured25["policyVersion"] == POLICY_VERSION \
            and (not JIEBA_AVAILABLE      # 没装 jieba（这里也没有热词表）时是空结果，空结果本来就不带组装版本
                 or structured25["assemblyPolicyVersion"] == ASSEMBLY_POLICY_VERSION), \
            f"宿主那条路一个字都不许动，三个 version 对不上宿主会判契约漂移：{structured25}"
        httpd25.shutdown()
        #    fail-closed（取代原来的「回滚态」判据）：
        #    不配 hook_token 不再是「所有凭证都看得见隐藏入口」，而是对所有凭证关闭。
        #    漏配的后果因此从「全世界都能看见、永远没人发现」变成「宿主 hook 当场
        #    -32601、立刻发现」——这正是要的，所以它跟「部署必须配 --hook-token」
        #    是一套；要恢复得把凭证补上，不是把凭证拿掉。
        httpd25b = make_http_server(srv25, host="127.0.0.1", port=0, token="plain-2026")
        threading.Thread(target=httpd25b.serve_forever, daemon=True).start()
        base25 = f"http://127.0.0.1:{httpd25b.server_address[1]}/mcp"
        tools25b = post25(list25, "plain-2026")["result"]["tools"]
        assert len(tools25b) == 9 \
            and PASSIVE_RECALL_TOOL not in {t["name"] for t in tools25b}, \
            (f"fail-closed：没配 --hook-token 时任何凭证都不许看见隐藏入口："
             f"{[t['name'] for t in tools25b]}")
        blind25b = post25({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                           "params": {"name": PASSIVE_RECALL_TOOL}}, "plain-2026")
        assert blind25b["error"]["code"] == E_METHOD_NOT_FOUND, \
            f"fail-closed：没配 --hook-token 时盲调也要当未知工具挡掉：{blind25b}"
        httpd25b.shutdown()

    # 27.【页面读数据的口子·真端口】默认关；三把钥匙互不通用；只收 GET；外来 Origin 403；
    #     no-store；参数超限 400；静态页不用钥匙、也不许 ../ 走出目录
    from admin_api import AdminAPI
    from pathlib import Path as _P27
    with tempfile.TemporaryDirectory() as td27:
        ui27 = _P27(td27) / "ui"
        ui27.mkdir()
        (ui27 / "prototype.html").write_text("<p>hut</p>", encoding="utf-8")
        (_P27(td27) / "secret.txt").write_text("不许读到", encoding="utf-8")
        idx27 = MemoryIndex()
        idx27.add("## 修咖啡机\n保险丝熔断。", {"heading": "修咖啡机", "local_date": "2026-08-29"})
        srv27 = MemoryServer(index=idx27, thread_store=ThreadStore(), corpus_dir=td27)

        def serve27(**kw):
            h = make_http_server(srv27, host="127.0.0.1", port=0, token="mcp-27", **kw)
            threading.Thread(target=h.serve_forever, daemon=True).start()
            return h, f"http://127.0.0.1:{h.server_address[1]}"

        def get27(url, tok=None, origin=None, method="GET"):
            rq = urllib.request.Request(url, method=method,
                                        data=b"{}" if method == "POST" else None)
            if tok:
                rq.add_header("Authorization", f"Bearer {tok}")
            if origin:
                rq.add_header("Origin", origin)
            try:
                with urllib.request.urlopen(rq, timeout=10) as r:
                    return r.status, r.headers, r.read().decode("utf-8")
            except urllib.error.HTTPError as e:
                return e.code, e.headers, e.read().decode("utf-8")

        h27, b27 = serve27()
        assert get27(b27 + "/admin/api/top", tok="mcp-27")[0] == 404, "没配 --admin-token，口子就不存在"
        h27.shutdown()
        def names27():
            return {t["name"] for t in srv27.handle(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
        assert NOTE_REPLY_TOOL not in names27(), "没开页面口子就没有回便条的工具"
        srv27.enable_notes()
        assert NOTE_REPLY_TOOL in names27()
        h27, b27 = serve27(admin=AdminAPI(srv27), admin_token="admin-27", ui_dir=str(ui27))
        assert get27(b27 + "/admin/api/top")[0] == 401
        assert get27(b27 + "/admin/api/top", tok="mcp-27")[0] == 401, "模型那把钥匙进不了页面口子"
        c27, hd27, body27 = get27(b27 + "/admin/api/top", tok="admin-27")
        assert c27 == 200 and "修咖啡机" in body27 and hd27["Cache-Control"] == "no-store"
        assert get27(b27 + "/mcp", tok="admin-27", method="POST")[0] == 401, "页面那把钥匙调不动 /mcp"
        assert get27(b27 + "/admin/api/top", tok="admin-27", method="POST")[0] == 404, "只收 GET"
        assert get27(b27 + "/admin/api/top", tok="admin-27", origin="https://evil.example")[0] == 403
        assert get27(b27 + "/admin/api/top?n=99", tok="admin-27")[0] == 400, "参数超限 400"
        assert get27(b27 + "/hut/prototype.html")[2] == "<p>hut</p>", "静态页不用钥匙"
        assert get27(b27 + "/hut/%2e%2e/secret.txt")[0] == 404, "不许走出 --ui 目录"

        # 便条：页面贴一张 → 开场最先给 → TA 回 → 页面看得到；模型那把钥匙贴不进
        def post27(url, tok, obj):
            rq = urllib.request.Request(url, method="POST", data=json.dumps(obj).encode("utf-8"),
                                        headers={"Content-Type": "application/json"})
            if tok:
                rq.add_header("Authorization", f"Bearer {tok}")
            try:
                with urllib.request.urlopen(rq, timeout=10) as r:
                    return r.status, json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode("utf-8")
        note = {"text": "保险丝不是熔断，是跳闸。", "recordId": "0123456789abcdef", "kind": "wrong"}
        assert post27(b27 + "/admin/api/notes", "mcp-27", note)[0] == 401, "模型那把钥匙贴不进便条"
        assert post27(b27 + "/admin/api/notes", "admin-27", {"text": "  "})[0] == 400, "空便条 400"
        assert post27(b27 + "/admin/api/top", "admin-27", note)[0] == 404, "POST 只有贴便条一条路"
        c27n, n27 = post27(b27 + "/admin/api/notes", "admin-27", note)
        assert c27n == 200 and n27["state"] == "wait" and n27["id"].startswith("N-"), n27
        def call27(name, args):
            return srv27.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                 "params": {"name": name, "arguments": args}})["result"]
        opening27 = call27("latent_session_start", {})["content"][0]["text"]
        assert opening27.startswith("【对方写给你的便条】") and n27["id"] in opening27 \
            and "record=0123456789abcdef" in opening27, opening27[:200]
        assert call27(NOTE_REPLY_TOOL, {"id": n27["id"], "decision": "declined"}).get("isError"), \
            "不改却不说为什么，要拒"
        r27 = call27(NOTE_REPLY_TOOL, {"id": n27["id"], "decision": "declined", "reply": "原文写的就是跳闸。"})
        assert not r27.get("isError"), r27
        c27g, _, body27g = get27(b27 + "/admin/api/notes", tok="admin-27")
        got27 = json.loads(body27g)["notes"][0]
        assert c27g == 200 and got27["state"] == "said" and got27["reply"] == "原文写的就是跳闸。", got27
        assert "【对方写给你的便条】" not in call27("latent_session_start", {})["content"][0]["text"], \
            "回过的便条不再进开场"
        h27.shutdown()

    # 28.【stdio 下配 --admin-token 也开便条·真进程】山屋页面常常由另一个 HTTP 进程起，
    #     TA 那边走 stdio：便条是写给 TA 看的，不该只在起了页面的那个进程里才看得见。
    #     判据：stdio 进程只配 MEMORY_HTTP_ADMIN_TOKEN（没有 --http），tools/list 里有
    #     latent_note_reply，开场最先给还没回的便条（断便条原文，不只断标题——坏行也会
    #     带着标题报出来）；不配时两样都没有（回归护栏：默认部署工具表、开场一个字不变）。
    #     变异：把 main() 里 if args.http 之前那句 enable_notes() 删掉 → 第一条红
    def stdio_run28(corpus_dir, env_extra):
        env = {k: v for k, v in os.environ.items() if k != "MEMORY_HTTP_ADMIN_TOKEN"}
        env.update(PYTHONIOENCODING="utf-8", **env_extra)
        msgs = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                       "clientInfo": {"name": "t28", "version": "0"}}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                            "params": {"name": "latent_session_start", "arguments": {}}})]
        p28 = subprocess.run([sys.executable, str(here / "mcp_server.py"), "--corpus", str(corpus_dir)],
                             input=("\n".join(msgs) + "\n").encode("utf-8"),
                             capture_output=True, env=env, timeout=120)
        got = {}
        for line in p28.stdout.decode("utf-8", "replace").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if "id" in d:
                got[d["id"]] = d
        assert 2 in got and 3 in got, f"stdio 往返不完整：{p28.stderr.decode('utf-8', 'replace')[-600:]}"
        names = {t["name"] for t in got[2]["result"]["tools"]}
        return names, got[3]["result"]["content"][0]["text"]

    with tempfile.TemporaryDirectory() as td28:
        c28 = _P(td28) / "corpus"
        (c28 / "timeline").mkdir(parents=True)
        (c28 / "timeline" / "window_01_2026-08-01.md").write_text(
            "# 第1个窗口 · 2026-08-01\n\n## 2026-08-01 记\n咖啡机周二跳闸。\n当下状态：已修好。\n",
            encoding="utf-8")
        NoteStore(c28 / "便条.jsonl").add("那天不是周二，是周三。", "2026-08-02T09:00:00+08:00", kind="wrong")
        names_on, opening_on = stdio_run28(c28, {"MEMORY_HTTP_ADMIN_TOKEN": "admin-28"})
        assert NOTE_REPLY_TOOL in names_on, \
            f"stdio 下配了 admin 钥匙也要开便条：工具表里没有 {NOTE_REPLY_TOOL}：{sorted(names_on)}"
        assert opening_on.startswith("【对方写给你的便条】") and "那天不是周二，是周三。" in opening_on, \
            f"stdio 下开场要最先给还没回的便条原文：{opening_on[:300]}"
        # 换窗召回记录只给山屋的拍立得看：开了页面钥匙才记，没开不写（没人读的账本不该写，
        # 语料在 git 里的用户会把它一起提交进去）。变异：把 enable_notes() 里接 log_path 那句删掉 → 第一条红；
        # 把构造 SessionRecall 时的 log_path 改回按 corpus 给 → 第二条红
        log28 = c28 / RECALL_LOG_FILENAME
        assert log28.exists() and "session_start" in log28.read_text(encoding="utf-8"), \
            "开了 admin 钥匙，换窗召回要记进 .recall-log.jsonl"
        log28.unlink()
        names_off, opening_off = stdio_run28(c28, {})
        assert NOTE_REPLY_TOOL not in names_off and "便条" not in opening_off, \
            f"没配 admin 钥匙时工具表与开场都不该变：{sorted(names_off)} / {opening_off[:200]}"
        assert not log28.exists(), "没开页面钥匙时不该写换窗召回记录（没人读它）"

    # 29.【翻原话·真进程】配了 --raw-dir 才有 latent_replay：模型写的记忆按日期、后台落档的按对应关系，
    #     都翻得回原话；撤回的翻不到；目录放在语料里拒绝启动；不配时工具表与服务说明一个字不变。
    #     变异：把 _record_rows 里跳过 retracted 那半删掉 → “撤回的翻不到”红
    with tempfile.TemporaryDirectory() as td29:
        root29 = _P(td29).resolve()
        c29 = root29 / "corpus"
        (c29 / "timeline").mkdir(parents=True)
        (c29 / "timeline" / "window_01_2026-08-01.md").write_text(
            "# 第1个窗口 · 2026-08-01\n\n## 2026-08-01 记\n陶艺课的杯子裂了，决定用金漆补。\n当下状态：等金漆到货。\n",
            encoding="utf-8")
        raw29 = RawStore(root29 / "raw")
        t29 = raw29.tc.midnight_epoch("2026-08-01") + 36000
        raw29.add([("1", t29, "user", "陶艺课的杯子裂了，我有点难过"), ("2", t29 + 60, "assistant", "拿金漆补上它")])

        def run29(*argv, env_extra=None):
            env = {k: v for k, v in os.environ.items() if k != "LATENT_RAW_DIR"}
            env.update(PYTHONIOENCODING="utf-8", **(env_extra or {}))
            msgs = [{"id": 1, "method": "initialize", "params": {}}, {"id": 2, "method": "tools/list"}]
            p29 = subprocess.run([sys.executable, str(here / "mcp_server.py"), "--corpus", str(c29), *argv],
                                 input="".join(json.dumps({"jsonrpc": "2.0", **m}) + "\n" for m in msgs).encode("utf-8"),
                                 capture_output=True, env=env, timeout=120)
            got = {d["id"]: d["result"] for d in map(json.loads, p29.stdout.decode("utf-8").splitlines())}
            return got[1]["instructions"], [t["name"] for t in got[2]["tools"]]

        off29, names_off29 = run29()
        for on29, names_on29 in (run29("--raw-dir", str(raw29.root)),
                                 run29(env_extra={"LATENT_RAW_DIR": str(raw29.root)})):
            assert names_on29 == names_off29 + [REPLAY_TOOL] and on29 == off29 + REPLAY_INSTRUCTIONS, names_on29
        assert REPLAY_TOOL not in names_off29 and names_off29 == [t["name"] for t in TOOLS]
        bad29, bad_names29 = run29("--raw-dir", str(c29 / "raw"))
        assert "不能放在语料目录里" in bad29 and bad_names29 == ["memory_startup_error"], bad29[:300]

        srv29 = MemoryServer(index=load_corpus(c29), corpus_dir=c29, retractions_path=c29 / ".retractions.json")
        srv29.enable_replay(raw29.root)

        def call29(**arguments):
            r = srv29.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                              "params": {"name": REPLAY_TOOL, "arguments": arguments}})["result"]
            return r["isError"], r["content"][0]["text"]

        rid29 = re.search(r"recordId=([0-9a-f]{16})", srv29._tool_memory_search({"query": "金漆补杯子"})).group(1)
        err29, text29 = call29(recordId=rid29, query="杯子裂了")
        assert not err29 and "对方：陶艺课的杯子裂了，我有点难过" in text29 and "我：拿金漆补上它" in text29, text29
        # 一次写回切成两条、只登记了其中一条：另一条也要翻得到过了零点的那句。变异：_same_write 返回空 → 红
        srv29._tool_memory_append({"text": "## 夜宵\n点了一份烤茄子。\n\n## 台风\n窗户用胶带贴了米字。",
                                   "current_state": "台风没来"}, now=t29 + 43200)
        ids29 = {m["heading"]: m["record_id"] for m in srv29.index.meta if m.get("heading") in ("夜宵", "台风")}
        late29 = raw29.tc.midnight_epoch("2026-08-02") + 600
        raw29.add([("3", t29 + 43200, "user", "胶带贴米字真的有用吗"), ("4", late29, "user", "烤茄子好咸"),
                   ("5", late29 + 60, "assistant", "多喝水")])
        raw29.link(ids29["台风"], t29 + 43200, late29 + 60)
        assert "烤茄子好咸" in call29(recordId=ids29["夜宵"], query="烤茄子")[1], "没登记的那一条也要对得回原话"
        assert call29(query="杯子")[0] and call29(recordId=rid29)[0] and call29(before="a", after="b")[0]
        assert call29(before="2026-08-01/1") == (True, "前面没有更早的原话了。")
        srv29._tool_memory_correct({"quote": "陶艺课的杯子裂了，决定用金漆补。", "reason": "记错了"})
        assert call29(recordId=rid29, query="杯子裂了")[0], "撤回的记忆翻不到原话"

    print("selftest ok（29项断言：握手 / 工具表 / 调用往返 / 薄适配层 / 错误分层（含 "
          "session_start 读取异常只重试一次、未预料异常不空断、写工具不重放）/ "
          "完整链路 / stdio / UTF-8 / 写回当场可查 / 写回预检（零写入、补索引预检、"
          "参数错误写错／写对对照）/ 事实变迁链（A→B→C 双向链接、默认只返回 current、"
          "历史意图与同链多节点命中突破 topN 补齐、换窗召回只见 current、按登记时间排序、"
          "重启恢复、纯 correct 仍全局撤回）/ "
          "精准清理（两阶段确认、引用阻断、"
          "隔离备份不回灌、sidecar 同步与故障回滚）/ 用进撑过重启 / "
          "无可靠命中明确说 / 撤回更正闭环 / 撤回粒度提醒（块级撤回、事实跨块：命中多块"
          "给总数＋最近定位、0 命中不冒提示且变异去 exclude 转红、只提示不自动撤；"
          "超全库 20% 降级不报精确条数、仍报仍给三条定位）/ "
          "缺失率标注接线 / 实体标注接线 / "
          "部署体检只读 / 部署体检走真进程（相对路径解析开、空语料非零退出、"
          "每句一个 `##` 的导出要报切块警告）/ HTTP 传输真端口往返（鉴权 401、"
          "非回环裸跑拒绝、非 ASCII token 拒绝起动、Origin 403、路径 404、通知 202、"
          "只要 JSON 的 GET 回 405、批量 400、超限 413、chunked 501、"
          "keep-alive 下被拒后同连接重试、"
          "UTF-8 写回即查、语料变化自动重读、同窗口手动上传不被写回吞掉、"
          "非回环绑定的起动横幅多打一行 TLS 提醒／回环时不打——真进程两个绑法都跑、"
          "被拒的请求在服务端留一行（码／方法／剥掉 query 的路径／客户端 IP／原因，"
          "正常请求照旧不打，token 与请求体不进日志，刷屏上限 60 行且溢出条数补一行）"
          "）/ "
          "CLI 入口把 stdout 锁成 UTF-8（⚠ 变异要在 PYTHONIOENCODING=gbk 下跑，"
          "默认 UTF-8 的机器上这条恒真）/ "
          "时区穿到进程级（--timezone 一路到文件名／H2／当场检索标签／重启后换窗召回，"
          "非法名非零退出、没配报 ⚠ 且打出实际时区、配了报 ✓ 并写出名字）/ "
          "启动失败给人话给出口·真进程（端口被占／拿不到模型／慢加载三条各造一次且互不串，"
          "都不再是裸堆栈，报告连堆栈落盘；stdio 档起降级壳把那段话从协议里回出去——"
          "instructions ＋ 任何 tools/call 都 isError，且一个真工具都不提供。"
          "⚠ 这验的是「协议里说得出来」，「用户界面上看得见」要真机）/ "
          "config 档失败也走同一条出口·真进程（--timezone 认不出，从前在 corpus 分支"
          "之前失败、stdout 全空；现在 stdio 档从协议里回人话＋落盘，反向断言 --http "
          "档 stdout 仍空不套壳）/ "
          "按 Accept 给客户端要的形态（只要 SSE 的 POST 回单事件 SSE 且能解回原响应，"
          "两个都写／`*/*`／没带头一律照旧回 JSON——回归护栏；GET 给只发心跳、"
          "永不发消息的空长流，没带 Accept 的懒客户端也给，心跳真的发，"
          "开满 4 条回 405，--no-sse-stream 退回恒 405。"
          "⚠ 这验的是「服务端形态已具备」，「哪个客户端接上了」要真机）/ "
          "被拒 405 GET 那行按三种原因各说各的（只要 JSON＝这不是错误、"
          "长流被关掉＝指出口、开满＝说开满），且三句都不许糊到别的被拒行上）/ "
          "--log-file 让 stderr 留得下痕·真进程（诊断人话落盘、父目录自建、"
          "每次启动一条带 pid 的横幅，同一文件跑两次＝两条横幅且追加不截断——"
          "「子进程重启过」由此可直接读出，不必再靠 token 账单倒推） / 隐藏入口按凭证隔离·真 HTTP（开自动浮现时宿主凭证 10 项、普通凭证恰 9 项且其余九项逐字不变；普通凭证盲调隐藏入口回「未知工具」而非参数校验错——凭证判断早于校验，错误文案不泄漏入口的存在与形状；宿主那条路的返回结构与三个 version 字段照旧；没配 --hook-token 时 fail-closed：所有凭证都看不见、盲调也是未知工具，宿主 hook 自己也用不了，漏配当场坏而不是静默全开） / 页面读数据的口子·真端口（默认关、三把钥匙互不通用、只收 GET、外来 Origin 403、no-store、参数超限 400、静态页不出目录；便条：不开口子没有回便条的工具、模型那把钥匙贴不进、空的 400、POST 只有便条一条路、开场最先列、不改必须说为什么、回了页面看得到、回过不再进开场） / stdio 下配 --admin-token 也开便条·真进程（只配环境变量、没有 --http：工具表有 latent_note_reply、开场最先给还没回的便条原文、换窗召回记录落盘；不配时三样都没有） / 翻原话·真进程（配 --raw-dir 才有 latent_replay，不配时工具表与服务说明逐字不变；目录放在语料里拒绝启动；同一次写回切出的几条都翻得回；撤回的翻不到）")


if __name__ == "__main__":
    # 中文 Windows（cp936/GBK）下 stdout 按系统区域编码写，`--doctor` 的中文报告
    # 一遇到 emoji 就 UnicodeEncodeError（缘由与判据见 memory_init.py 同一处注释）。
    # stdio 传输那条路本来就已经自己包了 UTF-8（见 serve_stdio），这里补的是
    # **面向控制台的那部分输出**；改的是编码，不是 ensure_ascii。
    # ⚠ 只放在 `__main__` 里：被 import 时不许改掉调用方进程的 stdout。
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--doctor", action="store_true",
                    help="部署体检：查语料目录、时间戳成色、sidecar、写回落点与 MCP 接线，"
                         "只读不写盘。有一项过不去时退出码为 1")
    ap.add_argument("--json", action="store_true",
                    help="配 --doctor：体检结果按 JSON 打到 stdout（给 UI／脚本读），退出码不变")
    ap.add_argument("--corpus", help="md 语料目录")
    ap.add_argument("--index-dir",
                    help="独立索引摘要目录（推荐；未配时 latent_append 兼容写入 <corpus>/index）")
    ap.add_argument("--write-dir",
                    help="latent_append／latent_correct 的正文落点（未配时用 "
                         "<corpus>/timeline）。**必须仍在 --corpus 之内**，检索范围只按 "
                         "--corpus 递归；配它是为了把这支笔写的记录跟语料里别处"
                         "（例如宿主客户端自动记的那一档）物理分开")
    ap.add_argument("--threads", help="会话线索 jsonl 路径（省略则内存态）")
    ap.add_argument("--require-unresolved-review", action="store_true",
                    help="严格要求完整 append／thread_close 显式提供 unresolvedOps；"
                         "只卡字段缺失，清单操作失败仍不阻断正文／thread")
    ap.add_argument("--passive-recall", action="store_true",
                    help="显式开放自动浮现宿主入口；默认关闭。入口只供宿主调用，"
                         "W1 阶段只返回只读候选，不会把候选直接注入模型")
    ap.add_argument("--embed", action="store_true", help="用真 embedding")
    ap.add_argument("--embed-provider", dest="embed_provider",
                    help="embedding 提供方：local（默认，需 fastembed）/ local:<模型> / "
                         "cloud（云端 HTTP，endpoint 与模型走 MEMORY_EMBED_* 环境变量，"
                         "key 只从环境变量读；**语料会发到那家服务商**）")
    ap.add_argument("--http", metavar="[HOST:]PORT",
                    help="改走 Streamable HTTP（省略 HOST 默认 127.0.0.1）——给只认 "
                         "HTTP 或本机拉不起 stdio 的客户端（如 Kelivo、proot 下的 "
                         "Operit）直连用，不再需要 "
                         "supergateway 桥。非回环地址必须配 token，否则拒绝起动；"
                         "绑非回环还会多打一行 TLS 提醒——那条链路是裸 HTTP")
    ap.add_argument("--no-sse-stream", dest="sse_stream", action="store_false",
                    help="GET 不给 SSE 空长流、退回恒回 405 的旧行为。默认是给的："
                         "有的客户端先发 GET 建长流、收到 405 也不改用 POST，就卡在"
                         "等长流上（表现是「连不上」）。那条长流永远不发消息、只发心跳，"
                         "本 server 没有服务器主动推送的场景")
    ap.add_argument("--timezone", metavar="IANA名",
                    help="记忆所有者的时区（例如 Asia/Shanghai），也可用环境变量 "
                         "MEMORY_TIMEZONE。自然日＝这个时区的 00:00～23:59，写回归窗、"
                         "记录标题与检索标签同一个口径。不配就用默认值 Asia/Shanghai"
                         "（东八区），--doctor 会报 ⚠——⚠ 不在东八区的话一定要配，"
                         "否则写下的记忆日期会静默错一天。没有 IANA 时区数据库的机器"
                         "（Windows 裸装）可以装 tzdata，或退而写固定偏移 UTC+08:00"
                         "（⚠ 不懂夏令时）")
    ap.add_argument("--token",
                    help="HTTP 传输的 Bearer token（也可用环境变量 MEMORY_HTTP_TOKEN；"
                         "客户端侧填进 bearerToken/Authorization 头）")
    ap.add_argument("--hook-token", dest="hook_token",
                    help="只发给宿主 hook 的第二条 Bearer token（也可用环境变量 "
                         "MEMORY_HTTP_HOOK_TOKEN）。配了它之后：拿这条 token 的请求"
                         "才看得见、调得动自动浮现宿主入口 latent_passive_recall；"
                         "--token 那条与其它任何调用方拿到的工具表少这一项，盲调也只"
                         "得到「未知工具」。⚠ fail-closed：不配＝对所有凭证关闭，宿主 hook 自己"
                         "也用不了——它跟「部署必须配 token」是一套。")
    ap.add_argument("--admin-token", dest="admin_token",
                    help="给人看的只读口子（/admin/api，山屋页面用）的钥匙，也认环境变量 "
                         "MEMORY_HTTP_ADMIN_TOKEN。不配＝这个口子不存在。不能跟 --token、"
                         "--hook-token 相同；模型看不见它，它也调不动 /mcp。配了它同时打开便条："
                         "工具表多 latent_note_reply、开场最先给还没回的便条——走 stdio 时没有"
                         "页面口子，但照样开便条，让另一个进程起的山屋页面上写的便条有人回")
    ap.add_argument("--raw-dir", dest="raw_dir", metavar="目录",
                    help="聊天原文目录（也认环境变量 LATENT_RAW_DIR），由后台落档写入，不能放在语料目录里。"
                         "配了工具表多一个 latent_replay，能从一条记忆翻回当时的原话；不配就没有")
    ap.add_argument("--ui", metavar="目录",
                    help="配 --http：把这个目录挂在 /hut/（记忆可视化的静态页；页面里没有记忆）")
    ap.add_argument("--persona", metavar="人格文件",
                    help="配 --admin-token：/admin/api/milestones 只读其中的里程碑那一节")
    ap.add_argument("--log-file", dest="log_file", metavar="路径",
                    help="把本该只走 stderr 的诊断输出（启动横幅、拒绝记录、异常堆栈）"
                         "同时追加落盘一份。stdio 形态下 stderr 由客户端接管、经常被直接"
                         "丢弃，不配这个就等于没有任何排查落点。文件按追加写，每次进程"
                         "启动写一行带 pid 的横幅——同一个文件里出现第二条横幅即可证明"
                         "子进程重启过")
    args = ap.parse_args()

    # ⚠ 紧跟在 parse 之后：再往下就是 config／load／bind 三段，那几段的失败正是最需要
    # 落盘的一类。装晚一行，就漏掉一类。
    if args.log_file:
        sys.stderr = install_stderr_tee(args.log_file)

    # 这次运行最终会不会把 stdout 交给 MCP 协议流？只有它为真，启动失败才需要走协议
    # 降级壳；这条谓词跟失败发生在哪一行无关（任务卡「stdio 档启动失败无出口」第一节）。
    # 它同时是既有 `if args.http:` 那半判据的补全——把 selftest／doctor／没给 corpus 也算上。
    _will_serve_stdio = bool(args.corpus) and not args.http \
                        and not args.selftest and not args.doctor

    def _startup_failed(stage, exc):
        """`args` 解析之后任何启动失败的唯一出口：给人话、落盘，再按传输形态送到用户
        眼前。作用域是 `args` 解析之后的**所有**失败（config／load／bind），不再只
        覆盖 `elif args.corpus:` 之内那一段（2026.08.22「stdio 档启动失败无出口」把它提前）。

        ⚠ **别在这里加任何"那就降级起来吧"的分支**——检查该拒还是拒
        （任务卡「服务端起不来时全是裸堆栈」第五节第一条：这次的问题是失败时没给
        出路，不是失败判得太严）。"""
        path = write_startup_log(
            startup_failure_report(stage, exc, embed=args.embed,
                                   http_bind=args.http), exc)
        report = startup_failure_report(stage, exc, embed=args.embed,
                                        http_bind=args.http, log_path=path)
        print(report, file=sys.stderr)
        if not _will_serve_stdio:
            # ⚠ 只有 stdout 将成为协议流时才套降级壳。--http／--doctor／--selftest／
            # 没给 --corpus 这几条，stdout 是给人读的（横幅／体检报告／帮助），人就在
            # 终端前盯着 stderr——**绝不许给它们套壳**：往给人看的输出里吐 JSON-RPC，
            # 是把一个能用的输出变成不能用的（任务卡第一节反向约束）。照常非零退出。
            sys.exit(1)
        # stdio 档：stderr 进不了用户界面（客户端只显示「连接失败」），
        # 改由降级壳把这段话从协议里送过去（2026.08.06 维护者拍板的修法）
        StartupFailureServer(report).serve_stdio()
        sys.exit(1)

    # 时区一个进程一份，stdio／HTTP／--doctor 三条路共用（任务卡"写回时区与跨日归窗"）。
    # ⚠ 非法时区名不静默退 UTC，走上面的启动失败唯一出口：stdio 档从前它走 ap.error →
    #   stderr → 客户端丢弃，stdout 全空、last-startup-error.log 也没写，一个字到不了
    #   用户眼前（任务卡「stdio 档启动失败无出口」第二节第 3b 条实测）。
    tz_name = args.timezone or os.environ.get("MEMORY_TIMEZONE") or ""
    try:
        time_ctx = TimeContext(tz_name.strip()) if tz_name.strip() else TimeContext.default()
    except ValueError as e:
        _startup_failed("config", e)
    timezone_notice = None
    if args.corpus and not args.selftest and not args.doctor and not tz_name.strip():
        timezone_notice = timezone_default_notice(time_ctx.name, detect_local_timezone())
        if timezone_notice:
            # HTTP／手动启动的人直接在终端看；stdio 客户端可能丢 stderr，下面还会把
            # 同一句接进 initialize instructions，不能只满足“代码确实 print 过”。
            print(timezone_notice, file=sys.stderr)
    if args.selftest:
        _selftest()
    elif args.doctor:
        if not args.corpus:
            ap.error("--doctor 要跟 --corpus 一起用：体检的就是它指向的那个目录")
        checks = diagnose(args.corpus, threads_path=args.threads, embed=args.embed,
                          time_context=time_ctx, index_dir=args.index_dir,
                          require_unresolved_review=args.require_unresolved_review,
                          write_dir=args.write_dir)
        print(json.dumps(doctor_json(checks), ensure_ascii=False, indent=2) if args.json
              else format_doctor_report(checks))
        # 退出码给自动化用：有 ✗ 就非零，⚠ 不算失败（那些是"能用但会悄悄变差"）
        sys.exit(1 if any(c["level"] == FAIL for c in checks) else 0)
    elif args.corpus:
        # 慢的时候要有话说（第 4 条）：stdio 只加提示，不动加载时序（靶心四）。
        # --http 例外（任务卡「HTTP 启动先握手后建索引」）：先开端口，真索引后台建，建好前工具回“还在建”。
        # stdio 握手走 stdout、客户端按进程起，不适用。
        _defer = bool(args.http)
        _load_done = slow_load_notice() if not _defer else (lambda: None)
        try:
            _provider = resolve_provider(args.embed_provider) if args.embed else None
            source_dirs, loader = make_corpus_loader(
                args.corpus, index_dir=args.index_dir, embed=args.embed,
                provider=_provider)
            srv = MemoryServer(index=None if _defer else loader(),
                               defer_index=_defer, fact_provider=_provider,
                               thread_store=ThreadStore(args.threads),
                               corpus_dir=args.corpus,
                               weights_path=Path(args.corpus) / ".weights.json",
                               retractions_path=Path(args.corpus) / ".retractions.json",
                               supersessions_path=Path(args.corpus) / ".supersessions.json",
                               entities_path=Path(args.corpus) / ".entities.json",
                               loader=loader, time_context=time_ctx,
                               source_dirs=source_dirs, index_dir=args.index_dir,
                               write_dir=args.write_dir,
                               startup_notice=timezone_notice,
                               require_unresolved_review=args.require_unresolved_review,
                               enable_passive_recall=args.passive_recall)
        except Exception as e:                       # noqa: BLE001（裸堆栈正是本卡要消灭的）
            _load_done()
            _startup_failed("load", e)
        finally:
            _load_done()
        raw_dir = args.raw_dir or os.environ.get("LATENT_RAW_DIR")
        if raw_dir:
            try:
                srv.enable_replay(raw_dir)
            except ValueError as e:
                _startup_failed("config", e)
        # 便条不只属于起了页面的那个进程：山屋常由另一个 HTTP 进程挂着，TA 这边走 stdio 也要
        # 看得到、回得了。配了页面钥匙（参数或环境变量）就开，不看传输形态。
        admin_token = (args.admin_token
                       or os.environ.get("MEMORY_HTTP_ADMIN_TOKEN") or None)
        if admin_token:
            srv.enable_notes()
        if args.http:
            host, _, port = args.http.rpartition(":")
            host = host or "127.0.0.1"
            token = args.token or os.environ.get("MEMORY_HTTP_TOKEN") or None
            hook_token = (args.hook_token
                          or os.environ.get("MEMORY_HTTP_HOOK_TOKEN") or None)
            if hook_token and hook_token == token:
                ap.error("--hook-token 跟 --token 一样等于没分开：两条凭证相同时"
                         "服务端照样分不出宿主 hook 与模型，隐藏入口仍然全开。")
            if admin_token and admin_token in (token, hook_token):
                ap.error("--admin-token 不能跟 --token／--hook-token 相同：三把钥匙要分开，"
                         "不然模型拿着自己那把就能读页面口子")
            admin = None
            if admin_token:
                from admin_api import AdminAPI
                admin = AdminAPI(
                    srv, persona_path=args.persona,
                    fact_path=(os.environ.get("LATENT_PASSIVE_FACTS")
                               or Path(args.corpus).resolve().parent / "事实库"),
                    diagnose=lambda: doctor_json(diagnose(
                        args.corpus, threads_path=args.threads, time_context=time_ctx,
                        index_dir=args.index_dir, write_dir=args.write_dir,
                        require_unresolved_review=args.require_unresolved_review)))
            try:
                httpd = make_http_server(srv, host=host, port=int(port), token=token,
                                         sse_stream=args.sse_stream,
                                         hook_token=hook_token, admin=admin,
                                         admin_token=admin_token, ui_dir=args.ui)
            except ValueError as e:
                ap.error(str(e))
            except OSError as e:                     # 端口被占等绑定失败（第 3 条）
                _startup_failed("bind", e)
            # 起动横幅进 stderr（stdio 传输里 stdout 是协议流，这里沿用习惯）
            hidden_note = ("仅宿主凭证可见" if hook_token else
                           "对所有凭证关闭（fail-closed：没配 --hook-token，宿主 hook 自己也用不了）")
            def _background_load_failed(exc):
                # 首次加载失败与改动前一样：给人话、落盘、非零退出（该拒还是拒，不降级成
                # “端口开着永远 503”）。后台线程里 sys.exit 只会结束线程，所以走 os._exit。
                path = write_startup_log(
                    startup_failure_report("load", exc, embed=args.embed, http_bind=args.http), exc)
                print(startup_failure_report("load", exc, embed=args.embed,
                                             http_bind=args.http, log_path=path), file=sys.stderr)
                sys.stderr.flush()
                os._exit(1)
            srv.start_background_load(on_error=_background_load_failed)
            print("索引在后台建：握手已经可用，建好之前工具调用会回“索引还在建”。", file=sys.stderr)
            print(f"Streamable HTTP 服务在 http://{host}:{httpd.server_address[1]} "
                  f"（鉴权：{'Bearer token' if (token or hook_token) else '无——仅限回环+外层反代'}；"
                  f"隐藏入口：{hidden_note}；"
                  f"{'页面口子：开（/admin/api）；' if admin else ''}"
                  f"{'静态页：/hut/；' if args.ui else ''}"
                  f"语料变化自动重读）", file=sys.stderr)
            # 非回环绑定多打一行 TLS 提醒：只提示、不拒绝起动，也不看有没有配 token
            notice = http_tls_notice(host)
            if notice:
                print(notice, file=sys.stderr)
            httpd.serve_forever()
        else:
            srv.serve_stdio()
    else:
        ap.print_help()

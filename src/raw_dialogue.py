#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原话库：聊天原文单独存一份，从一条整理过的记忆翻回当时那一段。

目录里只有两种文件，都只追加：
  YYYY-MM-DD.jsonl   一天一个，每行 {"id", "ts", "role": "user"|"assistant", "text"}
  links.jsonl        每行 {"recordId", "from", "to"}：这条记忆整理自哪段时间的对话

原文不进检索索引，也不自动浮现。定位靠 latent_search 先选中一条记忆，这里只在它对应的那段时间里
找最贴近的一轮；没有对应关系的记忆退回按日期找当天。

  python3 raw_dialogue.py import --raw-dir <目录> --source claude-code:<文件或目录>
  python3 raw_dialogue.py import --raw-dir <目录> --source jsonl:<文件>
  python3 raw_dialogue.py import --raw-dir <目录> --source export:<导出文件> [--me <AI 在里面的名字>]
  python3 raw_dialogue.py --selftest

零依赖，stdlib only。
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_retrieval import BM25, tokenize  # noqa: E402
from time_context import TimeContext  # noqa: E402

LINKS = "links.jsonl"
_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
GAP_SECONDS = 1800          # 隔这么久没说话算换了一场，同 memory_import 的会话边界
# 一次给多少：虚构对话上量过，12 条常把一来一回截断，20 条基本带得全
PAGE_MESSAGES = 20
PAGE_CHARS = 4000
RECORD_WEIGHT = 0.3         # 记忆正文只帮忙定位，问法优先
SPEAKER = {"user": "对方", "assistant": "我"}


class RawDialogueError(ValueError):
    """说给模型听的失败原因。"""


def _read_rows(path):
    """逐行读 jsonl；坏行跳过并报个数，不让一行坏数据挡住整天。"""
    try:
        # 只按 \n 切：splitlines() 把 U+2028、U+0085 也算换行，正文里带一个那句就读不出来
        lines = path.read_text(encoding="utf-8").split("\n")
    except FileNotFoundError:
        return []
    rows, bad = [], 0
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if isinstance(row, dict):
            rows.append(row)
        elif line.strip():
            bad += 1
    if bad:
        print(f"[raw_dialogue] {path.name} 有 {bad} 行读不了，已跳过", file=sys.stderr)
    return rows


def _append_rows(path, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    with open(path, "a+b") as f:
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":      # 上次写到一半断了：另起一行，别把新的接在坏行后面
                data = b"\n" + data
        f.write(data)


def _same(row):
    """同一条消息从不同来源导入时 id 会不同，按时刻＋说话人＋正文再认一次。"""
    return int(row["ts"]), row["role"], row["text"]


class RawStore:
    def __init__(self, root, time_context=None):
        self.root = Path(root).expanduser()
        self.tc = time_context or TimeContext.default()

    # ---------- 写 ----------

    def add(self, messages):
        """messages：(id, epoch 秒, role, text)。已经有的跳过，返回新写了几条。"""
        by_day = {}
        for mid, ts, role, text in messages:
            if role in SPEAKER and str(text).strip():
                by_day.setdefault(self.tc.local_date(ts), []).append(
                    {"id": str(mid), "ts": float(ts), "role": role, "text": str(text)})
        if not by_day:
            return 0
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        added = 0
        # ponytail: 每次都拿当天已有的全量比对；聊天文本量级够用，嫌慢再记写到哪一刻
        for day, rows in by_day.items():
            have = self.day(day)
            ids, seen = {r["id"] for r in have}, {_same(r) for r in have}
            fresh = []
            for row in rows:
                if row["id"] not in ids and _same(row) not in seen:
                    ids.add(row["id"])
                    seen.add(_same(row))
                    fresh.append(row)
            if fresh:
                _append_rows(self.root / f"{day}.jsonl", fresh)
                added += len(fresh)
        return added

    def link(self, record_id, start, end):
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        _append_rows(self.root / LINKS, [{"recordId": record_id, "from": float(start), "to": float(end)}])

    # ---------- 读 ----------

    def days(self):
        return sorted(p.stem for p in self.root.glob("*.jsonl") if _DAY_RE.fullmatch(p.stem))

    def day(self, day):
        out, ids, seen = [], set(), set()
        for r in _read_rows(self.root / f"{day}.jsonl"):
            if not (isinstance(r.get("ts"), (int, float)) and r.get("role") in SPEAKER
                    and isinstance(r.get("text"), str) and "id" in r):
                continue
            row = {"id": str(r["id"]), "ts": float(r["ts"]), "role": r["role"], "text": r["text"], "day": day}
            if row["id"] in ids or _same(row) in seen:
                continue
            ids.add(row["id"])
            seen.add(_same(row))
            out.append(row)
        return sorted(out, key=lambda r: r["ts"])

    def _nearby(self, first, last=None):
        """first～last 这几天，连同前后各一个有记录的日子（跨零点、隔天接着聊都接得上）。"""
        last = last or first
        days = self.days()
        inside = [d for d in days if first <= d <= last]
        before = [d for d in days if d < first][-1:]
        after = [d for d in days if d > last][:1]
        return [m for d in before + inside + after for m in self.day(d)]

    def _edge(self, day, forward):
        """day 之后（或之前）最近的一条，没有就 None。"""
        days = [d for d in self.days() if (d > day if forward else d < day)]
        for d in days if forward else reversed(days):
            rows = self.day(d)
            if rows:
                return rows[0 if forward else -1]
        return None

    def span(self, record_id):
        found = None
        for r in _read_rows(self.root / LINKS):
            if r.get("recordId") == record_id and "from" in r and "to" in r:
                found = float(r["from"]), float(r["to"])
        return found

    # ---------- 翻 ----------

    def locate(self, record_ids, query, record_text="", day=None):
        """从一条记忆翻到当时最贴近的那一段。record_ids 含旧编号，day 是记忆的日期（没有就 None）。"""
        if not self.days():
            raise RawDialogueError("原话库还是空的，没有可翻的聊天原文。整理过的记忆仍可用 latent_search 查。")
        span = next(filter(None, map(self.span, record_ids)), None)
        if span:
            msgs = self._nearby(self.tc.local_date(span[0]), self.tc.local_date(span[1]))
            inside = [span[0] <= m["ts"] <= span[1] for m in msgs]
        elif day:
            msgs = self._nearby(day)
            inside = [m["day"] == day for m in msgs]
        else:
            raise RawDialogueError("这条记忆没有可靠的日期，也没记来自哪段对话，翻不到原话。")
        if not any(inside):
            raise RawDialogueError("这条记忆那天的聊天原文不在原话库里，只有整理过的记录。"
                                   "如实说只记得大概，不要自己补当时的原话。")
        turns = _turns(msgs)
        scope = [i for i, (a, b) in enumerate(turns) if any(inside[a:b])]
        bm25 = BM25(tokenize("\n".join(m["text"] for m in msgs[slice(*turns[i])])) for i in scope)
        by_query, by_record = bm25.scores(tokenize(query)), bm25.scores(tokenize(record_text))
        qmax, rmax = max(by_query), max(by_record)
        if not qmax and not rmax:
            raise RawDialogueError("那段时间有原话，但问法和它对不上。换个当时可能说过的词再试一次。")
        score = [(q / qmax if qmax else 0) + RECORD_WEIGHT * (r / rmax if rmax else 0)
                 for q, r in zip(by_query, by_record)]
        hit = scope[score.index(max(score))]
        note = "" if qmax else "问法里的词当时没有原样出现，这是按那条记忆的内容找到的最接近的一段。"
        return self._render(msgs, *_around(msgs, turns, hit), note)

    def page(self, cursor, forward):
        """从游标（日期/消息 id）往前或往后翻一段，不含游标那条。"""
        day, _, mid = str(cursor).partition("/")
        msgs = self._nearby(day) if _DAY_RE.fullmatch(day) else []
        at = next((i for i, m in enumerate(msgs) if m["day"] == day and m["id"] == mid), None)
        if at is None:
            raise RawDialogueError("before／after 要从上一段末尾逐字抄，这个位置在原话库里找不到。")
        base = at + 1 if forward else 0
        part = msgs[base:] if forward else msgs[:at]
        if not part:
            raise RawDialogueError("后面没有更多原话了。" if forward else "前面没有更早的原话了。")
        turns = _turns(part)
        lo, hi = _around(part, turns, 0 if forward else len(turns) - 1)
        return self._render(msgs, base + lo, base + hi)

    def _render(self, msgs, lo, hi, note=""):
        shown = msgs[lo:hi]

        def clock(m, date=False):
            stamp = self.tc.isoformat(m["ts"])
            return (stamp[:10].replace("-", ".") + " " if date else "") + stamp[11:16]

        head = (f"【当时的原话】{clock(shown[0], True)} 到 "
                f"{clock(shown[-1], shown[-1]['day'] != shown[0]['day'])}，逐字记录。")
        lines = [head + note]
        lines += [f"[{clock(m)}] {SPEAKER[m['role']]}：{_clip(m['text'])}" for m in shown]
        lines.append("")
        # 到了已载入那几天的边上，再看更早／更晚的日子还有没有
        earlier = msgs[lo - 1] if lo else self._edge(shown[0]["day"], forward=False)
        later = msgs[hi] if hi < len(msgs) else self._edge(shown[-1]["day"], forward=True)
        if earlier:
            lines.append(f"往前翻：before={shown[0]['day']}/{shown[0]['id']}"
                         f"（上一条在 {clock(earlier, True)}）")
        else:
            lines.append("前面没有更早的原话了。")
        if later:
            lines.append(f"往后翻：after={shown[-1]['day']}/{shown[-1]['id']}"
                         f"（下一条在 {clock(later, True)}）")
        else:
            lines.append("后面没有更多原话了。")
        return "\n".join(lines)


def _clip(text):
    if len(text) <= PAGE_CHARS:
        return text
    return text[:PAGE_CHARS] + f"…（这条太长，只给前 {PAGE_CHARS} 字，全长 {len(text)} 字）"


def _size(msgs, lo, hi):
    return sum(min(len(m["text"]), PAGE_CHARS) for m in msgs[lo:hi])


def _turns(msgs):
    """切成一轮一轮：对方开口到我答完。中间隔太久、或一轮大到一页放不下，也断开。返回 [(起, 止)]。"""
    out, start = [], 0
    for i in range(1, len(msgs) + 1):
        if (i == len(msgs)
                or (msgs[i]["role"] == "user" and msgs[i - 1]["role"] == "assistant")
                or msgs[i]["ts"] - msgs[i - 1]["ts"] > GAP_SECONDS
                or i - start >= PAGE_MESSAGES or _size(msgs, start, i + 1) > PAGE_CHARS):
            out.append((start, i))
            start = i
    return out


def _around(msgs, turns, hit):
    """以命中那轮为中心整轮整轮往外扩，前文优先（两轮前、一轮后），放不下或隔太久就停在那一侧。"""
    first = last = hit
    room = {-1: True, 1: True}

    def grow(side):
        nonlocal first, last
        if not room[side]:
            return
        i = first - 1 if side < 0 else last + 1
        if 0 <= i < len(turns):
            lo, hi = turns[min(i, first)][0], turns[max(i, last)][1]
            edge = turns[first][0] if side < 0 else turns[i][0]
            if (msgs[edge]["ts"] - msgs[edge - 1]["ts"] <= GAP_SECONDS
                    and hi - lo <= PAGE_MESSAGES and _size(msgs, lo, hi) <= PAGE_CHARS):
                first, last = min(i, first), max(i, last)
                return
        room[side] = False

    while any(room.values()):
        for side in (-1, -1, 1):
            grow(side)
    return turns[first][0], turns[last][1]


# ---------------------------------------------------------------- 补旧对话

def _read_source(source, me, tc):
    kind, _, path = source.partition(":")
    if kind != "export":
        from background_archive import load_messages
        return [(m.key, m.epoch, m.role, m.text) for m in load_messages(source)], 0
    from memory_import import load_any
    out, skipped = [], 0
    for e in load_any(path, tc.zone):      # 导出文件里没写时区的时间，按用户的时区读，不看这台机器
        # 没有说话人的是整理稿，没有时间的放不进时间线：都不是能翻的原话
        if not e.speaker or e.timestamp is None:
            skipped += 1
            continue
        role = "assistant" if e.speaker.lower() == "assistant" or e.speaker == me else "user"
        key = hashlib.sha256(f"{e.timestamp}\x1f{role}\x1f{e.text}".encode("utf-8")).hexdigest()[:16]
        out.append((key, e.timestamp, role, e.text))
    return out, skipped


def main(argv):
    if argv[1:2] == ["--selftest"]:
        return _selftest()
    p = argparse.ArgumentParser(description="Latent 原话库：把已有的聊天记录补进来")
    p.add_argument("command", choices=["import"])
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--source", required=True, help="claude-code:<路径>、jsonl:<文件> 或 export:<导出文件>")
    p.add_argument("--me", help="export 用：AI 这一方在记录里的名字；说话人本来就是 assistant 的不用填")
    p.add_argument("--timezone", default=None, help="要和服务端一致；不填用东八区")
    args = p.parse_args(argv[1:])
    tc = TimeContext(args.timezone) if args.timezone else TimeContext.default()
    messages, skipped = _read_source(args.source, args.me, tc)
    roles = {role for _, _, role, _ in messages}
    if messages and roles != {"user", "assistant"}:
        print("只认出了一方在说话，没有写入。说话人是名字时，用 --me 写明哪个是 AI。", file=sys.stderr)
        return 1
    store = RawStore(args.raw_dir, tc)
    print(json.dumps({"read": len(messages), "added": store.add(messages),
                      "skippedNoSpeakerOrTime": skipped}, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- 自检（虚构对话）

def _selftest():
    import tempfile
    tc = TimeContext("UTC+08:00")
    base = tc.midnight_epoch("2026-09-01")

    def at(hour, minute=0):
        return base + hour * 3600 + minute * 60

    talk = []
    for i in range(20):                       # 上午闲聊 20 轮，每轮两句
        talk += [(f"u{i}", at(9, i * 2), "user", f"第{i}盆花浇过水没有"),
                 (f"a{i}", at(9, i * 2 + 1), "assistant", f"第{i}盆早上浇过")]
    talk += [("k1", at(14), "user", "陶艺课的杯子裂了"),
             ("k2", at(14, 1), "assistant", "裂在哪儿，拿给我看看"),
             ("k3", at(14, 2), "user", "杯口，我有点难过"),
             ("k4", at(14, 3), "assistant", "那我们拿金漆补上它"),
             ("n1", at(23, 58), "user", "睡不着"), ("n2", at(24, 1), "assistant", "我陪你说会儿话")]
    # 后面几天各只有一两句：翻到已载入那几天的边上时，不能误报“没有更多了”
    talk += [(f"s{d}", at(24 * d + 8), "user" if d % 2 else "assistant", f"第{d}天的早安") for d in range(2, 7)]
    with tempfile.TemporaryDirectory() as td:
        store = RawStore(Path(td) / "raw", tc)
        try:
            store.locate(["a" * 16], "杯子", day="2026-09-01")
            raise AssertionError("空库要明说")
        except RawDialogueError as e:
            assert "空的" in str(e)
        # 1. 重复写不多一条；换了 id 的同一句也认得出；跨零点落到第二天
        assert store.add(talk) == len(talk) and store.add(talk) == 0
        assert store.add([("另一个来源", *talk[0][1:])]) == 0
        assert store.days() == [f"2026-09-0{d}" for d in range(1, 8)]
        # 2. 有对应关系：落在那段时间里，整段给全，隔了几小时的上午不带进来
        store.link("b" * 16, at(14), at(14, 3))
        text = store.locate(["b" * 16], "杯子裂了怎么办", "杯子裂了，决定用金漆补")
        assert "[14:00] 对方：陶艺课的杯子裂了" in text and "[14:03] 我：那我们拿金漆补上它" in text, text
        assert "浇过" not in text and "睡不着" not in text, "隔了半小时以上就停"
        # 3. 没有对应关系：按记忆日期找当天；问法一个词都没对上时靠记忆正文，并说明
        assert "陶艺课" in store.locate(["c" * 16], "杯子裂了", day="2026-09-01")
        vague = store.locate(["c" * 16], "XYZQ", "金漆补杯子", day="2026-09-01")
        assert "金漆" in vague and "没有原样出现" in vague
        # 4. 对应关系压过日期：隔天补记的记忆也翻得到前一天
        assert "陶艺课" in store.locate(["b" * 16], "杯子", day="2026-09-02")
        # 5. 往前往后翻：不重不漏，拼起来就是原样
        first = store.locate(["d" * 16], "第10盆花", day="2026-09-01")
        ids = [m[0] for m in talk]

        def shown(block):
            return [ids[k] for k, m in enumerate(talk) if f"：{m[3]}\n" in block]

        got, block = shown(first), first
        assert "u10" in got and len(got) <= PAGE_MESSAGES
        assert got.index("u10") > len(got) - 1 - got.index("a10"), "前文要给得比后文多"
        while "before=" in block:
            block = store.page(re.search(r"before=(\S+?)（", block).group(1), forward=False)
            got = shown(block) + got
        block = first
        while "after=" in block:
            block = store.page(re.search(r"after=(\S+?)（", block).group(1), forward=True)
            got += shown(block)
        assert got == ids, got
        # 6. 跨零点接得上
        night = store.locate(["e" * 16], "睡不着", day="2026-09-01")
        assert "我陪你说会儿话" in night and "2026.09.02 00:01" in night, night
        # 7. 那天没有原文、没有日期、游标抄错：都明说
        for call, want in ((lambda: store.locate(["f" * 16], "杯子", day="2026-08-01"), "不在原话库里"),
                           (lambda: store.locate(["f" * 16], "杯子"), "没有可靠的日期"),
                           (lambda: store.page("2026-09-01/没有", True), "逐字抄"),
                           (lambda: store.page("../../etc/passwd", True), "逐字抄")):
            try:
                call()
                raise AssertionError(want)
            except RawDialogueError as e:
                assert want in str(e), e
        # 8. 上次写到一半断了：坏行跳过，新的照样读得到
        with open(store.root / "2026-10-03.jsonl", "w", encoding="utf-8") as f:
            f.write('{"id": "半行')
        store.add([("z1", tc.midnight_epoch("2026-10-03") + 60, "user", "新的一天")])
        assert [m["text"] for m in store.day("2026-10-03")] == ["新的一天"]
        # 正文里带 U+2028、U+0085：一行一条不能断在半截
        odd = "她把山茶搬进屋，\u2028又浇了一次水，\u0085还给它起了名字。"
        store.add([("z2", tc.midnight_epoch("2026-10-04") + 60, "user", odd)])
        assert [m["text"] for m in store.day("2026-10-04")] == [odd]
        # 9. 单条超长：截断要说明；一轮太大也放得下、翻得动
        later = tc.midnight_epoch("2026-10-05")
        store.add([("L1", later, "user", "讲个长故事"), ("L2", later + 60, "assistant", "从前" * 3000),
                   ("L3", later + 120, "user", "真好听")])
        long = store.locate(["f" * 16], "从前", day="2026-10-05")
        assert "全长 6000 字" in long and "before=" in long and "after=" in long
        # 10. 导出文件：说话人是名字时必须写明谁是 AI
        log = Path(td) / "chat.txt"
        log.write_text("2026-10-08 21:03 林夏\n风好大\n2026-10-08 21:04 阿澈\n把窗关上\n", encoding="utf-8")
        argv = ["x", "import", "--raw-dir", str(store.root), "--source", f"export:{log}"]
        assert main(argv) == 1 and not store.day("2026-10-08")
        assert main(argv + ["--me", "阿澈"]) == 0
        assert [(m["role"], tc.isoformat(m["ts"])) for m in store.day("2026-10-08")] \
            == [("user", tc.isoformat(tc.midnight_epoch("2026-10-08") + 75780)),
                ("assistant", tc.isoformat(tc.midnight_epoch("2026-10-08") + 75840))], "21:03 就是用户那边的 21:03，不看机器时区"
    print("selftest ok（raw_dialogue：重复写不多条 / 按对应关系和日期定位 / 隔久就停、前文优先 / "
          "前后翻不重不漏 / 跨零点 / 没有原文明说 / 半行坏数据 / 特殊换行符 / 超长截断 / 导出补录）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

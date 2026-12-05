"""小説家になろう版 PDF から抽出したテキストを整え、話ごとに分ける（フェーズ1b、SPEC 5.1.2）。

なろう版 PDF の構成（抽出後のテキストで見た形）：
- 先頭に、注意事項・作品情報（【…】の項目）・URL などの前付けがある。最初の話の見出しより前は
  すべて本文ではないので除く。
- 各話は「字下げ + タイトル」の見出し行と空行で始まる。作者の前書き・後書きは、
  「タイトル（前書き）」「タイトル（後書き）」という別の見出しの区切りとして、本文の前後に入る。
- 章が変わるところでは、前の章の最後の話の末尾に「第◯章 …編 － 終 －」、次の話の見出しの直前に
  章の見出しが入る。どちらも物語の文ではないので本文から除き、章の名前は話のメタ情報に残す。

前書き・後書きは、作者が物語の外から話す文（お礼や告知など）なので、既定では学習データから外す。
混ぜると、物語の途中で作者の語りに切り替わる書き方まで学習してしまうため。外したものは notes/ に
保存し、残したいものは設定で選べるようにする。

話ごとにファイルを分けるのは、train/val を話の単位で分けるため（SPEC 5.4）。

作品の本文は端末に出さない。端末と stats.json には数値だけを出し、本文を含む確認用の抜粋は
review.txt（dataset/ の中、gitignore）に書いて、作業者が自分で開いて読む。

実行：uv run python -m pastiche_lm.preprocess.clean_narou
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field

from pastiche_lm.config import load_config, load_local, resolve_path
from pastiche_lm.extract.pdf_text import pick_even, text_stats
from pastiche_lm.preprocess.normalize import (
    FULLWIDTH_SPACE,
    blank_run_lengths,
    collapse_blank_lines,
    normalize_lines,
    normalize_separators,
)

BODY, PREFACE, AFTERWORD = "body", "preface", "afterword"
NOTE_KIND = {"前書き": PREFACE, "後書き": AFTERWORD}


@dataclass
class Section:
    """見出しから次の見出しの前までの区切り。"""

    kind: str  # BODY / PREFACE / AFTERWORD
    title: str  # 字下げと（前書き）（後書き）の印を除いたタイトル
    line_no: int  # 見出し行の位置（0 始まり。review.txt で場所を示すため）
    lines: list[str] = field(default_factory=list)
    text: str = ""  # 正規化を終えた中身（見出し行を含まない）


@dataclass
class Episode:
    title: str
    body: Section
    chapter: str | None
    preface: Section | None = None
    afterword: Section | None = None


class Rules:
    """設定の正規表現をまとめてコンパイルしておく。"""

    def __init__(self, cfg: dict):
        self.max_indent = cfg["max_heading_indent"]
        self.max_chars = cfg["max_heading_chars"]
        self.note_suffix = re.compile(cfg["note_suffix"])
        self.heading = [re.compile(p) for p in cfg["heading_patterns"]]
        self.chapter_heading = [re.compile(p) for p in cfg["chapter_heading_patterns"]]
        self.chapter_end = [re.compile(p) for p in cfg["chapter_end_patterns"]]
        self.separator_chars = cfg["separator_chars"]

    def split_heading(self, line: str) -> tuple[str, str | None] | None:
        """見出しになり得る形なら (タイトル, 前書き/後書きの種類 or None) を返す。

        見出しは全角空白 1〜max_indent 個で字下げされている（PDF の列の位置から付いた字下げ）。
        字下げのない行は章の行、それより深い行は本文の飾り（階段状の行など）なので見出しにしない。
        """
        if len(line) > self.max_chars:
            return None
        rest = line.lstrip(FULLWIDTH_SPACE)
        indent = len(line) - len(rest)
        if not (1 <= indent <= self.max_indent) or not rest or rest[0] == " ":
            return None
        m = self.note_suffix.search(rest)
        if m:
            return rest[: m.start()], NOTE_KIND[m.group(1)]
        return rest, None

    def is_body_title(self, title: str) -> bool:
        return any(p.search(title) for p in self.heading)

    def is_chapter_heading(self, line: str) -> bool:
        return not self.is_chapter_end(line) and any(p.search(line) for p in self.chapter_heading)

    def is_chapter_end(self, line: str) -> bool:
        return any(p.search(line) for p in self.chapter_end)


# ---------------------------------------------------------------------------
# 見出しの検出と区切り
# ---------------------------------------------------------------------------


def find_headings(lines: list[str], rules: Rules) -> list[tuple[int, str, str]]:
    """見出し行を探し、(行番号, 種類, タイトル) のリストを返す。

    1回目で前書き・後書きの見出しを集め、2回目で本文の見出しを決める。本文の見出しは
    heading_patterns に合うもの（直後が空行）と、前書き・後書きと同じタイトルの行。
    後者は「第◯話「…」」の形でない話（番外編など）の見出しを拾うため。
    """

    def next_blank(i: int) -> bool:
        return i + 1 >= len(lines) or lines[i + 1] == ""

    parsed = {i: rules.split_heading(ln) for i, ln in enumerate(lines) if ln}
    parsed = {i: v for i, v in parsed.items() if v is not None}
    notes = {i: v for i, v in parsed.items() if v[1] is not None and next_blank(i)}
    note_titles = {title for title, _ in notes.values()}

    found = []
    for i, (title, kind) in sorted(parsed.items()):
        if i in notes:
            found.append((i, kind, title))
        elif kind is None and (
            (rules.is_body_title(title) and next_blank(i)) or title in note_titles
        ):
            found.append((i, BODY, title))
    return found


def split_sections(lines: list[str], headings) -> tuple[list[str], list[Section]]:
    """見出しで区切る。最初の見出しより前（前付け）は別に返す。"""
    if not headings:
        return lines, []
    front = lines[: headings[0][0]]
    sections = []
    bounds = [h[0] for h in headings] + [len(lines)]
    for (i, kind, title), end in zip(headings, bounds[1:]):
        sections.append(Section(kind=kind, title=title, line_no=i, lines=lines[i + 1: end]))
    return front, sections


def strip_chapter_tail(lines: list[str], rules: Rules) -> tuple[list[str], list[str], list[str]]:
    """区切りの末尾にある章の行（章の終わりの印と、次の章の見出し）を取り除く。

    返り値：(残りの行, 取り除いた章の見出し行, 取り除いた章の終わりの印)。
    章の行は、話の見出しの直前（＝前の区切りの末尾）にしか来ないので、末尾だけを見る。
    本文の途中にある同じ形の行は、作中の文の可能性があるので消さない（数えて報告する）。
    """
    end = len(lines)
    headings: list[str] = []
    ends: list[str] = []
    while True:
        while end > 0 and lines[end - 1] == "":
            end -= 1
        if end == 0:
            break
        last = lines[end - 1]
        if rules.is_chapter_end(last):
            ends.insert(0, last)
        elif rules.is_chapter_heading(last):
            headings.insert(0, last)
        else:
            break
        end -= 1
    return lines[:end], headings, ends


def group_episodes(sections: list[Section], chapters: dict[int, str]) -> tuple[list[Episode], list[Section]]:
    """本文の区切りに、同じタイトルの前書き（直前）と後書き（直後）を付けて、話にまとめる。

    chapters：区切りの番号 → その区切りから始まる章の名前。
    返り値の2つ目は、隣に同じタイトルの本文がない前書き・後書き（見出しの見落としの疑い）。
    """
    episodes: list[Episode] = []
    unpaired: list[Section] = []
    pending: list[Section] = []
    chapter = None
    for k, s in enumerate(sections):
        chapter = chapters.get(k, chapter)
        if s.kind == PREFACE:
            pending.append(s)
        elif s.kind == BODY:
            ep = Episode(title=s.title, body=s, chapter=chapter)
            for p in pending:
                if p.title == s.title and ep.preface is None:
                    ep.preface = p
                else:
                    unpaired.append(p)
            pending = []
            episodes.append(ep)
        else:
            last = episodes[-1] if episodes else None
            if not pending and last and last.title == s.title and last.afterword is None:
                last.afterword = s
            else:
                unpaired.append(s)
    unpaired.extend(pending)
    return episodes, unpaired


# ---------------------------------------------------------------------------
# 全体の処理
# ---------------------------------------------------------------------------


def note_id(ep_index: int, kind: str) -> str:
    return f"{ep_index:04d}-{kind}"


def process(raw: str, cfg: dict, keep_notes: set[str] | None = None) -> dict:
    """テキスト全体を整形して話に分ける。ファイルには書かず、結果を辞書で返す（テストしやすくするため）。"""
    keep_notes = keep_notes or set()
    rules = Rules(cfg)
    stats: dict = {}
    counts: Counter = Counter()
    shapes: Counter = Counter()

    # 1. 行単位の正規化。見出しの形（字下げと直後の空行）を正しく見るため、先に行う。
    #    空行の連続の分布は、まとめる前の状態で記録する（作業者の確認用）。
    stats["空行の連続の分布（抽出直後）"] = blank_run_lengths(raw.replace("\r\n", "\n"))
    text, line_counts = normalize_lines(raw)
    counts.update(line_counts)
    stats["空行の連続の分布（空白だけの行を空行にした後、まとめる前）"] = blank_run_lengths(text)
    lines = text.split("\n")

    # 2. 見出しで区切り、前付けを除く。
    headings = find_headings(lines, rules)
    front, sections = split_sections(lines, headings)

    # 3. 区切りごとに、末尾の章の行を除き、区切り線と空行を整える。
    chapters: dict[int, str] = {}
    removed_chapter_lines: list[tuple[int, str]] = []
    for k, s in enumerate(sections):
        body_lines, ch_heads, ch_ends = strip_chapter_tail(s.lines, rules)
        removed_chapter_lines += [(s.line_no, ln) for ln in ch_ends + ch_heads]
        counts["除いた章の見出し行"] += len(ch_heads)
        counts["除いた章の終わりの印"] += len(ch_ends)
        if ch_heads and k + 1 < len(sections):
            # 章の見出しは次の話の直前にある。2行に分かれている場合もあるので、つないで1つの名前にする。
            chapters[k + 1] = FULLWIDTH_SPACE.join(ch_heads)
        t, n, sh = normalize_separators("\n".join(body_lines), rules.separator_chars)
        counts["区切り線の空白を除いた行"] += n
        shapes.update(sh)
        s.text, n = collapse_blank_lines(t)
        counts["空行の連続をまとめた箇所"] += n

    # 本文に残した、章の行と同じ形の行（作中の文かもしれないので消さず、報告だけする）。
    chapter_like_kept = [
        (s.line_no, ln)
        for s in sections
        for ln in s.text.split("\n")
        if ln and (rules.is_chapter_heading(ln) or rules.is_chapter_end(ln))
    ]

    # 4. 話にまとめ、前書き・後書きを学習に使うか決める。
    episodes, unpaired = group_episodes(sections, chapters)
    texts: list[str] = []
    meta: list[dict] = []
    notes: dict[str, Section] = {}
    for idx, ep in enumerate(episodes, 1):
        parts = []
        included = []
        for kind, sec in ((PREFACE, ep.preface), (BODY, ep.body), (AFTERWORD, ep.afterword)):
            if sec is None:
                continue
            if kind != BODY:
                nid = note_id(idx, kind)
                notes[nid] = sec
                if not (cfg["author_notes"] == "keep" or nid in keep_notes):
                    continue
                included.append(nid)
            if sec.text:
                parts.append(sec.text)
        body = "\n\n".join(parts)
        texts.append(f"{ep.title}\n\n{body}\n" if cfg["keep_title"] else f"{body}\n")
        meta.append({
            "index": idx,
            "file": f"{idx:04d}.txt",
            "title": ep.title,
            "chapter": ep.chapter,
            "chars": len(texts[-1].replace("\n", "")),
            "lines": texts[-1].count("\n"),
            "preface": note_id(idx, PREFACE) if ep.preface else None,
            "afterword": note_id(idx, AFTERWORD) if ep.afterword else None,
            "notes_included": included,
        })
    for k, s in enumerate(unpaired, 1):
        notes[f"unpaired-{k:02d}-{s.kind}"] = s

    # 5. 検証：本文が空の話、長さの外れ値（見出しの見落としの疑い）。
    lengths = [m["chars"] for m in meta]
    median = statistics.median(lengths) if lengths else 0
    ratio = cfg["review"]["max_episode_ratio"]
    outliers = [m["index"] for m in meta if median and m["chars"] > ratio * median]
    empty = [m["index"] for m, ep in zip(meta, episodes) if not ep.body.text]

    kinds = Counter(s.kind for s in sections)
    note_chars = {nid: len(s.text.replace("\n", "")) for nid, s in notes.items()}
    excluded = [nid for nid in notes if not any(nid in m["notes_included"] for m in meta)]
    joined = "\n".join(texts)
    stats.update({
        "前付け（除去）": {"行数": len(front), "文字数": sum(len(ln) for ln in front)},
        "見出し": {"本文": kinds[BODY], "前書き": kinds[PREFACE], "後書き": kinds[AFTERWORD]},
        "話の数": len(episodes),
        "前書き・後書き": {
            "学習に使う": len(notes) - len(excluded),
            "外した数": len(excluded),
            "外した文字数": sum(note_chars[n] for n in excluded),
            "対応する本文のないもの": len(unpaired),
        },
        "本文に残した章らしい行": len(chapter_like_kept),
        "正規化で変えた箇所": dict(counts),
        "区切り線の形（記号×長さ: 数）": dict(shapes.most_common()),
        "2個以上の字下げで始まる本文の行": sum(
            1 for t in texts for ln in t.split("\n") if ln.startswith(FULLWIDTH_SPACE * 2)
        ),
        "空行の連続の分布（整形後）": blank_run_lengths(joined),
        "話の文字数 min/p10/p50/p90/max": _percentiles(lengths),
        "本文が空の話（番号）": empty,
        "長さが外れ値の話（番号）": outliers,
        "出力": text_stats(joined),
    })
    for key in [k for k in stats if k.startswith("空行の連続の分布")]:
        stats[key] = dict(sorted(stats[key].items()))
    return {
        "stats": stats,
        "texts": texts,
        "meta": meta,
        "notes": notes,
        "front": front,
        "sections": sections,
        "removed_chapter_lines": removed_chapter_lines,
        "chapter_like_kept": chapter_like_kept,
        "unpaired": unpaired,
        "outliers": outliers,
        "excluded_notes": excluded,
    }


def _percentiles(values: list[int]) -> list[int]:
    if not values:
        return [0] * 5
    v = sorted(values)

    def p(q):
        return v[min(len(v) - 1, int(len(v) * q / 100))]

    return [v[0], p(10), p(50), p(90), v[-1]]


# ---------------------------------------------------------------------------
# 目視確認用（本文を含む。作業者が自分で開いて読む）
# ---------------------------------------------------------------------------


def build_review(result: dict, rules: Rules, rcfg: dict) -> str:
    out = [
        "# 整形結果の目視確認用（dataset/ の中にあり、Git には入らない）",
        "",
        f"## 1. 前付け（除去した {len(result['front'])} 行）",
        *result["front"],
        "",
        "## 2. 見出しの一覧（行番号 / 種類 / タイトル）",
        *(f"{s.line_no}\t{s.kind}\t{s.title}" for s in result["sections"]),
        "",
        "## 3. 除いた章の行（行番号は直前の見出しの位置）",
        *(f"{n}\t{ln}" for n, ln in result["removed_chapter_lines"]),
        "",
        "## 4. 本文に残した、章の行と同じ形の行（作中の文か確認）",
        *(f"{n}\t{ln}" for n, ln in result["chapter_like_kept"]),
        "",
        "## 5. 対応する本文のない前書き・後書き（見出しの見落としの疑い）",
        *(f"{s.line_no}\t{s.kind}\t{s.title}" for s in result["unpaired"]),
        "",
    ]

    limit = rcfg["note_review_chars"]
    out.append(f"## 6. {limit} 文字を超える前書き・後書き（学習に使うか判断。残すときは local.yaml の preprocess.keep_notes に ID を書く）")
    for nid, s in result["notes"].items():
        if len(s.text) > limit:
            out += [f"--- {nid}（{len(s.text)} 文字）{s.title}", s.text, ""]
    out.append("")

    out.append("## 7. 長さが外れ値の話（見出しを見落としていないか。見出しらしい行を挙げる）")
    for idx in result["outliers"]:
        m = result["meta"][idx - 1]
        out.append(f"--- {m['file']}（{m['chars']} 文字）{m['title']}")
        lines = result["texts"][idx - 1].split("\n")
        for i, ln in enumerate(lines[2:], 2):
            nb = i + 1 >= len(lines) or lines[i + 1] == ""
            # 短く、直後が空行で、文の終わりの記号で終わらない字下げ行を、見出しの候補とする。
            if nb and len(ln) <= 40 and rules.split_heading(ln) and not ln.endswith(("。", "」", "』", "…", "？", "！")):
                out.append(f"  {i}\t{ln}")
    out.append("")

    out.append("## 8. 2個以上の字下げで始まる本文の行（そのまま残した）")
    for m, t in zip(result["meta"], result["texts"]):
        for ln in t.split("\n"):
            if ln.startswith(FULLWIDTH_SPACE * 2):
                out.append(f"{m['file']}\t{ln}")
    out.append("")

    h = rcfg["head_chars"]
    out.append(f"## 9. 話の冒頭（{rcfg['sample_episodes']} 話、各 {h} 文字）")
    for i in pick_even(list(range(len(result["texts"]))), rcfg["sample_episodes"]):
        out += [f"--- {result['meta'][i]['file']}", result["texts"][i][:h], ""]
    return "\n".join(out) + "\n"


def main() -> None:
    cfg = load_config("data")["preprocess"]
    local = load_local().get("preprocess") or {}
    raw = resolve_path(cfg["input"]).read_text(encoding="utf-8")
    result = process(raw, cfg, set(local.get("keep_notes") or []))

    out_dir = resolve_path(cfg["output_dir"])
    ep_dir, notes_dir = out_dir / "episodes", out_dir / "notes"
    for d in (ep_dir, notes_dir):
        d.mkdir(parents=True, exist_ok=True)
        # 前回の出力を消す。話の数が変わったときに古いファイルが残らないように。
        for old in d.glob("*.txt"):
            old.unlink()
    for m, t in zip(result["meta"], result["texts"]):
        (ep_dir / m["file"]).write_text(t, encoding="utf-8")
    for nid, s in result["notes"].items():
        (notes_dir / f"{nid}.txt").write_text(f"{s.title}（{s.kind}）\n\n{s.text}\n", encoding="utf-8")
    with open(out_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for m in result["meta"]:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    report = json.dumps(result["stats"], ensure_ascii=False, indent=2)
    (out_dir / "stats.json").write_text(report, encoding="utf-8")
    (out_dir / "review.txt").write_text(build_review(result, Rules(cfg), cfg["review"]), encoding="utf-8")

    # 本文は表示しない。統計だけを出す。
    print(report)
    print(f"話ごとの本文: {ep_dir}\n目視確認用: {out_dir / 'review.txt'}\n統計: {out_dir / 'stats.json'}")


if __name__ == "__main__":
    main()

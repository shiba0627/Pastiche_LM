"""PDF → 生テキスト（フェーズ1a、SPEC 5.1.1）。

この PDF は縦書きで、1文字ごとに別の要素として入っている。そのため get_text() でそのまま
取り出すと、ほぼ1文字ごとに改行が入る（旧 load_pdf.py の結果）。ここでは文字の座標から
列を組み直し、列のつながり方から段落の切れ目を推定する。

レイアウト調査（inspect_layout.py）でわかったことと、それに基づく処理：
- 本文は縦書き。横書きの文字はページ番号（ページ下端）と表紙だけなので、すべて除く。
- 本文より小さい縦書きの文字はルビ。設定に従って消すか、「｜親文字《るび》」で残す。
- 段落の初めの字下げは、全角空白の文字として入っている。そのまま残す。
  ただし一部の列は、空白の文字がなく、位置だけが下がっている。この場合は、
  下がった文字数だけ全角空白を補い、ほかの段落の書き出しと形を揃える。
- 列が下端まで届かずに終わったら、段落の終わりとみなす。
- 同じページで、列と列の間が標準の間隔の2倍以上空いていたら、空行が入っている。
  空行はいくつ続いても1行にまとめる。ページの境目や、文字のないページでは空行を作らない。

作品の本文は端末に出さない。統計は stats_output、目視確認用の抜粋は review_output に書く。
どちらも dataset/ の中（gitignore）に置く。

実行：uv run python -m pastiche_lm.extract.pdf_text [--ruby drop|annotate]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from dataclasses import dataclass, field

import fitz  # PyMuPDF

from pastiche_lm.config import load_config, load_local, resolve_path

FULLWIDTH_SPACE = "　"


@dataclass
class Char:
    """1文字。x は文字の中心、y は文字の中心（縦書きなので y が読む方向）。"""

    x: float
    y: float
    c: str
    size: float


@dataclass
class Column:
    """縦書きの1列。chars は上から下の順。"""

    page: int
    x: float
    chars: list[Char]
    # ルビ：(親文字の開始位置, 終了位置(含まない), ルビの文字列)。chars の添字で表す。
    ruby: list[tuple[int, int, str]] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.chars[0].y

    @property
    def end(self) -> float:
        return self.chars[-1].y

    def text(self, with_ruby: bool) -> str:
        if not with_ruby or not self.ruby:
            return "".join(ch.c for ch in self.chars)
        out, pos = [], 0
        for s, e, r in sorted(self.ruby):
            out.append("".join(ch.c for ch in self.chars[pos:s]))
            # ｜ で親文字の始まりを示す（青空文庫の記法）。どこまでがルビの対象かが曖昧にならない。
            out.append("｜" + "".join(ch.c for ch in self.chars[s:e]) + "《" + r + "》")
            pos = e
        out.append("".join(ch.c for ch in self.chars[pos:]))
        return "".join(out)


@dataclass
class Geometry:
    """文書全体で共通の、列の位置の基準。"""

    size: float  # 本文のフォントサイズ
    top: float  # 列の始まりの標準位置（字下げなし）
    bottom: float  # 満杯の列の終わりの位置
    pitch: float  # 隣り合う列の標準の間隔


# ---------------------------------------------------------------------------
# 列の組み立て
# ---------------------------------------------------------------------------


def group_columns(chars: list[Char], page: int, tol: float) -> list[Column]:
    """本文の文字を x 座標で列にまとめ、右の列から順に並べる（縦書きは右から左へ読む）。"""
    columns: list[list[Char]] = []
    for ch in sorted(chars, key=lambda c: -c.x):
        if columns and abs(columns[-1][-1].x - ch.x) <= tol:
            columns[-1].append(ch)
        else:
            columns.append([ch])
    result = []
    for col in columns:
        col.sort(key=lambda c: c.y)
        result.append(Column(page=page, x=statistics.mean(c.x for c in col), chars=col))
    return result


def attach_ruby(columns: list[Column], ruby_chars: list[Char], size: float, margin: float) -> int:
    """ルビの文字を、その左側の列の親文字に結びつける。結びつけられなかった文字数を返す。

    縦書きでは、ルビは親文字の右側に小さい文字で並ぶ。この PDF では、ルビはどれも
    親の列のちょうど 11.3pt 右にあり、そこは右隣の列とのちょうど中間でもある。そのため
    「いちばん近い列」では決まらない（距離が同じになる）。必ず「左側の列」を親の列にする。
    左側の列が1文字分より遠いときは、親の列が見つからないとして数える。

    近いルビの文字どうしを1つのまとまりにして、そのまとまりの上下の範囲に
    中心がある本文の文字を、親文字とみなす。
    """
    by_col: dict[int, list[Char]] = {}
    unassigned = 0
    for rc in ruby_chars:
        left = [i for i, col in enumerate(columns) if 0 < rc.x - col.x <= size]
        if not left:
            unassigned += 1
            continue
        idx = min(left, key=lambda i: rc.x - columns[i].x)
        by_col.setdefault(idx, []).append(rc)
    for idx, rcs in by_col.items():
        rcs.sort(key=lambda c: c.y)
        runs: list[list[Char]] = []
        for rc in rcs:
            # ルビの文字どうしの間隔が、ルビ1文字分の1.5倍以内なら同じまとまり。
            if runs and rc.y - runs[-1][-1].y <= rc.size * 1.5:
                runs[-1].append(rc)
            else:
                runs.append([rc])
        col = columns[idx]
        for run in runs:
            lo, hi = run[0].y - size * margin, run[-1].y + size * margin
            base = [i for i, ch in enumerate(col.chars) if lo <= ch.y <= hi]
            if not base:
                unassigned += len(run)
                continue
            col.ruby.append((base[0], base[-1] + 1, "".join(c.c for c in run)))
    return unassigned


def estimate_geometry(columns: list[Column], size: float) -> Geometry:
    """列の始まり・終わり・間隔の標準値を、最も多い値（最頻値）から決める。

    満杯の列はどれも同じ位置で終わるので、終わりの位置の最頻値が下端になる
    （調査では、満杯の列が他のどの長さよりも数倍多い）。
    """
    top = Counter(round(c.start, 1) for c in columns).most_common(1)[0][0]
    bottom = Counter(round(c.end, 1) for c in columns).most_common(1)[0][0]
    gaps = [a.x - b.x for a, b in zip(columns, columns[1:]) if a.page == b.page]
    pitch = statistics.median(gaps) if gaps else size
    return Geometry(size=size, top=top, bottom=bottom, pitch=pitch)


# ---------------------------------------------------------------------------
# 段落の組み立て
# ---------------------------------------------------------------------------


def indent_chars(col: Column, geom: Geometry, edge_tol: float) -> int:
    """列の始まりが、標準の位置から何文字分下がっているか。"""
    offset = col.start - geom.top
    if offset <= geom.size * edge_tol:
        return 0
    return round(offset / geom.size)


def classify(a: Column, b: Column, geom: Geometry, cfg: dict) -> tuple[str, bool, bool]:
    """隣り合う列 a → b の関係を分類し、(分類名, 段落を切るか, 空行を入れるか) を返す。

    分類名は統計と目視確認用。判断の根拠：
    - 同じページで間が空いている → 空行（段落も切る）
    - b の位置が下がっている、または b が全角空白で始まる → b は段落の書き出し
    - a が下端まで届いていない → a で段落が終わった
    - a が満杯で、b が開き括弧で始まる → 会話文の始まりとみなして切る（不確か）
    - a が満杯で、b がそれ以外で始まる → 同じ段落が折り返して続いている
    """
    tol = geom.size * cfg["edge_tolerance"]
    if a.page == b.page and round((a.x - b.x) / geom.pitch) >= cfg["blank_gap_multiple"]:
        return "空の列あり", True, True
    full = a.end >= geom.bottom - tol
    head = "満杯" if full else "途中で終わる"
    if indent_chars(b, geom, cfg["edge_tolerance"]) > 0:
        return f"{head}→位置が下がった列", True, False
    first = b.chars[0].c
    if first == FULLWIDTH_SPACE:
        return f"{head}→全角空白", True, False
    if first in cfg["open_brackets"]:
        return f"{head}→開き括弧", True, False
    if not full:
        return f"{head}→その他", True, False
    return f"{head}→その他（つなぐ）", False, False


# 判断が不確かで、目視確認に回す分類。
UNCERTAIN_KINDS = ("満杯→開き括弧", "途中で終わる→その他")


def assemble(columns: list[Column], geom: Geometry, cfg: dict, with_ruby: bool):
    """列を読む順につなぎ、段落ごとに改行したテキストを作る。

    返り値：(テキスト, 分類ごとの件数, 分類ごとの「つなぎ目の文字位置」のリスト,
    位置の下がった列に補った全角空白の数)。
    """
    pieces: list[str] = []
    length = 0
    kinds: Counter = Counter()
    junctions: dict[str, list[int]] = {}
    added_spaces: Counter = Counter()

    def put(s: str) -> None:
        nonlocal length
        pieces.append(s)
        length += len(s)

    for i, col in enumerate(columns):
        if i > 0:
            kind, brk, blank = classify(columns[i - 1], col, geom, cfg)
            kinds[kind] += 1
            junctions.setdefault(kind, []).append(length)
            if brk:
                put("\n\n" if blank else "\n")
        n = indent_chars(col, geom, cfg["edge_tolerance"])
        if n:
            # 空白の文字がなく位置だけで字下げされた列。下がった分だけ全角空白を補う。
            added_spaces[n] += 1
            put(FULLWIDTH_SPACE * n)
        put(col.text(with_ruby))
    put("\n")
    return "".join(pieces), kinds, junctions, added_spaces


# ---------------------------------------------------------------------------
# PDF の読み込み
# ---------------------------------------------------------------------------


def read_pdf_chars(pdf_path):
    """ページごとに、縦書きの文字のリストを返す。横書きの文字は数えるだけで捨てる。"""
    pages: list[list[Char]] = []
    dropped = Counter()
    with fitz.open(pdf_path) as doc:
        for page in doc:
            chars: list[Char] = []
            for block in page.get_text("rawdict")["blocks"]:
                if block["type"] != 0:
                    continue
                for line in block["lines"]:
                    dx, dy = line["dir"]
                    for span in line["spans"]:
                        if abs(dy) <= abs(dx):
                            # 横書き：ページ番号と表紙。本文ではないので除く（SPEC 5.1.1）。
                            dropped["横書きの span"] += 1
                            dropped["横書きの文字"] += len(span["chars"])
                            continue
                        for c in span["chars"]:
                            x0, y0, x1, y1 = c["bbox"]
                            chars.append(Char((x0 + x1) / 2, (y0 + y1) / 2, c["c"], round(span["size"], 1)))
            pages.append(chars)
    return pages, dropped


def extract(pdf_path, cfg: dict, ruby_mode: str):
    pages, dropped = read_pdf_chars(pdf_path)
    sizes = Counter(ch.size for page in pages for ch in page)
    # 本文のフォントサイズ：最も多く使われているサイズ。
    size = sizes.most_common(1)[0][0]
    ruby_limit = size * cfg["ruby_size_ratio"]

    columns: list[Column] = []
    stats = Counter()
    for pno, chars in enumerate(pages):
        body = [c for c in chars if c.size == size]
        ruby = [c for c in chars if c.size <= ruby_limit]
        other = len(chars) - len(body) - len(ruby)
        stats["本文でもルビでもないサイズの文字（除外）"] += other
        if not body:
            # 文字のないページ（または本文のないページ）は飛ばす。空行は作らない。
            stats["本文のないページ"] += 1
            stats["本文のないページにあったルビの文字（除外）"] += len(ruby)
            continue
        cols = group_columns(body, pno, size * cfg["column_tolerance"])
        stats["ルビの文字"] += len(ruby)
        stats["親文字が見つからないルビの文字（除外）"] += attach_ruby(cols, ruby, size, cfg["ruby_base_margin"])
        columns.extend(cols)

    geom = estimate_geometry(columns, size)
    text, kinds, junctions, added = assemble(columns, geom, cfg, with_ruby=(ruby_mode == "annotate"))
    stats.update(dropped)
    return text, geom, columns, kinds, junctions, added, stats, sizes


# ---------------------------------------------------------------------------
# 統計と目視確認用の抜粋
# ---------------------------------------------------------------------------


def text_stats(text: str) -> dict:
    lines = text.rstrip("\n").split("\n")
    nonblank = [ln for ln in lines if ln.strip()]
    lengths = sorted(len(ln) for ln in nonblank)

    def p(q):
        return lengths[min(len(lengths) - 1, int(len(lengths) * q / 100))] if lengths else 0

    one = sum(1 for n in lengths if n == 1)
    return {
        "文字数（改行を除く）": len(text.replace("\n", "")),
        "行数": len(lines),
        "空でない行": len(nonblank),
        "空行": len(lines) - len(nonblank),
        "1文字だけの行": one,
        "1文字行の割合（空でない行に対する）": round(one / max(1, len(nonblank)), 5),
        "行の長さ p10/p50/p90/p99/max": [p(10), p(50), p(90), p(99), lengths[-1] if lengths else 0],
    }


def pick_even(items: list[int], n: int) -> list[int]:
    """全体から均等な間隔で n 個選ぶ（先頭だけに偏らないように）。"""
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)] if n > 1 else [items[0]]


def build_review(text: str, junctions: dict[str, list[int]], kinds: Counter, rcfg: dict) -> str:
    """作業者が読んで確認するための抜粋を作る。つなぎ目は【‖】で示す。"""
    h = rcfg["head_chars"]
    mid = len(text) // 2
    out = [
        "# 抽出結果の目視確認用（dataset/ の中にあり、Git には入らない）",
        "# 改行はそのまま表示している。【‖】は列と列のつなぎ目（そこで改行したか、つないだか）。",
        "",
        f"## 冒頭（{h} 文字）",
        text[:h],
        f"## 中盤（{h} 文字）",
        text[mid - h // 2: mid + h // 2],
        f"## 末尾（{h} 文字）",
        text[-h:],
    ]
    ctx = rcfg["context_chars"]
    for kind in UNCERTAIN_KINDS:
        positions = junctions.get(kind, [])
        shown = min(len(positions), rcfg["samples_per_kind"])
        # どちらの分類も、規則に従って段落を切っている（改行が正しいかを見てもらう）。
        out.append(f"## 不確かな分類：{kind}（全 {kinds.get(kind, 0)} 件のうち {shown} 件。改行した）")
        for n, pos in enumerate(pick_even(positions, rcfg["samples_per_kind"]), 1):
            out.append(f"--- 例 {n}（文字位置 {pos}）")
            out.append(text[max(0, pos - ctx): pos] + "【‖】" + text[pos: pos + ctx])
    return "\n".join(out) + "\n"


def main() -> None:
    cfg = load_config("data")["extract"]
    parser = argparse.ArgumentParser(description="PDF から本文を抽出する")
    parser.add_argument("--ruby", choices=["drop", "annotate"], default=cfg["ruby"])
    args = parser.parse_args()

    pdf_path = resolve_path(load_local()["work"]["pdf"])
    out_path = resolve_path(cfg["raw_output"])
    text, geom, columns, kinds, junctions, added, stats, sizes = extract(pdf_path, cfg, args.ruby)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    review_path = resolve_path(cfg["review_output"])
    review_path.write_text(build_review(text, junctions, kinds, cfg["review"]), encoding="utf-8")

    report = {
        "ルビの扱い": args.ruby,
        "文字サイズごとの文字数（縦書き）": {str(k): v for k, v in sizes.most_common()},
        "基準": {"本文サイズ": geom.size, "上端": geom.top, "下端": geom.bottom, "列の間隔": round(geom.pitch, 2)},
        "列の数": len(columns),
        "列のつなぎ目の分類": dict(kinds.most_common()),
        "位置が下がった列に補った全角空白（下がった文字数: 列の数）": dict(sorted(added.items())),
        "除外・処理した文字": dict(stats),
        "出力": text_stats(text),
    }
    stats_path = resolve_path(cfg["stats_output"])
    stats_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # 本文は表示しない。統計だけを出す。
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"本文: {out_path}\n目視確認用: {review_path}\n統計: {stats_path}")


if __name__ == "__main__":
    main()

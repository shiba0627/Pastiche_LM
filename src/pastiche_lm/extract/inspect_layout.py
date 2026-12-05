"""フェーズ1a：PDF のレイアウト調査（SPEC 5.1.1）。

抽出方法を決める前に、PDF の作りを数値で調べる。
- 縦書きか横書きか（行の方向ベクトル dir と wmode）
- 1文字ごとに別ブロック・別行になっていないか（いまの抽出で1文字行だらけになる原因）
- 段組みの有無、列（行）の間隔
- ページ番号・ヘッダ・フッタがページのどこにあるか
- 列（行）の終わりの位置のばらつき（段落の終わりを推定できるかの材料）

作品の本文は出力しない。出すのは数値だけ。

実行：uv run python -m pastiche_lm.extract.inspect_layout [--max-pages N]
"""

from __future__ import annotations

import argparse
import re
import statistics
from collections import Counter

import fitz  # PyMuPDF

from pastiche_lm.config import load_local, resolve_path

# ページ番号らしい span（数字だけ）を見分ける。全角数字も含める。
DIGITS = re.compile(r"^[0-9０-９]+$")


def pct(values: list[float], qs=(0, 10, 50, 90, 100)) -> str:
    """分布をパーセンタイルで短く表す。"""
    if not values:
        return "（なし）"
    s = sorted(values)
    return " ".join(f"p{q}={s[min(len(s) - 1, int(len(s) * q / 100))]:.1f}" for q in qs)


def cluster_1d(values: list[float], tol: float) -> list[list[float]]:
    """1次元の座標を、tol 以内の間隔でつながるまとまりに分ける（列・行の検出に使う）。"""
    groups: list[list[float]] = []
    for v in sorted(values):
        if groups and v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return groups


def inspect(pdf_path, max_pages: int | None) -> None:
    doc = fitz.open(pdf_path)
    n_pages = doc.page_count if max_pages is None else min(max_pages, doc.page_count)
    print(f"ページ数: {doc.page_count}（調査対象 {n_pages}）")
    print(f"PDF メタ情報のキー: {sorted(k for k, v in (doc.metadata or {}).items() if v)}")

    page_sizes = Counter()
    dirs = Counter()  # 行の方向ベクトル（丸めたもの）
    wmodes = Counter()
    blocks_per_page, lines_per_page, chars_per_line, spans_per_line = [], [], [], []
    font_sizes = Counter()
    empty_pages = 0
    image_blocks = 0
    # ページ番号らしい数字だけの span の位置（ページに対する割合）
    digit_pos = Counter()
    digit_rel_y, digit_rel_x = [], []
    # 列・行の構造
    groups_per_page, group_gap, group_len = [], [], []
    group_start_rel, group_end_rel = [], []
    # 向き×フォントサイズごとの内訳。本文以外（ヘッダ、ページ番号、ルビ、見出し）が
    # どこに、どれだけあるかを見分けるため。
    style = {}  # key -> dict(chars, lines, pages:set, rx:list, ry:list, cpl:list)
    digits_by_style = Counter()

    for pno in range(n_pages):
        page = doc[pno]
        w, h = page.rect.width, page.rect.height
        page_sizes[(round(w), round(h))] += 1
        raw = page.get_text("rawdict")
        blocks = raw["blocks"]
        text_blocks = [b for b in blocks if b["type"] == 0]
        image_blocks += sum(1 for b in blocks if b["type"] == 1)
        blocks_per_page.append(len(text_blocks))

        chars = []  # (中心x, 中心y, 幅, 高さ, 行の向き)
        n_lines = 0
        for b in text_blocks:
            for line in b["lines"]:
                n_lines += 1
                d = (round(line["dir"][0], 2), round(line["dir"][1], 2))
                dirs[d] += 1
                wmodes[line.get("wmode", 0)] += 1
                spans_per_line.append(len(line["spans"]))
                n_chars = 0
                for span in line["spans"]:
                    font_sizes[round(span["size"], 1)] += len(span["chars"])
                    key = ("縦" if abs(d[1]) > abs(d[0]) else "横", round(span["size"], 1))
                    st = style.setdefault(
                        key, {"chars": 0, "lines": 0, "pages": set(), "rx": [], "ry": [], "cpl": []}
                    )
                    st["chars"] += len(span["chars"])
                    st["lines"] += 1
                    st["pages"].add(pno)
                    st["cpl"].append(len(span["chars"]))
                    sx0, sy0, sx1, sy1 = span["bbox"]
                    st["rx"].append((sx0 + sx1) / 2 / w * 100)
                    st["ry"].append((sy0 + sy1) / 2 / h * 100)
                    span_text = "".join(c["c"] for c in span["chars"]).strip()
                    if span_text and DIGITS.match(span_text):
                        digits_by_style[key] += 1
                        x0, y0, x1, y1 = span["bbox"]
                        ry, rx = (y0 + y1) / 2 / h, (x0 + x1) / 2 / w
                        digit_rel_y.append(ry * 100)
                        digit_rel_x.append(rx * 100)
                        vert = "上端" if ry < 0.1 else "下端" if ry > 0.9 else "中央"
                        horiz = "左端" if rx < 0.1 else "右端" if rx > 0.9 else "中央"
                        digit_pos[f"{vert}/{horiz}"] += 1
                    for c in span["chars"]:
                        if not c["c"].strip():
                            continue
                        x0, y0, x1, y1 = c["bbox"]
                        chars.append(
                            ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, d, round(span["size"], 1))
                        )
                        n_chars += 1
                chars_per_line.append(n_chars)
        lines_per_page.append(n_lines)
        if not chars:
            empty_pages += 1
            continue

        # 文字の向きの多数決で、縦書きなら x で列に、横書きなら y で行にまとめる。
        # PyMuPDF の「行」は1文字ずつに分かれている可能性があるので、座標から組み直して調べる。
        main_dir = Counter(c[4] for c in chars).most_common(1)[0][0]
        vertical = abs(main_dir[1]) > abs(main_dir[0])
        # 列の検出は本文のフォントサイズの文字だけで行う。ルビや見出しが混ざると、
        # 列の間隔が細かく割れて見えてしまうため。
        body_size = Counter(c[5] for c in chars).most_common(1)[0][0]
        chars = [c for c in chars if c[5] == body_size and c[4] == main_dir]
        axis, along = (0, 1) if vertical else (1, 0)
        size = statistics.median(c[2] if vertical else c[3] for c in chars)
        groups = cluster_1d([c[axis] for c in chars], tol=size * 0.5)
        groups_per_page.append(len(groups))
        centers = [statistics.mean(g) for g in groups]
        group_gap += [abs(b - a) for a, b in zip(centers, centers[1:])]
        # 各列（行）の始まりと終わり（読む方向の座標）をページに対する割合で記録する。
        # 終わりの位置がばらつけば、途中で途切れた列＝段落の終わりを推定できる可能性がある。
        extent = w if not vertical else h
        for center in centers:
            members = [c[along] for c in chars if abs(c[axis] - center) <= size * 0.5]
            group_len.append(len(members))
            group_start_rel.append(min(members) / extent * 100)
            group_end_rel.append(max(members) / extent * 100)

    print(f"ページサイズ（pt）: {page_sizes.most_common(3)}")
    print(f"文字のないページ: {empty_pages} / 画像ブロック: {image_blocks}")
    print(f"行の方向 dir（上位）: {dirs.most_common(4)}  ※(1,0)=横書き、(0,1)=縦書き")
    print(f"wmode: {dict(wmodes)}  ※1=縦書きモード")
    print(f"ページあたりのテキストブロック数: {pct(blocks_per_page)}")
    print(f"ページあたりの行数（PyMuPDF の line）: {pct(lines_per_page)}")
    print(f"1行あたりの文字数: {pct(chars_per_line)}")
    one = sum(1 for n in chars_per_line if n == 1)
    print(f"  1文字だけの行: {one}/{len(chars_per_line)}（{one / max(1, len(chars_per_line)):.1%}）")
    print(f"1行あたりの span 数: {pct(spans_per_line)}")
    print(f"フォントサイズ（文字数の多い順）: {font_sizes.most_common(6)}")
    print("--- 向き×フォントサイズ別の内訳（位置はページに対する%） ---")
    for key, st in sorted(style.items(), key=lambda kv: -kv[1]["chars"]):
        print(
            f"{key[0]} {key[1]}pt: 文字 {st['chars']} / span {st['lines']} / ページ {len(st['pages'])}"
            f" / 数字だけの span {digits_by_style[key]}"
        )
        print(f"    span の文字数: {pct(st['cpl'])}")
        print(f"    横位置%: {pct(st['rx'])}")
        print(f"    縦位置%: {pct(st['ry'])}")
    print("--- 座標から組み直した列（縦書き）/行（横書き）。本文サイズの文字のみ ---")
    print(f"ページあたりの列数: {pct(groups_per_page)}")
    print(f"列の間隔（pt）: {pct(group_gap)}")
    if group_gap:
        # 標準の列間隔の何倍か。2倍なら間に空の列（空行）が1つある、と読める。
        pitch = statistics.median(group_gap)
        ratio = Counter(round(g / pitch) for g in group_gap)
        print(f"  標準間隔 {pitch:.1f}pt の倍数ごとの件数: {sorted(ratio.items())[:8]}")
    print(f"1列の文字数: {pct(group_len)}")
    print(f"列の始まり（ページに対する%）: {pct(group_start_rel)}")
    print(f"列の終わり（ページに対する%）: {pct(group_end_rel)}")
    print("--- 数字だけの span（ページ番号の候補） ---")
    print(f"件数: {sum(digit_pos.values())} / 位置: {digit_pos.most_common(6)}")
    print(f"縦位置%: {pct(digit_rel_y)} / 横位置%: {pct(digit_rel_x)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-pages", type=int, default=None, help="調べるページ数の上限")
    args = parser.parse_args()
    pdf_path = resolve_path(load_local()["work"]["pdf"])
    if not pdf_path.exists():
        raise SystemExit(f"PDF がありません: {pdf_path}（configs/local.yaml の work.pdf を確認）")
    inspect(pdf_path, args.max_pages)


if __name__ == "__main__":
    main()

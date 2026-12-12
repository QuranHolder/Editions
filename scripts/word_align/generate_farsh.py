"""
Automated Farsh Lines Generator for Unsupported Mushaf Editions.

Generates complete Qira'at Farsh tables (all 24 Qarees including Waqf `Q` and Tayseer 10 `T`)
by joining:
  1. Qira'at rules & tags from `qeraat_data_simple.db` (`quran_data`, `wordsall`, `quran_quarter`)
  2. Per-edition word bounding boxes from `D:/editions/coordinates/<edition>/words/<page>.json`
  3. The unified 24-Qaree visual encoding ruleset in `word_align.farsh_rules`

Outputs:
  - SQLite tables inside `D:/Qeraat/QuranData/farsh.db` (schema: qaree, page_number, color, x, y, width, style, circle)
  - Per-page compact JSON files in `D:/books/farsh/<edition>/1..<maxPage>.json`
  - Updated `D:/books/farsh/version.json` preserving all existing tables
  - Optional visual QA overlay PNGs in `D:/editions/coordinates/_qa_farsh/<edition>/`

Usage (from D:\\editions\\scripts):
  # Benchmark rule engine against existing madina farsh (read-only):
  python -m word_align.generate_farsh --benchmark-madina

  # Generate for all 13 unsupported dedicated editions + visual QA samples:
  python -m word_align.generate_farsh --qa-pages 3,4,50 --qa-qarees A,M,T

  # Generate specific editions only:
  python -m word_align.generate_farsh --editions hafs,oldMadina,shmrlyDoc
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

if __package__ is None or __package__ == '':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from word_align.farsh_rules import (
    ALL_QAREES,
    VERSE_COUNT_SCHOOL,
    QiraatRow,
    RawMark,
    WordBox,
    decollide_page_items,
    evaluate_row_for_qarees,
    resolve_mark_geometry,
)

DEFAULT_QERAAT_DB = r'D:\Qeraat\QeraatFasrhTools\QeraatSearch\qeraat_data_simple.db'
DEFAULT_COORDS_ROOT = r'D:\editions\coordinates'
DEFAULT_EDITIONS_ROOT = r'D:\editions'
DEFAULT_FARSH_DB = r'D:\Qeraat\QuranData\farsh.db'
DEFAULT_BOOKS_FARSH = r'D:\books\farsh'

# Handcrafted / already-supported bases protected by default unless explicitly named via --editions
PROTECTED_BASES: Set[str] = {'madina', 'shmrly', 'shmrlyut'}


class QeraatKnowledgeBase:
    """In-memory snapshot of `quran_data`, `wordsall` metadata, and `quran_quarter`."""

    def __init__(self, db_path: str) -> None:
        t0 = time.time()
        conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
        cur = conn.cursor()

        # 1. Load wordsall (wordsno < 999) metadata keyed by wordindex
        self.rawword_by_wi: Dict[int, str] = {}
        self.waqf_by_wi: Dict[int, Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]] = {}
        self.verse_diffs_by_school: Dict[str, List[Tuple[int, int]]] = defaultdict(list)  # school -> [(wi, 0|1)]
        self.first_wi_by_surah_aya: Dict[Tuple[int, int], int] = {}

        for row in cur.execute(
            """
            SELECT wordindex, surah, ayah, wordsno, rawword,
                   waqf, waqf_shmrly, waqf_azhar, waqf_warsh,
                   madani1, madani2, maki, basri, shami
            FROM wordsall
            WHERE wordsno < 999
            ORDER BY wordindex
            """
        ):
            wi, s, a, wn, raw, w_m, w_s, w_a, w_w, mad1, mad2, maki, basri, shami = row
            if wi is None:
                continue
            wi = int(wi)
            self.rawword_by_wi[wi] = (raw or '').strip()
            if (s, a) not in self.first_wi_by_surah_aya:
                self.first_wi_by_surah_aya[(int(s), int(a))] = wi
            if w_m or w_s or w_a or w_w:
                self.waqf_by_wi[wi] = (w_m, w_s, w_a, w_w)
            for school, val in (
                ('madani1', mad1),
                ('madani2', mad2),
                ('maki', maki),
                ('basri', basri),
                ('shami', shami),
            ):
                if val is not None:
                    self.verse_diffs_by_school[school].append((wi, int(val)))

        # 2. Load quarter start (sora_number, aya_number) -> 239 quarters (skipping quarter 1 = 1:1)
        self.quarter_start_wis: List[int] = []
        for qnum, sora, aya in cur.execute(
            "SELECT quarter_number, sora_number, aya_number FROM quran_quarter WHERE quarter_number > 1 ORDER BY quarter_number"
        ):
            wi = self.first_wi_by_surah_aya.get((int(sora), int(aya)))
            if wi is not None:
                self.quarter_start_wis.append(wi)

        # 3. Load all quran_data rows
        self.rows_by_wi: Dict[int, List[QiraatRow]] = defaultdict(list)
        self.all_rows: List[QiraatRow] = []

        for r in cur.execute(
            """
            SELECT id, aya_index, sora, aya, wordindex, wordsno, sub_subject, reading, tags,
                   R1_1, R1_2, R2_1, R2_2, R3_1, R3_2, R4_1, R4_2, R5_1, R5_2,
                   R6_1, R6_2, R7_1, R7_2, R8_1, R8_2, R9_1, R9_2, R10_1, R10_2
            FROM quran_data
            WHERE wordindex IS NOT NULL
            ORDER BY aya_index, id
            """
        ):
            wi = int(r[4])
            tag_set = frozenset(t.strip() for t in (r[8] or '').split(',') if t.strip())
            w_meta = self.waqf_by_wi.get(wi, (None, None, None, None))
            qr = QiraatRow(
                id=int(r[0]),
                aya_index=int(r[1] or 0),
                sora=int(r[2] or 0),
                aya=int(r[3] or 0),
                wordindex=wi,
                wordsno=int(r[5] or 0),
                sub_subject=(r[6] or '').strip(),
                reading=(r[7] or '').strip(),
                tags=tag_set,
                r1_1=bool(r[9]),
                r1_2=bool(r[10]),
                r2_1=bool(r[11]),
                r2_2=bool(r[12]),
                r3_1=bool(r[13]),
                r3_2=bool(r[14]),
                r4_1=bool(r[15]),
                r4_2=bool(r[16]),
                r5_1=bool(r[17]),
                r5_2=bool(r[18]),
                r6_1=bool(r[19]),
                r6_2=bool(r[20]),
                r7_1=bool(r[21]),
                r7_2=bool(r[22]),
                r8_1=bool(r[23]),
                r8_2=bool(r[24]),
                r9_1=bool(r[25]),
                r9_2=bool(r[26]),
                r10_1=bool(r[27]),
                r10_2=bool(r[28]),
                rawword=self.rawword_by_wi.get(wi, ''),
                waqf_madina=w_meta[0],
                waqf_shmrly=w_meta[1],
            )
            self.all_rows.append(qr)
            self.rows_by_wi[wi].append(qr)

        conn.close()
        print(
            f"Loaded QeraatKnowledgeBase in {time.time() - t0:.2f}s: "
            f"{len(self.all_rows)} quran_data rows, {len(self.rawword_by_wi)} words, "
            f"{len(self.quarter_start_wis)} quarters."
        )


def _coalesce_waqf_diff(primary: Optional[str], others: Sequence[Optional[str]]) -> Optional[str]:
    """
    Replicates the exact `Q` (Waqf Mushaf) priority logic from `woordcoordinates.sql`:
      - If primary IS NULL: prefer first non-'لا' among others, else any non-null (even 'لا').
      - If primary == 'لا': emit only if another mushaf has a valid non-'لا' waqf sign.
      - Otherwise (primary already has a real waqf sign): emit nothing.
    """
    valid_others = [v for v in others if v and v != 'لا' and v != 'ر' and v != 'س']
    any_others = [v for v in others if v and v != 'ر' and v != 'س']
    if primary is None:
        if valid_others:
            return valid_others[0]
        if any_others:
            return any_others[0]
        return None
    if primary == 'لا':
        return valid_others[0] if valid_others else None
    return None


def load_edition_words(
    coords_root: str,
    edition_id: str,
    pages_from: int,
    pages_to: int,
) -> Tuple[Dict[int, WordBox], Dict[int, List[Tuple[int, float, float, float, float]]]]:
    """
    Load all compact word tuples `[id, s, a, n, x, y_bottom, w, h]` for an edition.
    Returns:
      - `words_by_wi`: wordindex -> WordBox (only real words, wordsno < 999)
      - `rub_markers_by_page`: page -> list of (wordindex, x, y_bottom, w, h) for explicit wordsno == 1001 markers
    """
    words_dir = os.path.join(coords_root, edition_id, 'words')
    if not os.path.isdir(words_dir):
        raise FileNotFoundError(f"Missing coordinates words directory: {words_dir}")

    words_by_wi: Dict[int, WordBox] = {}
    rub_markers_by_page: Dict[int, List[Tuple[int, float, float, float, float]]] = defaultdict(list)

    for p in range(pages_from, pages_to + 1):
        fp = os.path.join(words_dir, f'{p}.json')
        if not os.path.exists(fp):
            continue
        with open(fp, 'r', encoding='utf-8') as f:
            arr = json.load(f)
        if not isinstance(arr, list):
            continue
        for entry in arr:
            if not isinstance(entry, list) or len(entry) < 7:
                continue
            wi = int(entry[0])
            s = int(entry[1])
            a = int(entry[2])
            n = int(entry[3])
            x = float(entry[4])
            y_bot = float(entry[5])
            w = float(entry[6])
            h = float(entry[7]) if len(entry) >= 8 and entry[7] is not None else 0.058
            if n == 1001:
                rub_markers_by_page[p].append((wi, x, y_bot, w, h))
                continue
            if n >= 999:
                continue
            if wi not in words_by_wi:
                words_by_wi[wi] = WordBox(
                    wordindex=wi,
                    surah=s,
                    ayah=a,
                    wordsno=n,
                    page=p,
                    x=x,
                    y_bottom=y_bot,
                    w=w,
                    h=h,
                )
    return words_by_wi, rub_markers_by_page


def generate_edition_farsh(
    kb: QeraatKnowledgeBase,
    coords_root: str,
    edition_id: str,
    dialect: str,
    pages_from: int,
    pages_to: int,
    qarees: Set[str],
) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[str, Any]]:
    """
    Generate the complete per-page Farsh item lists for one Mushaf edition.
    Returns `(by_page, stats)`.
    """
    t0 = time.time()
    words_by_wi, rub_markers_by_page = load_edition_words(coords_root, edition_id, pages_from, pages_to)

    is_shmrly = (dialect == 'shmrly') or (pages_to == 522)
    raw_by_page: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    # Pre-evaluate all Qira'at rows once against the requested Qarees
    # (filtering out 'Q' which is handled via wordsall waqf + quarters)
    qarees_no_q = qarees - {'Q'}
    missed_wi = 0

    for row in kb.all_rows:
        wb = words_by_wi.get(row.wordindex)
        if wb is None:
            missed_wi += 1
            continue
        marks = evaluate_row_for_qarees(row, qarees_no_q)
        if not marks:
            continue
        next_wb = words_by_wi.get(row.wordindex + 1)
        for m in marks:
            geom = resolve_mark_geometry(m, wb, next_wb, row.rawword)
            raw_by_page[wb.page].append(geom)

    # Emit verse-end differences (عدّ الآي) per Qaree's school
    for qcode, school in VERSE_COUNT_SCHOOL.items():
        if qcode not in qarees_no_q:
            continue
        for wi, diff_val in kb.verse_diffs_by_school.get(school, ()):
            wb = words_by_wi.get(wi)
            if wb is None:
                continue
            # diff_val == 0 -> dropped vs Kofi (hollow circle 'H'); 1 -> added vs Kofi (solid circle 'S')
            st = 'S' if diff_val == 1 else 'H'
            m = RawMark(
                qaree=qcode,
                wordindex=wi,
                color='#8B0000',
                style=st,
                circle='4',
                anchor='end',
                vpos='center',
                width_mode='dot',
                priority=80,
            )
            geom = resolve_mark_geometry(m, wb, None, '')
            raw_by_page[wb.page].append(geom)

    # Emit Waqf Mushaf ('Q') markers + 239 Quarter markers
    if 'Q' in qarees:
        for wi, (w_m, w_s, w_a, w_w) in kb.waqf_by_wi.items():
            wb = words_by_wi.get(wi)
            if wb is None:
                continue
            if is_shmrly:
                badge = _coalesce_waqf_diff(w_s, (w_m, w_a, w_w))
            else:
                badge = _coalesce_waqf_diff(w_m, (w_s, w_a, w_w))
            if not badge:
                continue
            m = RawMark(
                qaree='Q',
                wordindex=wi,
                color='#FF0000',
                style='S',
                circle=badge,
                anchor='end',
                vpos='above',
                width_mode='dot',
                priority=10,
            )
            geom = resolve_mark_geometry(m, wb, None, '')
            raw_by_page[wb.page].append(geom)

        # Quarter markers (239 red solid dots '#FF0000', 'S', '4')
        total_explicit_rubs = sum(len(v) for v in rub_markers_by_page.values())
        if total_explicit_rubs >= 200:
            for p, rlist in rub_markers_by_page.items():
                for wi, rx, ry_bot, rw, rh in rlist:
                    raw_by_page[p].append({
                        'q': 'Q',
                        'c': '#FF0000',
                        'x': round(max(0.004, min(0.994, rx + rw * 0.5)), 5),
                        'y': round(max(0.004, min(0.996, ry_bot - rh * 0.5)), 5),
                        'w': 0.05,
                        's': 'S',
                        'circ': '4',
                        '_wi': wi,
                        '_prio': 5,
                        '_dot': True,
                    })
        else:
            for wi in kb.quarter_start_wis:
                wb = words_by_wi.get(wi)
                if wb is None:
                    continue
                m = RawMark(
                    qaree='Q',
                    wordindex=wi,
                    color='#FF0000',
                    style='S',
                    circle='4',
                    anchor='start',
                    vpos='center',
                    width_mode='dot',
                    priority=5,
                )
                geom = resolve_mark_geometry(m, wb, None, '')
                raw_by_page[wb.page].append(geom)

    # Deduplicate and apply vertical/horizontal anti-collision per page
    final_by_page: Dict[int, List[Dict[str, Any]]] = {}
    q_counts: Counter = Counter()
    total_items = 0

    for p in range(1, pages_to + 1):
        items = raw_by_page.get(p, [])
        if items:
            cleaned = decollide_page_items(items)
        else:
            cleaned = []
        final_by_page[p] = cleaned
        total_items += len(cleaned)
        for it in cleaned:
            q_counts[it['q']] += 1

    stats = {
        'edition': edition_id,
        'dialect': dialect,
        'pages_total': pages_to,
        'words_loaded': len(words_by_wi),
        'total_items': total_items,
        'qaree_counts': dict(sorted(q_counts.items())),
        'missed_wordindex_rows': missed_wi,
        'elapsed_sec': round(time.time() - t0, 2),
    }
    return final_by_page, stats


def write_edition_to_sqlite(
    db_path: str,
    table_name: str,
    by_page: Dict[int, List[Dict[str, Any]]],
) -> int:
    """Write/replace table `table_name` in `farsh.db` matching the exact canonical 8-column schema."""
    if not table_name.isidentifier():
        raise ValueError(f"Unsafe SQLite table name: {table_name!r}")

    rows: List[Tuple[str, int, str, float, float, float, str, str]] = []
    for p in sorted(by_page.keys()):
        for it in by_page[p]:
            rows.append((
                str(it['q']),
                int(p),
                str(it['c']),
                float(it['x']),
                float(it['y']),
                float(it['w']),
                str(it.get('s') or 'S'),
                str(it.get('circ') or ''),
            ))

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(f'DROP TABLE IF EXISTS "{table_name}"')
        cur.execute(
            f'CREATE TABLE "{table_name}" (\n'
            '\t"qaree"\tTEXT,\n'
            '\t"page_number"\tINTEGER,\n'
            '\t"color"\tTEXT,\n'
            '\t"x"\tREAL,\n'
            '\t"y"\tREAL,\n'
            '\t"width"\tREAL,\n'
            '\t"style"\tTEXT,\n'
            '\t"circle"\tTEXT\n'
            ')'
        )
        cur.executemany(
            f'INSERT INTO "{table_name}" '
            '("qaree", "page_number", "color", "x", "y", "width", "style", "circle") '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            rows,
        )
        cur.execute(
            f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_page_qaree" '
            f'ON "{table_name}" ("page_number", "qaree")'
        )
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def export_edition_json(
    books_farsh_root: str,
    edition_id: str,
    by_page: Dict[int, List[Dict[str, Any]]],
    max_pages: int,
) -> Tuple[int, int]:
    """Write compact per-page JSON files `1..max_pages.json` under `D:/books/farsh/<edition_id>/`."""
    out_dir = os.path.join(books_farsh_root, edition_id)
    os.makedirs(out_dir, exist_ok=True)
    total_bytes = 0
    for p in range(1, max_pages + 1):
        items = by_page.get(p, [])
        content = json.dumps(items, separators=(',', ':'), ensure_ascii=False)
        fp = os.path.join(out_dir, f'{p}.json')
        with open(fp, 'w', encoding='utf-8') as f:
            f.write(content)
        total_bytes += len(content.encode('utf-8'))
    return max_pages, total_bytes


def update_books_version_json(books_farsh_root: str) -> Dict[str, int]:
    """Scan all edition folders in `D:/books/farsh/` and write an up-to-date `version.json`."""
    tables_meta: Dict[str, int] = {}
    for entry in sorted(os.listdir(books_farsh_root)):
        full = os.path.join(books_farsh_root, entry)
        if not os.path.isdir(full):
            continue
        page_nums = [
            int(fn[:-5])
            for fn in os.listdir(full)
            if fn.endswith('.json') and fn[:-5].isdigit()
        ]
        if page_nums:
            tables_meta[entry] = max(page_nums)

    version_data = {
        'version': int(time.time()),
        'updatedAt': time.strftime('%Y-%m-%d %H:%M:%S'),
        'tables': tables_meta,
    }
    vp = os.path.join(books_farsh_root, 'version.json')
    with open(vp, 'w', encoding='utf-8') as f:
        json.dump(version_data, f, indent=2, ensure_ascii=False)
        f.write('\n')
    return tables_meta


def render_qa_overlays(
    editions_root: str,
    coords_root: str,
    edition_id: str,
    by_page: Dict[int, List[Dict[str, Any]]],
    pages: Sequence[int],
    qarees: Sequence[str],
) -> List[str]:
    """
    Render visual QA PNG overlays drawing generated Farsh lines/circles onto real Mushaf page images
    so alignment, colors, dotted styles, Rawi circles, and multi-rule stacking can be inspected visually.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("Pillow (PIL) not installed — skipping visual QA render.")
        return []

    out_dir = os.path.join(coords_root, '_qa_farsh', edition_id)
    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []

    def _hex_to_rgba(h: str, alpha: int = 210) -> Tuple[int, int, int, int]:
        h = (h or '#FF0000').lstrip('#')
        if len(h) != 6:
            return (255, 0, 0, alpha)
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)

    for p in pages:
        # Locate page image
        img_path = None
        for ext in ('png', 'jpg', 'jpeg', 'webp'):
            cand = os.path.join(editions_root, edition_id, 'assets', 'edition', 'pages', f'{p}.{ext}')
            if os.path.exists(cand):
                img_path = cand
                break
        if not img_path:
            continue

        raw_img = Image.open(img_path).convert('RGBA')
        W, H = raw_img.size
        # Composite onto white canvas so transparent-background editions (e.g., hafs) render crisply
        white_bg = Image.new('RGBA', (W, H), (255, 255, 255, 255))
        base = Image.alpha_composite(white_bg, raw_img)
        items_p = by_page.get(p, [])

        for q in qarees:
            q_items = [it for it in items_p if it['q'] == q]
            if not q_items:
                continue
            overlay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            lw = max(3, int(round(0.0055 * H)))
            r = max(5, int(round(0.0055 * H)))

            for it in q_items:
                rgba = _hex_to_rgba(it['c'], 215)
                x1 = it['x'] * W
                y1 = it['y'] * H
                w_px = max(4.0, it['w'] * W)
                x2 = x1 + w_px
                circ = it.get('circ', '') or ''
                st = (it.get('s', 'S') or 'S').upper()

                is_text = bool(circ) and not any(d in circ for d in ('1', '2', '3', '4'))
                if is_text:
                    draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), outline=rgba, width=2)
                    continue
                if '4' in circ:
                    if 'H' in st:
                        draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), outline=rgba, width=max(2, lw // 2))
                    else:
                        draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=rgba)
                    continue

                if 'D' in st:
                    # Draw dashed line
                    step = max(6.0, lw * 2.2)
                    cur_x = x1
                    while cur_x < x2:
                        draw.ellipse((cur_x - lw / 2, y1 - lw / 2, cur_x + lw / 2, y1 + lw / 2), fill=rgba)
                        cur_x += step
                else:
                    draw.line((x1, y1, x2, y1), fill=rgba, width=lw)

                if '1' in circ:
                    draw.ellipse((x2 - r, y1 - r, x2 + r, y1 + r), fill=rgba)
                if '2' in circ:
                    draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=rgba)

            merged = Image.alpha_composite(base, overlay).convert('RGB')
            out_fp = os.path.join(out_dir, f'p{p}_q{q}.png')
            merged.save(out_fp, optimize=True)
            saved.append(out_fp)

    return saved


def benchmark_against_madina(kb: QeraatKnowledgeBase, coords_root: str, books_farsh_root: str) -> None:
    """Compare rule-engine output on `madina` against existing `D:/books/farsh/madina` (read-only)."""
    print("\n=== BENCHMARKING RULE ENGINE AGAINST EXISTING D:\\books\\farsh\\madina ===")
    by_page, stats = generate_edition_farsh(
        kb, coords_root, 'madina', 'madina', 1, 604, set(ALL_QAREES)
    )
    gen_counts = stats['qaree_counts']

    ref_counts: Counter = Counter()
    madina_dir = os.path.join(books_farsh_root, 'madina')
    for p in range(1, 605):
        fp = os.path.join(madina_dir, f'{p}.json')
        if not os.path.exists(fp):
            continue
        with open(fp, 'r', encoding='utf-8') as f:
            for it in json.load(f):
                ref_counts[it['q']] += 1

    print(f"{'Qaree':>6} | {'Ref(madina)':>11} | {'Generated':>10} | {'Delta':>8} | {'Ratio':>7}")
    print('-' * 54)
    for q in ALL_QAREES:
        rc = ref_counts.get(q, 0)
        gc = gen_counts.get(q, 0)
        delta = gc - rc
        ratio = f"{(gc / rc * 100):.1f}%" if rc > 0 else "NEW"
        print(f"{q:>6} | {rc:>11,d} | {gc:>10,d} | {delta:>+8,d} | {ratio:>7}")
    print('-' * 54)
    print(f"Total generated: {stats['total_items']:,d} items in {stats['elapsed_sec']}s (missed wi={stats['missed_wordindex_rows']})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated Farsh table & JSON generator for unsupported Mushaf editions."
    )
    parser.add_argument('--qeraat-db', default=DEFAULT_QERAAT_DB, help='Path to qeraat_data_simple.db')
    parser.add_argument('--coords-root', default=DEFAULT_COORDS_ROOT, help='Path to D:\\editions\\coordinates')
    parser.add_argument('--editions-root', default=DEFAULT_EDITIONS_ROOT, help='Path to D:\\editions')
    parser.add_argument('--farsh-db', default=DEFAULT_FARSH_DB, help='Path to target farsh.db SQLite database')
    parser.add_argument('--books-farsh', default=DEFAULT_BOOKS_FARSH, help='Path to D:\\books\\farsh')
    parser.add_argument(
        '--editions',
        default='',
        help='Comma-separated edition IDs to generate (default: all unsupported dedicated bases in manifest.json)',
    )
    parser.add_argument(
        '--qarees',
        default='',
        help='Comma-separated Qaree codes to generate (default: all 24 codes)',
    )
    parser.add_argument('--no-sqlite', action='store_true', help='Skip writing tables into farsh.db')
    parser.add_argument('--no-json', action='store_true', help='Skip exporting JSON into D:\\books\\farsh')
    parser.add_argument('--benchmark-madina', action='store_true', help='Run read-only benchmark against existing madina farsh')
    parser.add_argument('--qa-pages', default='', help='Comma-separated page numbers to render visual QA PNGs')
    parser.add_argument('--qa-qarees', default='A,M,T', help='Comma-separated Qaree codes for visual QA renders')
    args = parser.parse_args()

    kb = QeraatKnowledgeBase(args.qeraat_db)

    if args.benchmark_madina:
        benchmark_against_madina(kb, args.coords_root, args.books_farsh)
        if not args.editions and not args.qa_pages:
            return

    manifest_path = os.path.join(args.coords_root, 'manifest.json')
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    dedicated: Dict[str, Dict[str, Any]] = {
        ed: info
        for ed, info in manifest.get('editions', {}).items()
        if info.get('mode') == 'dedicated'
    }

    if args.editions.strip():
        target_editions = [e.strip() for e in args.editions.split(',') if e.strip()]
        for e in target_editions:
            if e not in dedicated:
                raise SystemExit(f"Edition '{e}' is not a dedicated base in {manifest_path}. Available: {sorted(dedicated)}")
    else:
        target_editions = sorted(ed for ed in dedicated if ed not in PROTECTED_BASES)

    if args.qarees.strip():
        target_qarees = {q.strip().upper() for q in args.qarees.split(',') if q.strip()}
    else:
        target_qarees = set(ALL_QAREES)

    qa_pages = [int(p.strip()) for p in args.qa_pages.split(',') if p.strip().isdigit()]
    qa_qarees = [q.strip().upper() for q in args.qa_qarees.split(',') if q.strip()]

    # Create a one-time timestamped backup of farsh.db before first write
    if not args.no_sqlite and os.path.exists(args.farsh_db) and target_editions:
        bak = f"{args.farsh_db}.bak_gen_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy2(args.farsh_db, bak)
        print(f"Created automatic SQLite backup: {bak}")

    print(f"\nGenerating Farsh for {len(target_editions)} editions ({len(target_qarees)} Qarees each): {target_editions}")
    t_all = time.time()
    summary: List[Dict[str, Any]] = []

    for idx, ed in enumerate(target_editions, start=1):
        info = dedicated[ed]
        dialect = info.get('dialect', 'madina')
        p_from = int(info.get('pagesFrom', 2 if dialect == 'shmrly' else 1))
        p_to = int(info.get('pagesTo', 522 if dialect == 'shmrly' else 604))

        print(f"\n[{idx}/{len(target_editions)}] Processing '{ed}' (dialect={dialect}, pages={p_from}..{p_to})...")
        by_page, stats = generate_edition_farsh(
            kb, args.coords_root, ed, dialect, p_from, p_to, target_qarees
        )

        if not args.no_sqlite:
            nrows = write_edition_to_sqlite(args.farsh_db, ed, by_page)
            stats['sqlite_rows'] = nrows
            print(f"  SQLite -> farsh.db table '{ed}': {nrows:,d} rows")

        if not args.no_json:
            nfiles, nbytes = export_edition_json(args.books_farsh, ed, by_page, p_to)
            stats['json_files'] = nfiles
            stats['json_kb'] = round(nbytes / 1024.0, 1)
            print(f"  JSON   -> {os.path.join(args.books_farsh, ed)} ({nfiles} files, {stats['json_kb']:,.1f} KB)")

        if qa_pages:
            saved_qa = render_qa_overlays(args.editions_root, args.coords_root, ed, by_page, qa_pages, qa_qarees)
            if saved_qa:
                print(f"  QA PNG -> {len(saved_qa)} images in {os.path.dirname(saved_qa[0])}")

        print(f"  Done '{ed}': {stats['total_items']:,d} items across {len(stats['qaree_counts'])} Qarees in {stats['elapsed_sec']}s")
        summary.append(stats)

    if not args.no_json and target_editions:
        tables_meta = update_books_version_json(args.books_farsh)
        print(f"\nUpdated {os.path.join(args.books_farsh, 'version.json')} with {len(tables_meta)} editions: {sorted(tables_meta)}")

    # Save generation report JSON inside coordinates/_qa_farsh/report.json
    report_dir = os.path.join(args.coords_root, '_qa_farsh')
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, 'generation_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'generatedAt': time.strftime('%Y-%m-%d %H:%M:%S'),
                'elapsedTotalSec': round(time.time() - t_all, 2),
                'editions': summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nAll done in {time.time() - t_all:.1f}s! Report: {report_path}")


if __name__ == '__main__':
    main()

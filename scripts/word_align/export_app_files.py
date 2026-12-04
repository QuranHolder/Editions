"""
Export aligned edition coordinates from Wordsall (qeraat_data_simple.db) into:
  1. Wathkro bundled ayah bounds JSON:
       D:/Qeraat/wathkro/public/data/editions/bounds/<edition>_bounds.json
  2. QuranHolder/Books per-page word JSONs (preserving all morphology/tafsir/qeraat fields):
       D:/books/words/<edition>/<page>.json

Usage:
  python -m word_align.export_app_files --edition shmrlyut
"""
import argparse
import json
import os
import sqlite3
import sys
from typing import Dict, List, Optional, Tuple

if __package__ is None or __package__ == '':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from word_align.config import EDITIONS, EditionConfig

WATHKRO_BOUNDS_DIR = r'D:\Qeraat\wathkro\public\data\editions\bounds'
BOOKS_WORDS_ROOT = r'D:\books\words'


def export_ayah_bounds(cfg: EditionConfig, conn: sqlite3.Connection, out_path: str) -> Dict:
    """Build compact <edition>_bounds.json matching AyahBoundsService schema."""
    prefix = cfg.db_col_prefix
    if not prefix:
        raise ValueError(f"Edition '{cfg.edition_id}' has no db_col_prefix configured.")
    col_x, col_y, col_w, col_h = f'x_{prefix}', f'y_{prefix}', f'w_{prefix}', f'h_{prefix}'

    c = conn.cursor()
    bounds_by_page: Dict[str, List[List]] = {}
    total_entries = 0

    for p in range(cfg.pages_from, cfg.pages_to + 1):
        rows = c.execute(
            f"SELECT wordindex, surah, ayah, wordsno, aya_index, {col_x}, {col_y}, {col_w}, {col_h} "
            f"FROM wordsall WHERE {cfg.page_col}=? ORDER BY wordindex, wordsno",
            (p,),
        ).fetchall()
        if not rows:
            continue

        # Determine page right margin for ornate vs standard pages
        if cfg.edition_id == 'shmrlyut' and p == 2:
            page_right = 0.725
        elif cfg.edition_id == 'shmrlyut' and p == 3:
            page_right = 0.927
        else:
            page_right = 1.0

        # Group tokens by aya_index in reading order on this page
        ayah_order: List[int] = []
        ayah_tokens: Dict[int, Dict] = {}
        for wi, s, a, wn, aidx, x, y_bot, w, h in rows:
            if aidx not in ayah_tokens:
                ayah_order.append(aidx)
                ayah_tokens[aidx] = {'s': s, 'a': a, 'words': [], 'med': None}
            y_top = max(0.0, y_bot - h)
            tok = {'wi': wi, 'wn': wn, 'x': x, 'y_top': y_top, 'y_bot': y_bot, 'w': w, 'h': h}
            if wn == 999:
                ayah_tokens[aidx]['med'] = tok
            elif wn < 999:
                ayah_tokens[aidx]['words'].append(tok)

        page_entries: List[List] = []
        prev_entry: Optional[Dict] = None

        for aidx in ayah_order:
            info = ayah_tokens[aidx]
            words = info['words']
            med = info['med']
            if not words and not med:
                continue

            first_tok = words[0] if words else med
            last_tok = words[-1] if words else med
            y_prev = round(first_tok['y_top'], 5)

            # Determine start X (xPrevRatio):
            # Starts at right margin if first ayah on page, new Surah, or on a lower line than prev ayah's end
            if prev_entry is None or info['a'] == 1 or info['s'] != prev_entry['s']:
                x_prev = page_right
            elif y_prev - prev_entry['yRatio'] > 0.025:
                # Previous ayah ended on an earlier line -> this ayah starts at right margin of its line
                x_prev = page_right
            else:
                # Same line as previous ayah's end -> join seamlessly at prev ayah's left edge
                x_prev = prev_entry['xRatio']
                y_prev = prev_entry['yRatio']

            if med is not None:
                x_end = round(med['x'], 4)
                y_end = round(med['y_top'], 5)
            else:
                # Ayah continues onto next page
                x_end = 0.01
                y_end = round(last_tok['y_top'], 5)

            # Guard: if on same line and x_prev <= x_end, start must be page_right
            if abs(y_end - y_prev) < 0.025 and x_prev <= x_end + 0.005:
                x_prev = page_right

            entry_obj = {
                'ayaIdx': aidx,
                's': info['s'],
                'a': info['a'],
                'xRatio': x_end,
                'yRatio': y_end,
                'xPrevRatio': round(x_prev, 4) if x_prev != 1.0 else 1,
                'yPrevRatio': y_prev,
            }
            page_entries.append([
                entry_obj['ayaIdx'],
                entry_obj['s'],
                entry_obj['a'],
                entry_obj['xRatio'],
                entry_obj['yRatio'],
                entry_obj['xPrevRatio'],
                entry_obj['yPrevRatio'],
            ])
            prev_entry = entry_obj
            total_entries += 1

        bounds_by_page[str(p)] = page_entries

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(bounds_by_page, f, ensure_ascii=False, separators=(',', ':'))

    print(f"Exported ayah bounds: {out_path} ({len(bounds_by_page)} pages, {total_entries} entries)")
    return bounds_by_page


def export_books_word_jsons(
    cfg: EditionConfig,
    conn: sqlite3.Connection,
    base_layout_dir: str,
    out_dir: str,
):
    """
    Generate D:/books/words/<edition>/<page>.json preserving all rich linguistic/qeraat fields
    from `base_layout_dir` while updating (x, y, w_, h) from Wordsall.<prefix> columns.
    """
    prefix = cfg.db_col_prefix
    col_x, col_y, col_w, col_h = f'x_{prefix}', f'y_{prefix}', f'w_{prefix}', f'h_{prefix}'

    c = conn.cursor()
    coords_map: Dict[Tuple[int, int], Tuple[float, float, float, float]] = {}
    for wi, wn, x, y_bot, w, h in c.execute(
        f"SELECT wordindex, wordsno, {col_x}, {col_y}, {col_w}, {col_h} FROM wordsall"
    ):
        if x is not None and y_bot is not None:
            coords_map[(wi, wn)] = (x, y_bot, w, h)

    os.makedirs(out_dir, exist_ok=True)
    pages_written = 0
    total_items = 0
    matched_items = 0
    unmatched_items = 0

    for p in range(cfg.pages_from, cfg.pages_to + 1):
        src_path = os.path.join(base_layout_dir, f'{p}.json')
        if not os.path.exists(src_path):
            continue
        with open(src_path, 'r', encoding='utf-8') as f:
            items = json.load(f)

        out_items = []
        for it in items:
            total_items += 1
            key = (it.get('id'), it.get('n'))
            new_it = dict(it)
            if key in coords_map:
                nx, ny_bot, nw, nh = coords_map[key]
                new_it['x'] = round(nx, 4)
                new_it['y'] = round(ny_bot, 4)
                new_it['w_'] = round(nw, 4)
                new_it['h'] = round(nh, 4)
                matched_items += 1
            else:
                unmatched_items += 1
            out_items.append(new_it)

        dst_path = os.path.join(out_dir, f'{p}.json')
        with open(dst_path, 'w', encoding='utf-8') as f:
            json.dump(out_items, f, ensure_ascii=False, separators=(',', ':'))
        pages_written += 1

    print(
        f"Exported word JSONs: {out_dir} ({pages_written} pages, "
        f"{matched_items}/{total_items} coords updated, {unmatched_items} fallback)"
    )


def main():
    parser = argparse.ArgumentParser(description='Export Wathkro bounds & Books word JSONs from Wordsall.')
    parser.add_argument('--edition', required=True, choices=list(EDITIONS.keys()))
    parser.add_argument('--base-words-layout', default='shmrly', help='Base words dir in D:/books/words for metadata')
    args = parser.parse_args()

    cfg = EDITIONS[args.edition]
    conn = sqlite3.connect(cfg.words_db_path)

    bounds_out = os.path.join(WATHKRO_BOUNDS_DIR, f'{cfg.edition_id}_bounds.json')
    export_ayah_bounds(cfg, conn, bounds_out)

    base_dir = os.path.join(BOOKS_WORDS_ROOT, args.base_words_layout)
    words_out = os.path.join(BOOKS_WORDS_ROOT, cfg.edition_id)
    if os.path.isdir(base_dir):
        export_books_word_jsons(cfg, conn, base_dir, words_out)
    else:
        print(f"Skipping Books word JSON export (missing base dir: {base_dir})")

    conn.close()


if __name__ == '__main__':
    main()

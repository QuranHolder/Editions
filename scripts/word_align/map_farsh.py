"""
Piecewise-Linear Word-to-Word Farsh Coordinate Mapper (Shamrly -> Shmrlyut / any Shamrly-layout edition).

Maps every manually-drawn Farsh line, circle/dot, and Waqf badge from `D:/books/farsh/shmrly/*.json`
onto the exact corresponding word & letter-proportion position in a target edition (e.g., `shmrlyut`):

  - Standard pages (4..522):
      For each line L, pairs every word/marker's horizontal span [sx0, sx1] in `shmrly_words.db`
      with its aligned span [ux0, ux1] in `Wordsall` (`x_<ed>, y_<ed>, w_<ed>, h_<ed>`), building
      a monotone piecewise-linear warp f_L(x) plus line-band vertical mapping u -> [ut_y0, ut_y1].
      Thus a line drawn under the first half of a word or spanning two words lands on the exact
      same letter range of the exact same word(s) in Othman Taha!
  - Ornate pages (2..3):
      Maps directly by nearest matched word `(wordindex, wordsno)` so even words that shifted
      lines between classic Shamrly and Othman Taha's oval frame carry their Farsh marks with them!

Usage:
  python -m word_align.map_farsh --edition shmrlyut
"""
import argparse
import json
import os
import sqlite3
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

if __package__ is None or __package__ == '':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from word_align.config import EDITIONS, EditionConfig

SHMRLY_WORDS_DB = r'D:\editions\words\shmrly\shmrly_words.db'
BOOKS_FARSH_ROOT = r'D:\books\farsh'


def load_paired_tokens_for_page(
    p: int,
    c_sh: sqlite3.Cursor,
    c_ut: sqlite3.Cursor,
    cfg: EditionConfig,
) -> List[Dict]:
    """Load paired (shmrly, target_edition) token boxes for page `p`."""
    prefix = cfg.db_col_prefix
    sh_rows = c_sh.execute(
        'SELECT wordindex, wordsno, x, y, width, height FROM words WHERE page=?',
        (p,),
    ).fetchall()
    sh_by_key = {(r[0], r[1]): r[2:] for r in sh_rows}

    ut_rows = c_ut.execute(
        f'SELECT wordindex, wordsno, lineno, x_{prefix}, y_{prefix}, w_{prefix}, h_{prefix} '
        f'FROM wordsall WHERE {cfg.page_col}=? ORDER BY wordindex, wordsno',
        (p,),
    ).fetchall()

    paired = []
    for wi, wn, ln, ux, uy_bot, uw, uh in ut_rows:
        if (wi, wn) not in sh_by_key or ux is None or uy_bot is None:
            continue
        sx, sy_top, sw, sh = sh_by_key[(wi, wn)]
        paired.append({
            'wi': wi,
            'wn': wn,
            'ln': int(ln),
            'sx0': float(sx),
            'sx1': float(sx + sw),
            'sy0': float(sy_top),
            'sy1': float(sy_top + sh),
            'ux0': float(ux),
            'ux1': float(ux + uw),
            'uy0': float(max(0.0, uy_bot - uh)),
            'uy1': float(uy_bot),
        })
    return paired


def build_standard_line_models(paired: List[Dict]) -> List[Dict]:
    """Build monotone piecewise-linear x-warper + vertical band model per line for pages 4..522."""
    by_ln: Dict[int, List[Dict]] = {}
    for t in paired:
        by_ln.setdefault(t['ln'], []).append(t)

    models: List[Dict] = []
    for ln in sorted(by_ln):
        toks = by_ln[ln]
        sh_y0 = float(np.median([t['sy0'] for t in toks]))
        sh_y1 = float(np.median([t['sy1'] for t in toks]))
        ut_y0 = float(np.median([t['uy0'] for t in toks]))
        ut_y1 = float(np.median([t['uy1'] for t in toks]))
        ut_ym = 0.5 * (ut_y0 + ut_y1)

        # Keep only tokens staying on this visual line in the target edition (skip rare wrapped markers)
        same_line_toks = [
            t for t in toks
            if abs(0.5 * (t['uy0'] + t['uy1']) - ut_ym) <= 0.032
        ]
        if not same_line_toks:
            same_line_toks = toks

        # Sort left-to-right (increasing sx0) to construct monotone piecewise-linear knots
        toks_ltr = sorted(same_line_toks, key=lambda t: (t['sx0'], t['sx1']))

        sh_knots = [0.0]
        ut_knots = [0.0]
        for t in toks_ltr:
            if t['sx0'] > sh_knots[-1] + 1e-5 and t['ux0'] >= ut_knots[-1]:
                sh_knots.append(t['sx0'])
                ut_knots.append(t['ux0'])
            if t['sx1'] > sh_knots[-1] + 1e-5 and t['ux1'] >= ut_knots[-1]:
                sh_knots.append(t['sx1'])
                ut_knots.append(t['ux1'])
        if sh_knots[-1] < 1.0:
            sh_knots.append(1.0)
            ut_knots.append(1.0)

        models.append({
            'ln': ln,
            'sh_y0': sh_y0,
            'sh_y1': sh_y1,
            'ut_y0': ut_y0,
            'ut_y1': ut_y1,
            'sh_knots': np.array(sh_knots, dtype=np.float64),
            'ut_knots': np.array(ut_knots, dtype=np.float64),
        })
    return models


def _classify_item(it: Dict) -> str:
    """Return 'waqf' | 'circle' | 'line'."""
    if it.get('q') == 'Q':
        return 'waqf'
    circ = it.get('circ', '') or ''
    if '4' in circ:
        return 'circle'
    if len(circ) > 0 and not any(d in circ for d in ('1', '2', '3', '4')):
        return 'waqf'
    return 'line'


def warp_item_standard(it: Dict, line_models: List[Dict]) -> Dict:
    """Warp a single FarshItem on a standard 15-line page (4..522)."""
    if not line_models:
        return dict(it)

    kind = _classify_item(it)
    y = float(it['y'])

    # Empirical vertical anchor within [sh_y0, sh_y1] for each marker class:
    # - Horizontal lines are predominantly underlines (median u=0.92), so anchor=0.64 avoids flipping
    #   an underline at u=1.02 onto the line below.
    # - Point circles sit on/above/below letters (median u=0.43), anchor=0.54.
    # - Waqf badges sit above the word (median u=0.12), anchor=0.32.
    anchor = 0.64 if kind == 'line' else (0.54 if kind == 'circle' else 0.32)
    best_lm = min(
        line_models,
        key=lambda lm: abs(y - (lm['sh_y0'] + anchor * (lm['sh_y1'] - lm['sh_y0']))),
    )

    sh_h = max(0.025, best_lm['sh_y1'] - best_lm['sh_y0'])
    ut_h = max(0.025, best_lm['ut_y1'] - best_lm['ut_y0'])
    u = (y - best_lm['sh_y0']) / sh_h
    u = max(-0.22, min(1.18, u))
    new_y = max(0.002, min(0.998, best_lm['ut_y0'] + u * ut_h))

    if kind in ('circle', 'waqf'):
        new_x = float(np.interp(float(it['x']), best_lm['sh_knots'], best_lm['ut_knots']))
        new_w = float(it.get('w', 0.05))
    else:
        x1 = max(0.0, min(1.0, float(it['x'])))
        x2 = max(x1, min(1.0, x1 + float(it.get('w', 0.05))))
        nx1 = float(np.interp(x1, best_lm['sh_knots'], best_lm['ut_knots']))
        nx2 = float(np.interp(x2, best_lm['sh_knots'], best_lm['ut_knots']))
        new_x = nx1
        new_w = max(0.012, nx2 - nx1)

    out = dict(it)
    out['x'] = round(max(0.002, min(0.994, new_x)), 5)
    out['y'] = round(new_y, 5)
    out['w'] = round(max(0.005, min(0.999 - out['x'], new_w)), 5)
    return out


def warp_item_ornate(it: Dict, paired: List[Dict]) -> Dict:
    """
    Warp a single FarshItem on ornate opening pages (p2 & p3) by direct per-word matching.
    Handles words that moved to a different visual line inside Othman Taha's oval frame!
    """
    word_toks = [t for t in paired if t['wn'] < 999]
    if not word_toks:
        return dict(it)

    kind = _classify_item(it)
    y = float(it['y'])
    x1 = float(it['x'])
    w = float(it.get('w', 0.05))
    x2 = x1 if kind in ('circle', 'waqf') else (x1 + w)
    xm = 0.5 * (x1 + x2)
    anchor = 0.64 if kind == 'line' else (0.54 if kind == 'circle' else 0.32)

    # First pick the Shamrly line closest vertically to `y`
    sh_lns = sorted({t['ln'] for t in word_toks})
    ln_y_ref = {}
    for ln in sh_lns:
        lt = [t for t in word_toks if t['ln'] == ln]
        y0 = float(np.median([t['sy0'] for t in lt]))
        y1 = float(np.median([t['sy1'] for t in lt]))
        ln_y_ref[ln] = (y0, y1)
    best_sh_ln = min(sh_lns, key=lambda ln: abs(y - (ln_y_ref[ln][0] + anchor * (ln_y_ref[ln][1] - ln_y_ref[ln][0]))))
    cand_toks = [t for t in word_toks if t['ln'] == best_sh_ln]

    if kind in ('circle', 'waqf'):
        # Find word containing x1 (or nearest word on that Shamrly line)
        best_t = min(
            cand_toks,
            key=lambda t: 0.0 if (t['sx0'] <= x1 <= t['sx1']) else min(abs(x1 - t['sx0']), abs(x1 - t['sx1'])),
        )
        sw = max(0.008, best_t['sx1'] - best_t['sx0'])
        sh = max(0.025, best_t['sy1'] - best_t['sy0'])
        tx = max(-0.15, min(1.15, (x1 - best_t['sx0']) / sw))
        uy = max(-0.22, min(1.18, (y - best_t['sy0']) / sh))
        new_x = best_t['ux0'] + tx * (best_t['ux1'] - best_t['ux0'])
        new_y = best_t['uy0'] + uy * (best_t['uy1'] - best_t['uy0'])
        new_w = w
    else:
        # Find all words on best_sh_ln overlapped by [x1, x2]
        overlapped = [
            t for t in cand_toks
            if min(x2, t['sx1']) - max(x1, t['sx0']) > 0.004
        ]
        if not overlapped:
            best_t = min(cand_toks, key=lambda t: abs(xm - 0.5 * (t['sx0'] + t['sx1'])))
            overlapped = [best_t]

        # If overlapped words split across 2 lines in shmrlyut, pick the word with largest overlap
        primary = max(overlapped, key=lambda t: min(x2, t['sx1']) - max(x1, t['sx0']))
        same_ut_line = [
            t for t in overlapped
            if abs(0.5 * (t['uy0'] + t['uy1']) - 0.5 * (primary['uy0'] + primary['uy1'])) < 0.025
        ]
        # Map x1 relative to leftmost overlapped word on same target line, x2 relative to rightmost
        t_left = min(same_ut_line, key=lambda t: t['sx0'])
        t_right = max(same_ut_line, key=lambda t: t['sx1'])
        tx1 = max(-0.10, min(1.10, (x1 - t_left['sx0']) / max(0.008, t_left['sx1'] - t_left['sx0'])))
        tx2 = max(-0.10, min(1.10, (x2 - t_right['sx0']) / max(0.008, t_right['sx1'] - t_right['sx0'])))
        nx1 = t_left['ux0'] + tx1 * (t_left['ux1'] - t_left['ux0'])
        nx2 = t_right['ux0'] + tx2 * (t_right['ux1'] - t_right['ux0'])
        if nx2 < nx1:
            nx1, nx2 = nx2, nx1
        sh = max(0.025, primary['sy1'] - primary['sy0'])
        uy = max(-0.22, min(1.18, (y - primary['sy0']) / sh))
        new_x = nx1
        new_w = max(0.015, nx2 - nx1)
        new_y = primary['uy0'] + uy * (primary['uy1'] - primary['uy0'])

    out = dict(it)
    out['x'] = round(max(0.002, min(0.994, new_x)), 5)
    out['y'] = round(max(0.002, min(0.998, new_y)), 5)
    out['w'] = round(max(0.005, min(0.999 - out['x'], new_w)), 5)
    return out


def map_farsh_for_edition(cfg: EditionConfig, src_farsh_dir: str, out_farsh_dir: str):
    t0 = time.time()
    os.makedirs(out_farsh_dir, exist_ok=True)
    conn_sh = sqlite3.connect(SHMRLY_WORDS_DB)
    conn_ut = sqlite3.connect(cfg.words_db_path)
    c_sh = conn_sh.cursor()
    c_ut = conn_ut.cursor()

    pages_done = 0
    items_total = 0

    # Copy page 1 if present in src_farsh_dir to maintain 1..522 file parity
    p1_src = os.path.join(src_farsh_dir, '1.json')
    if os.path.exists(p1_src):
        with open(p1_src, 'r', encoding='utf-8') as f:
            p1_items = json.load(f)
        with open(os.path.join(out_farsh_dir, '1.json'), 'w', encoding='utf-8') as f:
            json.dump(p1_items, f, ensure_ascii=False, separators=(',', ':'))
        pages_done += 1
        items_total += len(p1_items)

    for p in range(cfg.pages_from, cfg.pages_to + 1):
        src_path = os.path.join(src_farsh_dir, f'{p}.json')
        if not os.path.exists(src_path):
            continue
        with open(src_path, 'r', encoding='utf-8') as f:
            src_items = json.load(f)

        paired = load_paired_tokens_for_page(p, c_sh, c_ut, cfg)
        if p in cfg.ornamental_pages:
            mapped = [warp_item_ornate(it, paired) for it in src_items]
        else:
            line_models = build_standard_line_models(paired)
            mapped = [warp_item_standard(it, line_models) for it in src_items]

        dst_path = os.path.join(out_farsh_dir, f'{p}.json')
        with open(dst_path, 'w', encoding='utf-8') as f:
            json.dump(mapped, f, ensure_ascii=False, separators=(',', ':'))

        pages_done += 1
        items_total += len(mapped)

    conn_sh.close()
    conn_ut.close()
    print(f"Mapped Farsh for '{cfg.edition_id}': {pages_done} pages, {items_total} items -> {out_farsh_dir} ({time.time()-t0:.1f}s)")


DEFAULT_FARSH_DB = r'D:\Qeraat\QuranData\farsh.db'


def export_farsh_to_db(farsh_dir: str, db_path: str, table_name: str):
    """Export per-page Farsh JSON files into farsh.db matching the shmrly/madina table schema."""
    if not table_name.isidentifier():
        raise ValueError(f"Invalid SQLite table name: {table_name!r}")
    t0 = time.time()
    page_files = []
    for fname in os.listdir(farsh_dir):
        if fname.endswith('.json'):
            stem = fname[:-5]
            if stem.isdigit():
                page_files.append((int(stem), os.path.join(farsh_dir, fname)))
    page_files.sort(key=lambda pair: pair[0])

    rows = []
    for page_num, fpath in page_files:
        with open(fpath, 'r', encoding='utf-8') as f:
            items = json.load(f)
        for it in items:
            rows.append((
                str(it['q']),
                page_num,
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
        conn.commit()
    finally:
        conn.close()

    print(
        f"Exported table '{table_name}' into {db_path}: "
        f"{len(page_files)} pages, {len(rows)} rows ({time.time()-t0:.2f}s)"
    )


def main():
    parser = argparse.ArgumentParser(description='Map Shamrly Farsh coordinates to a Shamrly-layout target edition.')
    parser.add_argument('--edition', required=True, choices=list(EDITIONS.keys()))
    parser.add_argument('--src', default=os.path.join(BOOKS_FARSH_ROOT, 'shmrly'))
    parser.add_argument('--out', default='')
    parser.add_argument('--export-db', default='', help=f'Optional SQLite DB path (e.g. {DEFAULT_FARSH_DB}) to export table')
    parser.add_argument('--table', default='', help='Target SQLite table name (defaults to --edition)')
    parser.add_argument('--db-only', action='store_true', help='Skip JSON mapping and only export existing --out JSONs to --export-db')
    args = parser.parse_args()

    cfg = EDITIONS[args.edition]
    out_dir = args.out or os.path.join(BOOKS_FARSH_ROOT, cfg.edition_id)
    if not args.db_only:
        map_farsh_for_edition(cfg, args.src, out_dir)
    if args.export_db:
        export_farsh_to_db(out_dir, args.export_db, args.table or cfg.edition_id)


if __name__ == '__main__':
    main()

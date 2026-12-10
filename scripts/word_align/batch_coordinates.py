"""
Unified Standalone Batch Pipeline for Quran Edition Coordinates & Inheritance Registry.

Populates `D:/editions/coordinates/` inside the QuranHolder/Editions repo:
  coordinates/
    manifest.json               # Master inheritance registry + dialect defaults + similarity/QA metrics
    <edition>/
      bounds.json               # Compact AyahBounds JSON (direct Wathkro schema)
      geometry.json             # Empirical EditionGeometry params
      meta.json                 # Source, calibration, and QA metrics
      words/<page>.json         # Compact word tuples: [id, s, a, n, x, y_bot, w, h]

Three composable phases (resumable, idempotent, multi-core, logged to batch.log):
  1. --bootstrap   Export existing verified bases (madina, oldMadina, tjwid, libya, shmrly, shmrlyut).
  2. --scan-only   Sample stratified pages across all editions in D:/editions, detect visual/geometric
                   similarity, and mark identical editions as `mode: "inherits"` (no duplicate files).
  3. --align       Auto-calibrate (colored ink, outer frames, 15-line grid) and run full PAW forced
                   alignment ONLY for distinct editions that do not match an existing base.

Examples (run from D:\\editions\\scripts):
  python -m word_align.batch_coordinates --bootstrap --scan-only
  python -m word_align.batch_coordinates --workers 8
  python -m word_align.batch_coordinates --editions hafs,shmrly_nahas_hafs_qasr --workers 8
  python -m word_align.batch_coordinates --editions hafs --pages 4,10,200 --qa-samples 3 --dry-run
"""
import argparse
import datetime
import json
import logging
import os
import random
import re
import shutil
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

if __package__ is None or __package__ == '':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from word_align.aligner import align_page
from word_align.anchors import build_marker_templates
from word_align.arabic_features import load_quran_text
from word_align.config import (
    DEFAULT_QERAAT_DB,
    DEFAULT_QURAN_TEXT,
    EDITIONS,
    EDITIONS_ROOT,
    EditionConfig,
)

COORDS_ROOT = os.path.join(EDITIONS_ROOT, 'coordinates')
WATHKRO_ROOT = r'D:\Qeraat\wathkro'
WATHKRO_BOUNDS_DIR = os.path.join(WATHKRO_ROOT, 'public', 'data', 'editions', 'bounds')
WATHKRO_EDITIONS_TS = os.path.join(WATHKRO_ROOT, 'src', 'services', 'quran-edition.service.ts')
BOOKS_WORDS_ROOT = r'D:\books\words'
SHMRLY_WORDS_DB = os.path.join(EDITIONS_ROOT, 'words', 'shmrly', 'shmrly_words.db')

# Known verified EDITION_GEOMETRY presets (mirrors AyahBoundsService)
KNOWN_GEOMETRY: Dict[str, Dict[str, Any]] = {
    'madina': {
        'boxHeight': 0.06527, 'leftMargin': 0.01, 'rightMargin': 0.01,
        'fixTopRatio': 0, 'leftEndThresh': 0.035, 'gridY0': 0.0088,
        'gridStep': 0.06518, 'gridStartPage': 3,
        'ornatePitchRatio': 0.05205, 'ornateBoxHeightRatio': 0.05205,
    },
    'oldMadina': {
        'boxHeight': 0.06655, 'leftMargin': 0.01, 'rightMargin': 0.01,
        'fixTopRatio': 0, 'leftEndThresh': 0.065, 'gridY0': 0.014,
        'gridStep': 0.06626, 'gridStartPage': 3,
        'ornatePitchRatio': 0.07686, 'ornateBoxHeightRatio': 0.07686,
    },
    'tjwid': {
        'boxHeight': 0.06655, 'leftMargin': 0.01, 'rightMargin': 0.01,
        'fixTopRatio': 0, 'leftEndThresh': 0.065, 'gridY0': 0.014,
        'gridStep': 0.06626, 'gridStartPage': 3,
        'ornatePitchRatio': 0.07686, 'ornateBoxHeightRatio': 0.07686,
    },
    'libya': {
        'boxHeight': 0.06622, 'leftMargin': 0.01, 'rightMargin': 0.01,
        'fixTopRatio': 0, 'leftEndThresh': 0.035, 'gridY0': 0.0199,
        'gridStep': 0.06622, 'gridStartPage': 3,
        'ornatePitchRatio': 0.052, 'ornateBoxHeightRatio': 0.048,
    },
    'shmrly': {
        'boxHeight': 0.06446, 'leftMargin': 0.01, 'rightMargin': 0.01,
        'fixTopRatio': 0, 'leftEndThresh': 0.038, 'gridY0': 0.0171,
        'gridStep': 0.06442, 'gridStartPage': 4,
        'ornatePitchRatio': 0.0686, 'ornateBoxHeightRatio': 0.0686,
    },
    'shmrlyut': {
        'boxHeight': 0.06615, 'leftMargin': 0.008, 'rightMargin': 0.008,
        'fixTopRatio': 0, 'leftEndThresh': 0.038, 'gridY0': 0.0038,
        'gridStep': 0.06615, 'gridStartPage': 4,
        'ornatePitchRatio': 0.0558, 'ornateBoxHeightRatio': 0.0558,
    },
}

BOOTSTRAP_BASES = ['madina', 'oldMadina', 'tjwid', 'libya', 'shmrly', 'shmrlyut']

# Preferred canonical family leaders when multiple identical editions exist (cleanest/highest-res first)
PREFERRED_LEADERS = [
    'hafs',
    'shmrly_nahas_hafs_qasr',
    'shmrlyDoc',
    'shmrlyT',
    'shmrly10',
    'Asbahanitjwid',
    'madinaold1',
    'tjwidwarshazrak',
    'warshkf',
]

# Similarity comparison defaults
SIM_W, SIM_H = 480, 760
SIM_KERNEL = np.ones((9, 9), np.uint8)  # ~0.8% spatial tolerance radius
DEFAULT_SAMPLE_PAGES = [10, 48, 96, 152, 210, 275, 340, 405, 460, 508]

SIM_THRESHOLDS = {
    'min_dice': 0.90,
    'min_y_corr': 0.92,
    'min_line_x_corr': 0.72,
    'max_y_shift': 0.006,
}

_WORKER_CTX: Dict[str, Any] = {}


def _init_worker(cfg: EditionConfig, quran_text: Dict[str, str], templates: Dict):
    _WORKER_CTX['cfg'] = cfg
    _WORKER_CTX['quran_text'] = quran_text
    _WORKER_CTX['templates'] = templates


def _run_page_worker(args: Tuple[int, List[Tuple]]) -> Dict:
    pnum, rows = args
    return align_page(
        pnum,
        rows,
        _WORKER_CTX['quran_text'],
        _WORKER_CTX['templates'],
        _WORKER_CTX['cfg'],
    )


def setup_logger(coords_root: str) -> logging.Logger:
    os.makedirs(coords_root, exist_ok=True)
    log = logging.getLogger('batch_coordinates')
    log.setLevel(logging.INFO)
    if not log.handlers:
        fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', '%Y-%m-%d %H:%M:%S')
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(sh)
        fh = logging.FileHandler(os.path.join(coords_root, 'batch.log'), encoding='utf-8')
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def load_wathkro_dialect_map() -> Dict[str, Dict[str, Any]]:
    """Read edition dialect/name metadata from Wathkro's quran-edition.service.ts if available."""
    out: Dict[str, Dict[str, Any]] = {}
    if not os.path.exists(WATHKRO_EDITIONS_TS):
        return out
    try:
        txt = open(WATHKRO_EDITIONS_TS, encoding='utf-8').read()
        m = re.search(r'export const QURAN_EDITIONS: QuranEditionMeta\[\] = (\[.*?\n\]);', txt, re.S)
        if m:
            for item in json.loads(m.group(1)):
                folder = item.get('folder') or item.get('id')
                if folder:
                    out[folder] = item
                    out[item['id']] = item
    except Exception:
        pass
    return out


def discover_editions(editions_root: str, wathkro_meta: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Discover all image-based Mushaf edition folders in D:/editions."""
    found: Dict[str, Dict[str, Any]] = {}
    for name in sorted(os.listdir(editions_root)):
        full = os.path.join(editions_root, name)
        if not os.path.isdir(full) or name.startswith('.') or name in ('coordinates', 'words', 'scripts', 'frames', 'shmrlysides', 'tajwidv'):
            continue
        pdir = os.path.join(full, 'assets', 'edition', 'pages')
        if not os.path.isdir(pdir):
            continue
        nums = sorted([
            int(os.path.splitext(f)[0])
            for f in os.listdir(pdir)
            if os.path.splitext(f)[1].lower() in ('.png', '.jpg', '.jpeg', '.webp')
            and os.path.splitext(f)[0].isdigit()
        ])
        if len(nums) < 100:
            continue

        # Measure sample page 10 resolution
        sample_p = 10 if 10 in nums else nums[len(nums) // 2]
        sample_path = os.path.join(pdir, f'{sample_p}.png')
        img_w, img_h = 0, 0
        if os.path.exists(sample_path):
            try:
                with Image.open(sample_path) as im:
                    img_w, img_h = im.size
            except Exception:
                pass

        wm = wathkro_meta.get(name, {})
        count = len(nums)
        if 'dialect' in wm:
            dialect = wm['dialect']
        elif 520 <= count <= 525:
            dialect = 'shmrly'
        elif count == 604:
            dialect = 'oldmadina' if ('old' in name.lower() or 'tjwid' in name.lower()) else 'madina'
        else:
            dialect = 'custom'

        layout_family = 'shmrly' if (520 <= count <= 525) else ('madina' if count == 604 else 'custom')
        found[name] = {
            'id': name,
            'name': wm.get('name', name),
            'dialect': dialect,
            'layoutFamily': layout_family,
            'pagesDir': pdir,
            'pagesFrom': nums[0],
            'pagesTo': min(nums[-1], 522) if layout_family == 'shmrly' else nums[-1],
            'rawPagesTo': nums[-1],
            'totalPages': count,
            'width': img_w,
            'height': img_h,
        }
    return found


def load_manifest(coords_root: str) -> Dict[str, Any]:
    mpath = os.path.join(coords_root, 'manifest.json')
    if os.path.exists(mpath):
        try:
            with open(mpath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {
        'schemaVersion': 1,
        'updatedAt': '',
        'coordFormat': {
            'words': 'compact_tuple [id, s, a, n, x, y_bottom, w, h]',
            'bounds': 'page -> [[ayaIdx, s, a, xEnd, yEndTop, xStart, yStartTop]]',
            'yOriginWords': 'bottom',
            'yOriginBounds': 'top',
        },
        'dialectDefaults': {
            'madina': 'madina',
            'oldmadina': 'oldMadina',
            'shmrly': 'shmrly',
        },
        'similarityThresholds': SIM_THRESHOLDS,
        'editions': {},
    }


def save_manifest(coords_root: str, manifest: Dict[str, Any]):
    os.makedirs(coords_root, exist_ok=True)
    manifest['updatedAt'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    manifest['editions'] = dict(sorted(manifest['editions'].items(), key=lambda kv: kv[0].lower()))
    mpath = os.path.join(coords_root, 'manifest.json')
    tmp = mpath + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write('\n')
    os.replace(tmp, mpath)


def write_compact_words(out_dir: str, by_page: Dict[int, List[List[Any]]]):
    wdir = os.path.join(out_dir, 'words')
    os.makedirs(wdir, exist_ok=True)
    for p, tuples in sorted(by_page.items()):
        with open(os.path.join(wdir, f'{p}.json'), 'w', encoding='utf-8') as f:
            json.dump(tuples, f, ensure_ascii=False, separators=(',', ':'))


def build_bounds_from_word_tuples(
    by_page_tuples: Dict[int, List[List[Any]]],
    aya_index_map: Dict[Tuple[int, int], int],
    layout_family: str,
    ornate_right_map: Optional[Dict[int, float]] = None,
) -> Dict[str, List[List[Any]]]:
    """Build compact bounds.json matching Wathkro's AyahBoundsService from compact word tuples."""
    bounds_by_page: Dict[str, List[List[Any]]] = {}
    ornate_right_map = ornate_right_map or {}

    for p in sorted(by_page_tuples.keys()):
        rows = by_page_tuples[p]
        if not rows:
            continue
        page_right = ornate_right_map.get(p, 1.0)

        ayah_order: List[int] = []
        ayah_tokens: Dict[int, Dict[str, Any]] = {}
        for row in rows:
            wi, s, a, wn, x, y_bot, w, h = row
            aidx = aya_index_map.get((s, a), 0)
            if aidx not in ayah_tokens:
                ayah_order.append(aidx)
                ayah_tokens[aidx] = {'s': s, 'a': a, 'words': [], 'med': None}
            y_top = max(0.0, float(y_bot) - float(h))
            tok = {'wi': wi, 'wn': wn, 'x': float(x), 'y_top': y_top, 'y_bot': float(y_bot), 'w': float(w), 'h': float(h)}
            if wn == 999:
                ayah_tokens[aidx]['med'] = tok
            elif wn < 999:
                ayah_tokens[aidx]['words'].append(tok)

        page_entries: List[List[Any]] = []
        prev_entry: Optional[Dict[str, Any]] = None
        for aidx in ayah_order:
            info = ayah_tokens[aidx]
            words = info['words']
            med = info['med']
            if not words and not med:
                continue

            first_tok = words[0] if words else med
            last_tok = words[-1] if words else med
            y_prev = round(first_tok['y_top'], 5)

            if prev_entry is None or info['a'] == 1 or info['s'] != prev_entry['s']:
                x_prev = page_right
            elif y_prev - prev_entry['yRatio'] > 0.025:
                x_prev = page_right
            else:
                x_prev = prev_entry['xRatio']
                y_prev = prev_entry['yRatio']

            if med is not None:
                x_end = round(med['x'], 4)
                y_end = round(med['y_top'], 5)
            else:
                x_end = 0.01
                y_end = round(last_tok['y_top'], 5)

            if abs(y_end - y_prev) < 0.025 and x_prev <= x_end + 0.005:
                x_prev = page_right

            entry = {
                'ayaIdx': aidx, 's': info['s'], 'a': info['a'],
                'xRatio': x_end, 'yRatio': y_end,
                'xPrevRatio': round(x_prev, 4) if x_prev != 1.0 else 1,
                'yPrevRatio': y_prev,
            }
            page_entries.append([
                entry['ayaIdx'], entry['s'], entry['a'],
                entry['xRatio'], entry['yRatio'],
                entry['xPrevRatio'], entry['yPrevRatio'],
            ])
            prev_entry = entry

        if page_entries:
            bounds_by_page[str(p)] = page_entries

    return bounds_by_page


def derive_geometry_from_tuples(
    by_page_tuples: Dict[int, List[List[Any]]],
    layout_family: str,
    crop_box: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, Any]:
    """Compute EditionGeometry parameters empirically from aligned pages."""
    grid_start = 4 if layout_family == 'shmrly' else 3
    std_hs, std_ytops, std_steps = [], [], []
    orn_hs = []

    for p, rows in by_page_tuples.items():
        if not rows:
            continue
        if p < grid_start:
            for r in rows:
                if r[3] < 999 and r[7] > 0.01:
                    orn_hs.append(r[7])
            continue
        # Cluster unique line y_tops on this standard page
        ys = sorted([round(r[5] - r[7], 4) for r in rows if r[3] < 999 and r[7] > 0.01])
        hs = [r[7] for r in rows if r[3] < 999 and r[7] > 0.01]
        if hs:
            std_hs.append(float(np.median(hs)))
        # Distinct line tops separated by > 0.025
        line_ys: List[float] = []
        for y in ys:
            if not line_ys or (y - line_ys[-1]) > 0.025:
                line_ys.append(y)
        if len(line_ys) == 15:
            std_ytops.append(line_ys[0])
            diffs = [line_ys[i] - line_ys[i - 1] for i in range(1, 15)]
            std_steps.append(float(np.median(diffs)))

    grid_step = round(float(np.median(std_steps)), 5) if std_steps else (0.0645 if layout_family == 'shmrly' else 0.0652)
    box_h = round(float(np.median(std_hs)), 5) if std_hs else grid_step
    grid_y0 = round(float(np.median(std_ytops)), 5) if std_ytops else 0.01
    orn_h = round(float(np.median(orn_hs)), 5) if orn_hs else round(box_h * 0.9, 5)
    left_m = round(crop_box[0], 4) if crop_box else 0.01
    right_m = round(1.0 - crop_box[2], 4) if crop_box else 0.01

    return {
        'boxHeight': box_h,
        'leftMargin': left_m,
        'rightMargin': right_m,
        'fixTopRatio': 0,
        'leftEndThresh': 0.038 if layout_family == 'shmrly' else 0.035,
        'gridY0': grid_y0,
        'gridStep': grid_step,
        'gridStartPage': grid_start,
        'ornatePitchRatio': orn_h,
        'ornateBoxHeightRatio': orn_h,
    }


# ============================================================================
# Phase 1: Bootstrap existing verified bases into D:/editions/coordinates/
# ============================================================================

def _load_books_words_as_tuples(folder: str, default_h: float, ornate_h: float, ornate_pages: Tuple[int, ...]) -> Dict[int, List[List[Any]]]:
    by_page: Dict[int, List[List[Any]]] = {}
    if not os.path.isdir(folder):
        return by_page
    for fname in os.listdir(folder):
        if not fname.endswith('.json') or not fname[:-5].isdigit():
            continue
        p = int(fname[:-5])
        items = json.load(open(os.path.join(folder, fname), encoding='utf-8'))
        h_def = ornate_h if p in ornate_pages else default_h
        tuples = []
        for it in items:
            x = it.get('x')
            y = it.get('y')
            w = it.get('w_')
            if x is None or y is None:
                continue
            h = it.get('h') or h_def
            tuples.append([
                int(it['id']), int(it['s']), int(it['a']), int(it['n']),
                round(float(x), 4), round(float(y), 4),
                round(float(w if w is not None else 0.05), 4),
                round(float(h), 4),
            ])
        by_page[p] = tuples
    return by_page


def bootstrap_existing_editions(
    coords_root: str,
    discovered: Dict[str, Dict[str, Any]],
    manifest: Dict[str, Any],
    log: logging.Logger,
    force: bool = False,
):
    """Export all existing verified base editions into D:/editions/coordinates/<edition>/."""
    log.info('=== Phase 1: Bootstrapping existing verified base editions ===')

    def save_base(
        ed_id: str,
        dialect: str,
        pages_from: int,
        pages_to: int,
        bounds_src: Optional[str],
        words_by_page: Optional[Dict[int, List[List[Any]]]],
        source_desc: str,
    ):
        ed_dir = os.path.join(coords_root, ed_id)
        existing = manifest['editions'].get(ed_id, {})
        if not force and existing.get('mode') == 'dedicated' and existing.get('hasBounds') and (words_by_page is None or existing.get('hasWords')):
            if os.path.exists(os.path.join(ed_dir, 'bounds.json')):
                log.info(f'  [SKIP] {ed_id} already bootstrapped.')
                return

        os.makedirs(ed_dir, exist_ok=True)
        has_bounds = False
        if bounds_src and os.path.exists(bounds_src):
            shutil.copy2(bounds_src, os.path.join(ed_dir, 'bounds.json'))
            has_bounds = True

        has_words = False
        total_tokens = 0
        if words_by_page:
            write_compact_words(ed_dir, words_by_page)
            has_words = True
            total_tokens = sum(len(v) for v in words_by_page.values())

        geo = KNOWN_GEOMETRY.get(ed_id, KNOWN_GEOMETRY['madina'])
        with open(os.path.join(ed_dir, 'geometry.json'), 'w', encoding='utf-8') as f:
            json.dump(geo, f, indent=2)
            f.write('\n')

        meta = {
            'edition': ed_id,
            'name': discovered.get(ed_id, {}).get('name', ed_id),
            'dialect': dialect,
            'source': 'bootstrap',
            'sourceDetail': source_desc,
            'pagesFrom': pages_from,
            'pagesTo': pages_to,
            'hasWords': has_words,
            'hasBounds': has_bounds,
            'totalWordTokens': total_tokens,
            'exportedAt': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        }
        with open(os.path.join(ed_dir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
            f.write('\n')

        manifest['editions'][ed_id] = {
            'dialect': dialect,
            'mode': 'dedicated',
            'source': 'bootstrap',
            'pagesFrom': pages_from,
            'pagesTo': pages_to,
            'hasWords': has_words,
            'hasBounds': has_bounds,
            'hasGeometry': True,
            'path': ed_id,
        }
        save_manifest(coords_root, manifest)
        log.info(f'  [BOOTSTRAPPED] {ed_id:12s} | words={has_words} ({total_tokens} tokens) | bounds={has_bounds}')

    # 1. madina
    madina_words = _load_books_words_as_tuples(
        os.path.join(BOOKS_WORDS_ROOT, 'madina'), 0.0653, 0.0521, (1, 2),
    )
    save_base('madina', 'madina', 1, 604, os.path.join(WATHKRO_BOUNDS_DIR, 'madina_bounds.json'), madina_words, 'Books/words/madina + wathkro/madina_bounds.json')

    # 2. oldMadina
    oldmadina_words = _load_books_words_as_tuples(
        os.path.join(BOOKS_WORDS_ROOT, 'oldmadina'), 0.0666, 0.0769, (1, 2),
    )
    save_base('oldMadina', 'oldmadina', 1, 604, os.path.join(WATHKRO_BOUNDS_DIR, 'tjwid_bounds.json'), oldmadina_words, 'Books/words/oldmadina + wathkro/tjwid_bounds.json')

    # 3. tjwid (uses Old Madina verified grid + dedicated tjwid_bounds.json)
    save_base('tjwid', 'oldmadina', 1, 604, os.path.join(WATHKRO_BOUNDS_DIR, 'tjwid_bounds.json'), oldmadina_words, 'Books/words/oldmadina + wathkro/tjwid_bounds.json')

    # 4. libya (bounds already verified; words left for alignment if requested)
    save_base('libya', 'madina', 1, 604, os.path.join(WATHKRO_BOUNDS_DIR, 'libya_bounds.json'), None, 'wathkro/libya_bounds.json (words pending alignment)')

    # 5. shmrly (prefer pixel-aligned shmrly_words.db for full 999/1000/1001 markers + exact height)
    shmrly_words: Dict[int, List[List[Any]]] = {}
    if os.path.exists(SHMRLY_WORDS_DB):
        conn = sqlite3.connect(SHMRLY_WORDS_DB)
        for p, wi, s, a, wn, x, y_top, w, h in conn.execute(
            'SELECT page, wordindex, surah, ayah, wordsno, x, y, width, height FROM words ORDER BY page, wordindex, wordsno'
        ):
            y_bot = min(1.0, float(y_top) + float(h))
            shmrly_words.setdefault(int(p), []).append([
                int(wi), int(s), int(a), int(wn),
                round(float(x), 4), round(y_bot, 4), round(float(w), 4), round(float(h), 4),
            ])
        conn.close()
    else:
        shmrly_words = _load_books_words_as_tuples(
            os.path.join(BOOKS_WORDS_ROOT, 'shmrly'), 0.0645, 0.0686, (2, 3),
        )
    save_base('shmrly', 'shmrly', 2, 522, os.path.join(WATHKRO_BOUNDS_DIR, 'shmrly_bounds.json'), shmrly_words, 'editions/words/shmrly/shmrly_words.db + wathkro/shmrly_bounds.json')

    # 6. shmrlyut (directly from Wordsall verified columns)
    shmrlyut_words: Dict[int, List[List[Any]]] = {}
    if os.path.exists(DEFAULT_QERAAT_DB):
        conn = sqlite3.connect(DEFAULT_QERAAT_DB)
        for p, wi, s, a, wn, x, y_bot, w, h in conn.execute(
            'SELECT page_number2, wordindex, surah, ayah, wordsno, x_shmrlyut, y_shmrlyut, w_shmrlyut, h_shmrlyut '
            'FROM wordsall WHERE x_shmrlyut IS NOT NULL ORDER BY page_number2, wordindex, wordsno'
        ):
            shmrlyut_words.setdefault(int(p), []).append([
                int(wi), int(s), int(a), int(wn),
                round(float(x), 4), round(float(y_bot), 4), round(float(w), 4), round(float(h), 4),
            ])
        conn.close()
    save_base('shmrlyut', 'shmrly', 2, 522, os.path.join(WATHKRO_BOUNDS_DIR, 'shmrlyut_bounds.json'), shmrlyut_words, 'Wordsall (*_shmrlyut) + wathkro/shmrlyut_bounds.json')


# ============================================================================
# Phase 2: Visual / Geometric Similarity & Inheritance Detection
# ============================================================================

def _load_norm_ink_mask(pages_dir: str, p: int) -> Optional[np.ndarray]:
    path = os.path.join(pages_dir, f'{p}.png')
    if not os.path.exists(path):
        return None
    im = Image.open(path).convert('RGBA')
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    comp = Image.alpha_composite(bg, im).convert('RGB')
    arr = cv2.resize(np.array(comp), (SIM_W, SIM_H), interpolation=cv2.INTER_AREA)
    # Any non-white ink (black OR colored Tajweed/Qeraat highlights)
    return (arr.min(axis=2) < 205).astype(np.uint8)


def compute_edition_similarity(
    masks_a: Dict[int, Optional[np.ndarray]],
    masks_b: Dict[int, Optional[np.ndarray]],
    sample_pages: List[int],
) -> Dict[str, float]:
    dices, ycs, xcs, ysh = [], [], [], []
    for p in sample_pages:
        ma, mb = masks_a.get(p), masks_b.get(p)
        if ma is None or mb is None:
            continue
        ma_d = cv2.dilate(ma, SIM_KERNEL, iterations=1)
        mb_d = cv2.dilate(mb, SIM_KERNEL, iterations=1)
        prec = (ma & mb_d).sum() / max(1, ma.sum())
        rec = (mb & ma_d).sum() / max(1, mb.sum())
        dices.append(2.0 * prec * rec / max(1e-6, prec + rec))

        py_a = cv2.GaussianBlur(ma.sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 15), 4).ravel()
        py_b = cv2.GaussianBlur(mb.sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 15), 4).ravel()
        py_a -= py_a.mean()
        py_b -= py_b.mean()
        ycs.append(float(np.dot(py_a, py_b) / (np.linalg.norm(py_a) * np.linalg.norm(py_b) + 1e-6)))

        best_lag, best_v = 0, -1e9
        for lag in range(-20, 21):
            v = float(np.dot(py_a[lag:], py_b[:SIM_H - lag])) if lag >= 0 else float(np.dot(py_a[:SIM_H + lag], py_b[-lag:]))
            if v > best_v:
                best_v, best_lag = v, lag
        ysh.append(abs(best_lag) / float(SIM_H))

        band_xcs = []
        bh = SIM_H // 15
        for b in range(15):
            r0, r1 = b * bh, min(SIM_H, (b + 1) * bh)
            px_a = cv2.GaussianBlur(ma[r0:r1, :].sum(axis=0).astype(np.float32).reshape(1, -1), (13, 1), 3).ravel()
            px_b = cv2.GaussianBlur(mb[r0:r1, :].sum(axis=0).astype(np.float32).reshape(1, -1), (13, 1), 3).ravel()
            if px_a.sum() < 20 or px_b.sum() < 20:
                continue
            px_a -= px_a.mean()
            px_b -= px_b.mean()
            band_xcs.append(float(np.dot(px_a, px_b) / (np.linalg.norm(px_a) * np.linalg.norm(px_b) + 1e-6)))
        if band_xcs:
            xcs.append(float(np.median(band_xcs)))

    return {
        'sampledPages': len(dices),
        'dice': round(float(np.median(dices)) if dices else 0.0, 4),
        'yCorr': round(float(np.median(ycs)) if ycs else 0.0, 4),
        'lineXCorr': round(float(np.median(xcs)) if xcs else 0.0, 4),
        'yShift': round(float(np.median(ysh)) if ysh else 1.0, 4),
    }


def is_similar_layout(metrics: Dict[str, float]) -> bool:
    if metrics['sampledPages'] < 5:
        return False
    # Fast-path for near-identical pixel-for-pixel overlays (e.g. madina10, tajweed_uthmani)
    if (
        metrics['dice'] >= 0.985
        and metrics['yCorr'] >= 0.86
        and metrics['lineXCorr'] >= 0.78
        and metrics['yShift'] <= 0.004
    ):
        return True
    return (
        metrics['dice'] >= SIM_THRESHOLDS['min_dice']
        and metrics['yCorr'] >= SIM_THRESHOLDS['min_y_corr']
        and metrics['lineXCorr'] >= SIM_THRESHOLDS['min_line_x_corr']
        and metrics['yShift'] <= SIM_THRESHOLDS['max_y_shift']
    )


def pick_sample_pages(random_sample: bool = False, seed: Optional[int] = None) -> List[int]:
    if not random_sample:
        return list(DEFAULT_SAMPLE_PAGES)
    rng = random.Random(seed)
    # 10 stratified random pages across [8..515] so both Shamrly and Madina share identical sample indices
    bins = [(8, 55), (56, 110), (111, 165), (166, 220), (221, 275),
            (276, 330), (331, 385), (386, 440), (441, 485), (486, 516)]
    return [rng.randint(lo, hi) for lo, hi in bins]


def scan_and_classify_editions(
    coords_root: str,
    discovered: Dict[str, Dict[str, Any]],
    manifest: Dict[str, Any],
    log: logging.Logger,
    sample_pages: List[int],
    force: bool = False,
) -> List[str]:
    """
    Compare all discovered editions against existing bases & incremental cluster leaders.
    Returns ordered list of edition IDs that need dedicated alignment.
    """
    log.info(f'=== Phase 2: Scanning similarity across {len(discovered)} editions (pages={sample_pages}) ===')

    # Preload sample ink masks once for every standard-layout edition
    masks_cache: Dict[str, Dict[int, Optional[np.ndarray]]] = {}
    for ed_id, info in discovered.items():
        if info['layoutFamily'] == 'custom':
            manifest['editions'][ed_id] = {
                'dialect': 'custom',
                'mode': 'unsupported_layout',
                'pagesFrom': info['pagesFrom'],
                'pagesTo': info['pagesTo'],
                'totalPages': info['totalPages'],
                'reason': f"non_standard_page_count_{info['totalPages']}",
            }
            log.info(f"  [UNSUPPORTED] {ed_id:26s} ({info['totalPages']} pages)")
            continue
        masks_cache[ed_id] = {p: _load_norm_ink_mask(info['pagesDir'], p) for p in sample_pages}

    pending_alignment: List[str] = []

    for family in ('shmrly', 'madina'):
        fam_eds = [ed_id for ed_id, info in discovered.items() if info['layoutFamily'] == family]

        def sort_key(eid: str):
            if eid in BOOTSTRAP_BASES:
                return (0, BOOTSTRAP_BASES.index(eid), 0, eid)
            if eid in PREFERRED_LEADERS:
                return (1, PREFERRED_LEADERS.index(eid), 0, eid)
            # Higher-resolution editions first so cleanest plate becomes cluster leader
            area = discovered[eid]['width'] * discovered[eid]['height']
            return (2, 0, -area, eid)

        ordered = sorted(fam_eds, key=sort_key)
        pool: List[str] = []

        for ed_id in ordered:
            info = discovered[ed_id]
            existing = manifest['editions'].get(ed_id, {})

            # Already dedicated & complete? Keep in pool!
            if ed_id in BOOTSTRAP_BASES:
                pool.append(ed_id)
                if not existing.get('hasWords'):
                    pending_alignment.append(ed_id)
                continue

            if not force and existing.get('mode') == 'dedicated' and existing.get('hasWords') and existing.get('hasBounds'):
                pool.append(ed_id)
                log.info(f'  [DEDICATED-DONE] {ed_id:26s} (kept in base pool)')
                continue

            best_base, best_m = None, None
            for base_id in pool:
                m = compute_edition_similarity(masks_cache[ed_id], masks_cache[base_id], sample_pages)
                score = m['dice'] + m['yCorr'] + m['lineXCorr']
                if best_m is None or score > (best_m['dice'] + best_m['yCorr'] + best_m['lineXCorr']):
                    best_base, best_m = base_id, m

            if best_base and best_m and is_similar_layout(best_m):
                # Resolve root base (avoid multi-hop chains if base itself inherits)
                root_base = manifest['editions'].get(best_base, {}).get('inheritsFrom', best_base)
                manifest['editions'][ed_id] = {
                    'dialect': info['dialect'],
                    'mode': 'inherits',
                    'inheritsFrom': root_base,
                    'source': 'similarity_check',
                    'pagesFrom': info['pagesFrom'],
                    'pagesTo': info['pagesTo'],
                    'similarity': {
                        'matchedBase': best_base,
                        **best_m,
                        'verdict': 'identical_layout',
                    },
                }
                log.info(
                    f"  [INHERITS]  {ed_id:26s} -> {root_base:24s} "
                    f"(dice={best_m['dice']:.3f}, yc={best_m['yCorr']:.3f}, lxc={best_m['lineXCorr']:.3f}, ysh={best_m['yShift']:.4f})"
                )
            else:
                # Distinct layout: becomes a new cluster leader in pool + queued for alignment
                pool.append(ed_id)
                pending_alignment.append(ed_id)
                manifest['editions'][ed_id] = {
                    'dialect': info['dialect'],
                    'mode': 'pending_alignment',
                    'source': 'similarity_check',
                    'pagesFrom': info['pagesFrom'],
                    'pagesTo': info['pagesTo'],
                    'hasWords': False,
                    'hasBounds': False,
                    'hasGeometry': False,
                    'similarity': {
                        'matchedBase': best_base,
                        **(best_m or {}),
                        'verdict': 'different_layout',
                    },
                }
                log.info(
                    f"  [DEDICATED] {ed_id:26s} (closest={best_base}, "
                    f"dice={best_m['dice']:.3f}, yc={best_m['yCorr']:.3f}, lxc={best_m['lineXCorr']:.3f}) -> QUEUED"
                )

    save_manifest(coords_root, manifest)
    log.info(f'Scan complete: {len(pending_alignment)} edition(s) queued for dedicated alignment: {pending_alignment}')
    return pending_alignment


# ============================================================================
# Phase 3: Auto-Calibration & Full PAW Forced Alignment
# ============================================================================

def auto_calibrate_edition(info: Dict[str, Any], log: logging.Logger) -> EditionConfig:
    """
    Auto-detect edition visual properties on 15 sample standard pages:
      1. Colored Tajweed/Qeraat text words -> include_colored_text
      2. Outer ornamental frame (like warshkf) -> crop_box
      3. Empirical 15-line vertical centers -> line_y_centers
    """
    ed_id = info['id']
    pdir = info['pagesDir']
    fam = info['layoutFamily']
    cal_pages = [10, 25, 48, 80, 120, 165, 210, 255, 300, 345, 390, 430, 470, 495, 510]

    colored_fracs = []
    frame_boxes = []
    line_centers_samples = []
    sample_w, sample_h = info['width'] or 1409, info['height'] or 2189

    for p in cal_pages:
        fpath = os.path.join(pdir, f'{p}.png')
        if not os.path.exists(fpath):
            continue
        im = np.array(Image.open(fpath).convert('RGBA'))
        H, W = im.shape[:2]
        sample_w, sample_h = W, H
        alpha = im[:, :, 3] >= 128
        r, g, b = im[:, :, 0].astype(np.int16), im[:, :, 1].astype(np.int16), im[:, :, 2].astype(np.int16)
        min_rgb = np.minimum(np.minimum(r, g), b)
        max_rgb = np.maximum(np.maximum(r, g), b)

        black = alpha & (max_rgb < 100)
        colored = alpha & (min_rgb < 140) & ((max_rgb - min_rgb) > 45)
        tot_ink = int(black.sum() + colored.sum())
        if tot_ink > 100:
            colored_fracs.append(float(colored.sum()) / tot_ink)

        # Detect outer ornamental frame: solid continuous border bands (strictly >58% full-page density)
        any_ink = alpha & (min_rgb < 200)
        col_d = any_ink.mean(axis=0)
        row_d = any_ink.mean(axis=1)
        left_frame = np.where(col_d[:int(W * 0.24)] > 0.58)[0]
        right_frame = np.where(col_d[int(W * 0.76):] > 0.58)[0]
        top_frame = np.where(row_d[:int(H * 0.14)] > 0.58)[0]
        bot_frame = np.where(row_d[int(H * 0.86):] > 0.58)[0]
        if len(left_frame) >= 3 and len(right_frame) >= 3 and len(top_frame) >= 3 and len(bot_frame) >= 3:
            fx0 = (int(left_frame[-1]) + max(4, int(0.006 * W))) / float(W)
            fx1 = (int(W * 0.76) + int(right_frame[0]) - max(4, int(0.006 * W))) / float(W)
            fy0 = (int(top_frame[-1]) + max(4, int(0.004 * H))) / float(H)
            fy1 = (int(H * 0.86) + int(bot_frame[0]) - max(4, int(0.004 * H))) / float(H)
            if (fx1 - fx0) > 0.55 and (fy1 - fy0) > 0.65:
                frame_boxes.append((fx0, fy0, fx1, fy1))

    include_colored = bool(colored_fracs and float(np.median(colored_fracs)) > 0.025)
    crop_box: Optional[Tuple[float, float, float, float]] = None
    if len(frame_boxes) >= max(3, len(cal_pages) // 3):
        crop_box = (
            round(float(np.median([fb[0] for fb in frame_boxes])), 4),
            round(float(np.median([fb[1] for fb in frame_boxes])), 4),
            round(float(np.median([fb[2] for fb in frame_boxes])), 4),
            round(float(np.median([fb[3] for fb in frame_boxes])), 4),
        )

    # Measure empirical 15-line vertical centers using the calibrated mask & crop box
    for p in cal_pages:
        fpath = os.path.join(pdir, f'{p}.png')
        if not os.path.exists(fpath):
            continue
        im = np.array(Image.open(fpath).convert('RGBA'))
        H, W = im.shape[:2]
        alpha = im[:, :, 3] >= 128
        r, g, b = im[:, :, 0].astype(np.int16), im[:, :, 1].astype(np.int16), im[:, :, 2].astype(np.int16)
        min_rgb = np.minimum(np.minimum(r, g), b)
        max_rgb = np.maximum(np.maximum(r, g), b)
        ink = alpha & (max_rgb < 105)
        if include_colored:
            ink = ink | (alpha & (min_rgb < 120) & ((max_rgb - min_rgb) > 40))
        if crop_box is not None:
            ix0, ix1 = int(crop_box[0] * W), int(crop_box[2] * W)
            iy0, iy1 = int(crop_box[1] * H), int(crop_box[3] * H)
            m = np.zeros((H, W), dtype=bool)
            m[iy0:iy1, ix0:ix1] = True
            ink = ink & m

        row_sum = ink.sum(axis=1).astype(np.float32)
        k = max(5, int(round(11 * (H / 2189.0))) | 1)
        smooth = np.convolve(row_sum, np.ones(k, dtype=np.float32) / k, mode='same')
        min_dist = max(25, int(round(0.038 * H)))
        thresh = max(12.0, float(np.percentile(smooth[smooth > 0], 25)) * 0.4) if (smooth > 0).any() else 12.0
        peaks: List[int] = []
        for y in range(int(0.01 * H), int(0.99 * H)):
            if smooth[y] > thresh and smooth[y] >= smooth[y - 1] and smooth[y] >= smooth[y + 1]:
                if peaks and y - peaks[-1] < min_dist:
                    if smooth[y] > smooth[peaks[-1]]:
                        peaks[-1] = y
                else:
                    peaks.append(y)
        if len(peaks) == 15:
            line_centers_samples.append([y / float(H) for y in peaks])

    line_y_centers: Optional[Tuple[float, ...]] = None
    if len(line_centers_samples) >= 3:
        arr = np.array(line_centers_samples)
        line_y_centers = tuple(round(float(v), 4) for v in np.median(arr, axis=0))

    # Build EditionConfig dynamically
    is_shmrly = (fam == 'shmrly')
    # Check if edition is already defined in EDITIONS
    if ed_id in EDITIONS:
        return EDITIONS[ed_id]

    cfg = EditionConfig(
        edition_id=ed_id,
        name=info['name'],
        pages_dir=pdir,
        pages_from=2 if is_shmrly else 1,
        pages_to=522 if is_shmrly else 604,
        output_dir=os.path.join(EDITIONS_ROOT, 'words', ed_id),
        words_db_path=DEFAULT_QERAAT_DB,
        quran_text_path=DEFAULT_QURAN_TEXT,
        page_col='page_number2' if is_shmrly else 'page_number1',
        line_col='lineno' if is_shmrly else 'lineno2',
        mshfword_col='mshfword',
        x_col='x' if is_shmrly else ('x2' if info['dialect'] == 'oldmadina' else 'x1'),
        y_col='y' if is_shmrly else ('y2' if info['dialect'] == 'oldmadina' else 'y1'),
        w_col='width' if is_shmrly else ('width2' if info['dialect'] == 'oldmadina' else 'width1'),
        use_prior_x=False,
        black_max_rgb=105,
        include_colored_text=include_colored,
        crop_box=crop_box,
        medallion_mode='any_ring',
        sajdah_mode='black_arch',
        rub_mode='black_star',
        rub_template_page=6 if is_shmrly else 11,
        sajdah_template_page=206 if is_shmrly else 176,
        line_y_centers=line_y_centers,
        ornamental_pages=(2, 3) if is_shmrly else (1, 2),
    )
    log.info(
        f'  [CALIBRATED] {ed_id}: {sample_w}x{sample_h}, family={fam}, colored={include_colored}, '
        f'crop_box={crop_box}, 15-line-grid={line_y_centers is not None} ({len(line_centers_samples)}/15 samples)'
    )
    return cfg


def render_qa_overlay(pages_dir: str, pnum: int, tuples: List[List[Any]], out_path: str):
    """Render visual QA PNG showing aligned words (blue), medallions (red), rubs (green), sajdahs (purple)."""
    fpath = os.path.join(pages_dir, f'{pnum}.png')
    if not os.path.exists(fpath):
        return
    im = Image.open(fpath).convert('RGBA')
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    comp = np.array(Image.alpha_composite(bg, im).convert('RGB'))
    H, W = comp.shape[:2]
    bgr = cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)
    for row in tuples:
        _, _, _, wn, x, y_bot, w, h = row
        x0 = int(round(x * W))
        x1 = int(round((x + w) * W))
        y0 = int(round(max(0.0, y_bot - h) * H))
        y1 = int(round(y_bot * H))
        if wn == 999:
            color = (0, 0, 230)
        elif wn == 1001:
            color = (0, 175, 0)
        elif wn == 1000:
            color = (190, 0, 190)
        else:
            color = (220, 110, 0)
        cv2.rectangle(bgr, (x0, y0), (x1, y1), color, max(1, W // 600))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, bgr)


def align_and_export_edition(
    info: Dict[str, Any],
    coords_root: str,
    manifest: Dict[str, Any],
    log: logging.Logger,
    workers: int,
    target_pages: Optional[List[int]] = None,
    qa_samples: int = 3,
    dry_run: bool = False,
):
    """Run auto-calibration + multi-core PAW alignment and save directly into D:/editions/coordinates/<edition>/."""
    ed_id = info['id']
    t0 = time.time()
    log.info(f'--- Aligning dedicated edition: {ed_id} ({info["name"]}) ---')
    cfg = auto_calibrate_edition(info, log)

    quran_text = load_quran_text(cfg.quran_text_path)
    conn = sqlite3.connect(cfg.words_db_path)
    templates = build_marker_templates(cfg, conn)

    pages = target_pages if target_pages else list(range(cfg.pages_from, cfg.pages_to + 1))
    c = conn.cursor()
    mshf_sel = cfg.mshfword_col or 'NULL'
    line_sel = cfg.line_col or 'NULL'
    x_sel = cfg.x_col or 'NULL'
    y_sel = cfg.y_col or 'NULL'
    w_sel = cfg.w_col or 'NULL'

    aya_index_map: Dict[Tuple[int, int], int] = {
        (s, a): aidx
        for s, a, aidx in c.execute('SELECT DISTINCT surah, ayah, aya_index FROM wordsall')
    }

    # For Madina (page_number1), wordsno IN (999, 1000, 1001) have page_number1=NULL in Wordsall;
    # map them to their anchor word's (wordindex) page_number1 & lineno2 so medallions/rubs/sajdahs align cleanly!
    extra_markers_by_page: Dict[int, List[Tuple]] = {}
    if cfg.page_col == 'page_number1':
        wi_to_p1 = {
            wi: (p1, ln2)
            for wi, p1, ln2 in c.execute(
                'SELECT wordindex, page_number1, lineno2 FROM wordsall WHERE wordsno < 999 AND page_number1 IS NOT NULL'
            )
        }
        marker_rows = c.execute(
            f'SELECT wordindex, surah, ayah, wordsno, aya_index, word, rawword, '
            f'{mshf_sel}, {line_sel}, COALESCE({x_sel}, x2), COALESCE({y_sel}, y2), COALESCE({w_sel}, width2) '
            f'FROM wordsall WHERE wordsno IN (999, 1000, 1001) ORDER BY wordindex, wordsno'
        ).fetchall()
        for mr in marker_rows:
            wi = mr[0]
            anchor = wi_to_p1.get(wi)
            if anchor is None:
                continue
            p1, ln2 = anchor
            # Use anchor's lineno2 if marker's line_sel is None
            ln_val = mr[8] if mr[8] is not None else ln2
            mr_fixed = mr[:8] + (ln_val,) + mr[9:]
            extra_markers_by_page.setdefault(int(p1), []).append(mr_fixed)

    tasks = []
    for p in pages:
        rows = c.execute(
            f'SELECT wordindex, surah, ayah, wordsno, aya_index, word, rawword, '
            f'{mshf_sel}, {line_sel}, {x_sel}, {y_sel}, {w_sel} '
            f'FROM wordsall WHERE {cfg.page_col}=? ORDER BY wordindex, wordsno',
            (p,),
        ).fetchall()
        if p in extra_markers_by_page:
            rows = sorted(list(rows) + extra_markers_by_page[p], key=lambda r: (r[0], r[3]))
        if rows:
            tasks.append((p, rows))
    conn.close()

    log.info(f'  Running PAW forced alignment on {len(tasks)} pages ({workers} workers)...')
    results = []
    if workers <= 1 or len(tasks) <= 4:
        _init_worker(cfg, quran_text, templates)
        for t in tasks:
            results.append(_run_page_worker(t))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(cfg, quran_text, templates),
        ) as ex:
            futs = [ex.submit(_run_page_worker, t) for t in tasks]
            done = 0
            for fut in as_completed(futs):
                results.append(fut.result())
                done += 1
                if done % 100 == 0 or done == len(tasks):
                    log.info(f'    {ed_id}: {done}/{len(tasks)} pages ({time.time() - t0:.1f}s)')

    results.sort(key=lambda r: r['page'])

    # Convert to compact tuples [id, s, a, n, x, y_bot, w, h]
    by_page_tuples: Dict[int, List[List[Any]]] = {}
    tot_med_exp = tot_med_mat = tot_rub_exp = tot_rub_mat = tot_saj_exp = tot_saj_mat = 0
    dp_costs = []
    flagged_pages = []
    for r in results:
        p = r['page']
        qa = r['qa']
        tot_med_exp += qa['meds_expected']
        tot_med_mat += qa['meds_matched']
        tot_rub_exp += qa['rubs_expected']
        tot_rub_mat += qa['rubs_matched']
        tot_saj_exp += qa['sajdahs_expected']
        tot_saj_mat += qa['sajdahs_matched']
        dp_costs.append(qa['mean_dp_cost'])
        if qa['meds_matched'] < qa['meds_expected'] or qa['mean_dp_cost'] > 2.2:
            flagged_pages.append({'page': p, 'meds': f"{qa['meds_matched']}/{qa['meds_expected']}", 'dp': qa['mean_dp_cost']})

        by_page_tuples[p] = [
            [
                int(it['id']), int(it['s']), int(it['a']), int(it['n']),
                round(float(it['x']), 4), round(float(it['y_bot']), 4),
                round(float(it['w']), 4), round(float(it['h']), 4),
            ]
            for it in r['items']
        ]

    mean_dp = round(float(np.mean(dp_costs)) if dp_costs else 0.0, 3)
    qa_summary = {
        'medallions': f'{tot_med_mat}/{tot_med_exp}',
        'rubs': f'{tot_rub_mat}/{tot_rub_exp}',
        'sajdahs': f'{tot_saj_mat}/{tot_saj_exp}',
        'meanDpCost': mean_dp,
        'flaggedPagesCount': len(flagged_pages),
    }
    log.info(
        f'  [QA] {ed_id}: meds={qa_summary["medallions"]}, rubs={qa_summary["rubs"]}, '
        f'sajdahs={qa_summary["sajdahs"]}, meanDP={mean_dp}, flagged={len(flagged_pages)} ({time.time() - t0:.1f}s)'
    )

    # Render QA sample overlays if requested
    if qa_samples > 0 and by_page_tuples:
        avail = sorted(by_page_tuples.keys())
        picks = [avail[min(len(avail) - 1, i)] for i in np.linspace(min(3, len(avail) - 1), len(avail) - 1, min(qa_samples, len(avail)), dtype=int)]
        qa_dir = os.path.join(coords_root, '_qa', ed_id)
        for qp in sorted(set(picks)):
            render_qa_overlay(cfg.pages_dir, qp, by_page_tuples[qp], os.path.join(qa_dir, f'p{qp}.png'))
        log.info(f'  [QA-IMG] Saved {len(set(picks))} overlay(s) to {qa_dir}')

    if dry_run or target_pages:
        log.info(f'  [DRY-RUN/PARTIAL] Skipping manifest & full export write for {ed_id}.')
        return

    # Save full edition outputs into D:/editions/coordinates/<edition>/
    ed_dir = os.path.join(coords_root, ed_id)
    os.makedirs(ed_dir, exist_ok=True)
    write_compact_words(ed_dir, by_page_tuples)

    bounds_path = os.path.join(ed_dir, 'bounds.json')
    # Preserve existing verified bounds (e.g., libya) if already bootstrapped
    keep_existing_bounds = (ed_id == 'libya' and os.path.exists(bounds_path))
    if not keep_existing_bounds:
        bounds = build_bounds_from_word_tuples(by_page_tuples, aya_index_map, info['layoutFamily'])
        with open(bounds_path, 'w', encoding='utf-8') as f:
            json.dump(bounds, f, ensure_ascii=False, separators=(',', ':'))

    geo_path = os.path.join(ed_dir, 'geometry.json')
    if not (ed_id in KNOWN_GEOMETRY and os.path.exists(geo_path)):
        geo = derive_geometry_from_tuples(by_page_tuples, info['layoutFamily'], cfg.crop_box)
        with open(geo_path, 'w', encoding='utf-8') as f:
            json.dump(geo, f, indent=2)
            f.write('\n')

    meta = {
        'edition': ed_id,
        'name': info['name'],
        'dialect': info['dialect'],
        'source': 'auto_aligned',
        'pagesFrom': cfg.pages_from,
        'pagesTo': cfg.pages_to,
        'hasWords': True,
        'hasBounds': True,
        'totalWordTokens': sum(len(v) for v in by_page_tuples.values()),
        'calibration': {
            'includeColoredText': cfg.include_colored_text,
            'cropBox': cfg.crop_box,
            'lineYCenters': list(cfg.line_y_centers) if cfg.line_y_centers else None,
        },
        'qaSummary': qa_summary,
        'flaggedPagesSample': flagged_pages[:30],
        'alignedAt': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    with open(os.path.join(ed_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write('\n')

    prev = manifest['editions'].get(ed_id, {})
    manifest['editions'][ed_id] = {
        'dialect': info['dialect'],
        'mode': 'dedicated',
        'source': 'auto_aligned',
        'pagesFrom': cfg.pages_from,
        'pagesTo': cfg.pages_to,
        'hasWords': True,
        'hasBounds': True,
        'hasGeometry': True,
        'path': ed_id,
        'similarity': prev.get('similarity'),
        'qa': qa_summary,
    }
    save_manifest(coords_root, manifest)
    log.info(f'  [SAVED] {ed_dir} + manifest.json updated!')


def main():
    parser = argparse.ArgumentParser(description='Batch Quran coordinates & inheritance builder for D:/editions/coordinates/')
    parser.add_argument('--coords-root', default=COORDS_ROOT, help='Output coordinates root directory')
    parser.add_argument('--bootstrap', action='store_true', help='Run Phase 1 (export existing verified bases)')
    parser.add_argument('--scan-only', action='store_true', help='Stop after Phase 2 similarity & inheritance scan')
    parser.add_argument('--editions', default='', help='Comma-separated edition IDs to align specifically')
    parser.add_argument('--pages', default='', help='Comma-separated page numbers (partial test mode, skips manifest save)')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument('--random-sample', action='store_true', help='Use random stratified pages for similarity check')
    parser.add_argument('--seed', type=int, default=None, help='Optional RNG seed for --random-sample')
    parser.add_argument('--qa-samples', type=int, default=3, help='Number of QA overlay PNGs to render per aligned edition')
    parser.add_argument('--force', action='store_true', help='Force re-bootstrap / re-scan / re-align existing editions')
    parser.add_argument('--dry-run', action='store_true', help='Run alignment without writing final coordinates or manifest')
    args = parser.parse_args()

    log = setup_logger(args.coords_root)
    t_start = time.time()
    wathkro_meta = load_wathkro_dialect_map()
    discovered = discover_editions(EDITIONS_ROOT, wathkro_meta)
    manifest = load_manifest(args.coords_root)

    log.info(f'Discovered {len(discovered)} editions in {EDITIONS_ROOT}')

    # Always ensure bootstrap bases exist (or when --bootstrap is requested)
    if args.bootstrap or not any(b in manifest['editions'] for b in ('madina', 'shmrly', 'shmrlyut')):
        bootstrap_existing_editions(args.coords_root, discovered, manifest, log, force=args.force)

    if args.editions.strip():
        target_eds = [e.strip() for e in args.editions.split(',') if e.strip()]
        target_pages = [int(p.strip()) for p in args.pages.split(',') if p.strip()] if args.pages.strip() else None
        for ed_id in target_eds:
            if ed_id not in discovered:
                log.error(f'Edition not found in {EDITIONS_ROOT}: {ed_id}')
                continue
            align_and_export_edition(
                discovered[ed_id], args.coords_root, manifest, log,
                workers=args.workers, target_pages=target_pages,
                qa_samples=args.qa_samples, dry_run=args.dry_run,
            )
        log.info(f'Batch finished in {time.time() - t_start:.1f}s.')
        return

    sample_pages = pick_sample_pages(args.random_sample, args.seed)
    queue = scan_and_classify_editions(args.coords_root, discovered, manifest, log, sample_pages, force=args.force)

    if args.scan_only:
        log.info(f'Scan-only finished in {time.time() - t_start:.1f}s. Manifest saved to {os.path.join(args.coords_root, "manifest.json")}')
        return

    log.info(f'=== Phase 3: Running dedicated alignment for {len(queue)} edition(s) ===')
    for idx, ed_id in enumerate(queue, 1):
        log.info(f'[{idx}/{len(queue)}] Starting {ed_id}...')
        try:
            align_and_export_edition(
                discovered[ed_id], args.coords_root, manifest, log,
                workers=args.workers, qa_samples=args.qa_samples, dry_run=args.dry_run,
            )
        except Exception as exc:
            log.exception(f'Failed aligning {ed_id}: {exc}')

    log.info(f'=== All batch tasks completed in {time.time() - t_start:.1f}s ===')


if __name__ == '__main__':
    main()

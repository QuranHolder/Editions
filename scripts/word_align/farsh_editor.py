"""
Local Visual Farsh Editor — Direct SQLite (farsh.db) <-> Books JSON editor.

Features:
  - Direct read/write on D:/Qeraat/QuranData/farsh.db (table: shmrlyut, shmrly, madina)
  - Automatic session safety backup of farsh.db before first modification
  - Three editing modes:
      1. ALL_CLUSTERED: groups identical/overlapping marks across all Qarees into one
         handle (with xN badge) so a single drag fixes all shared Qarees at once.
      2. Multi-Qaree (e.g. Warsh Shatibiyyah + Warsh Asbahani): filters to the chosen
         Qarees, clusters shared spots with clear code badges (A+W vs A vs W), and
         optionally syncs peers across remaining Qarees.
      3. Single Qaree (with optional "Sync Peers" toggle to propagate dx/dy/dw to peers).
  - Optional side-by-side Shamrly original reference pane (image + original shmrly Farsh)
  - Optional Wordsall word-box overlay + one-key "Snap to Word" (W underline / Shift+W overline)
  - Drag to move, edge handles to resize width, Arrow keys nudge, Ctrl+Z / Ctrl+Y undo/redo,
    add/duplicate/delete marks, per-page review checklist, and one-click JSON export to D:/books/farsh/.

Usage:
  cd D:\\editions\\scripts
  python -m word_align.farsh_editor --edition shmrlyut --port 8765
"""
import argparse
import datetime
import json
import mimetypes
import os
import shutil
import sqlite3
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

if __package__ is None or __package__ == '':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from word_align.config import DEFAULT_QERAAT_DB, EDITIONS, EditionConfig

DEFAULT_FARSH_DB = r'D:\Qeraat\QuranData\farsh.db'
DEFAULT_BOOKS_FARSH_DIR = r'D:\books\farsh'
DEFAULT_SHMRLY_PAGES_DIR = r'D:\editions\shmrly\assets\edition\pages'

QAREE_LIST = [
    {'code': 'ALL', 'name': 'جميع القراء (مجمّعة بدون تكرار)'},
    {'code': 'T', 'name': 'تيسير العشر (T)'},
    {'code': 'Q', 'name': 'وقف المصاحف (Q)'},
    {'code': 'K', 'name': 'قالون (K)'},
    {'code': 'A', 'name': 'ورش الشاطبية (A)'},
    {'code': 'W', 'name': 'ورش الأصبهاني (W)'},
    {'code': 'R', 'name': 'ورش قصر البدل (R)'},
    {'code': 'B', 'name': 'ابن كثير (B)'},
    {'code': 'C', 'name': 'أبو عمرو (C)'},
    {'code': 'D', 'name': 'دوري أبي عمرو (D)'},
    {'code': 'G', 'name': 'السوسي (G)'},
    {'code': 'I', 'name': 'ابن عامر (I)'},
    {'code': 'H', 'name': 'هشام (H)'},
    {'code': 'Z', 'name': 'ابن ذكوان (Z)'},
    {'code': 'S', 'name': 'شعبة (S)'},
    {'code': 'M', 'name': 'حمزة (M)'},
    {'code': 'E', 'name': 'الكسائي (E)'},
    {'code': 'J', 'name': 'أبو جعفر (J)'},
    {'code': 'Y', 'name': 'يعقوب (Y)'},
    {'code': 'F', 'name': 'خلف العاشر (F)'},
    {'code': 'U', 'name': 'أصحاب الصلة (U)'},
    {'code': 'L', 'name': 'أصحاب التوسط (L)'},
    {'code': 'O', 'name': 'عاصم وابن عامر (O)'},
    {'code': 'P', 'name': 'البصريان (P)'},
    {'code': 'X', 'name': 'الكسائي وخلف (X)'},
]


class EditorState:
    def __init__(
        self,
        cfg: EditionConfig,
        farsh_db: str,
        table_name: str,
        ref_table: str,
        ref_pages_dir: str,
        books_farsh_dir: str,
        words_db: str,
        exclude_qarees: Tuple[str, ...] = ('T',),
    ):
        if not table_name.isidentifier() or not ref_table.isidentifier():
            raise ValueError('Invalid SQLite table name')
        self.cfg = cfg
        self.farsh_db = farsh_db
        self.table_name = table_name
        self.ref_table = ref_table
        self.ref_pages_dir = ref_pages_dir
        self.books_farsh_dir = books_farsh_dir
        self.words_db = words_db
        self.exclude_qarees = tuple(exclude_qarees)
        self.db_lock = threading.Lock()
        self.backup_created_path: Optional[str] = None
        self.progress_path = os.path.join(
            os.path.dirname(farsh_db),
            f'farsh_editor_progress_{table_name}.json',
        )
        self.progress = self._load_progress()

    def _load_progress(self) -> Dict[str, Any]:
        if os.path.exists(self.progress_path):
            try:
                with open(self.progress_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    data.setdefault('reviewed', [])
                    data.setdefault('lastPage', self.cfg.pages_from)
                    data.setdefault('lastQaree', 'ALL')
                    return data
            except Exception:
                pass
        return {'reviewed': [], 'lastPage': self.cfg.pages_from, 'lastQaree': 'ALL'}

    def _save_progress(self):
        tmp = self.progress_path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.progress, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.progress_path)

    def ensure_backup(self, force: bool = False) -> str:
        if self.backup_created_path and not force:
            return self.backup_created_path
        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        bak = f'{self.farsh_db}.bak_editor_{ts}'
        shutil.copy2(self.farsh_db, bak)
        self.backup_created_path = bak
        return bak

    def _open_farsh(self) -> sqlite3.Connection:
        return sqlite3.connect(self.farsh_db, timeout=15.0)

    def _exclude_sql(self, prefix: str = 'WHERE') -> Tuple[str, Tuple[str, ...]]:
        if not self.exclude_qarees:
            return '', ()
        ph = ','.join('?' for _ in self.exclude_qarees)
        return f' {prefix} qaree NOT IN ({ph})', self.exclude_qarees

    def get_meta(self) -> Dict[str, Any]:
        excl_where, excl_params = self._exclude_sql('WHERE')
        with self.db_lock:
            conn = self._open_farsh()
            try:
                total_rows = conn.execute(
                    f'SELECT COUNT(*) FROM "{self.table_name}"{excl_where}',
                    excl_params,
                ).fetchone()[0]
                page_counts = dict(
                    conn.execute(
                        f'SELECT page_number, COUNT(*) FROM "{self.table_name}"{excl_where} GROUP BY page_number',
                        excl_params,
                    ).fetchall()
                )
            finally:
                conn.close()
        excl_set = set(self.exclude_qarees)
        visible_qarees = [q for q in QAREE_LIST if q['code'] not in excl_set]
        valid_codes = {q['code'] for q in visible_qarees if q['code'] != 'ALL'}
        last_q = str(self.progress.get('lastQaree', 'ALL') or 'ALL').strip()
        if last_q != 'ALL':
            codes = [c.strip() for c in last_q.split(',') if c.strip() in valid_codes]
            # Preserve order while deduplicating
            seen = set()
            dedup = []
            for c in codes:
                if c not in seen:
                    seen.add(c)
                    dedup.append(c)
            last_q = ','.join(dedup) if dedup else 'ALL'
        return {
            'edition': self.cfg.edition_id,
            'editionName': self.cfg.name,
            'table': self.table_name,
            'refTable': self.ref_table,
            'pagesFrom': self.cfg.pages_from,
            'pagesTo': self.cfg.pages_to,
            'totalRows': total_rows,
            'qarees': visible_qarees,
            'reviewed': sorted(set(self.progress.get('reviewed', []))),
            'lastPage': self.progress.get('lastPage', self.cfg.pages_from),
            'lastQaree': last_q,
            'backupPath': self.backup_created_path,
            'hasRef': os.path.isdir(self.ref_pages_dir),
            'pageCounts': page_counts,
        }

    def get_page_data(self, page_num: int) -> Dict[str, Any]:
        excl_and, excl_params = self._exclude_sql('AND')
        with self.db_lock:
            conn = self._open_farsh()
            try:
                rows = conn.execute(
                    f'SELECT rowid, qaree, color, x, y, width, style, circle '
                    f'FROM "{self.table_name}" WHERE page_number=?{excl_and} ORDER BY rowid',
                    (page_num, *excl_params),
                ).fetchall()
                ref_rows = []
                try:
                    ref_rows = conn.execute(
                        f'SELECT rowid, qaree, color, x, y, width, style, circle '
                        f'FROM "{self.ref_table}" WHERE page_number=?{excl_and} ORDER BY rowid',
                        (page_num, *excl_params),
                    ).fetchall()
                except sqlite3.OperationalError:
                    ref_rows = []
            finally:
                conn.close()

        items = [
            {
                'id': r[0],
                'q': r[1],
                'c': r[2],
                'x': round(float(r[3]), 5),
                'y': round(float(r[4]), 5),
                'w': round(float(r[5]), 5),
                's': r[6] or '',
                'circ': r[7] or '',
            }
            for r in rows
        ]
        ref_items = [
            {
                'id': r[0],
                'q': r[1],
                'c': r[2],
                'x': round(float(r[3]), 5),
                'y': round(float(r[4]), 5),
                'w': round(float(r[5]), 5),
                's': r[6] or '',
                'circ': r[7] or '',
            }
            for r in ref_rows
        ]
        words = self._load_words_for_page(page_num)
        return {
            'page': page_num,
            'items': items,
            'refItems': ref_items,
            'words': words,
            'reviewed': page_num in self.progress.get('reviewed', []),
        }

    def _load_words_for_page(self, page_num: int) -> List[Dict[str, Any]]:
        if not os.path.exists(self.words_db):
            return []
        prefix = self.cfg.db_col_prefix
        if not prefix:
            return []
        col_x, col_y, col_w, col_h = f'x_{prefix}', f'y_{prefix}', f'w_{prefix}', f'h_{prefix}'
        conn = sqlite3.connect(self.words_db, timeout=10.0)
        try:
            rows = conn.execute(
                f'SELECT wordindex, surah, ayah, wordsno, {col_x}, {col_y}, {col_w}, {col_h} '
                f'FROM wordsall WHERE {self.cfg.page_col}=? AND {col_x} IS NOT NULL '
                f'ORDER BY wordindex, wordsno',
                (page_num,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()
        out = []
        for wi, s, a, wn, x, y_bot, w, h in rows:
            y_top = max(0.0, float(y_bot) - float(h))
            out.append({
                'wi': wi,
                's': s,
                'a': a,
                'wn': wn,
                'x': round(float(x), 5),
                'yTop': round(y_top, 5),
                'yBot': round(float(y_bot), 5),
                'w': round(float(w), 5),
                'h': round(float(h), 5),
            })
        return out

    def apply_mutations(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        page_num = int(payload['page'])
        updates = payload.get('updates') or []
        deletes = payload.get('deletes') or []
        inserts = payload.get('inserts') or []

        with self.db_lock:
            bak = self.ensure_backup(force=False)
            conn = self._open_farsh()
            inserted_ids: List[int] = []
            try:
                cur = conn.cursor()
                for u in updates:
                    cur.execute(
                        f'UPDATE "{self.table_name}" '
                        f'SET color=?, x=?, y=?, width=?, style=?, circle=? '
                        f'WHERE rowid=? AND page_number=?',
                        (
                            str(u['c']),
                            round(float(u['x']), 5),
                            round(float(u['y']), 5),
                            round(float(u['w']), 5),
                            str(u.get('s') or ''),
                            str(u.get('circ') or ''),
                            int(u['id']),
                            page_num,
                        ),
                    )
                for del_id in deletes:
                    cur.execute(
                        f'DELETE FROM "{self.table_name}" WHERE rowid=? AND page_number=?',
                        (int(del_id), page_num),
                    )
                for ins in inserts:
                    if ins.get('id') is not None:
                        cur.execute(
                            f'INSERT OR REPLACE INTO "{self.table_name}" '
                            f'(rowid, qaree, page_number, color, x, y, width, style, circle) '
                            f'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                            (
                                int(ins['id']),
                                str(ins['q']),
                                page_num,
                                str(ins['c']),
                                round(float(ins['x']), 5),
                                round(float(ins['y']), 5),
                                round(float(ins['w']), 5),
                                str(ins.get('s') or 'S'),
                                str(ins.get('circ') or ''),
                            ),
                        )
                        inserted_ids.append(int(ins['id']))
                    else:
                        cur.execute(
                            f'INSERT INTO "{self.table_name}" '
                            f'(qaree, page_number, color, x, y, width, style, circle) '
                            f'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                            (
                                str(ins['q']),
                                page_num,
                                str(ins['c']),
                                round(float(ins['x']), 5),
                                round(float(ins['y']), 5),
                                round(float(ins['w']), 5),
                                str(ins.get('s') or 'S'),
                                str(ins.get('circ') or ''),
                            ),
                        )
                        inserted_ids.append(int(cur.lastrowid))
                conn.commit()
            finally:
                conn.close()

        return {
            'ok': True,
            'updated': len(updates),
            'deleted': len(deletes),
            'insertedIds': inserted_ids,
            'backupPath': bak,
        }

    def export_json(self, page_num: Optional[int] = None) -> Dict[str, Any]:
        out_table_dir = os.path.join(self.books_farsh_dir, self.table_name)
        os.makedirs(out_table_dir, exist_ok=True)
        with self.db_lock:
            conn = self._open_farsh()
            try:
                if page_num is not None:
                    rows = conn.execute(
                        f'SELECT qaree, color, x, y, width, style, circle '
                        f'FROM "{self.table_name}" WHERE page_number=? ORDER BY qaree, rowid',
                        (page_num,),
                    ).fetchall()
                    items = []
                    for q, c, x, y, w, s, circ in rows:
                        obj: Dict[str, Any] = {
                            'q': q,
                            'c': c,
                            'x': round(float(x), 5),
                            'y': round(float(y), 5),
                            'w': round(float(w), 5),
                        }
                        if s:
                            obj['s'] = s
                        if circ:
                            obj['circ'] = circ
                        items.append(obj)
                    fpath = os.path.join(out_table_dir, f'{page_num}.json')
                    with open(fpath, 'w', encoding='utf-8') as f:
                        json.dump(items, f, separators=(',', ':'), ensure_ascii=False)
                    self._update_version_json(conn)
                    return {'ok': True, 'mode': 'page', 'page': page_num, 'count': len(items), 'path': fpath}
                else:
                    rows = conn.execute(
                        f'SELECT page_number, qaree, color, x, y, width, style, circle '
                        f'FROM "{self.table_name}" ORDER BY page_number, qaree, rowid'
                    ).fetchall()
                    by_page: Dict[int, List[Dict[str, Any]]] = {}
                    for p, q, c, x, y, w, s, circ in rows:
                        obj = {
                            'q': q,
                            'c': c,
                            'x': round(float(x), 5),
                            'y': round(float(y), 5),
                            'w': round(float(w), 5),
                        }
                        if s:
                            obj['s'] = s
                        if circ:
                            obj['circ'] = circ
                        by_page.setdefault(int(p), []).append(obj)
                    max_p = 604 if self.table_name == 'madina' else 522
                    for p in range(1, max_p + 1):
                        fpath = os.path.join(out_table_dir, f'{p}.json')
                        with open(fpath, 'w', encoding='utf-8') as f:
                            json.dump(by_page.get(p, []), f, separators=(',', ':'), ensure_ascii=False)
                    self._update_version_json(conn)
                    return {'ok': True, 'mode': 'all', 'pages': max_p, 'totalRows': len(rows), 'dir': out_table_dir}
            finally:
                conn.close()

    def _update_version_json(self, conn: sqlite3.Connection):
        existing = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        known = {'madina': 604, 'shmrly': 522, 'shmrlyut': 522}
        tables_meta = {k: v for k, v in known.items() if k in existing}
        if self.table_name not in tables_meta:
            tables_meta[self.table_name] = self.cfg.pages_to
        vpath = os.path.join(self.books_farsh_dir, 'version.json')
        with open(vpath, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'version': int(time.time()),
                    'updatedAt': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'tables': tables_meta,
                },
                f,
                indent=2,
            )
            f.write('\n')

    def update_review(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.db_lock:
            reviewed = set(self.progress.get('reviewed', []))
            if 'page' in payload and 'reviewed' in payload:
                p = int(payload['page'])
                if payload['reviewed']:
                    reviewed.add(p)
                else:
                    reviewed.discard(p)
            if 'lastPage' in payload:
                self.progress['lastPage'] = int(payload['lastPage'])
            if 'lastQaree' in payload:
                self.progress['lastQaree'] = str(payload['lastQaree'])
            self.progress['reviewed'] = sorted(reviewed)
            self._save_progress()
        return {'ok': True, 'reviewed': self.progress['reviewed']}

    def resolve_image_path(self, kind: str, page_num: int) -> Optional[str]:
        base = self.cfg.pages_dir if kind == 'main' else self.ref_pages_dir
        for ext in ('.png', '.jpg', '.jpeg', '.webp'):
            cand = os.path.join(base, f'{page_num}{ext}')
            if os.path.exists(cand):
                return cand
        return None


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>محرر خطوط الفرش — واذكروا</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #273549;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #10b981;
    --accent2: #3b82f6;
    --danger: #ef4444;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: 'Segoe UI', Tahoma, Arial, sans-serif; font-size: 13px;
  }
  body { display: flex; flex-direction: column; }

  /* Top toolbar */
  header {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    padding: 8px 12px; background: var(--panel); border-bottom: 1px solid var(--border);
    z-index: 20;
  }
  .brand {
    font-weight: 700; font-size: 14px; color: var(--accent);
    padding-left: 8px; border-left: 1px solid var(--border);
    white-space: nowrap;
  }
  .group {
    display: flex; align-items: center; gap: 5px;
    padding-left: 8px; border-left: 1px solid var(--border);
  }
  .group:last-child { border-left: none; }

  button, select, input[type="number"], input[type="text"] {
    background: var(--panel2); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 9px; font-size: 12.5px; font-family: inherit;
  }
  button { cursor: pointer; transition: background 0.12s, border-color 0.12s; white-space: nowrap; }
  button:hover { background: #334155; border-color: #475569; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: var(--accent); color: #052e16; border-color: var(--accent); font-weight: 600; }
  button.primary:hover { background: #34d399; }
  button.blue { background: var(--accent2); color: #fff; border-color: var(--accent2); font-weight: 600; }
  button.blue:hover { background: #60a5fa; }
  button.danger { background: rgba(239,68,68,0.18); color: #fca5a5; border-color: rgba(239,68,68,0.5); }
  button.danger:hover { background: rgba(239,68,68,0.32); }
  button.active { background: #0d9488; color: #fff; border-color: #14b8a6; }

  input[type="number"] { width: 66px; text-align: center; }
  select { max-width: 230px; }
  label.chk {
    display: inline-flex; align-items: center; gap: 4px; cursor: pointer;
    padding: 4px 7px; border-radius: 6px; background: rgba(255,255,255,0.04);
    border: 1px solid transparent; user-select: none; white-space: nowrap;
  }
  label.chk:hover { border-color: var(--border); }
  label.chk input { accent-color: var(--accent); }

  /* Multi-Qaree dropdown picker */
  .qaree-picker { position: relative; }
  .qaree-trigger {
    display: inline-flex; align-items: center; gap: 7px;
    max-width: 280px; text-align: right;
  }
  .qaree-trigger.multi-active {
    border-color: var(--accent);
    background: rgba(16,185,129,0.14);
    color: #d1fae5;
  }
  .qaree-trigger span:first-child {
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .qaree-popover {
    display: none; position: absolute; top: calc(100% + 6px); right: 0;
    width: 440px; max-width: calc(100vw - 24px);
    background: var(--panel); border: 1px solid #475569;
    border-radius: 10px; box-shadow: 0 16px 40px rgba(0,0,0,0.6);
    padding: 10px; z-index: 100;
  }
  .qaree-popover.open { display: block; }
  .qaree-pop-head {
    display: flex; align-items: center; gap: 6px; margin-bottom: 8px;
    padding-bottom: 8px; border-bottom: 1px solid var(--border);
  }
  .qaree-pop-hint {
    margin-right: auto; font-size: 11px; color: var(--muted);
  }
  .qaree-presets {
    display: flex; flex-wrap: wrap; align-items: center; gap: 5px;
    margin-bottom: 8px; padding-bottom: 8px; border-bottom: 1px solid var(--border);
  }
  .preset-btn {
    padding: 3px 7px; font-size: 11px; border-radius: 999px;
    background: rgba(59,130,246,0.14); color: #93c5fd;
    border: 1px solid rgba(59,130,246,0.35);
  }
  .preset-btn:hover { background: rgba(59,130,246,0.28); color: #fff; }
  .qaree-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 4px 8px;
    max-height: 360px; overflow-y: auto;
  }
  .qaree-opt {
    display: flex; align-items: center; gap: 6px;
    padding: 4px 6px; border-radius: 6px;
    background: rgba(255,255,255,0.03); border: 1px solid transparent;
    cursor: pointer; user-select: none; font-size: 12px;
  }
  .qaree-opt:hover { background: rgba(255,255,255,0.07); border-color: var(--border); }
  .qaree-opt.checked {
    background: rgba(16,185,129,0.14); border-color: rgba(16,185,129,0.45);
    color: #ecfdf5;
  }
  .qaree-opt input { accent-color: var(--accent); margin: 0; cursor: pointer; }
  .qaree-opt-name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .qaree-opt-cnt {
    font-size: 10.5px; padding: 1px 5px; border-radius: 999px;
    background: rgba(148,163,184,0.16); color: #cbd5e1;
    min-width: 22px; text-align: center;
  }
  .qaree-opt-cnt.zero { opacity: 0.4; }
  .qaree-only-btn {
    font-size: 10px; padding: 1px 5px; border-radius: 4px;
    background: transparent; color: var(--muted); border: 1px solid transparent;
    opacity: 0; transition: opacity 0.1s;
  }
  .qaree-opt:hover .qaree-only-btn { opacity: 1; }
  .qaree-only-btn:hover { background: var(--panel2); color: #fff; border-color: var(--border); }
  .pill.peer-ext {
    background: rgba(148,163,184,0.15); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.35);
  }

  /* Main layout */
  .main {
    flex: 1; display: flex; min-height: 0; overflow: hidden;
  }
  .workspace {
    flex: 1; display: flex; gap: 10px; padding: 10px;
    overflow: auto; justify-content: center; align-items: flex-start;
    background: #0b1120;
  }
  .stage-wrap {
    display: flex; flex-direction: column; align-items: center; gap: 6px;
  }
  .stage-caption {
    font-size: 12px; color: var(--muted); display: flex; gap: 10px; align-items: center;
  }
  .page-frame {
    position: relative; background: #ffffff;
    box-shadow: 0 12px 35px rgba(0,0,0,0.55);
    border-radius: 4px; overflow: hidden; user-select: none;
    transform-origin: top center;
  }
  .page-frame.paper { background: #fdfaf3; }
  .page-frame img {
    display: block; width: 100%; height: auto; pointer-events: none; user-select: none;
  }
  .page-frame svg {
    position: absolute; inset: 0; width: 100%; height: 100%;
    overflow: visible;
  }
  .ref-wrap { display: none; }
  .ref-wrap.visible { display: flex; }

  /* Sidebar inspector */
  aside {
    width: 315px; flex-shrink: 0; background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex; flex-direction: column; overflow: hidden;
  }
  .aside-scroll {
    flex: 1; overflow-y: auto; padding: 10px 12px; display: flex; flex-direction: column; gap: 10px;
  }
  .card {
    background: var(--panel2); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 10px;
  }
  .card h3 {
    margin: 0 0 8px 0; font-size: 12.5px; color: #e2e8f0;
    display: flex; justify-content: space-between; align-items: center;
  }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
  .field { display: flex; flex-direction: column; gap: 3px; }
  .field span { font-size: 11px; color: var(--muted); }
  .field input, .field select { width: 100%; padding: 4px 6px; font-size: 12px; }

  .peer-list {
    display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px;
  }
  .pill {
    font-size: 11px; padding: 2px 7px; border-radius: 999px;
    background: rgba(16,185,129,0.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.35);
  }
  .pill.warn {
    background: rgba(245,158,11,0.16); color: #fcd34d; border-color: rgba(245,158,11,0.35);
  }
  .hint-list {
    margin: 0; padding: 0 14px 0 0; font-size: 11.5px; color: var(--muted); line-height: 1.7;
  }
  .hint-list kbd {
    background: #0f172a; border: 1px solid #475569; border-radius: 4px;
    padding: 0 4px; font-size: 10.5px; color: #e2e8f0; font-family: monospace;
  }

  /* Status bar */
  footer {
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    padding: 5px 12px; background: #0b1220; border-top: 1px solid var(--border);
    font-size: 11.5px; color: var(--muted);
  }
  #statusMsg { color: #6ee7b7; font-weight: 500; }
  #statusMsg.err { color: #fca5a5; }
  #statusMsg.saving { color: #fcd34d; }

  /* SVG interactive elements */
  .farsh-hit { cursor: move; }
  .farsh-handle { cursor: ew-resize; }
  .farsh-selected-box { pointer-events: none; }
  .cluster-badge {
    pointer-events: none; font-size: 10px; font-weight: 700;
    font-family: sans-serif;
  }
  .marquee {
    fill: rgba(59,130,246,0.15); stroke: #3b82f6; stroke-width: 1.5;
    stroke-dasharray: 4 3; pointer-events: none;
  }
</style>
</head>
<body>

<header>
  <div class="brand">محرر الفرش — <span id="tableBadge">shmrlyut</span></div>

  <div class="group">
    <button id="btnPrev" title="الصفحة السابقة (PageUp)">السابقة</button>
    <input id="pageInput" type="number" min="2" max="522" value="2" />
    <span id="pageRangeLabel" style="color:var(--muted);font-size:11.5px;">/ 522</span>
    <button id="btnNext" title="الصفحة التالية (PageDown)">التالية</button>
    <button id="btnNextUnrev" title="الانتقال لأقرب صفحة غير مراجعة">غير مراجعة ←</button>
    <button id="btnReviewed" title="تعليم هذه الصفحة كمراجعة (M)">تمت المراجعة</button>
  </div>

  <div class="group">
    <div class="qaree-picker" id="qareePicker">
      <button type="button" id="btnQareePicker" class="qaree-trigger" title="اختر قارئاً واحداً أو عدة قراء للمراجعة معاً أو الكل">
        <span id="qareeTriggerText">جميع القراء (مجمّع)</span>
        <span style="opacity:.75;font-size:10px;">▾</span>
      </button>
      <div class="qaree-popover" id="qareePopover">
        <div class="qaree-pop-head">
          <button type="button" id="btnQareeAll" class="active">الكل (مجمّع)</button>
          <button type="button" id="btnQareeClear" title="إلغاء تحديد جميع القراء للاختيار من جديد">مسح</button>
          <span class="qaree-pop-hint" id="qareePopCount">عرض جميع القراء</span>
        </div>
        <div class="qaree-presets">
          <span style="font-size:11px;color:var(--muted);">مجموعات سريعة:</span>
          <button type="button" class="preset-btn" data-codes="A,W">ورش (شاطبية + أصبهاني)</button>
          <button type="button" class="preset-btn" data-codes="A,W,R">طرق ورش (A+W+R)</button>
          <button type="button" class="preset-btn" data-codes="C,D,G">أبو عمرو (C+D+G)</button>
          <button type="button" class="preset-btn" data-codes="I,H,Z">ابن عامر (I+H+Z)</button>
        </div>
        <div class="qaree-grid" id="qareeGrid"></div>
      </div>
    </div>
    <label class="chk" title="عند التفعيل: أي تحريك لخط يحدّث تلقائياً باقي القراء المشتركين في نفس الموضع (اضغط Alt لتجاهل المزامنة مؤقتاً)">
      <input id="chkSyncPeers" type="checkbox" checked />
      مزامنة القراء
    </label>
    <select id="tolSelect" title="هامش التسامح لاكتشاف العلامات المتطابقة بين القراء">
      <option value="0.008">تسامح دقيق (0.8%)</option>
      <option value="0.015" selected>تسامح متوسط (1.5%)</option>
      <option value="0.025">تسامح واسع (2.5%)</option>
    </select>
  </div>

  <div class="group">
    <button id="btnToggleRef" title="عرض صفحة الشمرلي الأصلية للمقارنة (R)">الشمرلي الأصلي</button>
    <button id="btnToggleWords" title="إظهار حدود كلمات Wordsall (B)">حدود الكلمات</button>
    <button id="btnZoomOut" title="تصغير (-)">−</button>
    <span id="zoomLabel" style="min-width:42px;text-align:center;font-size:11.5px;">100%</span>
    <button id="btnZoomIn" title="تكبير (+)">+</button>
    <button id="btnUndo" title="تراجع (Ctrl+Z)" disabled>تراجع</button>
    <button id="btnRedo" title="إعادة (Ctrl+Y)" disabled>إعادة</button>
  </div>

  <div class="group">
    <button id="btnExportPage" class="blue" title="تحديث ملف JSON لهذه الصفحة فقط داخل D:\books\farsh">تصدير الصفحة</button>
    <button id="btnExportAll" class="primary" title="تصدير كامل الجدول (522 صفحة) + version.json إلى D:\books\farsh">تصدير الكل لـ Books</button>
  </div>
</header>

<div class="main">
  <aside>
    <div class="aside-scroll">
      <div class="card">
        <h3>
          <span>العنصر المحدد</span>
          <span id="selCountBadge" class="pill" style="display:none;">0</span>
        </h3>
        <div id="noSelMsg" style="color:var(--muted);font-size:12px;">
          انقر على أي خط أو نقطة أو علامة وقف لتعديلها، أو اسحب مربع تحديد حول عدة عناصر.
        </div>
        <div id="selEditor" style="display:none;">
          <div class="grid3" style="margin-bottom:6px;">
            <div class="field"><span>X</span><input id="inX" type="number" step="0.001" /></div>
            <div class="field"><span>Y</span><input id="inY" type="number" step="0.001" /></div>
            <div class="field"><span>العرض W</span><input id="inW" type="number" step="0.001" /></div>
          </div>
          <div class="grid3" style="margin-bottom:8px;">
            <div class="field"><span>اللون</span><input id="inColor" type="text" /></div>
            <div class="field">
              <span>النمط (s)</span>
              <select id="inStyle">
                <option value="S">S (متصل/ممتلئ)</option>
                <option value="D">D (متقطع)</option>
                <option value="H">H (دائرة مفرغة)</option>
                <option value="B">B (خلفية نص)</option>
                <option value="">(فارغ)</option>
              </select>
            </div>
            <div class="field"><span>circ</span><input id="inCirc" type="text" placeholder="4 / 1 / 2 / ص" /></div>
          </div>
          <div class="grid2" style="margin-bottom:6px;">
            <button id="btnSnapUnder" title="محاذاة أسفل الكلمة الأقرب (W)">التقاط أسفل الكلمة (W)</button>
            <button id="btnSnapOver" title="محاذاة أعلى الكلمة الأقرب (Shift+W)">التقاط أعلى الكلمة</button>
          </div>
          <div class="grid2">
            <button id="btnDuplicate" title="نسخ العنصر المحدد">تكرار</button>
            <button id="btnDelete" class="danger" title="حذف المحدد (Delete)">حذف</button>
          </div>
          <div id="peerInfoBox" style="margin-top:8px;border-top:1px solid var(--border);padding-top:7px;">
            <div style="font-size:11.5px;color:var(--muted);" id="peerSummary"></div>
            <div class="peer-list" id="peerPills"></div>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>إضافة علامة جديدة</h3>
        <div class="grid2">
          <button id="btnAddLine">+ خط جديد</button>
          <button id="btnAddDot">+ نقطة جديدة</button>
        </div>
        <div id="addTargetHint" style="font-size:11px;color:var(--muted);margin-top:5px;">
          تُضاف للقارئ المحدد حالياً (في منتصف الصفحة لتسحبها للموضع المطلوب).
        </div>
      </div>

      <div class="card">
        <h3>إحصائيات الصفحة والتقدم</h3>
        <div id="pageStats" style="font-size:12px;line-height:1.7;color:#cbd5e1;"></div>
        <div style="margin-top:7px;display:flex;gap:6px;">
          <button id="btnBackup" style="flex:1;">نسخة احتياطية لـ farsh.db</button>
          <button id="btnPaper" style="flex:1;">خلفية ورقية</button>
        </div>
      </div>

      <div class="card">
        <h3>اختصارات سريعة</h3>
        <ul class="hint-list">
          <li><kbd>↑ ↓ ← →</kbd> تحريك دقيق (<kbd>Shift</kbd> خطوة أكبر 5×)</li>
          <li><kbd>[</kbd> / <kbd>]</kbd> تضييق / توسيع عرض الخط</li>
          <li><kbd>W</kbd> التقاط أسفل الكلمة | <kbd>Shift+W</kbd> أعلى الكلمة</li>
          <li><kbd>Alt</kbd> + سحب: تحريك العنصر وحده دون القراء المشتركين</li>
          <li><kbd>Shift</kbd> + نقر أو سحب مربع: تحديد عدة عناصر</li>
          <li><kbd>Ctrl+Z</kbd> / <kbd>Ctrl+Y</kbd> تراجع / إعادة</li>
          <li><kbd>R</kbd> إظهار/إخفاء الشمرلي الأصلي | <kbd>B</kbd> حدود الكلمات</li>
          <li><kbd>PageDown</kbd> / <kbd>PageUp</kbd> الصفحة التالية / السابقة</li>
          <li><kbd>M</kbd> تعليم الصفحة كمراجعة ✓</li>
        </ul>
      </div>
    </div>
  </aside>

  <div class="workspace" id="workspace">
    <div class="stage-wrap">
      <div class="stage-caption">
        <strong id="mainCaption">عثمان طه (shmrlyut)</strong>
        <span id="visibleStats"></span>
      </div>
      <div class="page-frame" id="mainFrame" style="width:620px;">
        <img id="mainImg" alt="صفحة المصحف" />
        <svg id="mainSvg"></svg>
      </div>
    </div>

    <div class="stage-wrap ref-wrap" id="refWrap">
      <div class="stage-caption">
        <strong>الشمرلي الأصلي (للمقارنة فقط)</strong>
        <span id="refStats"></span>
      </div>
      <div class="page-frame" id="refFrame" style="width:520px;">
        <img id="refImg" alt="الشمرلي الأصلي" />
        <svg id="refSvg"></svg>
      </div>
    </div>
  </div>
</div>

<footer>
  <div id="statusMsg">جاهز — التعديلات تُحفظ تلقائياً في farsh.db</div>
  <div id="metaFooter"></div>
</footer>

<script>
const STATE = {
  meta: null,
  page: 2,
  allQarees: true,
  selectedQarees: new Set(),
  syncPeers: true,
  tol: 0.015,
  showRef: false,
  showWords: false,
  paperBg: false,
  zoom: 1.0,
  baseWidth: 620,
  items: [],
  refItems: [],
  words: [],
  reviewedSet: new Set(),
  // Render entities: each entity has { key, primary, visibleMembers: [item,...], members: [item,...] }
  entities: [],
  selectedKeys: new Set(),
  undoStack: [],
  redoStack: [],
  qareeNames: {},
  qareeOrder: {},
};

const $ = (id) => document.getElementById(id);

function getOrderedSelectedCodes() {
  return Array.from(STATE.selectedQarees).sort(
    (a, b) => (STATE.qareeOrder[a] ?? 999) - (STATE.qareeOrder[b] ?? 999)
  );
}

function serializeQareeSelection() {
  if (STATE.allQarees || STATE.selectedQarees.size === 0) return 'ALL';
  return getOrderedSelectedCodes().join(',');
}

function isMultiQareeMode() {
  return !STATE.allQarees && STATE.selectedQarees.size >= 2;
}

function setStatus(msg, cls = '') {
  const el = $('statusMsg');
  el.textContent = msg;
  el.className = cls;
}

function itemKind(it) {
  const circ = String(it.circ || '').trim();
  if (circ.includes('4')) return 'circle';
  if (circ.length > 0 && !['1', '2', '3', '4'].some(n => circ.includes(n))) return 'badge';
  return 'line';
}

function arePeers(a, b, tol) {
  if (itemKind(a) !== itemKind(b)) return false;
  if (Math.abs(a.x - b.x) > tol || Math.abs(a.y - b.y) > tol) return false;
  if (itemKind(a) === 'line') {
    const ax2 = a.x + a.w, bx2 = b.x + b.w;
    if (Math.abs(ax2 - bx2) > tol * 1.8) return false;
  }
  return true;
}

function clusterItems(list, tol, preferOrder = false) {
  const n = list.length;
  const visited = new Uint8Array(n);
  const clusters = [];
  for (let i = 0; i < n; i++) {
    if (visited[i]) continue;
    visited[i] = 1;
    const comp = [list[i]];
    const queue = [list[i]];
    while (queue.length) {
      const cur = queue.pop();
      for (let j = 0; j < n; j++) {
        if (visited[j]) continue;
        if (arePeers(cur, list[j], tol)) {
          visited[j] = 1;
          comp.push(list[j]);
          queue.push(list[j]);
        }
      }
    }
    if (preferOrder) {
      comp.sort((a, b) => (STATE.qareeOrder[a.q] ?? 999) - (STATE.qareeOrder[b.q] ?? 999) || a.id - b.id);
    } else {
      comp.sort((a, b) => {
        const rank = (q) => q === 'Q' ? 0 : q === 'A' ? 1 : q === 'K' ? 2 : 10;
        return rank(a.q) - rank(b.q) || a.id - b.id;
      });
    }
    clusters.push(comp);
  }
  return clusters;
}

function formatClusterBadge(visibleMembers) {
  const counts = new Map();
  for (const m of visibleMembers) {
    counts.set(m.q, (counts.get(m.q) || 0) + 1);
  }
  const codes = Array.from(counts.keys()).sort(
    (a, b) => (STATE.qareeOrder[a] ?? 999) - (STATE.qareeOrder[b] ?? 999)
  );
  const allSelectedPresent = isMultiQareeMode() && codes.length >= STATE.selectedQarees.size;
  let text;
  if (codes.length <= 4) {
    text = codes.map(q => counts.get(q) > 1 ? `${q}×${counts.get(q)}` : q).join('+');
  } else {
    text = '×' + visibleMembers.length;
  }
  return { text, allSelectedPresent, uniqueCount: codes.length };
}

function buildEntities() {
  const tol = STATE.tol;
  const items = STATE.items;
  if (STATE.allQarees) {
    const clusters = clusterItems(items, tol, false);
    STATE.entities = clusters.map(comp => ({
      key: 'c_' + comp[0].id,
      primary: comp[0],
      visibleMembers: comp,
      members: comp,
    }));
  } else if (STATE.selectedQarees.size === 0) {
    STATE.entities = [];
  } else if (STATE.selectedQarees.size === 1) {
    const [onlyQ] = Array.from(STATE.selectedQarees);
    const filtered = items.filter(it => it.q === onlyQ);
    STATE.entities = filtered.map(it => {
      const peers = STATE.syncPeers
        ? items.filter(other => other.id === it.id || arePeers(it, other, tol))
        : [it];
      return {
        key: 'i_' + it.id,
        primary: it,
        visibleMembers: [it],
        members: peers,
      };
    });
  } else {
    // Multi-Qaree mode: filter to selected Qarees, cluster overlaps across them,
    // and optionally sync peers across remaining Qarees.
    const filtered = items.filter(it => STATE.selectedQarees.has(it.q));
    const clusters = clusterItems(filtered, tol, true);
    STATE.entities = clusters.map(comp => {
      let members = comp;
      if (STATE.syncPeers) {
        const byId = new Map(comp.map(m => [m.id, m]));
        for (const other of items) {
          if (byId.has(other.id)) continue;
          if (comp.some(vm => arePeers(vm, other, tol))) {
            byId.set(other.id, other);
          }
        }
        members = Array.from(byId.values());
      }
      return {
        key: 'm_' + comp[0].id,
        primary: comp[0],
        visibleMembers: comp,
        members,
      };
    });
  }
  // Prune stale selection keys
  const valid = new Set(STATE.entities.map(e => e.key));
  for (const k of Array.from(STATE.selectedKeys)) {
    if (!valid.has(k)) STATE.selectedKeys.delete(k);
  }
}

function getSelectedEntities() {
  return STATE.entities.filter(e => STATE.selectedKeys.has(e.key));
}

function getTargetItemsForMutation(ignoreSync = false) {
  const ents = getSelectedEntities();
  const byId = new Map();
  for (const e of ents) {
    let list;
    if (!ignoreSync || STATE.allQarees) {
      list = e.members;
    } else if (STATE.selectedQarees.size >= 2) {
      // Alt+drag in multi-qaree mode ignores external synced peers first;
      // if syncPeers is already off, isolates the primary item.
      list = e.members.length > e.visibleMembers.length ? e.visibleMembers : [e.primary];
    } else {
      list = [e.primary];
    }
    for (const m of list) byId.set(m.id, m);
  }
  return Array.from(byId.values());
}

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error('HTTP ' + res.status);
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error('HTTP ' + res.status);
  return res.json();
}

function updateZoom() {
  const w = Math.round(STATE.baseWidth * STATE.zoom);
  $('mainFrame').style.width = w + 'px';
  $('refFrame').style.width = Math.round(520 * STATE.zoom) + 'px';
  $('zoomLabel').textContent = Math.round(STATE.zoom * 100) + '%';
}

function updateReviewUI() {
  const isRev = STATE.reviewedSet.has(STATE.page);
  const btn = $('btnReviewed');
  btn.classList.toggle('active', isRev);
  btn.textContent = isRev ? 'تمت المراجعة ✓' : 'تعليم كمراجعة';
  const totalPages = STATE.meta ? (STATE.meta.pagesTo - STATE.meta.pagesFrom + 1) : 521;
  const revCount = STATE.reviewedSet.size;
  let extraLine = '';
  if (!STATE.allQarees && STATE.selectedQarees.size > 0) {
    const selRaw = STATE.items.filter(it => STATE.selectedQarees.has(it.q)).length;
    extraLine = `سجلات القراء المحددين: <b>${selRaw}</b><br>`;
  }
  $('pageStats').innerHTML =
    `إجمالي العلامات بالصفحة (كل القراء): <b>${STATE.items.length}</b><br>` +
    extraLine +
    `العناصر المعروضة حالياً: <b>${STATE.entities.length}</b><br>` +
    `الكلمات المرصودة (Wordsall): <b>${STATE.words.length}</b><br>` +
    `الصفحات المراجعة: <b>${revCount} / ${totalPages}</b>`;
}

function renderSvgOn(svgEl, imgEl, entities, isMain) {
  const W = imgEl.naturalWidth || 1409;
  const H = imgEl.naturalHeight || 2189;
  svgEl.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const ns = 'http://www.w3.org/2000/svg';
  svgEl.innerHTML = '';

  // Optional Wordsall word boxes
  if (isMain && STATE.showWords && STATE.words.length) {
    const wg = document.createElementNS(ns, 'g');
    for (const wd of STATE.words) {
      const r = document.createElementNS(ns, 'rect');
      r.setAttribute('x', wd.x * W);
      r.setAttribute('y', wd.yTop * H);
      r.setAttribute('width', wd.w * W);
      r.setAttribute('height', wd.h * H);
      r.setAttribute('fill', wd.wn >= 999 ? 'rgba(245,158,11,0.12)' : 'rgba(59,130,246,0.06)');
      r.setAttribute('stroke', wd.wn >= 999 ? 'rgba(245,158,11,0.45)' : 'rgba(59,130,246,0.32)');
      r.setAttribute('stroke-width', 1.2);
      r.setAttribute('pointer-events', 'none');
      wg.appendChild(r);
    }
    svgEl.appendChild(wg);
  }

  const lineThick = Math.max(4, Math.round(0.0055 * H));
  const dotR = Math.max(5.5, Math.round(0.0046 * W));

  for (const ent of entities) {
    const it = ent.primary;
    const kind = itemKind(it);
    const isSel = isMain && STATE.selectedKeys.has(ent.key);
    const g = document.createElementNS(ns, 'g');
    g.dataset.key = ent.key;

    const xAbs = it.x * W;
    const yAbs = it.y * H;
    const wAbs = Math.max(8, it.w * W);
    const col = it.c || '#ff0000';
    const st = (it.s || '').toUpperCase();
    const circ = String(it.circ || '');

    if (kind === 'badge') {
      if (st.includes('B')) {
        const bg = document.createElementNS(ns, 'rect');
        bg.setAttribute('x', xAbs - 18);
        bg.setAttribute('y', yAbs - 14);
        bg.setAttribute('width', 36);
        bg.setAttribute('height', 28);
        bg.setAttribute('rx', 5);
        bg.setAttribute('fill', 'rgba(255,255,255,0.88)');
        bg.setAttribute('stroke', col);
        bg.setAttribute('stroke-width', 1.8);
        g.appendChild(bg);
      }
      const txt = document.createElementNS(ns, 'text');
      txt.setAttribute('x', xAbs);
      txt.setAttribute('y', yAbs);
      txt.setAttribute('fill', col);
      txt.setAttribute('font-size', Math.max(18, Math.round(0.015 * H)));
      txt.setAttribute('font-weight', 'bold');
      txt.setAttribute('text-anchor', 'middle');
      txt.setAttribute('dominant-baseline', 'central');
      txt.setAttribute('class', isMain ? 'farsh-hit' : '');
      txt.textContent = circ;
      g.appendChild(txt);

      if (isMain) {
        const hit = document.createElementNS(ns, 'circle');
        hit.setAttribute('cx', xAbs);
        hit.setAttribute('cy', yAbs);
        hit.setAttribute('r', Math.max(16, dotR * 2.5));
        hit.setAttribute('fill', 'transparent');
        hit.setAttribute('class', 'farsh-hit');
        hit.dataset.role = 'move';
        g.appendChild(hit);
      }
      if (isSel) {
        const ring = document.createElementNS(ns, 'circle');
        ring.setAttribute('cx', xAbs);
        ring.setAttribute('cy', yAbs);
        ring.setAttribute('r', Math.max(20, dotR * 3));
        ring.setAttribute('fill', 'rgba(59,130,246,0.14)');
        ring.setAttribute('stroke', '#2563eb');
        ring.setAttribute('stroke-width', 2.5);
        ring.setAttribute('class', 'farsh-selected-box');
        g.appendChild(ring);
      }
    } else if (kind === 'circle') {
      const c = document.createElementNS(ns, 'circle');
      c.setAttribute('cx', xAbs);
      c.setAttribute('cy', yAbs);
      c.setAttribute('r', dotR);
      if (st.includes('H')) {
        c.setAttribute('fill', 'none');
        c.setAttribute('stroke', col);
        c.setAttribute('stroke-width', Math.max(3, lineThick * 0.45));
      } else {
        c.setAttribute('fill', col);
      }
      g.appendChild(c);

      if (isMain) {
        const hit = document.createElementNS(ns, 'circle');
        hit.setAttribute('cx', xAbs);
        hit.setAttribute('cy', yAbs);
        hit.setAttribute('r', Math.max(15, dotR * 2.3));
        hit.setAttribute('fill', 'transparent');
        hit.setAttribute('class', 'farsh-hit');
        hit.dataset.role = 'move';
        g.appendChild(hit);
      }
      if (isSel) {
        const ring = document.createElementNS(ns, 'circle');
        ring.setAttribute('cx', xAbs);
        ring.setAttribute('cy', yAbs);
        ring.setAttribute('r', dotR + 8);
        ring.setAttribute('fill', 'rgba(59,130,246,0.14)');
        ring.setAttribute('stroke', '#2563eb');
        ring.setAttribute('stroke-width', 2.5);
        ring.setAttribute('class', 'farsh-selected-box');
        g.appendChild(ring);
      }
    } else {
      // Horizontal line
      const x2 = xAbs + wAbs;
      const ln = document.createElementNS(ns, 'line');
      ln.setAttribute('x1', xAbs);
      ln.setAttribute('y1', yAbs);
      ln.setAttribute('x2', x2);
      ln.setAttribute('y2', yAbs);
      ln.setAttribute('stroke', col);
      ln.setAttribute('stroke-width', lineThick);
      ln.setAttribute('stroke-linecap', 'round');
      if (st.includes('D')) {
        ln.setAttribute('stroke-dasharray', `0.1 ${lineThick * 2.2}`);
      }
      g.appendChild(ln);

      if (circ.includes('1')) {
        const c1 = document.createElementNS(ns, 'circle');
        c1.setAttribute('cx', x2);
        c1.setAttribute('cy', yAbs);
        c1.setAttribute('r', dotR);
        c1.setAttribute('fill', col);
        g.appendChild(c1);
      }
      if (circ.includes('2')) {
        const c2 = document.createElementNS(ns, 'circle');
        c2.setAttribute('cx', xAbs);
        c2.setAttribute('cy', yAbs);
        c2.setAttribute('r', dotR);
        c2.setAttribute('fill', col);
        g.appendChild(c2);
      }

      if (isMain) {
        const hit = document.createElementNS(ns, 'line');
        hit.setAttribute('x1', xAbs);
        hit.setAttribute('y1', yAbs);
        hit.setAttribute('x2', x2);
        hit.setAttribute('y2', yAbs);
        hit.setAttribute('stroke', 'transparent');
        hit.setAttribute('stroke-width', Math.max(24, lineThick * 3.5));
        hit.setAttribute('class', 'farsh-hit');
        hit.dataset.role = 'move';
        g.appendChild(hit);
      }

      if (isSel) {
        const box = document.createElementNS(ns, 'rect');
        box.setAttribute('x', xAbs - 6);
        box.setAttribute('y', yAbs - lineThick - 7);
        box.setAttribute('width', wAbs + 12);
        box.setAttribute('height', lineThick * 2 + 14);
        box.setAttribute('rx', 4);
        box.setAttribute('fill', 'rgba(59,130,246,0.12)');
        box.setAttribute('stroke', '#2563eb');
        box.setAttribute('stroke-width', 2.4);
        box.setAttribute('class', 'farsh-selected-box');
        g.appendChild(box);

        // Left & right resize handles
        for (const [role, hx] of [['resize-l', xAbs], ['resize-r', x2]]) {
          const h = document.createElementNS(ns, 'rect');
          h.setAttribute('x', hx - 7);
          h.setAttribute('y', yAbs - 10);
          h.setAttribute('width', 14);
          h.setAttribute('height', 20);
          h.setAttribute('rx', 3);
          h.setAttribute('fill', '#2563eb');
          h.setAttribute('stroke', '#ffffff');
          h.setAttribute('stroke-width', 2);
          h.setAttribute('class', 'farsh-handle');
          h.dataset.role = role;
          g.appendChild(h);
        }
      }
    }

    // Cluster badge: xN in ALL mode, or exact Qaree codes (A+W vs A vs W) in Multi-Qaree mode
    const showAllBadge = isMain && STATE.allQarees && ent.members.length > 1;
    const showMultiBadge = isMultiQareeMode() && ent.visibleMembers && ent.visibleMembers.length > 0;
    if (showAllBadge || showMultiBadge) {
      let badgeText = '';
      let badgeFill = isSel ? '#2563eb' : 'rgba(15,23,42,0.78)';
      if (showMultiBadge) {
        const info = formatClusterBadge(ent.visibleMembers);
        badgeText = info.text;
        badgeFill = isSel
          ? '#2563eb'
          : (info.allSelectedPresent ? 'rgba(6,95,70,0.88)' : 'rgba(180,83,9,0.90)');
      } else {
        badgeText = '×' + ent.members.length;
      }

      const bx = kind === 'line' ? (xAbs + wAbs + 6) : (xAbs + dotR + 6);
      const by = yAbs - 8;
      const bw = Math.max(24, badgeText.length * 10 + 12);
      const pill = document.createElementNS(ns, 'rect');
      pill.setAttribute('x', bx - 2);
      pill.setAttribute('y', by - 12);
      pill.setAttribute('width', bw);
      pill.setAttribute('height', 18);
      pill.setAttribute('rx', 9);
      pill.setAttribute('fill', badgeFill);
      pill.setAttribute('pointer-events', 'none');
      g.appendChild(pill);

      const bt = document.createElementNS(ns, 'text');
      bt.setAttribute('x', bx - 2 + bw / 2);
      bt.setAttribute('y', by - 3);
      bt.setAttribute('fill', '#ffffff');
      bt.setAttribute('font-size', 12.5);
      bt.setAttribute('text-anchor', 'middle');
      bt.setAttribute('dominant-baseline', 'central');
      bt.setAttribute('class', 'cluster-badge');
      bt.textContent = badgeText;
      g.appendChild(bt);
    }

    svgEl.appendChild(g);
  }
}

function renderAll() {
  renderSvgOn($('mainSvg'), $('mainImg'), STATE.entities, true);
  if (isMultiQareeMode()) {
    let sharedCnt = 0;
    for (const ent of STATE.entities) {
      const uniqueQ = new Set(ent.visibleMembers.map(m => m.q));
      if (uniqueQ.size >= STATE.selectedQarees.size) sharedCnt++;
    }
    const diffCnt = STATE.entities.length - sharedCnt;
    $('visibleStats').textContent = `(${STATE.entities.length} عنصر: ${sharedCnt} مشترك، ${diffCnt} منفرد)`;
  } else {
    $('visibleStats').textContent = `(${STATE.entities.length} عنصر)`;
  }
  if (STATE.showRef) {
    let refEnts;
    if (STATE.allQarees) {
      refEnts = STATE.refItems.map(it => ({ key: 'r_' + it.id, primary: it, visibleMembers: [it], members: [it] }));
    } else if (STATE.selectedQarees.size === 0) {
      refEnts = [];
    } else if (STATE.selectedQarees.size === 1) {
      const [onlyQ] = Array.from(STATE.selectedQarees);
      refEnts = STATE.refItems
        .filter(it => it.q === onlyQ)
        .map(it => ({ key: 'r_' + it.id, primary: it, visibleMembers: [it], members: [it] }));
    } else {
      const refFiltered = STATE.refItems.filter(it => STATE.selectedQarees.has(it.q));
      const refClusters = clusterItems(refFiltered, STATE.tol, true);
      refEnts = refClusters.map(comp => ({
        key: 'rm_' + comp[0].id,
        primary: comp[0],
        visibleMembers: comp,
        members: comp,
      }));
    }
    renderSvgOn($('refSvg'), $('refImg'), refEnts, false);
    $('refStats').textContent = `(${refEnts.length} عنصر)`;
  }
  renderInspector();
  updateReviewUI();
  updateQareePickerUI();
  $('btnUndo').disabled = STATE.undoStack.length === 0;
  $('btnRedo').disabled = STATE.redoStack.length === 0;
}

function renderInspector() {
  const ents = getSelectedEntities();
  const badge = $('selCountBadge');
  if (ents.length === 0) {
    badge.style.display = 'none';
    $('noSelMsg').style.display = 'block';
    $('selEditor').style.display = 'none';
    return;
  }
  badge.style.display = 'inline-block';
  badge.textContent = ents.length === 1 ? '1 محدد' : `${ents.length} محدد`;
  $('noSelMsg').style.display = 'none';
  $('selEditor').style.display = 'block';

  const p = ents[0].primary;
  $('inX').value = p.x.toFixed(5);
  $('inY').value = p.y.toFixed(5);
  $('inW').value = p.w.toFixed(5);
  $('inColor').value = p.c;
  $('inStyle').value = p.s || '';
  $('inCirc').value = p.circ || '';

  const affected = getTargetItemsForMutation(false);
  const qSet = Array.from(new Set(affected.map(it => it.q))).sort(
    (a, b) => {
      const aSel = !STATE.allQarees && STATE.selectedQarees.has(a) ? 0 : 1;
      const bSel = !STATE.allQarees && STATE.selectedQarees.has(b) ? 0 : 1;
      return aSel - bSel || (STATE.qareeOrder[a] ?? 999) - (STATE.qareeOrder[b] ?? 999);
    }
  );
  $('peerSummary').textContent =
    affected.length > 1
      ? `التعديل سيُطبَّق على ${affected.length} سجل عبر ${qSet.length} قراء:`
      : `سجل واحد فقط (${STATE.qareeNames[p.q] || p.q}):`;
  const pillsEl = $('peerPills');
  pillsEl.innerHTML = '';
  for (const q of qSet) {
    const sp = document.createElement('span');
    const isExtPeer = !STATE.allQarees && !STATE.selectedQarees.has(q);
    sp.className = 'pill' + (isExtPeer ? ' peer-ext' : (affected.length > 1 ? '' : ' warn'));
    sp.textContent = STATE.qareeNames[q] || q;
    if (isExtPeer) sp.title = 'قارئ متزامن خارج التحديد الحالي (اضغط Alt لتجاهله)';
    pillsEl.appendChild(sp);
  }
}

async function commitUpdates(beforeMap, afterItems, actionLabel = 'حفظ') {
  if (!afterItems.length) return;
  const beforeList = afterItems.map(it => beforeMap.get(it.id)).filter(Boolean);
  const afterCopy = afterItems.map(it => ({ ...it }));
  STATE.undoStack.push({ type: 'update', before: beforeList, after: afterCopy, label: actionLabel });
  STATE.redoStack = [];

  setStatus('جارٍ الحفظ في farsh.db ...', 'saving');
  try {
    await apiPost('/api/update', { page: STATE.page, updates: afterCopy });
    setStatus(`تم ${actionLabel} (${afterCopy.length} سجل في farsh.db) ✓`);
  } catch (err) {
    setStatus('خطأ في الحفظ: ' + err.message, 'err');
  }
  renderAll();
}

async function applyDeltaToSelection(dx, dy, dw, ignoreSync = false, label = 'تحريك') {
  const targets = getTargetItemsForMutation(ignoreSync);
  if (!targets.length) return;
  const beforeMap = new Map(targets.map(it => [it.id, { ...it }]));
  for (const it of targets) {
    const kind = itemKind(it);
    it.x = Math.max(0.002, Math.min(0.994, +(it.x + dx).toFixed(5)));
    it.y = Math.max(0.002, Math.min(0.998, +(it.y + dy).toFixed(5)));
    if (kind === 'line' && dw !== 0) {
      it.w = Math.max(0.008, Math.min(0.999 - it.x, +(it.w + dw).toFixed(5)));
    }
  }
  await commitUpdates(beforeMap, targets, label);
}

async function snapToNearestWord(overline = false) {
  const ents = getSelectedEntities();
  if (!ents.length || !STATE.words.length) return;
  const targets = getTargetItemsForMutation(false);
  const beforeMap = new Map(targets.map(it => [it.id, { ...it }]));

  for (const ent of ents) {
    const p = ent.primary;
    const kind = itemKind(p);
    const cx = kind === 'line' ? (p.x + p.w / 2) : p.x;
    const cy = p.y;
    let best = null, bestDist = 1e9;
    for (const wd of STATE.words) {
      if (wd.wn >= 999) continue;
      const wcx = wd.x + wd.w / 2;
      const wcy = (wd.yTop + wd.yBot) / 2;
      const d = Math.hypot((cx - wcx) * 0.7, (cy - wcy) * 2.2);
      if (d < bestDist) { bestDist = d; best = wd; }
    }
    if (!best) continue;
    const targetY = overline ? Math.max(0.004, best.yTop - 0.0015) : Math.min(0.996, best.yBot + 0.0015);
    const dy = targetY - p.y;
    for (const it of ent.members) {
      if (itemKind(it) === 'line') {
        it.x = +best.x.toFixed(5);
        it.w = +Math.max(0.012, best.w).toFixed(5);
        it.y = +targetY.toFixed(5);
      } else {
        it.y = +Math.max(0.002, Math.min(0.998, it.y + dy)).toFixed(5);
      }
    }
  }
  await commitUpdates(beforeMap, targets, overline ? 'التقاط أعلى الكلمة' : 'التقاط أسفل الكلمة');
}

async function undo() {
  const op = STATE.undoStack.pop();
  if (!op) return;
  STATE.redoStack.push(op);
  setStatus('جارٍ التراجع ...', 'saving');
  if (op.type === 'update') {
    const byId = new Map(STATE.items.map(it => [it.id, it]));
    for (const b of op.before) {
      const cur = byId.get(b.id);
      if (cur) Object.assign(cur, b);
    }
    await apiPost('/api/update', { page: STATE.page, updates: op.before });
  } else if (op.type === 'delete') {
    await apiPost('/api/update', { page: STATE.page, inserts: op.deleted });
    for (const d of op.deleted) STATE.items.push({ ...d });
    buildEntities();
  } else if (op.type === 'insert') {
    const ids = op.inserted.map(x => x.id);
    await apiPost('/api/update', { page: STATE.page, deletes: ids });
    const idSet = new Set(ids);
    STATE.items = STATE.items.filter(it => !idSet.has(it.id));
    buildEntities();
  }
  setStatus('تم التراجع ✓');
  renderAll();
}

async function redo() {
  const op = STATE.redoStack.pop();
  if (!op) return;
  STATE.undoStack.push(op);
  setStatus('جارٍ الإعادة ...', 'saving');
  if (op.type === 'update') {
    const byId = new Map(STATE.items.map(it => [it.id, it]));
    for (const a of op.after) {
      const cur = byId.get(a.id);
      if (cur) Object.assign(cur, a);
    }
    await apiPost('/api/update', { page: STATE.page, updates: op.after });
  } else if (op.type === 'delete') {
    const ids = op.deleted.map(x => x.id);
    await apiPost('/api/update', { page: STATE.page, deletes: ids });
    const idSet = new Set(ids);
    STATE.items = STATE.items.filter(it => !idSet.has(it.id));
    buildEntities();
  } else if (op.type === 'insert') {
    await apiPost('/api/update', { page: STATE.page, inserts: op.inserted });
    for (const ins of op.inserted) STATE.items.push({ ...ins });
    buildEntities();
  }
  setStatus('تمت الإعادة ✓');
  renderAll();
}

async function loadPage(p) {
  const minP = STATE.meta.pagesFrom, maxP = STATE.meta.pagesTo;
  p = Math.max(minP, Math.min(maxP, parseInt(p, 10) || minP));
  STATE.page = p;
  $('pageInput').value = p;
  STATE.selectedKeys.clear();
  STATE.undoStack = [];
  STATE.redoStack = [];
  setStatus(`جارٍ تحميل صفحة ${p} ...`, 'saving');

  const data = await apiGet(`/api/page/${p}`);
  STATE.items = data.items;
  STATE.refItems = data.refItems || [];
  STATE.words = data.words || [];
  if (data.reviewed) STATE.reviewedSet.add(p); else STATE.reviewedSet.delete(p);
  buildEntities();

  const mainImg = $('mainImg');
  await new Promise((resolve) => {
    mainImg.onload = resolve;
    mainImg.onerror = resolve;
    mainImg.src = `/api/image/main/${p}`;
  });
  if (STATE.showRef) {
    const refImg = $('refImg');
    await new Promise((resolve) => {
      refImg.onload = resolve;
      refImg.onerror = resolve;
      refImg.src = `/api/image/ref/${p}`;
    });
  }
  renderAll();
  apiPost('/api/review', { lastPage: p, lastQaree: serializeQareeSelection() }).catch(() => {});
  setStatus(`صفحة ${p} جاهزة (${STATE.items.length} سجل في farsh.db)`);
}

// Interactive SVG pointer handling (drag, resize, marquee select)
let DRAG = null;
function clientToNorm(svgEl, evt) {
  const rect = svgEl.getBoundingClientRect();
  return {
    nx: (evt.clientX - rect.left) / rect.width,
    ny: (evt.clientY - rect.top) / rect.height,
  };
}

function setupPointerEvents() {
  const svg = $('mainSvg');
  svg.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const target = e.target;
    const role = target.dataset ? target.dataset.role : null;
    const g = target.closest('g[data-key]');
    const pos = clientToNorm(svg, e);

    if (g && role) {
      e.preventDefault();
      svg.setPointerCapture(e.pointerId);
      const key = g.dataset.key;
      if (e.shiftKey) {
        if (STATE.selectedKeys.has(key)) STATE.selectedKeys.delete(key);
        else STATE.selectedKeys.add(key);
      } else if (!STATE.selectedKeys.has(key)) {
        STATE.selectedKeys.clear();
        STATE.selectedKeys.add(key);
      }
      const ignoreSync = e.altKey;
      const targets = getTargetItemsForMutation(ignoreSync);
      const beforeMap = new Map(targets.map(it => [it.id, { ...it }]));
      DRAG = {
        mode: role, // 'move' | 'resize-l' | 'resize-r'
        startX: pos.nx,
        startY: pos.ny,
        targets,
        beforeMap,
        moved: false,
      };
      renderAll();
    } else {
      // Marquee selection
      e.preventDefault();
      svg.setPointerCapture(e.pointerId);
      if (!e.shiftKey) STATE.selectedKeys.clear();
      DRAG = {
        mode: 'marquee',
        startX: pos.nx,
        startY: pos.ny,
        curX: pos.nx,
        curY: pos.ny,
      };
      renderAll();
    }
  });

  svg.addEventListener('pointermove', (e) => {
    if (!DRAG) return;
    const pos = clientToNorm(svg, e);
    const dx = pos.nx - DRAG.startX;
    const dy = pos.ny - DRAG.startY;

    if (DRAG.mode === 'marquee') {
      DRAG.curX = pos.nx;
      DRAG.curY = pos.ny;
      const W = $('mainImg').naturalWidth || 1409;
      const H = $('mainImg').naturalHeight || 2189;
      let mr = svg.querySelector('#marqueeRect');
      if (!mr) {
        mr = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        mr.id = 'marqueeRect';
        mr.setAttribute('class', 'marquee');
        svg.appendChild(mr);
      }
      const x1 = Math.min(DRAG.startX, DRAG.curX) * W;
      const y1 = Math.min(DRAG.startY, DRAG.curY) * H;
      const rw = Math.abs(DRAG.curX - DRAG.startX) * W;
      const rh = Math.abs(DRAG.curY - DRAG.startY) * H;
      mr.setAttribute('x', x1);
      mr.setAttribute('y', y1);
      mr.setAttribute('width', rw);
      mr.setAttribute('height', rh);
      return;
    }

    if (Math.abs(dx) > 0.0002 || Math.abs(dy) > 0.0002) DRAG.moved = true;

    for (const it of DRAG.targets) {
      const orig = DRAG.beforeMap.get(it.id);
      const kind = itemKind(orig);
      if (DRAG.mode === 'move') {
        it.x = Math.max(0.002, Math.min(0.994, +(orig.x + dx).toFixed(5)));
        it.y = Math.max(0.002, Math.min(0.998, +(orig.y + dy).toFixed(5)));
      } else if (DRAG.mode === 'resize-r' && kind === 'line') {
        it.w = Math.max(0.008, Math.min(0.999 - orig.x, +(orig.w + dx).toFixed(5)));
      } else if (DRAG.mode === 'resize-l' && kind === 'line') {
        const right = orig.x + orig.w;
        const nx = Math.max(0.002, Math.min(right - 0.008, +(orig.x + dx).toFixed(5)));
        it.x = nx;
        it.w = +(right - nx).toFixed(5);
      }
    }
    renderAll();
  });

  svg.addEventListener('pointerup', async (e) => {
    if (!DRAG) return;
    const d = DRAG;
    DRAG = null;
    try { svg.releasePointerCapture(e.pointerId); } catch {}

    if (d.mode === 'marquee') {
      const xMin = Math.min(d.startX, d.curX), xMax = Math.max(d.startX, d.curX);
      const yMin = Math.min(d.startY, d.curY), yMax = Math.max(d.startY, d.curY);
      if (xMax - xMin > 0.004 || yMax - yMin > 0.004) {
        for (const ent of STATE.entities) {
          const p = ent.primary;
          const cx = itemKind(p) === 'line' ? (p.x + p.w / 2) : p.x;
          if (cx >= xMin && cx <= xMax && p.y >= yMin && p.y <= yMax) {
            STATE.selectedKeys.add(ent.key);
          }
        }
      }
      renderAll();
      return;
    }

    if (d.moved) {
      await commitUpdates(d.beforeMap, d.targets, d.mode === 'move' ? 'تحريك' : 'تغيير العرض');
    }
  });
}

function setupControls() {
  $('btnPrev').onclick = () => loadPage(STATE.page - 1);
  $('btnNext').onclick = () => loadPage(STATE.page + 1);
  $('pageInput').onchange = () => loadPage($('pageInput').value);

  $('btnNextUnrev').onclick = () => {
    for (let p = STATE.page + 1; p <= STATE.meta.pagesTo; p++) {
      if (!STATE.reviewedSet.has(p)) return loadPage(p);
    }
    for (let p = STATE.meta.pagesFrom; p < STATE.page; p++) {
      if (!STATE.reviewedSet.has(p)) return loadPage(p);
    }
    setStatus('تمت مراجعة جميع الصفحات!');
  };

  $('btnReviewed').onclick = async () => {
    const nextVal = !STATE.reviewedSet.has(STATE.page);
    if (nextVal) STATE.reviewedSet.add(STATE.page);
    else STATE.reviewedSet.delete(STATE.page);
    updateReviewUI();
    await apiPost('/api/review', { page: STATE.page, reviewed: nextVal, lastPage: STATE.page, lastQaree: serializeQareeSelection() });
    setStatus(nextVal ? `تم تعليم صفحة ${STATE.page} كمراجعة ✓` : `تم إلغاء علامة المراجعة لصفحة ${STATE.page}`);
  };

  // Multi-Qaree dropdown picker events
  const closeQareePopover = () => {
    const pop = $('qareePopover');
    if (!pop.classList.contains('open')) return;
    pop.classList.remove('open');
    if (!STATE.allQarees && STATE.selectedQarees.size === 0) {
      STATE.allQarees = true;
      applyQareeSelectionChange(true);
    }
  };

  $('btnQareePicker').onclick = (e) => {
    e.stopPropagation();
    const pop = $('qareePopover');
    if (pop.classList.contains('open')) closeQareePopover();
    else {
      updateQareePickerUI();
      pop.classList.add('open');
    }
  };
  $('qareePopover').onclick = (e) => e.stopPropagation();
  document.addEventListener('click', closeQareePopover);

  $('btnQareeAll').onclick = () => {
    STATE.allQarees = true;
    STATE.selectedQarees.clear();
    applyQareeSelectionChange(true);
    $('qareePopover').classList.remove('open');
  };

  $('btnQareeClear').onclick = () => {
    STATE.allQarees = false;
    STATE.selectedQarees.clear();
    applyQareeSelectionChange(false);
  };

  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.onclick = () => {
      const valid = new Set(STATE.meta.qarees.map(q => q.code).filter(c => c !== 'ALL'));
      const codes = (btn.dataset.codes || '').split(',').map(c => c.trim()).filter(c => valid.has(c));
      if (!codes.length) return;
      STATE.allQarees = false;
      STATE.selectedQarees = new Set(codes);
      applyQareeSelectionChange(true);
      $('qareePopover').classList.remove('open');
    };
  });

  $('chkSyncPeers').onchange = () => {
    STATE.syncPeers = $('chkSyncPeers').checked;
    buildEntities();
    renderAll();
  };

  $('tolSelect').onchange = () => {
    STATE.tol = parseFloat($('tolSelect').value);
    STATE.selectedKeys.clear();
    buildEntities();
    renderAll();
  };

  $('btnToggleRef').onclick = async () => {
    STATE.showRef = !STATE.showRef;
    $('btnToggleRef').classList.toggle('active', STATE.showRef);
    $('refWrap').classList.toggle('visible', STATE.showRef);
    if (STATE.showRef) {
      const refImg = $('refImg');
      await new Promise((resolve) => {
        refImg.onload = resolve;
        refImg.onerror = resolve;
        refImg.src = `/api/image/ref/${STATE.page}`;
      });
    }
    renderAll();
  };

  $('btnToggleWords').onclick = () => {
    STATE.showWords = !STATE.showWords;
    $('btnToggleWords').classList.toggle('active', STATE.showWords);
    renderAll();
  };

  $('btnPaper').onclick = () => {
    STATE.paperBg = !STATE.paperBg;
    $('mainFrame').classList.toggle('paper', STATE.paperBg);
    $('refFrame').classList.toggle('paper', STATE.paperBg);
  };

  $('btnZoomIn').onclick = () => { STATE.zoom = Math.min(2.6, +(STATE.zoom + 0.15).toFixed(2)); updateZoom(); };
  $('btnZoomOut').onclick = () => { STATE.zoom = Math.max(0.55, +(STATE.zoom - 0.15).toFixed(2)); updateZoom(); };
  $('btnUndo').onclick = undo;
  $('btnRedo').onclick = redo;
  $('btnSnapUnder').onclick = () => snapToNearestWord(false);
  $('btnSnapOver').onclick = () => snapToNearestWord(true);

  // Direct numeric/property edits from inspector
  const applyInspectorChange = async () => {
    const ents = getSelectedEntities();
    if (!ents.length) return;
    const p = ents[0].primary;
    const nx = parseFloat($('inX').value);
    const ny = parseFloat($('inY').value);
    const nw = parseFloat($('inW').value);
    const dx = isNaN(nx) ? 0 : nx - p.x;
    const dy = isNaN(ny) ? 0 : ny - p.y;
    const dw = isNaN(nw) ? 0 : nw - p.w;
    const targets = getTargetItemsForMutation(false);
    const beforeMap = new Map(targets.map(it => [it.id, { ...it }]));
    const newColor = $('inColor').value.trim();
    const newStyle = $('inStyle').value;
    const newCirc = $('inCirc').value.trim();
    const onlyOne = targets.length === 1;
    for (const it of targets) {
      it.x = Math.max(0.002, Math.min(0.994, +(it.x + dx).toFixed(5)));
      it.y = Math.max(0.002, Math.min(0.998, +(it.y + dy).toFixed(5)));
      if (itemKind(it) === 'line') {
        it.w = Math.max(0.008, Math.min(0.999 - it.x, +(it.w + dw).toFixed(5)));
      }
      if (onlyOne) {
        if (newColor) it.c = newColor;
        it.s = newStyle;
        it.circ = newCirc;
      }
    }
    await commitUpdates(beforeMap, targets, 'تعديل الخصائص');
  };
  for (const id of ['inX', 'inY', 'inW', 'inColor', 'inStyle', 'inCirc']) {
    $(id).onchange = applyInspectorChange;
  }

  $('btnDelete').onclick = async () => {
    const targets = getTargetItemsForMutation(false);
    if (!targets.length) return;
    if (targets.length > 1 && !confirm(`سيتم حذف ${targets.length} سجل من farsh.db. هل أنت متأكد؟`)) return;
    const delCopy = targets.map(it => ({ ...it }));
    const ids = targets.map(it => it.id);
    STATE.undoStack.push({ type: 'delete', deleted: delCopy });
    STATE.redoStack = [];
    setStatus('جارٍ الحذف ...', 'saving');
    await apiPost('/api/update', { page: STATE.page, deletes: ids });
    const idSet = new Set(ids);
    STATE.items = STATE.items.filter(it => !idSet.has(it.id));
    STATE.selectedKeys.clear();
    buildEntities();
    setStatus(`تم حذف ${ids.length} سجل ✓`);
    renderAll();
  };

  const insertNewItems = async (specs, label) => {
    setStatus('جارٍ الإضافة ...', 'saving');
    const res = await apiPost('/api/update', { page: STATE.page, inserts: specs });
    const inserted = specs.map((sp, i) => ({ ...sp, id: res.insertedIds[i] }));
    for (const it of inserted) STATE.items.push(it);
    STATE.undoStack.push({ type: 'insert', inserted: inserted.map(x => ({ ...x })) });
    STATE.redoStack = [];
    buildEntities();
    STATE.selectedKeys.clear();
    const firstEnt = STATE.entities.find(e => e.members.some(m => m.id === inserted[0].id));
    if (firstEnt) STATE.selectedKeys.add(firstEnt.key);
    setStatus(`تمت ${label} ✓`);
    renderAll();
  };

  $('btnDuplicate').onclick = async () => {
    const targets = getTargetItemsForMutation(false);
    if (!targets.length) return;
    const specs = targets.map(it => ({
      q: it.q, c: it.c,
      x: Math.min(0.95, +(it.x + 0.015).toFixed(5)),
      y: Math.min(0.98, +(it.y + 0.015).toFixed(5)),
      w: it.w, s: it.s, circ: it.circ,
    }));
    await insertNewItems(specs, 'النسخ');
  };

  $('btnAddLine').onclick = async () => {
    const targetQarees = (STATE.allQarees || STATE.selectedQarees.size === 0)
      ? ['K']
      : getOrderedSelectedCodes();
    const specs = targetQarees.map(q => ({ q, c: '#ff0000', x: 0.45, y: 0.50, w: 0.08, s: 'S', circ: '' }));
    await insertNewItems(specs, targetQarees.length > 1 ? `إضافة خط جديد لـ ${targetQarees.join('+')}` : 'إضافة خط جديد');
  };

  $('btnAddDot').onclick = async () => {
    const targetQarees = (STATE.allQarees || STATE.selectedQarees.size === 0)
      ? ['K']
      : getOrderedSelectedCodes();
    const specs = targetQarees.map(q => ({ q, c: '#ff0000', x: 0.50, y: 0.50, w: 0.05, s: 'S', circ: '4' }));
    await insertNewItems(specs, targetQarees.length > 1 ? `إضافة نقطة جديدة لـ ${targetQarees.join('+')}` : 'إضافة نقطة جديدة');
  };

  $('btnExportPage').onclick = async () => {
    setStatus(`جارٍ تصدير صفحة ${STATE.page} إلى Books ...`, 'saving');
    const res = await apiPost('/api/export', { page: STATE.page });
    setStatus(`تم تصدير صفحة ${res.page} (${res.count} عنصر) → ${res.path} ✓`);
  };

  $('btnExportAll').onclick = async () => {
    setStatus('جارٍ تصدير جميع صفحات الجدول (522 صفحة) إلى Books ...', 'saving');
    const res = await apiPost('/api/export', { all: true });
    setStatus(`تم تصدير ${res.pages} صفحة (${res.totalRows} سجل) + version.json إلى ${res.dir} ✓`);
  };

  $('btnBackup').onclick = async () => {
    setStatus('جارٍ إنشاء نسخة احتياطية ...', 'saving');
    const res = await apiPost('/api/backup', {});
    setStatus('تم حفظ نسخة احتياطية: ' + res.path + ' ✓');
  };

  // Keyboard shortcuts
  window.addEventListener('keydown', async (e) => {
    if (e.key === 'Escape' && $('qareePopover').classList.contains('open')) {
      e.preventDefault();
      $('qareePopover').classList.remove('open');
      if (!STATE.allQarees && STATE.selectedQarees.size === 0) {
        STATE.allQarees = true;
        applyQareeSelectionChange(true);
      }
      return;
    }
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); return undo(); }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') { e.preventDefault(); return redo(); }

    const step = e.shiftKey ? 0.005 : 0.001;
    if (e.key === 'ArrowRight') { e.preventDefault(); return applyDeltaToSelection(step, 0, 0, e.altKey); }
    if (e.key === 'ArrowLeft')  { e.preventDefault(); return applyDeltaToSelection(-step, 0, 0, e.altKey); }
    if (e.key === 'ArrowUp')    { e.preventDefault(); return applyDeltaToSelection(0, -step, 0, e.altKey); }
    if (e.key === 'ArrowDown')  { e.preventDefault(); return applyDeltaToSelection(0, step, 0, e.altKey); }
    if (e.key === ']')          { e.preventDefault(); return applyDeltaToSelection(0, 0, step * 2, e.altKey, 'توسيع العرض'); }
    if (e.key === '[')          { e.preventDefault(); return applyDeltaToSelection(0, 0, -step * 2, e.altKey, 'تضييق العرض'); }
    if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); return $('btnDelete').click(); }
    if (e.key === 'PageDown')   { e.preventDefault(); return loadPage(STATE.page + 1); }
    if (e.key === 'PageUp')     { e.preventDefault(); return loadPage(STATE.page - 1); }
    if (e.key.toLowerCase() === 'w') { e.preventDefault(); return snapToNearestWord(e.shiftKey); }
    if (e.key.toLowerCase() === 'r') { e.preventDefault(); return $('btnToggleRef').click(); }
    if (e.key.toLowerCase() === 'b') { e.preventDefault(); return $('btnToggleWords').click(); }
    if (e.key.toLowerCase() === 'm') { e.preventDefault(); return $('btnReviewed').click(); }
    if (e.key === '+' || e.key === '=') { e.preventDefault(); return $('btnZoomIn').click(); }
    if (e.key === '-') { e.preventDefault(); return $('btnZoomOut').click(); }
  });
}

function applyQareeSelectionChange(persist = true) {
  STATE.selectedKeys.clear();
  buildEntities();
  renderAll();
  if (persist) {
    apiPost('/api/review', { lastPage: STATE.page, lastQaree: serializeQareeSelection() }).catch(() => {});
  }
}

function updateQareePickerUI() {
  const triggerBtn = $('btnQareePicker');
  const triggerText = $('qareeTriggerText');
  const btnAll = $('btnQareeAll');
  const popCount = $('qareePopCount');
  const addHint = $('addTargetHint');
  const codes = getOrderedSelectedCodes();

  if (STATE.allQarees) {
    triggerText.textContent = 'جميع القراء (مجمّع)';
    triggerBtn.title = 'عرض جميع القراء مجمّعين بدون تكرار';
    triggerBtn.classList.remove('multi-active');
    btnAll.classList.add('active');
    popCount.textContent = 'وضع الكل (مجمّع)';
    if (addHint) addHint.textContent = 'تُضاف لـ قالون (K) افتراضياً في وضع الكل (اختر قارئاً أو أكثر للتخصيص).';
  } else if (codes.length === 0) {
    triggerText.textContent = 'لم يُحدَّد قارئ بعد...';
    triggerBtn.title = 'اختر قارئاً واحداً أو أكثر';
    triggerBtn.classList.remove('multi-active');
    btnAll.classList.remove('active');
    popCount.textContent = 'اختر قارئاً واحداً أو أكثر';
    if (addHint) addHint.textContent = 'اختر قارئاً أو أكثر من الأعلى.';
  } else if (codes.length === 1) {
    const q = codes[0];
    triggerText.textContent = STATE.qareeNames[q] || q;
    triggerBtn.title = STATE.qareeNames[q] || q;
    triggerBtn.classList.remove('multi-active');
    btnAll.classList.remove('active');
    popCount.textContent = 'قارئ واحد محدد';
    if (addHint) addHint.textContent = `تُضاف لـ: ${STATE.qareeNames[q] || q} (في منتصف الصفحة).`;
  } else {
    const shortNames = codes.map(c => (STATE.qareeNames[c] || c).replace(/\s*\([^)]+\)\s*$/, ''));
    triggerText.textContent =
      codes.length === 2
        ? `${shortNames[0]} + ${shortNames[1]}`
        : `(${codes.length} قراء): ${codes.join(' + ')}`;
    triggerBtn.title = codes.map(c => STATE.qareeNames[c] || c).join(' • ');
    triggerBtn.classList.add('multi-active');
    btnAll.classList.remove('active');
    popCount.textContent = `${codes.length} قراء محددون معاً`;
    if (addHint) addHint.textContent = `تُضاف معاً لـ (${codes.length} قراء): ${codes.join(' + ')} (في منتصف الصفحة).`;
  }

  // Count marks per Qaree on the current page
  const pageCounts = new Map();
  for (const it of STATE.items) {
    pageCounts.set(it.q, (pageCounts.get(it.q) || 0) + 1);
  }

  document.querySelectorAll('#qareeGrid .qaree-opt').forEach(row => {
    const code = row.dataset.code;
    const isChecked = !STATE.allQarees && STATE.selectedQarees.has(code);
    row.classList.toggle('checked', isChecked);
    const cb = row.querySelector('input[type="checkbox"]');
    if (cb) cb.checked = isChecked;
    const cntEl = row.querySelector('.qaree-opt-cnt');
    if (cntEl) {
      const cnt = pageCounts.get(code) || 0;
      cntEl.textContent = cnt;
      cntEl.classList.toggle('zero', cnt === 0);
    }
  });
}

function buildQareePickerGrid(qarees) {
  const grid = $('qareeGrid');
  grid.innerHTML = '';
  for (const q of qarees) {
    if (q.code === 'ALL') continue;
    const row = document.createElement('label');
    row.className = 'qaree-opt';
    row.dataset.code = q.code;

    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.onchange = () => {
      if (STATE.allQarees) {
        STATE.allQarees = false;
        STATE.selectedQarees.clear();
      }
      if (cb.checked) STATE.selectedQarees.add(q.code);
      else STATE.selectedQarees.delete(q.code);
      applyQareeSelectionChange(STATE.selectedQarees.size > 0);
    };

    const nameSpan = document.createElement('span');
    nameSpan.className = 'qaree-opt-name';
    nameSpan.textContent = q.name;
    nameSpan.title = q.name;

    const onlyBtn = document.createElement('button');
    onlyBtn.type = 'button';
    onlyBtn.className = 'qaree-only-btn';
    onlyBtn.textContent = 'فقط';
    onlyBtn.title = `عرض ${q.name} فقط`;
    onlyBtn.onclick = (e) => {
      e.preventDefault();
      e.stopPropagation();
      STATE.allQarees = false;
      STATE.selectedQarees = new Set([q.code]);
      applyQareeSelectionChange(true);
      $('qareePopover').classList.remove('open');
    };

    const cntSpan = document.createElement('span');
    cntSpan.className = 'qaree-opt-cnt zero';
    cntSpan.textContent = '0';
    cntSpan.title = 'عدد العلامات في هذه الصفحة';

    row.appendChild(cb);
    row.appendChild(nameSpan);
    row.appendChild(onlyBtn);
    row.appendChild(cntSpan);
    grid.appendChild(row);
  }
}

async function init() {
  const meta = await apiGet('/api/meta');
  STATE.meta = meta;
  STATE.reviewedSet = new Set(meta.reviewed || []);
  $('tableBadge').textContent = meta.table;
  $('pageInput').min = meta.pagesFrom;
  $('pageInput').max = meta.pagesTo;
  $('pageRangeLabel').textContent = `/ ${meta.pagesTo}`;
  $('metaFooter').textContent = `farsh.db [${meta.table}] • ${meta.totalRows.toLocaleString()} سجل`;

  meta.qarees.forEach((q, idx) => {
    STATE.qareeNames[q.code] = q.name;
    STATE.qareeOrder[q.code] = idx;
  });
  buildQareePickerGrid(meta.qarees);

  const validCodes = new Set(meta.qarees.map(q => q.code).filter(c => c !== 'ALL'));
  const saved = String(meta.lastQaree || 'ALL').trim();
  if (saved === 'ALL' || !saved) {
    STATE.allQarees = true;
    STATE.selectedQarees.clear();
  } else {
    const codes = saved.split(',').map(c => c.trim()).filter(c => validCodes.has(c));
    if (codes.length) {
      STATE.allQarees = false;
      STATE.selectedQarees = new Set(codes);
    } else {
      STATE.allQarees = true;
      STATE.selectedQarees.clear();
    }
  }
  updateQareePickerUI();

  if (!meta.hasRef) $('btnToggleRef').disabled = true;

  setupPointerEvents();
  setupControls();
  updateZoom();
  await loadPage(meta.lastPage || meta.pagesFrom);
}

init().catch(err => setStatus('فشل تهيئة المحرر: ' + err.message, 'err'));
</script>
</body>
</html>
"""


def make_handler(state: EditorState):
    class FarshEditorHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Quiet standard HTTP logs except errors
            if args and len(args) >= 2 and str(args[1]).startswith(('4', '5')):
                super().log_message(fmt, *args)

        def _send_json(self, obj: Any, status: int = 200):
            body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get('Content-Length', '0'))
            raw = self.rfile.read(length) if length > 0 else b'{}'
            return json.loads(raw.decode('utf-8'))

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == '/' or path == '/index.html':
                body = HTML_PAGE.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == '/api/meta':
                self._send_json(state.get_meta())
                return

            if path.startswith('/api/page/'):
                try:
                    pnum = int(path.split('/')[-1])
                    self._send_json(state.get_page_data(pnum))
                except Exception as exc:
                    self._send_json({'error': str(exc)}, 400)
                return

            if path.startswith('/api/image/'):
                parts = path.strip('/').split('/')
                if len(parts) == 4:
                    kind = parts[2]
                    try:
                        pnum = int(parts[3])
                    except ValueError:
                        self.send_error(400)
                        return
                    img_path = state.resolve_image_path(kind, pnum)
                    if not img_path:
                        self.send_error(404)
                        return
                    ctype, _ = mimetypes.guess_type(img_path)
                    with open(img_path, 'rb') as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header('Content-Type', ctype or 'image/png')
                    self.send_header('Content-Length', str(len(data)))
                    self.send_header('Cache-Control', 'max-age=3600')
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
                if path == '/api/update':
                    self._send_json(state.apply_mutations(payload))
                elif path == '/api/export':
                    p = None if payload.get('all') else int(payload['page'])
                    self._send_json(state.export_json(p))
                elif path == '/api/review':
                    self._send_json(state.update_review(payload))
                elif path == '/api/backup':
                    bak = state.ensure_backup(force=True)
                    self._send_json({'ok': True, 'path': bak})
                else:
                    self.send_error(404)
            except Exception as exc:
                self._send_json({'error': str(exc)}, 500)

    return FarshEditorHandler


def main():
    parser = argparse.ArgumentParser(description='Local Visual Farsh Editor directly connected to farsh.db.')
    parser.add_argument('--edition', default='shmrlyut', choices=list(EDITIONS.keys()))
    parser.add_argument('--table', default='', help='Table name inside farsh.db (default: --edition)')
    parser.add_argument('--ref-table', default='shmrly', help='Reference table in farsh.db for side-by-side comparison')
    parser.add_argument('--ref-pages', default=DEFAULT_SHMRLY_PAGES_DIR, help='Reference Mushaf pages folder')
    parser.add_argument('--farsh-db', default=DEFAULT_FARSH_DB)
    parser.add_argument('--books-farsh', default=DEFAULT_BOOKS_FARSH_DIR)
    parser.add_argument('--words-db', default=DEFAULT_QERAAT_DB)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true', help='Do not auto-open browser')
    parser.add_argument('--include-t', action='store_true', help='Include qaree=T in display (excluded by default)')
    args = parser.parse_args()

    cfg = EDITIONS[args.edition]
    table_name = args.table or cfg.edition_id
    state = EditorState(
        cfg=cfg,
        farsh_db=args.farsh_db,
        table_name=table_name,
        ref_table=args.ref_table,
        ref_pages_dir=args.ref_pages,
        books_farsh_dir=args.books_farsh,
        words_db=args.words_db,
        exclude_qarees=() if args.include_t else ('T',),
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f'http://{args.host}:{args.port}/'
    print(f'Farsh Visual Editor running at {url}')
    print(f'  DB:     {args.farsh_db} (table: {table_name})')
    print(f'  Pages:  {cfg.pages_dir} ({cfg.pages_from}..{cfg.pages_to})')
    print(f'  Export: {os.path.join(args.books_farsh, table_name)}')
    print('Press Ctrl+C to stop.')

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nShutting down Farsh Editor...')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build D:/editions/riwayat/ from verified KFGQPC Uthmanic packages and
cross-validate against D:/Qeraat/QeraatFasrhTools/QeraatSearch/qeraat_data_simple.db.

Outputs:
  D:/editions/riwayat/
    manifest.json
    README.md
    QA_REPORT.md
    counting/counting_maps.json
    <slug>/
      text.json       (compact tuple array: [s,a,j,p1,p2,l1,l2,t])
      font.woff2      (Brotli-compressed from official KFGQPC TTF)
      diffs.json      (for non-hafs narrations: Farsh vs Usul flags from quran_data)
      waqf.json       (warsh only, from wordsall_warsh.waqf_warsh)
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import io
import json
import os
import re
import sqlite3
import ssl
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_KFGQPC_META_ROOT = Path(r"D:\kfgqpc-resources\resources\quran-dev")
DEFAULT_QERAAT_DB = Path(r"D:\Qeraat\QeraatFasrhTools\QeraatSearch\qeraat_data_simple.db")
DEFAULT_OUT_ROOT = Path(r"D:\editions\riwayat")

RIWAYAT_SPECS = [
    {
        "id": "hafs",
        "kfgqpc_folder": "uthmanic-hafs",
        "name_ar": "حفص عن عاصم",
        "name_en": "Hafs 'an 'Asim",
        "imam_ar": "عاصم الكوفي",
        "counting_system": "kufi",
        "basmala_in_fatiha": True,
        "db_col": "R5_2",
        "is_default": True,
        "font_family": "WathkroUthmanicHafs",
    },
    {
        "id": "qalon",
        "kfgqpc_folder": "uthmanic-qaloun",
        "name_ar": "قالون عن نافع",
        "name_en": "Qaloun 'an Nafi'",
        "imam_ar": "نافع المدني",
        "counting_system": "madani2",
        "basmala_in_fatiha": False,
        "db_col": "R1_1",
        "is_default": False,
        "font_family": "WathkroUthmanicQalon",
    },
    {
        "id": "warsh",
        "kfgqpc_folder": "uthmanic-warsh",
        "name_ar": "ورش عن نافع",
        "name_en": "Warsh 'an Nafi'",
        "imam_ar": "نافع المدني",
        "counting_system": "madani2",
        "basmala_in_fatiha": False,
        "db_col": "R1_2",
        "is_default": False,
        "font_family": "WathkroUthmanicWarsh",
    },
    {
        "id": "douri",
        "kfgqpc_folder": "uthmanic-douri",
        "name_ar": "الدوري عن أبي عمرو",
        "name_en": "Ad-Douri 'an Abi 'Amr",
        "imam_ar": "أبو عمرو البصري",
        "counting_system": "madani1",
        "counting_note_ar": "مصحف مجمع الملك فهد لرواية الدوري يعتمد العد المدني الأول (6217 آية) وليس البصري (6204 آية).",
        "basmala_in_fatiha": False,
        "db_col": "R3_1",
        "is_default": False,
        "font_family": "WathkroUthmanicDouri",
    },
    {
        "id": "shoba",
        "kfgqpc_folder": "uthmanic-shuba",
        "name_ar": "شعبة عن عاصم",
        "name_en": "Shu'bah 'an 'Asim",
        "imam_ar": "عاصم الكوفي",
        "counting_system": "kufi",
        "basmala_in_fatiha": True,
        "db_col": "R5_1",
        "is_default": False,
        "font_family": "WathkroUthmanicShoba",
    },
    {
        "id": "susi",
        "kfgqpc_folder": "uthmanic-sousi",
        "name_ar": "السوسي عن أبي عمرو",
        "name_en": "As-Sousi 'an Abi 'Amr",
        "imam_ar": "أبو عمرو البصري",
        "counting_system": "madani1",
        "counting_note_ar": "مصحف مجمع الملك فهد لرواية السوسي يعتمد العد المدني الأول (6217 آية) وليس البصري (6204 آية).",
        "basmala_in_fatiha": False,
        "db_col": "R3_2",
        "is_default": False,
        "font_family": "WathkroUthmanicSusi",
    },
]

COUNTING_SYSTEM_META = {
    "kufi": {"nameAr": "العد الكوفي", "nameEn": "Kufi", "canonicalTotal": 6236},
    "madani2": {"nameAr": "العد المدني الأخير", "nameEn": "Madani II (Late)", "canonicalTotal": 6214},
    "madani1": {"nameAr": "العد المدني الأول", "nameEn": "Madani I (Early)", "canonicalTotal": 6217},
    "basri": {"nameAr": "العد البصري", "nameEn": "Basri", "canonicalTotal": 6204},
}

# Trailing ayah-end mark: NBSP (or space) + KFGQPC PUA glyph OR Arabic-Indic digits
TRAILING_MARK_RE = re.compile(r"[\u00A0\s]*(?:[\uFC00-\uFDFF]|[\u0660-\u0669]+)$")

# Rub'/Hizb ornamental markers inside text (strip only for alignment comparison, KEEP in text.json)
ALIGN_STRIP_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u06DD\u06DE\u06E9\u08D3-\u08FF\u200C-\u200F\u00A0\u202F]"
)

# Flags bitmask for ayah mapping
FLAG_PARTIAL_START = 1
FLAG_PARTIAL_END = 2
FLAG_NO_BASMALA_MATCH = 4  # Target ayah has no Kufi counterpart (not expected except reversed)

FARSH_TAGS = {"farsh", "shahid"}

# Audited word-level overrides for wordsall.basri verified against
# Abu 'Amr ad-Dani's "Al-Bayan fi 'Add Ay al-Qur'an" (turath.io / quranpedia.net).
# Key: wordindex in wordsall, Value: override marker (None=defer to Kufi rasaya, 0=not ayah end, 1=ayah end).
BASRI_WORD_OVERRIDES: dict[int, int | None] = {
    # Surah 52 (At-Tur): Al-Bayan -> Basri=48 (والطور IS counted in Basri)
    67532: None,
    # Surah 56 (Al-Waqi'ah): Al-Bayan -> Basri=97 (وأصحاب اليمين first IS counted; ما أصحاب اليمين IS counted)
    68988: 1,
    68991: None,
    # Surah 65 (At-Talaq): Al-Bayan -> Basri=11 (يجعل له مخرجا is NOT counted in Basri)
    72002: 0,
    # Surah 69 (Al-Haqqah): Al-Bayan -> Basri=51 (الحاقة first is NOT counted; DB had typo 1 instead of 0)
    73101: 0,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_page_range(raw: Any) -> tuple[int, int]:
    s = str(raw).strip()
    if "-" in s:
        parts = s.split("-", 1)
        return int(parts[0].strip()), int(parts[1].strip())
    p = int(s)
    return p, p


def clean_ayah_text(text: str) -> str:
    t = text.strip()
    t = TRAILING_MARK_RE.sub("", t).rstrip()
    return t


def normalize_for_align(text: str) -> str:
    """Aggressive skeleton normalization solely for boundary alignment between riwayat."""
    s = text.replace("\u06DE", " ")  # rub' el hizb
    s = ALIGN_STRIP_RE.sub("", s)
    # Remove isolated hamza/diacritic artifacts used by KFGQPC Warsh/Qalon
    s = s.replace("\u065C", "").replace("\u065E", "").replace("\u06EA", "").replace("\u06EC", "")
    # Unify letters for skeletal match (e.g. ص/س, آ/أ/إ/ٱ/ا, ى/ي/ے/ئ, ؤ/و, ة/ه)
    s = (
        s.replace("ٱ", "ا")
        .replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ء", "")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("ى", "ي")
        .replace("ے", "ي")
        .replace("ة", "ه")
        .replace("ـ", "")
    )
    # Keep only Arabic letters
    s = re.sub(r"[^\u0621-\u064A]", "", s)
    # Collapse repeated alifs (e.g. ا+ا) and strip weak internal alifs for robust matching?
    # Keep consonants + most letters, only normalize common Uthmanic spelling variants
    return s


def skeleton_consonants(text: str) -> str:
    """Even tighter skeleton (drops ا/و/ي hamza carriers that vary in orthography between KFGQPC editions)."""
    s = normalize_for_align(text)
    s = s.replace("ا", "").replace("و", "").replace("ي", "")
    return s


def ensure_archive(spec: dict[str, Any], meta_root: Path, dl_dir: Path) -> tuple[Path, dict[str, Any]]:
    meta_path = meta_root / spec["kfgqpc_folder"] / "metadata.json"
    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    dl = meta["download"]
    expected_sha = meta["checksums"]["computed"]["sha256"]
    expected_md5 = meta["checksums"]["computed"]["md5"]
    zip_path = dl_dir / dl["filename"]

    if zip_path.exists() and zip_path.stat().st_size == dl["size_bytes"]:
        if sha256_file(zip_path) == expected_sha and md5_file(zip_path) == expected_md5:
            return zip_path, meta

    dl_dir.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context()
    last_err = None
    for url in [dl.get("url_cdn"), dl.get("url")]:
        if not url:
            continue
        try:
            print(f"[DOWNLOAD] {spec['id']} <- {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Wathkro-Editions-Builder)"})
            tmp = zip_path.with_suffix(".zip.part")
            with urllib.request.urlopen(req, context=ctx, timeout=180) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(zip_path)
            got_sha = sha256_file(zip_path)
            got_md5 = md5_file(zip_path)
            if got_sha == expected_sha and got_md5 == expected_md5:
                return zip_path, meta
            raise ValueError(f"Checksum mismatch for {zip_path.name}: sha256={got_sha}")
        except Exception as e:
            last_err = e
            print(f"[WARN] {spec['id']} ({url}): {e}", flush=True)
    raise RuntimeError(f"Failed to download {spec['id']}: {last_err}")


def convert_ttf_to_woff2(ttf_bytes: bytes, out_woff2: Path) -> dict[str, Any]:
    font = TTFont(io.BytesIO(ttf_bytes))
    # Extract font metadata before saving
    name_table = font.get("name")
    family = None
    version = None
    if name_table:
        for rec in name_table.names:
            if rec.nameID == 1 and not family:
                family = rec.toUnicode()
            elif rec.nameID == 5 and not version:
                version = rec.toUnicode()
    cmap = font.getBestCmap() or {}
    glyph_count = len(font.getGlyphOrder())
    font.flavor = "woff2"
    out_woff2.parent.mkdir(parents=True, exist_ok=True)
    font.save(str(out_woff2))
    woff2_bytes = out_woff2.read_bytes()
    return {
        "ttfBytes": len(ttf_bytes),
        "ttfSha256": sha256_bytes(ttf_bytes),
        "woff2Bytes": len(woff2_bytes),
        "woff2Sha256": sha256_bytes(woff2_bytes),
        "compressionRatio": round(1 - (len(woff2_bytes) / len(ttf_bytes)), 4),
        "originalFamily": family,
        "fontVersion": version,
        "glyphCount": glyph_count,
        "unicodeCodepoints": len(cmap),
    }


def extract_narration_rows(zip_path: Path) -> tuple[list[list[Any]], dict[str, Any], bytes, str]:
    with zipfile.ZipFile(zip_path) as z:
        json_name = [n for n in z.namelist() if n.lower().endswith(".json")][0]
        ttf_name = [n for n in z.namelist() if n.lower().endswith(".ttf")][0]
        raw_json = z.read(json_name).decode("utf-8-sig")
        data = json.loads(raw_json)
        ttf_bytes = z.read(ttf_name)

    rows: list[list[Any]] = []
    empty_texts = 0
    for r in data:
        s = int(r["sura_no"])
        a = int(r["aya_no"])
        j = int(r["jozz"])
        p1, p2 = parse_page_range(r["page"])
        l1 = int(r["line_start"])
        l2 = int(r["line_end"])
        txt = clean_ayah_text(r["aya_text"])
        if not txt:
            empty_texts += 1
        rows.append([s, a, j, p1, p2, l1, l2, txt])

    info = {
        "jsonEntry": json_name,
        "ttfEntry": ttf_name,
        "totalAyahs": len(rows),
        "emptyTexts": empty_texts,
    }
    return rows, info, ttf_bytes, ttf_name


# ---------------------------------------------------------------------------
# Ayah-counting Alignment (Surah-level exact character skeleton alignment)
# ---------------------------------------------------------------------------

def group_by_surah(rows: list[list[Any]]) -> dict[int, list[tuple[int, str]]]:
    out: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for r in rows:
        out[r[0]].append((r[1], r[7]))
    return out


def align_surah_to_kufi(
    surah: int,
    kufi_ayas: list[tuple[int, str]],
    target_ayas: list[tuple[int, str]],
    target_has_fatiha_basmala: bool,
) -> tuple[list[list[int]], dict[str, Any]]:
    """
    Align target counting ayahs to Kufi ayahs using consonant-skeleton matching.
    Returns:
      mapping: list of [fromKufiAya, toKufiAya, flags] of length len(target_ayas)
      qa: diagnostic dict (ratio, unaligned boundary diffs if any)
    """
    # Special clean case: Surah 1 (Al-Fatiha) when target excludes Basmala
    if surah == 1 and not target_has_fatiha_basmala and len(kufi_ayas) == 7 and len(target_ayas) == 7:
        # Fatiha 1->Kufi 2, 2->3, 3->4, 4->5, 5->6, 6->7(partialEnd), 7->7(partialStart)
        mapping = [
            [2, 2, 0],
            [3, 3, 0],
            [4, 4, 0],
            [5, 5, 0],
            [6, 6, 0],
            [7, 7, FLAG_PARTIAL_END],
            [7, 7, FLAG_PARTIAL_START],
        ]
        return mapping, {"similarity": 1.0, "special": "fatiha_no_basmala", "exactBoundaries": True}

    # Build concatenated consonant skeletons and record character end offsets
    k_parts = [skeleton_consonants(txt) for _, txt in kufi_ayas]
    t_parts = [skeleton_consonants(txt) for _, txt in target_ayas]

    k_stream = "".join(k_parts)
    t_stream = "".join(t_parts)

    k_bounds: list[tuple[int, int]] = []
    pos = 0
    for p in k_parts:
        k_bounds.append((pos, pos + len(p)))
        pos += len(p)

    t_bounds: list[tuple[int, int]] = []
    pos = 0
    for p in t_parts:
        t_bounds.append((pos, pos + len(p)))
        pos += len(p)

    # Identical skeleton and identical count -> fast exact check
    if len(kufi_ayas) == len(target_ayas) and k_stream == t_stream and k_bounds == t_bounds:
        return [[i + 1, i + 1, 0] for i in range(len(target_ayas))], {
            "similarity": 1.0,
            "exactBoundaries": True,
            "identicalToKufi": True,
        }

    # Map each target character index -> matched Kufi character index via SequenceMatcher opcodes
    sm = difflib.SequenceMatcher(None, t_stream, k_stream, autojunk=False)
    blocks = sm.get_matching_blocks()
    ratio = sm.ratio()

    # Build piecewise-linear map t_pos -> k_pos
    t_to_k = [0] * (len(t_stream) + 1)
    prev_t = 0
    prev_k = 0
    for b in blocks:
        # Interpolate unmatched gap proportionally
        gap_t = b.a - prev_t
        gap_k = b.b - prev_k
        if gap_t > 0:
            for i in range(gap_t):
                t_to_k[prev_t + i] = prev_k + round(i * gap_k / gap_t)
        for i in range(b.size):
            t_to_k[b.a + i] = b.b + i
        prev_t = b.a + b.size
        prev_k = b.b + b.size
    t_to_k[len(t_stream)] = len(k_stream)

    def kufi_span_for_range(k_start: int, k_end: int) -> tuple[int, int, int]:
        # Guard empty
        if k_end <= k_start:
            k_end = k_start + 1
        # Collect Kufi ayahs overlapping [k_start, k_end)
        hits = []
        for idx, (ks, ke) in enumerate(k_bounds):
            ov = min(ke, k_end) - max(ks, k_start)
            if ov > 0:
                hits.append((idx + 1, ks, ke, ov))
        if not hits:
            # Fallback to nearest Kufi ayah
            nearest = min(range(len(k_bounds)), key=lambda i: abs(k_bounds[i][0] - k_start)) + 1
            return nearest, nearest, 0
        # Filter out tiny edge jitter from difflib interpolation, NEVER dropping a fully/mostly matched short ayah (e.g. الم, حم, يس)
        filtered = []
        for aya_no, ks, ke, ov in hits:
            k_len = max(1, ke - ks)
            if len(hits) > 1 and ov <= 2 and (ov / k_len) < 0.5:
                continue
            filtered.append((aya_no, ks, ke, ov))
        if not filtered:
            filtered = hits
        first_a, f_ks, f_ke, _ = filtered[0]
        last_a, l_ks, l_ke, _ = filtered[-1]
        flags = 0
        # Partial start if k_start lands significantly inside first Kufi ayah
        if (k_start - f_ks) >= 3 and (f_ke - k_start) >= 3:
            flags |= FLAG_PARTIAL_START
        # Partial end if k_end lands significantly inside last Kufi ayah
        if (k_end - l_ks) >= 3 and (l_ke - k_end) >= 3:
            flags |= FLAG_PARTIAL_END
        return first_a, last_a, flags

    # Boundary-safe snap: snap only when distance <= 1 char and never swallow a short ayah (<= 4 chars)
    k_start_points = {b[0] for b in k_bounds} | {len(k_stream)}
    def safe_snap(pos: int, is_start: bool) -> int:
        if pos in k_start_points:
            return pos
        for idx, (ks, ke) in enumerate(k_bounds):
            if (ke - ks) <= 4:
                continue
            if is_start and abs(pos - ks) == 1:
                return ks
            if (not is_start) and abs(pos - ke) == 1:
                return ke
        return pos

    mapping: list[list[int]] = []
    for (ts, te) in t_bounds:
        ks = safe_snap(t_to_k[ts], is_start=True)
        ke = safe_snap(t_to_k[te], is_start=False)
        fa, la, fl = kufi_span_for_range(ks, ke)
        mapping.append([fa, la, fl])

    # Verify monotonicity of mapping
    mono_ok = all(mapping[i][0] >= mapping[i - 1][0] for i in range(1, len(mapping)))
    return mapping, {
        "similarity": round(ratio, 5),
        "exactBoundaries": ratio >= 0.96 and mono_ok,
        "monotonic": mono_ok,
    }


def extract_wordsall_counting_boundaries(
    conn: sqlite3.Connection,
    col: str,
    overrides: dict[int, int | None] | None = None,
) -> dict[int, list[tuple[int, int, int, int]]]:
    """
    Build per-surah ayah ranges in Kufi terms from wordsall.<col> diff markers (0=not end, 1=end).
    Returns: surah -> list of (fromKufiAya, toKufiAya, flags, endWordindex)
    """
    cur = conn.cursor()
    cur.execute(f"""
        SELECT wordindex, surah, ayah, mshfword, rasaya, {col}
        FROM wordsall
        WHERE (rasaya IS NULL OR rasaya = '1')
        ORDER BY wordindex
    """)
    surah_words: dict[int, list[tuple[int, int, str, str | None, int | None]]] = defaultdict(list)
    for wi, s, a, w, ras, mk in cur.fetchall():
        if overrides and wi in overrides:
            mk = overrides[wi]
        surah_words[s].append((wi, a, w, ras, mk))

    result: dict[int, list[tuple[int, int, int, int]]] = {}
    for s in sorted(surah_words):
        words = surah_words[s]
        # Group word indices per Kufi ayah for partial detection
        kufi_word_bounds: dict[int, tuple[int, int]] = {}
        for idx, (wi, a, w, ras, mk) in enumerate(words):
            if a not in kufi_word_bounds:
                kufi_word_bounds[a] = (idx, idx)
            else:
                kufi_word_bounds[a] = (kufi_word_bounds[a][0], idx)

        ayas: list[tuple[int, int, int, int]] = []
        start_idx = 0
        for idx, (wi, a, w, ras, mk) in enumerate(words):
            # In wordsall, Basmala in Fatiha is ayah 1 (rasaya='1', mk=0). Skip it when it's not counted.
            is_end = False
            if mk == 1:
                is_end = True
            elif mk == 0:
                is_end = False
            elif ras == "1":
                is_end = True
            if is_end:
                # Trim leading Basmala in Fatiha (s==1, a==1) for non-Kufi systems
                if s == 1 and words[start_idx][1] == 1 and words[idx][1] >= 2:
                    while start_idx < idx and words[start_idx][1] == 1:
                        start_idx += 1
                fa = words[start_idx][1]
                la = words[idx][1]
                flags = 0
                if start_idx > kufi_word_bounds[fa][0]:
                    flags |= FLAG_PARTIAL_START
                if idx < kufi_word_bounds[la][1]:
                    flags |= FLAG_PARTIAL_END
                ayas.append((fa, la, flags, wi))
                start_idx = idx + 1
        # Leftover (should not occur for canonical systems)
        if start_idx < len(words):
            fa = words[start_idx][1]
            la = words[-1][1]
            ayas.append((fa, la, FLAG_PARTIAL_START if start_idx > kufi_word_bounds[fa][0] else 0, words[-1][0]))
        result[s] = ayas
    return result


# ---------------------------------------------------------------------------
# Diffs extraction (Farsh vs Usul flags per narration from quran_data)
# ---------------------------------------------------------------------------

def build_kufi_aya_index_lookup(hafs_rows: list[list[Any]]) -> dict[tuple[int, int], int]:
    lookup: dict[tuple[int, int], int] = {}
    for i, r in enumerate(hafs_rows, start=1):
        lookup[(r[0], r[1])] = i
    return lookup


def extract_riwaya_diffs(
    conn: sqlite3.Connection,
    rawi_col: str,
    kufi_idx_lookup: dict[tuple[int, int], int],
    target_id: str,
) -> dict[str, Any]:
    """
    Extract every ayah/word position where rawi_col differs from Hafs (R5_2) in quran_data.
    Classifies each item as:
      - "farsh": tags contain 'farsh' or 'shahid' (may differ in root, meaning, or i'rab!)
      - "usul" : phonetic/orthographic rule (root & i'rab normally shared with Hafs)
    """
    cur = conn.cursor()
    cur.execute(f"""
        SELECT aya_index, sora, aya, wordindex, sub_subject, reading, readingresult, tags, qarees
        FROM quran_data
        WHERE "{rawi_col}" = '1'
          AND (R5_2 IS NULL OR R5_2 != '1')
          AND (tags IS NULL OR tags NOT LIKE '%,nochange,%')
        ORDER BY aya_index, wordindex, id
    """)
    items = []
    farsh_aya_set: set[int] = set()
    usul_aya_set: set[int] = set()
    farsh_count = 0
    usul_count = 0

    for aya_idx, s, a, wi, word, reading, reading_res, tags_raw, qarees in cur.fetchall():
        tag_list = [t.strip() for t in (tags_raw or "").split(",") if t.strip()]
        is_farsh = any(t in FARSH_TAGS for t in tag_list) or not tag_list
        kind = "farsh" if is_farsh else "usul"
        kidx = kufi_idx_lookup.get((s, a), aya_idx)
        if is_farsh:
            farsh_count += 1
            if kidx:
                farsh_aya_set.add(kidx)
        else:
            usul_count += 1
            if kidx:
                usul_aya_set.add(kidx)
        items.append({
            "kIdx": kidx,
            "s": s,
            "a": a,
            "wi": wi,
            "w": word,
            "r": reading_res or reading,
            "k": kind,
            "t": tag_list,
        })

    return {
        "schemaVersion": 1,
        "id": target_id,
        "dbColumn": rawi_col,
        "source": "qeraat_data_simple.db#quran_data",
        "noteAr": "المواضع الموسومة بـ farsh قد يختلف فيها الجذر أو الصرف أو الإعراب عن حفص؛ لا يُعرض تحليل حفص لها كأنه مطابق للرواية.",
        "summary": {
            "totalEntries": len(items),
            "farshEntries": farsh_count,
            "usulEntries": usul_count,
            "farshAyahCount": len(farsh_aya_set),
            "usulAyahCount": len(usul_aya_set),
        },
        "farshAyahIndices": sorted(farsh_aya_set),
        "entries": items,
    }


def extract_warsh_waqf(conn: sqlite3.Connection) -> dict[str, Any]:
    """Extract waqf_warsh stop marks from wordsall_warsh keyed by surah:ayah."""
    cur = conn.cursor()
    cur.execute("""
        SELECT surah, ayah, wordindex, wordsno, mshfword, waqf_warsh
        FROM wordsall_warsh
        WHERE waqf_warsh IS NOT NULL AND TRIM(waqf_warsh) != ''
        ORDER BY surah, ayah, id
    """)
    marks: dict[str, list[list[Any]]] = defaultdict(list)
    total = 0
    for s, a, wi, wno, w, mk in cur.fetchall():
        marks[f"{s}:{a}"].append([wno, w, mk.strip()])
        total += 1
    return {
        "schemaVersion": 1,
        "id": "warsh",
        "source": "qeraat_data_simple.db#wordsall_warsh.waqf_warsh",
        "warningAr": "يُرجى التحقق من سورة النحل آية 123 لأن wordsall_warsh ينقصها تلك الآية (127 آية بدل 128).",
        "totalMarks": total,
        "ayahsWithMarks": len(marks),
        "marks": dict(marks),
    }


# ---------------------------------------------------------------------------
# Inverse counting map builder
# ---------------------------------------------------------------------------

def invert_to_kufi_map(to_kufi_surah: list[list[int]], kufi_count: int) -> list[list[int]]:
    """Build fromKufi mapping: index (kAya-1) -> [firstTargetAya, lastTargetAya, flags]."""
    buckets: list[list[tuple[int, int]]] = [[] for _ in range(kufi_count)]
    for t_idx, (fa, la, fl) in enumerate(to_kufi_surah, start=1):
        for ka in range(max(1, fa), min(kufi_count, la) + 1):
            buckets[ka - 1].append((t_idx, fl))
    inv: list[list[int]] = []
    for hits in buckets:
        if not hits:
            inv.append([0, 0, FLAG_NO_BASMALA_MATCH])
        else:
            ft = hits[0][0]
            lt = hits[-1][0]
            # Inherit partial flag if a single Kufi ayah splits across multiple target ayahs
            fl = 0
            if len(hits) > 1:
                fl = FLAG_PARTIAL_START | FLAG_PARTIAL_END
            else:
                fl = hits[0][1]
            inv.append([ft, lt, fl])
    return inv


def write_json(path: Path, obj: Any, compact: bool = True) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    else:
        raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    path.write_bytes(raw)
    return {"bytes": len(raw), "sha256": sha256_bytes(raw)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Build D:/editions/riwayat/ from verified KFGQPC packages.")
    parser.add_argument("--kfgqpc-meta-root", type=Path, default=DEFAULT_KFGQPC_META_ROOT)
    parser.add_argument("--qeraat-db", type=Path, default=DEFAULT_QERAAT_DB)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--downloads-dir", type=Path, required=True)
    args = parser.parse_args()

    out_root: Path = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    qa_lines: list[str] = []
    qa_warnings: list[str] = []

    raw_rows_by_id: dict[str, list[list[Any]]] = {}
    manifest_riwayat: list[dict[str, Any]] = []

    print("=== Phase 1: Extracting KFGQPC texts & converting TTF -> WOFF2 ===", flush=True)
    for spec in RIWAYAT_SPECS:
        sid = spec["id"]
        zip_path, kmeta = ensure_archive(spec, args.kfgqpc_meta_root, args.downloads_dir)
        rows, info, ttf_bytes, ttf_name = extract_narration_rows(zip_path)
        raw_rows_by_id[sid] = rows

        riwaya_dir = out_root / sid
        riwaya_dir.mkdir(parents=True, exist_ok=True)

        # Write text.json
        text_payload = {
            "schemaVersion": 1,
            "id": sid,
            "nameAr": spec["name_ar"],
            "nameEn": spec["name_en"],
            "countingSystem": spec["counting_system"],
            "totalAyahs": len(rows),
            "basmalaInFatiha": spec["basmala_in_fatiha"],
            "fontFamily": spec["font_family"],
            "source": {
                "provider": "KFGQPC",
                "folder": spec["kfgqpc_folder"],
                "archive": kmeta["download"]["filename"],
                "version": kmeta["release_info"].get("version"),
                "archiveSha256": kmeta["checksums"]["computed"]["sha256"],
                "archiveMd5": kmeta["checksums"]["computed"]["md5"],
            },
            "fields": ["s", "a", "j", "p1", "p2", "l1", "l2", "t"],
            "ayahs": rows,
        }
        text_stat = write_json(riwaya_dir / "text.json", text_payload, compact=True)

        # Convert TTF -> WOFF2
        font_stat = convert_ttf_to_woff2(ttf_bytes, riwaya_dir / "font.woff2")

        print(
            f"  [{sid:5s}] ayahs={len(rows)} | text={text_stat['bytes']/1024:.0f} KB | "
            f"font ttf={font_stat['ttfBytes']/1024:.0f} KB -> woff2={font_stat['woff2Bytes']/1024:.0f} KB "
            f"({font_stat['compressionRatio']*100:.1f}% saved)",
            flush=True,
        )

        entry: dict[str, Any] = {
            "id": sid,
            "nameAr": spec["name_ar"],
            "nameEn": spec["name_en"],
            "imamAr": spec["imam_ar"],
            "countingSystem": spec["counting_system"],
            "basmalaInFatiha": spec["basmala_in_fatiha"],
            "totalAyahs": len(rows),
            "isDefault": spec["is_default"],
            "fontFamily": spec["font_family"],
            "source": text_payload["source"],
            "files": {
                "text": {"path": f"{sid}/text.json", **text_stat},
                "font": {"path": f"{sid}/font.woff2", "bytes": font_stat["woff2Bytes"], "sha256": font_stat["woff2Sha256"], "format": "woff2", "originalTtfBytes": font_stat["ttfBytes"], "originalFamily": font_stat["originalFamily"], "fontVersion": font_stat["fontVersion"], "glyphCount": font_stat["glyphCount"]},
            },
        }
        if "counting_note_ar" in spec:
            entry["countingNoteAr"] = spec["counting_note_ar"]
        manifest_riwayat.append(entry)

    # ------------------------------------------------------------------
    # Phase 2: Build counting_maps.json & cross-validate with wordsall
    # ------------------------------------------------------------------
    print("\n=== Phase 2: Building counting_maps.json & cross-validating ===", flush=True)
    hafs_by_s = group_by_surah(raw_rows_by_id["hafs"])
    shoba_by_s = group_by_surah(raw_rows_by_id["shoba"])
    qalon_by_s = group_by_surah(raw_rows_by_id["qalon"])
    warsh_by_s = group_by_surah(raw_rows_by_id["warsh"])
    douri_by_s = group_by_surah(raw_rows_by_id["douri"])
    susi_by_s = group_by_surah(raw_rows_by_id["susi"])

    # Verify sibling consistency inside KFGQPC
    for label, a_map, b_map in [
        ("hafs vs shoba (kufi)", hafs_by_s, shoba_by_s),
        ("qalon vs warsh (madani2)", qalon_by_s, warsh_by_s),
        ("douri vs susi (madani1)", douri_by_s, susi_by_s),
    ]:
        diffs = [(s, len(a_map[s]), len(b_map[s])) for s in range(1, 115) if len(a_map[s]) != len(b_map[s])]
        if diffs:
            qa_warnings.append(f"تباين داخلي بين {label}: {diffs}")
        else:
            qa_lines.append(f"- تطابق تام 114/114 سورة بين `{label}`.")

    # Align KFGQPC madani2 (qalon) and madani1 (douri) to kufi (hafs)
    conn = sqlite3.connect(str(args.qeraat_db))
    kufi_surah_counts = [len(hafs_by_s[s]) for s in range(1, 115)]

    systems_out: dict[str, Any] = {
        "kufi": {
            **COUNTING_SYSTEM_META["kufi"],
            "source": "kfgqpc:hafs,shoba",
            "totalAyahs": sum(kufi_surah_counts),
            "surahCounts": kufi_surah_counts,
        }
    }
    to_kufi_all: dict[str, dict[str, list[list[int]]]] = {}
    from_kufi_all: dict[str, dict[str, list[list[int]]]] = {}
    counting_audit: dict[str, Any] = {}

    for sys_id, rep_slug, rep_by_s, db_col in [
        ("madani2", "qalon", qalon_by_s, "madani2"),
        ("madani1", "douri", douri_by_s, "madani1"),
    ]:
        db_bounds = extract_wordsall_counting_boundaries(conn, db_col)
        to_kufi_surahs: dict[str, list[list[int]]] = {}
        from_kufi_surahs: dict[str, list[list[int]]] = {}
        surah_counts: list[int] = []
        low_sim: list[tuple[int, float]] = []
        db_mismatches: list[dict[str, Any]] = []
        count_diff_surahs = 0
        boundary_diff_surahs = 0
        merged_count = 0
        split_count = 0
        shifted_count = 0

        for s in range(1, 115):
            k_ayas = hafs_by_s[s]
            t_ayas = rep_by_s[s]
            surah_counts.append(len(t_ayas))

            mapping, qa = align_surah_to_kufi(s, k_ayas, t_ayas, target_has_fatiha_basmala=False)
            if not qa["exactBoundaries"]:
                low_sim.append((s, qa["similarity"]))

            # Compare mapping against wordsall.<db_col>
            db_s = [(fa, la, fl) for (fa, la, fl, _wi) in db_bounds.get(s, [])]
            if len(db_s) != len(mapping):
                db_mismatches.append({
                    "surah": s,
                    "kfgqpcCount": len(mapping),
                    "wordsallCount": len(db_s),
                    "type": "count_mismatch",
                })
            else:
                # Check individual ayah span discrepancies
                span_diffs = []
                for idx, (m_item, d_item) in enumerate(zip(mapping, db_s), start=1):
                    if m_item[0] != d_item[0] or m_item[1] != d_item[1]:
                        span_diffs.append({"aya": idx, "kfgqpc": m_item[:2], "wordsall": list(d_item[:2])})
                if span_diffs:
                    db_mismatches.append({
                        "surah": s,
                        "type": "boundary_mismatch",
                        "diffs": span_diffs[:10],
                        "totalDiffs": len(span_diffs),
                    })
                    # When wordsall has exact count AND identical ayah boundaries, prefer wordsall?
                    # No: keep wordsall strictly as cross-check unless alignment similarity was low!
                    if qa["similarity"] < 0.90:
                        qa_warnings.append(f"تشابه منخفض في {sys_id} سورة {s}: {qa['similarity']}")

            # Determine if this surah differs from Kufi at all
            is_identity = len(mapping) == len(k_ayas) and all(
                m == [i + 1, i + 1, 0] for i, m in enumerate(mapping)
            )
            if not is_identity:
                boundary_diff_surahs += 1
                if len(mapping) != len(k_ayas):
                    count_diff_surahs += 1
                to_kufi_surahs[str(s)] = mapping
                inv = invert_to_kufi_map(mapping, len(k_ayas))
                from_kufi_surahs[str(s)] = inv
                for idx, (fa, la, fl) in enumerate(mapping, start=1):
                    if la > fa:
                        merged_count += 1
                    elif fl & (FLAG_PARTIAL_START | FLAG_PARTIAL_END):
                        split_count += 1
                    elif fa != idx:
                        shifted_count += 1

        systems_out[sys_id] = {
            **COUNTING_SYSTEM_META[sys_id],
            "source": f"kfgqpc:{rep_slug} (verified vs wordsall.{db_col})",
            "totalAyahs": sum(surah_counts),
            "surahCounts": surah_counts,
            "differingSurahsFromKufi": boundary_diff_surahs,
            "countDiffSurahsFromKufi": count_diff_surahs,
        }
        to_kufi_all[sys_id] = to_kufi_surahs
        from_kufi_all[sys_id] = from_kufi_surahs
        counting_audit[sys_id] = {
            "totalAyahs": sum(surah_counts),
            "canonicalTotal": COUNTING_SYSTEM_META[sys_id]["canonicalTotal"],
            "matchesCanonicalTotal": sum(surah_counts) == COUNTING_SYSTEM_META[sys_id]["canonicalTotal"],
            "lowSimilaritySurahs": low_sim,
            "dbMismatches": db_mismatches,
            "stats": {
                "boundaryDiffSurahs": boundary_diff_surahs,
                "countDiffSurahs": count_diff_surahs,
                "mergedAyahs": merged_count,
                "splitAyahs": split_count,
                "shiftedAyahs": shifted_count,
            },
        }
        print(
            f"  [{sys_id:7s}] total={sum(surah_counts)} (canonical={COUNTING_SYSTEM_META[sys_id]['canonicalTotal']}) | "
            f"diffSurahs={boundary_diff_surahs} | dbMismatches={len(db_mismatches)} | lowSim={len(low_sim)}",
            flush=True,
        )

    # Also export basri (relevant to Ad-Douri & As-Sousi) from wordsall + audited Al-Bayan overrides
    # (maki & shami intentionally omitted for now: not relevant to the active 6 narrations)
    for sys_id in ["basri"]:
        db_bounds = extract_wordsall_counting_boundaries(conn, sys_id, overrides=BASRI_WORD_OVERRIDES)
        to_kufi_surahs = {}
        from_kufi_surahs = {}
        surah_counts = []
        diff_surahs = 0
        for s in range(1, 115):
            k_count = len(hafs_by_s[s])
            db_s = [[fa, la, fl] for (fa, la, fl, _wi) in db_bounds.get(s, [])]
            surah_counts.append(len(db_s))
            is_identity = len(db_s) == k_count and all(m == [i + 1, i + 1, 0] for i, m in enumerate(db_s))
            if not is_identity:
                diff_surahs += 1
                to_kufi_surahs[str(s)] = db_s
                from_kufi_surahs[str(s)] = invert_to_kufi_map(db_s, k_count)
        systems_out[sys_id] = {
            **COUNTING_SYSTEM_META[sys_id],
            "source": "wordsall.basri + audited Al-Bayan (ad-Dani) overrides",
            "totalAyahs": sum(surah_counts),
            "surahCounts": surah_counts,
            "differingSurahsFromKufi": diff_surahs,
            "appliedOverrides": {str(k): v for k, v in BASRI_WORD_OVERRIDES.items()},
            "noteAr": "طوبق العد البصري (6204 آية، رواية عاصم الجحدري) مقابل كتاب البيان في عد آي القرآن للإمام أبي عمرو الداني. سورة ص = 85 (الجحدري) و86 عند أيوب بن المتوكل.",
        }
        to_kufi_all[sys_id] = to_kufi_surahs
        from_kufi_all[sys_id] = from_kufi_surahs
        counting_audit[sys_id] = {
            "totalAyahs": sum(surah_counts),
            "canonicalTotal": COUNTING_SYSTEM_META[sys_id]["canonicalTotal"],
            "matchesCanonicalTotal": sum(surah_counts) == COUNTING_SYSTEM_META[sys_id]["canonicalTotal"],
            "audited": True,
            "overridesApplied": len(BASRI_WORD_OVERRIDES),
        }
        print(
            f"  [{sys_id:7s}] total={sum(surah_counts)} (canonical={COUNTING_SYSTEM_META[sys_id]['canonicalTotal']}) "
            f"[audited vs Al-Bayan, {len(BASRI_WORD_OVERRIDES)} overrides]",
            flush=True,
        )

    counting_payload = {
        "schemaVersion": 1,
        "canonicalSystem": "kufi",
        "flags": {
            "1": "PARTIAL_START",
            "2": "PARTIAL_END",
            "4": "NO_KUFI_MATCH",
        },
        "tupleFormat": "[fromAya, toAya, flags]",
        "noteAr": "السور غير المذكورة في toKufi أو fromKufi مطابقة تماماً للعد الكوفي (1:1 بدون أي إزاحة أو دمج أو تقسيم).",
        "systems": systems_out,
        "toKufi": to_kufi_all,
        "fromKufi": from_kufi_all,
    }
    counting_stat = write_json(out_root / "counting" / "counting_maps.json", counting_payload, compact=True)

    # ------------------------------------------------------------------
    # Phase 3: Extract diffs.json (Farsh vs Usul) & warsh waqf.json
    # ------------------------------------------------------------------
    print("\n=== Phase 3: Extracting Farsh/Usul diffs & Warsh waqf ===", flush=True)
    kufi_idx_lookup = build_kufi_aya_index_lookup(raw_rows_by_id["hafs"])
    diffs_audit: dict[str, Any] = {}
    for entry in manifest_riwayat:
        sid = entry["id"]
        spec = next(x for x in RIWAYAT_SPECS if x["id"] == sid)
        if sid == "hafs":
            continue
        diffs_obj = extract_riwaya_diffs(conn, spec["db_col"], kufi_idx_lookup, sid)
        d_stat = write_json(out_root / sid / "diffs.json", diffs_obj, compact=True)
        entry["files"]["diffs"] = {
            "path": f"{sid}/diffs.json",
            **d_stat,
            "summary": diffs_obj["summary"],
        }
        diffs_audit[sid] = diffs_obj["summary"]
        print(
            f"  [{sid:5s}] entries={diffs_obj['summary']['totalEntries']} "
            f"(farsh={diffs_obj['summary']['farshEntries']} across {diffs_obj['summary']['farshAyahCount']} ayahs, "
            f"usul={diffs_obj['summary']['usulEntries']}) | {d_stat['bytes']/1024:.0f} KB",
            flush=True,
        )

        if sid == "warsh":
            waqf_obj = extract_warsh_waqf(conn)
            w_stat = write_json(out_root / sid / "waqf.json", waqf_obj, compact=True)
            entry["files"]["waqf"] = {
                "path": f"{sid}/waqf.json",
                **w_stat,
                "totalMarks": waqf_obj["totalMarks"],
            }
            print(f"  [warsh] waqf.json: {waqf_obj['totalMarks']} marks across {waqf_obj['ayahsWithMarks']} ayahs | {w_stat['bytes']/1024:.0f} KB", flush=True)

    conn.close()

    # ------------------------------------------------------------------
    # Phase 4: Check text anomalies (empty ayahs, fatiha, baqarah, etc.)
    # ------------------------------------------------------------------
    for sid, rows in raw_rows_by_id.items():
        empties = [(r[0], r[1]) for r in rows if not r[7]]
        if empties:
            qa_warnings.append(f"آيات فارغة في {sid}: {empties}")
        # Verify no trailing PUA glyph remains
        leftover_pua = [
            (r[0], r[1]) for r in rows
            if any(0xFC00 <= ord(c) <= 0xFDFF or 0xE000 <= ord(c) <= 0xF8FF for c in r[7])
        ]
        if leftover_pua:
            qa_warnings.append(f"رموز PUA متبقية في {sid}: {len(leftover_pua)} -> {leftover_pua[:5]}")

    # ------------------------------------------------------------------
    # Phase 5: Write manifest.json, README.md, QA_REPORT.md
    # ------------------------------------------------------------------
    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    total_bundle_bytes = counting_stat["bytes"]
    for entry in manifest_riwayat:
        for fmeta in entry["files"].values():
            total_bundle_bytes += fmeta["bytes"]

    manifest = {
        "schemaVersion": 1,
        "generatedAt": now_iso,
        "defaultRiwaya": "hafs",
        "canonicalCountingSystem": "kufi",
        "totalBundleBytes": total_bundle_bytes,
        "countingMaps": {
            "path": "counting/counting_maps.json",
            **counting_stat,
            "systems": list(systems_out.keys()),
        },
        "riwayat": manifest_riwayat,
        "attribution": {
            "textAndFonts": "King Fahd Glorious Qur'an Printing Complex (KFGQPC) — archived via quran-ws/kfgqpc-resources",
            "farshAndCrossValidation": "qeraat_data_simple.db (quran_data, wordsall, wordsall_warsh)",
        },
    }
    write_json(out_root / "manifest.json", manifest, compact=False)

    # Write README.md
    readme_lines = [
        "# حزم الروايات والنصوص والخطوط وعدّ الآي (`riwayat/`)",
        "",
        "حزمة مستضافة محلياً داخل `QuranHolder/Editions` لضمان استمرارية البيانات وعدم الاعتماد على روابط خارجية قد تتوقف.",
        "",
        "## المحتوى",
        "",
        "| المعرّف | الرواية | نظام العدّ | الآيات | حجم النص | حجم الخط (`WOFF2`) | `diffs.json` |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for e in manifest_riwayat:
        f = e["files"]
        d_kb = f"{f['diffs']['bytes']/1024:.0f} KB" if "diffs" in f else "—"
        readme_lines.append(
            f"| `{e['id']}` | {e['nameAr']} | `{e['countingSystem']}` | {e['totalAyahs']} | "
            f"{f['text']['bytes']/1024:.0f} KB | {f['font']['bytes']/1024:.0f} KB | {d_kb} |"
        )
    readme_lines.extend([
        "",
        f"- ملف خرائط عدّ الآي: `counting/counting_maps.json` ({counting_stat['bytes']/1024:.0f} KB).",
        f"- إجمالي حجم `riwayat/` كاملاً: **{total_bundle_bytes/1024/1024:.2f} MB**.",
        "",
        "## تنسيق `text.json`",
        "",
        "كل عنصر في المصفوفة `ayahs` هو صف مضغوط بالترتيب:",
        "`[surah, ayah, jozz, pageStart, pageEnd, lineStart, lineEnd, text]`",
        "",
        "- أُزيلت فقط علامة نهاية الآية اللاحقة (`NBSP + PUA` أو أرقام عربية مثل `٢٨٦` في شعبة `2:286`).",
        "- لم يُغيَّر أي حرف أو حركة أو رمز ضبط عثماني من نص مجمع الملك فهد.",
        "",
        "## المصدر والوثوقية",
        "",
        "- النصوص والخطوط: **مجمع الملك فهد لطباعة المصحف الشريف** (عبر أرشيف `quran-ws/kfgqpc-resources`)، وتم التحقق من بصمات `MD5` و`SHA-256` لكل أرشيف أصلي.",
        "- تصنيف الفروق (`diffs.json` بين `farsh` و`usul`): مستخلص من `qeraat_data_simple.db` لتنبيه التطبيق عند احتمال اختلاف الجذر أو الإعراب أو الصرف عن حفص.",
        "",
        "راجع `QA_REPORT.md` لتفاصيل التدقيق والملاحظات.",
        "",
    ])
    (out_root / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    # Write QA_REPORT.md
    qa_doc = [
        "# تقرير التدقيق والتحقق — `D:\\editions\\riwayat\\`",
        "",
        f"- **تاريخ التوليد (UTC):** `{now_iso}`",
        f"- **الحجم الإجمالي للحزمة:** **{total_bundle_bytes/1024/1024:.2f} MB**",
        f"- **عدد التحذيرات:** {len(qa_warnings)}",
        "",
        "## 1. فحص الاتساق الداخلي لملفات KFGQPC",
        "",
        *qa_lines,
        "",
        "## 2. تدقيق أنظمة عدّ الآي ومطابقتها مع `wordsall`",
        "",
        "| النظام | المصدر | المجموع الفعلي | المجموع المرجعي | مطابق؟ | سور مختلفة عن الكوفي | ملاحظات |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for sys_id, aud in counting_audit.items():
        s_meta = systems_out[sys_id]
        match_str = "نعم" if aud["matchesCanonicalTotal"] else "**لا**"
        diff_s = s_meta.get("differingSurahsFromKufi", 0)
        note = ""
        if aud.get("preliminary"):
            note = "أولي من `wordsall` — يحتاج تحققاً من مصدر رسمي"
        elif aud.get("audited"):
            note = f"تمت مراجعته مقابل «البيان» للداني ({aud['overridesApplied']} تصحيحات)"
        elif aud.get("dbMismatches"):
            note = f"{len(aud['dbMismatches'])} تباين مع `wordsall`"
        else:
            note = "تطابق تام مع `wordsall`"
        src_label = (
            "wordsall + البيان للداني" if aud.get("audited")
            else ("KFGQPC" if not aud.get("preliminary") else "wordsall")
        )
        qa_doc.append(
            f"| `{sys_id}` | {src_label} | "
            f"{aud['totalAyahs']} | {aud['canonicalTotal']} | {match_str} | {diff_s} | {note} |"
        )

    qa_doc.extend([
        "",
        "### ملاحظات مهمة في أنظمة العدّ",
        "",
        "- **الدوري والسوسي (`douri`, `susi`)**: إصدارات مجمع الملك فهد تعتمد **العد المدني الأول (`6217` آية)**، وليس العد البصري (`6204` آية). لذلك فإن ربطهما في `manifest.json` هو `madani1`.",
        "- **قالون وورش (`qalon`, `warsh`)**: يعتمدان **العد المدني الأخير (`6214` آية)** بتطابق تام 114/114 سورة.",
        "- **حفص وشعبة (`hafs`, `shoba`)**: يعتمدان **العد الكوفي (`6236` آية)** بتطابق تام 114/114 سورة.",
        "- **سورة الفاتحة**: في غير الكوفي، البسملة غير معدودة آية مستقلة؛ آية 1 = `الحمد لله رب العالمين` (تقابل الكوفي 2)، وتُقسم آية 7 الكوفية إلى آيتين (6 و7).",
        "- **عيوب مرصودة في `qeraat_data_simple.db`**:",
        "  - `wordsall.madani2` يعطي 6213 بدل 6214 بسبب خطأ علامة في **سورة الطلاق (65)**: وجود `0` على كلمة `مَخۡرَجٗا` (wordindex `72002`). خريطة `madani2` لدينا مبنية من نص KFGQPC الرسمي الصحيح (12 آية).",
        "  - **تصحيحات العدّ البصري الموثّقة مقابل «البيان» للداني (`BASRI_WORD_OVERRIDES`):**",
        "    - **سورة الطور (`52:1` `وَالطُّورِ`، `wi=67532`):** إزالة `basri=0` ← المجموع **48** بدل 47.",
        "    - **سورة الواقعة (`56:27` `الْيَمِينِ`، `wi=68988`/`68991`):** إثبات الأولى `basri=1` وإزالة `basri=0` من الثانية ← المجموع **97** بدل 95.",
        "    - **سورة الطلاق (`65:2` `مَخْرَجًا`، `wi=72002`):** إضافة `basri=0` ← المجموع **11** بدل 12.",
        "    - **سورة الحاقة (`69:1` `الْحَاقَّةُ`، `wi=73101`):** تصحيح `basri=1` إلى `0` ← المجموع **51** بدل 52/53.",
        "    - **سورة ص (`38`):** **85** آية (رواية عاصم الجحدري المعتمدة في مجموع `6204`؛ وتُروى 86 عند أيوب بن المتوكل).",
        "  - تم استبعاد `maki` (ابن كثير) و`shami` (ابن عامر) حالياً لعدم ارتباطهما بالروايات الست النشطة.",
        "  - `wordsall_warsh` ينقصه الآية **16:123** (النحل 127 بدل 128)؛ لم نستخدمه لنص ورش (النص الرسمي من KFGQPC كامل 6214 آية).",
        "  - `wordsall_qalon` مزاح `wordindex` فيه بـ 7 كلمات عن `wordsall`؛ لم نستخدمه لنص قالون (النص الرسمي من KFGQPC كامل 6214 آية).",
        "  - **شعبة `2:286`**: في ملف KFGQPC تنتهي بـ `\\xa0٢٨٦` (أرقام عربية) بدلاً من رمز PUA، وقد عُولجت تلقائياً في التنظيف.",
        "",
        "### تفاصيل أي تباين بين `counting_maps.json` و`wordsall`",
        "",
    ])
    any_mm = False
    for sys_id in ["madani2", "madani1"]:
        mms = counting_audit[sys_id]["dbMismatches"]
        if mms:
            any_mm = True
            qa_doc.append(f"#### `{sys_id}`")
            for mm in mms:
                qa_doc.append(f"- سورة {mm['surah']} (`{mm['type']}`): `{json.dumps(mm, ensure_ascii=False)}`")
        ls = counting_audit[sys_id]["lowSimilaritySurahs"]
        if ls:
            qa_doc.append(f"- سور بتشابه محاذاة < 0.96 في `{sys_id}`: `{ls}`")
    if not any_mm:
        qa_doc.append("- لا توجد أي تباينات.")

    qa_doc.extend([
        "",
        "## 3. ملخص فروقات الفرش والأصول (`diffs.json`)",
        "",
        "| الرواية | عمود DB | إجمالي المواضع | مواضع `farsh` | آيات `farsh` (كوفي) | مواضع `usul` |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for e in manifest_riwayat:
        sid = e["id"]
        if sid in diffs_audit:
            da = diffs_audit[sid]
            spec = next(x for x in RIWAYAT_SPECS if x["id"] == sid)
            qa_doc.append(
                f"| `{sid}` | `{spec['db_col']}` | {da['totalEntries']} | "
                f"{da['farshEntries']} | {da['farshAyahCount']} | {da['usulEntries']} |"
            )

    qa_doc.extend([
        "",
        "## 4. التحقق من الخطوط (`TTF -> WOFF2`)",
        "",
        "| الرواية | اسم الخط الأصلي | `TTF` | `WOFF2` | نسبة الضغط | عدد المحارف |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for e in manifest_riwayat:
        f = e["files"]["font"]
        pct = (1 - f["bytes"] / f["originalTtfBytes"]) * 100
        qa_doc.append(
            f"| `{e['id']}` | `{f['originalFamily']}` | {f['originalTtfBytes']/1024:.0f} KB | "
            f"{f['bytes']/1024:.0f} KB | {pct:.1f}% | {f['glyphCount']} |"
        )

    if qa_warnings:
        qa_doc.extend(["", "## 5. التحذيرات المرصودة", ""])
        for w in qa_warnings:
            qa_doc.append(f"- {w}")
    else:
        qa_doc.extend(["", "## 5. التحذيرات المرصودة", "", "- لا توجد تحذيرات حرجة."])

    (out_root / "QA_REPORT.md").write_text("\n".join(qa_doc) + "\n", encoding="utf-8")

    print(f"\n=== DONE! Total bundle: {total_bundle_bytes/1024/1024:.2f} MB | Warnings: {len(qa_warnings)} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

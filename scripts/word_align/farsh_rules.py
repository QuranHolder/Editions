"""
Declarative Visual Encoding & Rule Engine for Quran Qira'at Farsh Lines (خطوط الفرش).

Encodes the complete historical visual methodology across all 24 Qaree codes in Wathkro:
  - Color (`c`): rule/category-specific hex color per Qaree (aligned with tagsmaster,
    woordcoordinates.sql, tayseer10.json, and the handcrafted Shamrly/Madina references).
  - Shape:
      * Horizontal line (`circ=''`), or line with Rawi circle (`circ='1'` right = Rawi 1,
        `circ='2'` left = Rawi 2).
      * Dotted/dashed line (`s='D'`) when a rule has two opinions/faces (بخلف / وجهان).
      * Standalone circle (`circ='4'`), solid (`s='S'`) or hollow (`s='H'`) for specific
        rules (e.g., dropped verse-end vs Kofi, conditional haa/meem vowel, Durrah agreement).
      * Text badge (`circ='ص'|'ج'|'م'|'ق'|'لا'|'ع'`) for Waqf Mushaf (`Q`).
  - Horizontal placement (`anchor`):
      * 'full'    : spans the full word [x, x + w].
      * 'between' : bridges the junction between word `wi` and `wi+1` for two-word wasl rules
                    (e.g., "أنتم إلا", "أنا أخوك", idgham, 2hamz2, two-word nakl).
      * 'end'     : near the end of the Arabic word (= left edge `x` in LTR coordinates) for
                    end-of-word rules (taklel/imala on ى/ا, imalah ة, haasela, haasakt, marsom,
                    meemsela, yaaend, yaafath, yaasokon).
      * 'start'   : near the beginning of the Arabic word (= right edge `x + w - seg_w`) for
                    initial-letter rules (single-word nakl on الـ).
      * 'letter:<chars>' : locates the actual target Arabic letter inside `rawword` (RTL) so
                    multi-rule words like "الآخرة" for Warsh place nakl (الـ) on the right,
                    badal (آ) in the middle, and raatarkek (ر) near the left!
  - Vertical placement (`vpos`):
      * 'under'   : immediately below word bottom (`y_bottom + dy`).
      * 'center'  : mid-word / lower-body circle (`y_bottom - 0.12*h`).
      * 'above'   : above word (`y_bottom - 0.78*h`, for hoomoo/marsom/waqf/Durrah circles).
  - Multi-rule de-collision:
      * Deduplicates identical marks per `(qaree, wordindex, color, style, circle, anchor)`.
      * Vertically offsets overlapping horizontal lines on the same word so every rule stays visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# All 24 supported Farsh Qaree codes matching Wathkro's FARSH_QAREE_LIST
ALL_QAREES: Tuple[str, ...] = (
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'O', 'P', 'Q', 'R', 'S', 'T', 'U',
    'W', 'X', 'Y', 'Z',
)

# Verse-end counting school (عدّ الآي) per Qaree code -> column in `wordsall`
# Column value 0 = dropped vs Kofi (hollow circle '#8B0000', 'H', '4')
# Column value 1 = added vs Kofi   (solid circle  '#8B0000', 'S', '4')
VERSE_COUNT_SCHOOL: Dict[str, str] = {
    'K': 'madani1',
    'J': 'madani1',
    'A': 'madani2',
    'R': 'madani2',
    'W': 'madani2',
    'B': 'maki',
    'C': 'basri',
    'D': 'basri',
    'G': 'basri',
    'Y': 'basri',
    'P': 'basri',
    'I': 'shami',
    'H': 'shami',
    'Z': 'shami',
    'O': 'shami',
}

# Tags that are never drawn as Farsh lines on their own
SKIP_TAGS_GLOBAL: Set[str] = {'basmala', 'nochange'}

# Tags indicating end-of-word phenomena (left edge in RTL coordinates)
END_ANCHOR_TAGS: Set[str] = {
    'taklel', 'imalah', 'haasela', 'haasakt', 'marsom', 'meemsela',
    'yaaend', 'yaaend1', 'yaaendw', 'yaafath', 'yaasokon', 'damwasla',
}

# Tags indicating two-word connection (wasl) when sub_subject contains a space
WASL_BETWEEN_TAGS: Set[str] = {
    'idgham', 'idghamk', 'idghamn', 'ikhfaa', '2hamz2', 'nakl',
    'meemsela', 'sakt', 'damwasla', 'haasela',
}


@dataclass(frozen=True)
class WordBox:
    """Normalized word bounding box from `coordinates/<edition>/words/<page>.json`."""
    wordindex: int
    surah: int
    ayah: int
    wordsno: int
    page: int
    x: float        # Left edge [0..1]
    y_bottom: float # Bottom edge [0..1] (y=0 top of page)
    w: float        # Width [0..1]
    h: float        # Line/box height [0..1]

    @property
    def y_top(self) -> float:
        return max(0.0, self.y_bottom - self.h)

    @property
    def x_right(self) -> float:
        return min(1.0, self.x + self.w)


@dataclass(frozen=True)
class QiraatRow:
    """Single parsed row from `qeraat_data_simple.db` -> `quran_data`."""
    id: int
    aya_index: int
    sora: int
    aya: int
    wordindex: int
    wordsno: int
    sub_subject: str
    reading: str
    tags: frozenset[str]
    # Individual rawi flags (True if non-null/truthy)
    r1_1: bool  # قالون
    r1_2: bool  # ورش
    r2_1: bool  # البزي
    r2_2: bool  # قنبل
    r3_1: bool  # الدوري (أبو عمرو)
    r3_2: bool  # السوسي
    r4_1: bool  # هشام
    r4_2: bool  # ابن ذكوان
    r5_1: bool  # شعبة
    r5_2: bool  # حفص
    r6_1: bool  # خلف (حمزة)
    r6_2: bool  # خلاد
    r7_1: bool  # أبو الحارث
    r7_2: bool  # الدوري (الكسائي)
    r8_1: bool  # ابن وردان
    r8_2: bool  # ابن جماز
    r9_1: bool  # رويس
    r9_2: bool  # روح
    r10_1: bool # إسحاق
    r10_2: bool # إدريس
    # Metadata joined from wordsall (for wordsno < 999)
    rawword: str
    waqf_madina: Optional[str]
    waqf_shmrly: Optional[str]

    @property
    def has_khulf(self) -> bool:
        """True if the reading text indicates two faces / خلف."""
        r = self.reading
        return ('بخلف' in r) or ('وجهان' in r) or ('بوجهين' in r)

    @property
    def is_two_words(self) -> bool:
        return ' ' in self.sub_subject.strip()

    @property
    def ends_with_alif_yaa(self) -> bool:
        s = self.sub_subject.strip()
        if not s:
            return False
        return s[-1] in ('ى', 'ا', 'ي', 'ة', 'ه')

    @property
    def is_waqf_position(self) -> bool:
        """True if this word is at a verse end ('ر') or has a Mushaf waqf sign."""
        return bool(self.waqf_madina or self.waqf_shmrly)

    @property
    def is_ayah_end(self) -> bool:
        return self.waqf_madina == 'ر' or self.waqf_shmrly == 'ر'


@dataclass
class RawMark:
    """Intermediate logical Farsh mark attached to a word before final geometry & de-collision."""
    qaree: str
    wordindex: int
    color: str
    style: str = 'S'      # 'S' solid, 'D' dashed, 'H' hollow circle
    circle: str = ''      # '' line, '1' right circle, '2' left circle, '4' standalone circle, or waqf text
    anchor: str = 'full'  # 'full' | 'start' | 'center' | 'end' | 'between' | 'letter:<chars>'
    vpos: str = 'under'   # 'under' | 'center' | 'above'
    width_mode: str = 'word'  # 'word' | 'half' | 'third' | 'fixed' | 'dot'
    dy_extra: float = 0.0
    priority: int = 50    # lower = closer to word baseline when stacking multiple marks


def _rawi_circle(r1: bool, r2: bool) -> str:
    """Return '1' (right circle) for Rawi 1 only, '2' (left circle) for Rawi 2 only, '' for both."""
    if r1 and not r2:
        return '1'
    if r2 and not r1:
        return '2'
    return ''


def _style_for(row: QiraatRow, allow_dashed: bool = True, default: str = 'S') -> str:
    if allow_dashed and row.has_khulf:
        return 'D'
    return default


def _is_meem_sela_only(row: QiraatRow) -> bool:
    """True if this row is solely a general meem-al-jam' sela rule (ignored for K/B/J)."""
    non_meta = row.tags - {'shahid', 'nochange'}
    if non_meta == {'meemsela'}:
        return True
    r = row.reading.strip()
    if r in (
        'بصلة ميم الجمع وصلا.',
        'بصلة ميم الجمع وصلا بخلف.',
        'بضم ميم الجمع، ووصلها بواو لفظية.',
        'قرأ بصلة ميم الجمع وصلا.',
        'قرأ بصلة ميم الجمع وصلاً بخلف عنه.',
    ):
        return True
    return False


def _is_waqf_hamza_only(row: QiraatRow) -> bool:
    non_meta = row.tags - {'shahid', 'nochange'}
    return bool(non_meta) and non_meta.issubset({'waqfhamza', 'waqfhesham', 'waqfhesha'})


def _imala_anchor(row: QiraatRow) -> str:
    s = row.sub_subject.strip()
    if s and s[-1] in ('ى', 'ا'):
        return 'end'
    return 'letter:اىي'


# =============================================================================
# Per-Qaree Rule Evaluators
# =============================================================================

def _eval_qalon(row: QiraatRow, out: List[RawMark]) -> None:
    """K: قالون عن نافع (R1_1)."""
    if not row.r1_1 or row.r5_2:
        return
    if _is_meem_sela_only(row):
        return
    tags = row.tags
    if 'haasokon' in tags:
        out.append(RawMark('K', row.wordindex, '#8B0000', 'S', '', 'full', 'under', 'word', priority=20))
        return
    if 'damwasla' in tags:
        out.append(RawMark('K', row.wordindex, '#007FFF', 'S', '4', 'between' if row.is_two_words else 'end', 'center', 'dot', priority=25))
        return
    if 'idgham' in tags:
        out.append(RawMark('K', row.wordindex, '#007FFF', _style_for(row), '', 'between' if row.is_two_words else 'full', 'under', 'word', priority=25))
        return
    if 'taklel' in tags or 'imala' in tags:
        out.append(RawMark('K', row.wordindex, '#00FFFF', _style_for(row), '', 'end', 'under', 'fixed', priority=30))
        return
    # General Farsh / 2hamz1 / 2hamz2 / yaafath / yaaend / etc.
    anchor = 'between' if (row.is_two_words and bool(tags & {'2hamz2', 'idgham'})) else ('end' if bool(tags & END_ANCHOR_TAGS) else 'full')
    out.append(RawMark('K', row.wordindex, '#FF0000', _style_for(row), '', anchor, 'under', 'word', priority=40))


def _eval_warsh_family(row: QiraatRow, qaree: str, out: List[RawMark]) -> None:
    """
    Warsh family (R1_2):
      - A: ورش الشاطبية (all rules: nakl, badal, raatarkek, taklel, ibdal, meemsela, leenhamz, lamtaghlez, idgham, damwasla, farsh)
      - R: ورش قصر البدل (same as A, WITHOUT badal and WITHOUT taklel-with-khulf)
      - W: ورش الأصبهاني (nakl, ibdal, meemsela, idgham, damwasla, farsh — NO badal, NO taklel, NO raatarkek, NO lamtaghlez, NO leenhamz)
    Multi-rule words like "الآخرة" emit separate marks at distinct letter slots (start / center / end)!
    """
    if not row.r1_2 or row.r5_2:
        return
    tags = row.tags
    emitted_usul = False

    # 1. النقل (nakl) -> bright azure #007FFF
    if 'nakl' in tags:
        anchor = 'between' if row.is_two_words else 'start'
        out.append(RawMark(qaree, row.wordindex, '#007FFF', _style_for(row), '', anchor, 'under', 'fixed', priority=10))
        emitted_usul = True

    # 2. ثلاثة البدل (badal) -> pink #FF78FF (Shatibiyyah A only)
    # Skip on two-word meemsela rows like "لهم آمنوا" because the second word ("آمنوا") has its own badal row.
    if 'badal' in tags and qaree == 'A' and not (row.is_two_words and 'meemsela' in tags):
        out.append(RawMark(qaree, row.wordindex, '#FF78FF', _style_for(row), '', 'letter:آأإاؤئء', 'under', 'fixed', dy_extra=-0.002, priority=15))
        emitted_usul = True

    # 3. ترقيق الراء (raatarkek) -> orange #FF8C00 (A & R)
    if 'raatarkek' in tags and qaree in ('A', 'R'):
        out.append(RawMark(qaree, row.wordindex, '#FF8C00', _style_for(row), '', 'letter:ر', 'under', 'third', dy_extra=-0.002, priority=20))
        emitted_usul = True

    # 4. التقليل (taklel / imala) -> #40E0D0 dashed (بخلف, A only) or #00FFFF solid (A & R)
    if ('taklel' in tags or 'imala' in tags) and qaree in ('A', 'R'):
        if row.has_khulf:
            if qaree == 'A':
                out.append(RawMark(qaree, row.wordindex, '#40E0D0', 'D', '', _imala_anchor(row), 'under', 'fixed', priority=22))
                emitted_usul = True
            else:
                # For R (قصر البدل), taklel-with-khulf is omitted (fath only), don't fall through to farsh
                emitted_usul = True
        else:
            out.append(RawMark(qaree, row.wordindex, '#00FFFF', 'S', '', _imala_anchor(row), 'under', 'fixed', priority=22))
            emitted_usul = True

    # 5. تغليظ اللام (lamtaghlez) -> purple #800080 (A & R)
    if 'lamtaghlez' in tags and qaree in ('A', 'R'):
        st = 'D' if (row.has_khulf or 'ترقيق' in row.reading) else 'S'
        out.append(RawMark(qaree, row.wordindex, '#800080', st, '', 'letter:ل', 'under', 'half', priority=24))
        emitted_usul = True

    # 6. مد اللين المهموز (leenhamz) -> magenta #FF00FF (A & R)
    if 'leenhamz' in tags and qaree in ('A', 'R'):
        out.append(RawMark(qaree, row.wordindex, '#FF00FF', 'S', '', 'center', 'under', 'half', priority=26))
        emitted_usul = True

    # 7. الإبدال (ibdal) -> lime green #32CD32 (A, R) / #008800 (W)
    if 'ibdal' in tags:
        col = '#008800' if qaree == 'W' else '#32CD32'
        out.append(RawMark(qaree, row.wordindex, col, _style_for(row), '', 'full', 'under', 'word', priority=28))
        emitted_usul = True

    # 8. صلة ميم الجمع قبل همزة القطع (meemsela) -> olive #808000 (all Warsh: 887 places)
    if 'meemsela' in tags:
        out.append(RawMark(qaree, row.wordindex, '#808000', _style_for(row), '', 'between' if row.is_two_words else 'end', 'under', 'fixed', dy_extra=-0.002, priority=30))
        emitted_usul = True

    # 9. الإدغام وضم الساكن (idgham / damwasla) -> blue #0000FF
    if 'idgham' in tags:
        out.append(RawMark(qaree, row.wordindex, '#0000FF', _style_for(row), '', 'between' if row.is_two_words else 'full', 'under', 'word', priority=32))
        emitted_usul = True
    if 'damwasla' in tags:
        out.append(RawMark(qaree, row.wordindex, '#0000FF', 'S', '4', 'between' if row.is_two_words else 'end', 'above', 'dot', priority=33))
        emitted_usul = True

    # For W (Asbahani), skip Shatibiyyah-only usul tags if no other farsh tag exists
    if qaree == 'W' and not emitted_usul:
        shatibiyyah_only = {'badal', 'raatarkek', 'taklel', 'imala', 'lamtaghlez', 'leenhamz'}
        remaining = tags - shatibiyyah_only - {'shahid', 'nochange'}
        if not remaining:
            return

    # For R (Qasr Badal), skip pure badal rows
    if qaree == 'R' and not emitted_usul:
        remaining = tags - {'badal', 'shahid', 'nochange'}
        if not remaining:
            return

    # 10. الفرش العام (farsh / 2hamz1 / 2hamz2 / yaafath / yaaend / etc.) -> red #FF0000
    # Emit red line if no usul was emitted OR if explicit farsh/2hamz/yaa tag co-occurs with usul
    farsh_co = tags & {'farsh', '2hamz1', '2hamz2', '1hamz1', 'yaafath', 'yaasokon', 'yaaend', 'yaaendw', 'yaaend1', 'tasheel', 'ishmam'}
    if (not emitted_usul) or farsh_co:
        # Don't double-emit red on pure ibdal+raatarkek or pure nakl+badal
        if not emitted_usul or farsh_co:
            anchor = 'between' if (row.is_two_words and '2hamz2' in tags) else ('end' if bool(tags & END_ANCHOR_TAGS) else 'full')
            out.append(RawMark(qaree, row.wordindex, '#FF0000', _style_for(row), '', anchor, 'under', 'word', priority=45))


def _eval_ibn_katheer(row: QiraatRow, out: List[RawMark]) -> None:
    """B: ابن كثير المكي (البزي R2_1، قنبل R2_2)."""
    if not (row.r2_1 or row.r2_2) or row.r5_2:
        return
    if _is_meem_sela_only(row):
        return
    circ = _rawi_circle(row.r2_1, row.r2_2)
    tags = row.tags
    if 'haasela' in tags:
        out.append(RawMark('B', row.wordindex, '#32CD32', _style_for(row), circ, 'end', 'under', 'half', priority=15))
        return
    if 'serat' in tags:
        out.append(RawMark('B', row.wordindex, '#00FFFF', 'S', circ or '2', 'full', 'under', 'word', priority=18))
        return
    if 'marsom' in tags:
        out.append(RawMark('B', row.wordindex, '#FF6820', 'S', '4', 'end', 'above', 'dot', priority=20))
        return
    if 'haasakt' in tags:
        out.append(RawMark('B', row.wordindex, '#FF6820', _style_for(row), circ or '1', 'end', 'under', 'word', priority=22))
        return
    anchor = 'between' if (row.is_two_words and bool(tags & {'2hamz2', 'idgham'})) else ('end' if bool(tags & END_ANCHOR_TAGS) else 'full')
    out.append(RawMark('B', row.wordindex, '#FF0000', _style_for(row), circ, anchor, 'under', 'word', priority=40))


def _eval_abu_amro_family(row: QiraatRow, qaree: str, out: List[RawMark]) -> None:
    """
    Abu Amr family:
      - C: أبو عمرو البصري (الدوري R3_1 + السوسي R3_2)
      - D: الدوري عن أبي عمرو (R3_1 only)
      - G: السوسي عن أبي عمرو (R3_2 only)
    """
    if row.r5_2:
        return
    if qaree == 'D':
        if not row.r3_1:
            return
        circ = '1' if (row.r3_1 and not row.r3_2) else ''
    elif qaree == 'G':
        if not row.r3_2:
            return
        circ = '2' if (row.r3_2 and not row.r3_1) else ''
    else:  # C
        if not (row.r3_1 or row.r3_2):
            return
        circ = _rawi_circle(row.r3_1, row.r3_2)

    tags = row.tags
    # 1. الإدغام الكبير (السوسي) -> #007FFF circle '4' (or line with '2')
    if 'idghamk' in tags:
        out.append(RawMark(qaree, row.wordindex, '#007FFF', _style_for(row), '4', 'between' if row.is_two_words else 'end', 'center', 'dot', priority=10))
        return
    # 2. الإبدال (السوسي) -> #009900 line with '2'
    if 'ibdal' in tags:
        out.append(RawMark(qaree, row.wordindex, '#009900', _style_for(row), circ or '2', 'full', 'under', 'word', priority=15))
        return
    # 3. الإمالة -> #00FFFF circle '4' (both) or line with '1'/'2' (rawi-specific)
    if 'imala' in tags:
        if circ:
            out.append(RawMark(qaree, row.wordindex, '#00FFFF', _style_for(row), circ, _imala_anchor(row), 'under', 'half', priority=18))
        else:
            out.append(RawMark(qaree, row.wordindex, '#00FFFF', 'S', '4', _imala_anchor(row), 'center', 'dot', priority=18))
        return
    # 4. التقليل -> brown #993300 line
    if 'taklel' in tags:
        out.append(RawMark(qaree, row.wordindex, '#993300', _style_for(row), circ, _imala_anchor(row), 'under', 'half', priority=20))
        return
    # 5. إسكان الهاء (وهو/فهو) -> purple #800080
    if 'haasokon' in tags:
        out.append(RawMark(qaree, row.wordindex, '#800080', 'S', '', 'full', 'under', 'word', priority=22))
        return
    # 6. كسر الهاء والميم وصلا (heemee) -> hollow blue circle #0000FF 'H' '4'
    if 'heemee' in tags:
        out.append(RawMark(qaree, row.wordindex, '#0000FF', 'H', '4', 'end', 'above', 'dot', priority=24))
        return
    # 7. الإدغام الصغير -> blue #0000FF
    if 'idgham' in tags:
        out.append(RawMark(qaree, row.wordindex, '#0000FF', _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=26))
        return
    # 8. مرسوم الخط (الوقف بالهاء) -> orange dot #FF6820 'S' '4'
    if 'marsom' in tags:
        out.append(RawMark(qaree, row.wordindex, '#FF6820', 'S', '4', 'end', 'above', 'dot', priority=28))
        return
    # 9. فرش عام -> red #FF0000
    anchor = 'between' if (row.is_two_words and '2hamz2' in tags) else ('end' if bool(tags & END_ANCHOR_TAGS) else 'full')
    out.append(RawMark(qaree, row.wordindex, '#FF0000', _style_for(row), circ, anchor, 'under', 'word', priority=40))


def _eval_ibn_amer_family(row: QiraatRow, qaree: str, out: List[RawMark]) -> None:
    """
    Ibn Amer family:
      - I: ابن عامر (هشام R4_1 + ابن ذكوان R4_2)
      - H: هشام عن ابن عامر (R4_1 only)
      - Z: ابن ذكوان عن ابن عامر (R4_2 only)
    """
    if row.r5_2:
        return
    if qaree == 'H':
        if not row.r4_1:
            return
        circ = '1' if (row.r4_1 and not row.r4_2) else ''
    elif qaree == 'Z':
        if not row.r4_2:
            return
        circ = '2' if (row.r4_2 and not row.r4_1) else ''
    else:  # I
        if not (row.r4_1 or row.r4_2):
            return
        circ = _rawi_circle(row.r4_1, row.r4_2)

    tags = row.tags
    # 1. وقف هشام (waqfhesham / waqfhesha)
    if 'waqfhesham' in tags or 'waqfhesha' in tags:
        if qaree != 'Z':
            if row.is_waqf_position:
                # Prominent teal line at actual stop/ayah-end positions (~167 places)
                out.append(RawMark(qaree, row.wordindex, '#408080', 'S', '1', 'end', 'under', 'half', priority=15))
            else:
                # Subtle olive-yellow line for all other hamza-end positions (~1,124 places)
                out.append(RawMark(qaree, row.wordindex, '#B3B300', 'S', '1', 'end', 'under', 'half', priority=55))
        # If row has ONLY waqfhesham/waqfhamza tags, stop here; otherwise continue for co-occurring farsh!
        if _is_waqf_hamza_only(row):
            return

    # 2. الإمالة -> #00FFFF (mostly Ibn Thakwan '2', some Hesham '1')
    if 'imala' in tags:
        out.append(RawMark(qaree, row.wordindex, '#00FFFF', _style_for(row), circ, _imala_anchor(row), 'under', 'half', dy_extra=0.003, priority=18))
        return
    # 3. الإشمام -> #FF8040
    if 'ishmam' in tags:
        out.append(RawMark(qaree, row.wordindex, '#FF8040', _style_for(row), circ, 'full', 'under', 'word', priority=20))
        return
    # 4. الإدغام -> #0000FF
    if 'idgham' in tags:
        out.append(RawMark(qaree, row.wordindex, '#0000FF', _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=24))
        return
    # 5. فرش عام -> #FF0000
    anchor = 'between' if (row.is_two_words and '2hamz2' in tags) else ('end' if bool(tags & END_ANCHOR_TAGS) else 'full')
    out.append(RawMark(qaree, row.wordindex, '#FF0000', _style_for(row), circ, anchor, 'under', 'word', priority=40))


def _eval_shoba(row: QiraatRow, out: List[RawMark]) -> None:
    """S: شعبة عن عاصم (R5_1)."""
    if not row.r5_1 or row.r5_2:
        return
    tags = row.tags
    if 'imala' in tags:
        out.append(RawMark('S', row.wordindex, '#00FFFF', _style_for(row), '', _imala_anchor(row), 'under', 'half', priority=18))
        return
    if 'idgham' in tags:
        out.append(RawMark('S', row.wordindex, '#007FFF', _style_for(row), '', 'between' if row.is_two_words else 'full', 'under', 'word', priority=22))
        return
    anchor = 'end' if bool(tags & END_ANCHOR_TAGS) else 'full'
    out.append(RawMark('S', row.wordindex, '#FF0000', _style_for(row), '', anchor, 'under', 'word', priority=40))


def _eval_hamza(row: QiraatRow, out: List[RawMark]) -> None:
    """M: حمزة الزيات (خلف R6_1، خلاد R6_2)."""
    if not (row.r6_1 or row.r6_2) or row.r5_2:
        return
    circ = _rawi_circle(row.r6_1, row.r6_2)
    tags = row.tags
    emitted = False

    # 1. ترك الغنة لخلف (idghamn) -> lavender/periwinkle circle #8080FF 'S' '4'
    if 'idghamn' in tags:
        out.append(RawMark('M', row.wordindex, '#8080FF', 'S', '4', 'between' if row.is_two_words else 'end', 'center', 'dot', priority=10))
        emitted = True

    # 2. السكت (sakt) -> green line #32CD32 (deduped across R6_1 & R6_2 per word)
    if 'sakt' in tags:
        out.append(RawMark('M', row.wordindex, '#32CD32', 'S', '', 'between' if row.is_two_words else 'start', 'under', 'fixed', priority=12))
        emitted = True

    # 3. الإمالة -> cyan circle #00FFFF 'S' '4'
    if 'imala' in tags:
        out.append(RawMark('M', row.wordindex, '#00FFFF', 'S', '4', _imala_anchor(row), 'center', 'dot', priority=15))
        emitted = True

    # 4. التقليل -> orange line #FF9900
    if 'taklel' in tags:
        out.append(RawMark('M', row.wordindex, '#FF9900', _style_for(row), '', _imala_anchor(row), 'under', 'fixed', priority=17))
        emitted = True

    # 5. ضم الهاء (عليهم/إليهم/لديهم: hoomoo) -> solid blue dot #0000FF 'S' '4' above
    if 'hoomoo' in tags:
        out.append(RawMark('M', row.wordindex, '#0000FF', 'S', '4', 'end', 'above', 'dot', priority=20))
        emitted = True

    # 6. ضم الهاء والميم وصلا (hoomoow) -> hollow blue dot #0000FF 'H' '4' above
    if 'hoomoow' in tags:
        out.append(RawMark('M', row.wordindex, '#0000FF', 'H', '4', 'end', 'above', 'dot', priority=22))
        emitted = True

    # 7. الإدغام -> blue line #0000FF
    if 'idgham' in tags:
        out.append(RawMark('M', row.wordindex, '#0000FF', _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=24))
        emitted = True

    # 8. إشمام الصاد (صراط لخلف) -> red line with '1'
    if 'ishmam' in tags:
        out.append(RawMark('M', row.wordindex, '#FF0000', 'S', circ or '1', 'full', 'under', 'word', priority=26))
        emitted = True

    # 9. وقف حمزة عند رؤوس الآي (waqfhamza where ayah end) -> olive line #808000
    if 'waqfhamza' in tags and row.is_ayah_end:
        out.append(RawMark('M', row.wordindex, '#808000', 'S', '', 'full', 'under', 'word', dy_extra=0.004, priority=30))
        emitted = True

    # 10. الفرش العام (skip pure waqfhamza/waqfhesham on non-stop words)
    if _is_waqf_hamza_only(row):
        return
    if not emitted or bool(tags & {'farsh', 'haadam', 'yaasokon', 'yaafath', 'yaaend'}):
        if 'farsh' in tags or not emitted:
            anchor = 'end' if bool(tags & END_ANCHOR_TAGS) else 'full'
            out.append(RawMark('M', row.wordindex, '#FF0000', _style_for(row), circ, anchor, 'under', 'word', priority=40))


def _eval_kisai(row: QiraatRow, out: List[RawMark]) -> None:
    """E: الكسائي (أبو الحارث R7_1، الدوري R7_2)."""
    if not (row.r7_1 or row.r7_2) or row.r5_2:
        return
    circ = _rawi_circle(row.r7_1, row.r7_2)
    tags = row.tags

    # 1. إمالة هاء التأنيث (imalah) -> #32CD32 dot (or #00FFFF for non-khulf / #32CD32 for khulf; madina uses #32CD32 S 4)
    if 'imalah' in tags:
        col = '#32CD32' if row.has_khulf else '#00FFFF'
        out.append(RawMark('E', row.wordindex, col, 'S', '4', 'end', 'center', 'dot', priority=12))
        if not (tags - {'imalah', 'shahid', 'nochange'}):
            return

    # 2. الإمالة (imala) -> #32CD32 line (both) or #32CD32 with '2' (Dori)
    if 'imala' in tags:
        out.append(RawMark('E', row.wordindex, '#32CD32', _style_for(row), circ, _imala_anchor(row), 'under', 'half', priority=15))
        return

    # 3. إسكان الهاء (haasokon) -> purple #800080
    if 'haasokon' in tags:
        out.append(RawMark('E', row.wordindex, '#800080', 'S', '', 'full', 'under', 'word', priority=20))
        return

    # 4. ضم الهاء والميم وصلا (hoomoow) -> solid blue dot #0000FF 'S' '4' above
    if 'hoomoow' in tags:
        out.append(RawMark('E', row.wordindex, '#0000FF', 'S', '4', 'end', 'above', 'dot', priority=22))
        return

    # 5. الإشمام (ishmam: قيل/غيض...) -> brown-red #A52A2A
    if 'ishmam' in tags:
        out.append(RawMark('E', row.wordindex, '#A52A2A', _style_for(row), circ, 'full', 'under', 'word', dy_extra=-0.003, priority=24))
        return

    # 6. الإدغام -> blue #0000FF
    if 'idgham' in tags:
        out.append(RawMark('E', row.wordindex, '#0000FF', _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=26))
        return

    # 7. الضم وصلا (damwasla) -> azure dot #007FFF 'S' '4'
    if 'damwasla' in tags:
        out.append(RawMark('E', row.wordindex, '#007FFF', 'S', '4', 'between' if row.is_two_words else 'end', 'center', 'dot', priority=28))
        return

    # 8. فرش عام -> red #FF0000
    anchor = 'end' if bool(tags & END_ANCHOR_TAGS) else 'full'
    out.append(RawMark('E', row.wordindex, '#FF0000', _style_for(row), circ, anchor, 'under', 'word', priority=40))


def _eval_abu_jafar(row: QiraatRow, out: List[RawMark]) -> None:
    """J: أبو جعفر المدني (ابن وردان R8_1، ابن جماز R8_2)."""
    if not (row.r8_1 or row.r8_2) or row.r5_2:
        return
    if _is_meem_sela_only(row):
        return
    circ = _rawi_circle(row.r8_1, row.r8_2)
    tags = row.tags

    # 1. الإخفاء عند الغين والخاء (ikhfaa) -> azure #007FFF
    if 'ikhfaa' in tags:
        out.append(RawMark('J', row.wordindex, '#007FFF', _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=14))
        return

    # 2. الإبدال (ibdal) -> green #32CD32
    if 'ibdal' in tags:
        out.append(RawMark('J', row.wordindex, '#32CD32', _style_for(row), circ, 'full', 'under', 'word', priority=16))
        return

    # 3. إسكان الهاء (haasokon) -> purple #800080
    if 'haasokon' in tags:
        out.append(RawMark('J', row.wordindex, '#800080', 'S', '', 'full', 'under', 'word', priority=20))
        return

    # 4. الإدغام -> blue #0000FF
    if 'idgham' in tags:
        out.append(RawMark('J', row.wordindex, '#0000FF', _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=24))
        return

    # 5. السكت على حروف الهجاء (saktharf) -> orange #FF8C00
    if 'saktharf' in tags:
        out.append(RawMark('J', row.wordindex, '#FF8C00', 'S', '', 'full', 'under', 'word', priority=26))
        return

    # 6. فرش / تسهيل / همزتان / ياءات -> red #FF0000
    anchor = 'between' if (row.is_two_words and '2hamz2' in tags) else ('end' if bool(tags & END_ANCHOR_TAGS) else 'full')
    out.append(RawMark('J', row.wordindex, '#FF0000', _style_for(row), circ, anchor, 'under', 'word', priority=40))


def _eval_yaqoob(row: QiraatRow, out: List[RawMark]) -> None:
    """Y: يعقوب الحضرمي (رويس R9_1، روح R9_2)."""
    if not (row.r9_1 or row.r9_2) or row.r5_2:
        return
    circ = _rawi_circle(row.r9_1, row.r9_2)
    tags = row.tags

    # 1. هاء السكت (haasakt) -> orange dot #FF8C00 'S' '4'
    if 'haasakt' in tags:
        out.append(RawMark('Y', row.wordindex, '#FF8C00', 'S', '4', 'end', 'center', 'dot', priority=12))
        if not (tags - {'haasakt', 'shahid', 'nochange'}):
            return

    # 2. ضم هاء الضمير (hoomoo / haadam) -> solid blue dot #0000FF 'S' '4' above
    if 'hoomoo' in tags or 'haadam' in tags:
        out.append(RawMark('Y', row.wordindex, '#0000FF', 'S', '4', 'end', 'above', 'dot', priority=16))
        return

    # 3. كسر الهاء والميم (heemee) -> hollow blue dot #0000FF 'H' '4'
    if 'heemee' in tags:
        out.append(RawMark('Y', row.wordindex, '#0000FF', 'H', '4', 'end', 'above', 'dot', priority=18))
        return

    # 4. إثبات الياء الزائدة (yaaend / yaaend1 / yaaendw) -> indigo #4B0082
    if tags & {'yaaend', 'yaaend1', 'yaaendw'}:
        out.append(RawMark('Y', row.wordindex, '#4B0082', _style_for(row), circ, 'end', 'under', 'word', priority=20))
        return

    # 5. الإمالة / التقليل -> green #32CD32
    if 'imala' in tags or 'taklel' in tags:
        out.append(RawMark('Y', row.wordindex, '#32CD32', _style_for(row), circ, _imala_anchor(row), 'under', 'half', priority=22))
        return

    # 6. الإشمام (قيل...) -> brown-red #A52A2A
    if 'ishmam' in tags:
        out.append(RawMark('Y', row.wordindex, '#A52A2A', _style_for(row), circ, 'full', 'under', 'word', priority=24))
        return

    # 7. صراط بالسين (رويس) -> cyan #00FFFF with '1'
    if 'serat' in tags:
        out.append(RawMark('Y', row.wordindex, '#00FFFF', 'S', circ or '1', 'full', 'under', 'word', priority=26))
        return

    # 8. مرسوم الخط (الوقف بالهاء) -> green dot #32CD32 'S' '4' above
    if 'marsom' in tags:
        out.append(RawMark('Y', row.wordindex, '#32CD32', 'S', '4', 'end', 'above', 'dot', priority=28))
        return

    # 9. الإدغام الكبير / الصغير -> #007FFF / #0000FF
    if 'idghamk' in tags:
        out.append(RawMark('Y', row.wordindex, '#007FFF', _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=30))
        return
    if 'idgham' in tags:
        out.append(RawMark('Y', row.wordindex, '#0000FF', _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=30))
        return

    # 10. فرش عام -> red #FF0000
    anchor = 'between' if (row.is_two_words and '2hamz2' in tags) else ('end' if bool(tags & END_ANCHOR_TAGS) else 'full')
    out.append(RawMark('Y', row.wordindex, '#FF0000', _style_for(row), circ, anchor, 'under', 'word', priority=40))


def _eval_khalaf10(row: QiraatRow, out: List[RawMark]) -> None:
    """F: خلف العاشر (إسحاق R10_1، إدريس R10_2)."""
    if not (row.r10_1 or row.r10_2) or row.r5_2:
        return
    circ = _rawi_circle(row.r10_1, row.r10_2)
    tags = row.tags

    # 1. الإمالة -> cyan dot #00FFFF 'S' '4' (or line if rawi-specific)
    if 'imala' in tags:
        if circ:
            out.append(RawMark('F', row.wordindex, '#00FFFF', _style_for(row), circ, _imala_anchor(row), 'under', 'half', priority=14))
        else:
            out.append(RawMark('F', row.wordindex, '#00FFFF', 'S', '4', _imala_anchor(row), 'center', 'dot', priority=14))
        return

    # 2. ضم الهاء والميم وصلا / ضم الهاء -> solid blue dot #0000FF 'S' '4' above
    if 'hoomoow' in tags or 'haadam' in tags:
        out.append(RawMark('F', row.wordindex, '#0000FF', 'S', '4', 'end', 'above', 'dot', priority=18))
        return

    # 3. الإدغام -> blue #0000FF
    if 'idgham' in tags:
        out.append(RawMark('F', row.wordindex, '#0000FF', _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=22))
        return

    # 4. الإشمام -> brown-red #A52A2A
    if 'ishmam' in tags:
        out.append(RawMark('F', row.wordindex, '#A52A2A', _style_for(row), circ, 'full', 'under', 'word', priority=24))
        return

    # 5. فرش عام -> red #FF0000
    anchor = 'end' if bool(tags & END_ANCHOR_TAGS) else 'full'
    out.append(RawMark('F', row.wordindex, '#FF0000', _style_for(row), circ, anchor, 'under', 'word', priority=40))


# =============================================================================
# Combined / Group Qarees (U, X, P, O, L, T)
# =============================================================================

def _eval_ashab_sela(row: QiraatRow, out: List[RawMark]) -> None:
    """
    U: أصحاب الصلة (قالون K + ابن كثير B + أبو جعفر J).
    Color legend (matches shmrly U):
      - #FF00FF: صلة هاء الضمير لابن كثير (haasela)
      - #FF8C00: إسكان الهاء لقالون وأبي جعفر (haasokon)
      - #007FFF: إخفاء أبي جعفر (ikhfaa)
      - #00FFFF: إبدال أبي جعفر (ibdal)
      - #FF0000: فرش قالون (K)
      - #00FF00: فرش ابن كثير (B)
      - #0000FF: فرش أبي جعفر (J)
    """
    if row.r5_2 or _is_meem_sela_only(row):
        return
    has_k = row.r1_1
    has_b = row.r2_1 or row.r2_2
    has_j = row.r8_1 or row.r8_2
    if not (has_k or has_b or has_j):
        return
    tags = row.tags
    if has_b and 'haasela' in tags:
        out.append(RawMark('U', row.wordindex, '#FF00FF', _style_for(row), '', 'end', 'under', 'half', priority=14))
        return
    if (has_k or has_j) and 'haasokon' in tags:
        out.append(RawMark('U', row.wordindex, '#FF8C00', 'S', '', 'full', 'under', 'word', priority=16))
        return
    if has_j and 'ikhfaa' in tags:
        out.append(RawMark('U', row.wordindex, '#007FFF', _style_for(row), '', 'between' if row.is_two_words else 'full', 'under', 'word', priority=18))
        return
    if has_j and 'ibdal' in tags:
        out.append(RawMark('U', row.wordindex, '#00FFFF', _style_for(row), '', 'full', 'under', 'word', priority=20))
        return
    # Farsh per member (stacked cleanly if multiple share same word)
    anchor = 'between' if (row.is_two_words and '2hamz2' in tags) else ('end' if bool(tags & END_ANCHOR_TAGS) else 'full')
    st = _style_for(row)
    if has_k:
        out.append(RawMark('U', row.wordindex, '#FF0000', st, '', anchor, 'under', 'word', priority=30))
    if has_b:
        out.append(RawMark('U', row.wordindex, '#00FF00', st, _rawi_circle(row.r2_1, row.r2_2), anchor, 'under', 'word', priority=35))
    if has_j:
        out.append(RawMark('U', row.wordindex, '#0000FF', st, _rawi_circle(row.r8_1, row.r8_2), anchor, 'under', 'word', priority=40))


def _eval_kisai_khalaf(row: QiraatRow, out: List[RawMark]) -> None:
    """
    X: الكسائي وخلف العاشر (E + F) — matches woordcoordinates.sql lines 1523–1600 & madina X:
      - إمالة هاء التأنيث للكسائي: #32CD32 S 4
      - إمالة الكسائي: #32CD32 S '' (أو '2' للدوري)
      - إمالة خلف: #00FFFF S 4
      - إدغام متفق عليه (E+F): #0000FF, للكسائي فقط: #8080FF
      - ضم الهاء والميم (hoomoow): #0000FF S 4
      - إسكان الهاء للكسائي: #800080
      - إشمام الكسائي: #A52A2A
      - فرش متفق (E+F): #800080 | فرش الكسائي فقط: #FF0000 | فرش خلف فقط: #FF00FF
    """
    if row.r5_2:
        return
    has_e = row.r7_1 or row.r7_2
    has_f = row.r10_1 or row.r10_2
    if not (has_e or has_f):
        return
    tags = row.tags
    circ_e = _rawi_circle(row.r7_1, row.r7_2) if has_e else ''
    circ_f = _rawi_circle(row.r10_1, row.r10_2) if has_f else ''

    if has_e and 'imalah' in tags:
        out.append(RawMark('X', row.wordindex, '#32CD32', 'S', '4', 'end', 'center', 'dot', priority=12))
        if not (tags - {'imalah', 'shahid', 'nochange'}):
            return
    if 'imala' in tags:
        if has_e:
            out.append(RawMark('X', row.wordindex, '#32CD32', _style_for(row), circ_e, _imala_anchor(row), 'under', 'half', priority=15))
        if has_f:
            out.append(RawMark('X', row.wordindex, '#00FFFF', 'S', '4', _imala_anchor(row), 'center', 'dot', priority=16))
        return
    if 'hoomoow' in tags or (has_f and 'haadam' in tags):
        out.append(RawMark('X', row.wordindex, '#0000FF', 'S', '4', 'end', 'above', 'dot', priority=20))
        return
    if 'idgham' in tags:
        col = '#0000FF' if (has_e and has_f) else ('#8080FF' if has_e else '#0000FF')
        circ = '' if (has_e and has_f) else (circ_e if has_e else circ_f)
        out.append(RawMark('X', row.wordindex, col, _style_for(row), circ, 'between' if row.is_two_words else 'full', 'under', 'word', priority=24))
        return
    if has_e and 'ishmam' in tags:
        out.append(RawMark('X', row.wordindex, '#A52A2A', _style_for(row), circ_e, 'full', 'under', 'word', priority=26))
        return
    if has_e and 'haasokon' in tags:
        out.append(RawMark('X', row.wordindex, '#FF0000', 'S', '1', 'full', 'under', 'word', priority=28))
        return

    anchor = 'end' if bool(tags & END_ANCHOR_TAGS) else 'full'
    if has_e and has_f:
        out.append(RawMark('X', row.wordindex, '#800080', _style_for(row), '', anchor, 'under', 'word', priority=36))
    elif has_e:
        out.append(RawMark('X', row.wordindex, '#FF0000', _style_for(row), circ_e, anchor, 'under', 'word', priority=38))
    else:
        out.append(RawMark('X', row.wordindex, '#FF00FF', _style_for(row), circ_f, anchor, 'under', 'word', priority=40))


def _eval_basryan(row: QiraatRow, out: List[RawMark]) -> None:
    """
    P: البصريان (أبو عمرو C + يعقوب Y) — matches shmrly P color legend:
      - أصول أبي عمرو: idghamk (#007FFF S '2'), ibdal (#009300 S '2'), taklel (#8B4510),
        imala (#00FFFF S '4'/'1'/'2'), idgham (#0000FF), heemee (#0000FF H '4')
      - أصول يعقوب: haasakt (#FF8C00 S '4'), hoomoo/haadam (#0000FF S '4'),
        yaaend (#4B0082), serat (#00FFFF S '1'), ishmam (#A52A2A S '1')
      - الفرش: متفق (C+Y) = #8000FF | أبو عمرو فقط = #FF0000 | يعقوب فقط = #A52A2A
    """
    if row.r5_2:
        return
    has_c = row.r3_1 or row.r3_2
    has_y = row.r9_1 or row.r9_2
    if not (has_c or has_y):
        return
    tags = row.tags
    circ_c = _rawi_circle(row.r3_1, row.r3_2) if has_c else ''
    circ_y = _rawi_circle(row.r9_1, row.r9_2) if has_y else ''

    if has_c and 'idghamk' in tags:
        out.append(RawMark('P', row.wordindex, '#007FFF', _style_for(row), '2', 'between' if row.is_two_words else 'end', 'under', 'word', priority=10))
        return
    if has_c and 'ibdal' in tags:
        out.append(RawMark('P', row.wordindex, '#009300', _style_for(row), '2', 'full', 'under', 'word', priority=12))
        return
    if has_y and 'haasakt' in tags:
        out.append(RawMark('P', row.wordindex, '#FF8C00', 'S', '4', 'end', 'center', 'dot', priority=14))
        if not (tags - {'haasakt', 'shahid', 'nochange'}):
            return
    if has_y and ('hoomoo' in tags or 'haadam' in tags):
        out.append(RawMark('P', row.wordindex, '#0000FF', 'S', '4', 'end', 'above', 'dot', priority=16))
        return
    if 'heemee' in tags:
        out.append(RawMark('P', row.wordindex, '#0000FF', 'H', '4', 'end', 'above', 'dot', priority=18))
        return
    if 'imala' in tags:
        if has_c and not circ_c:
            out.append(RawMark('P', row.wordindex, '#00FFFF', 'S', '4', _imala_anchor(row), 'center', 'dot', priority=20))
        else:
            out.append(RawMark('P', row.wordindex, '#00FFFF', _style_for(row), circ_c or circ_y, _imala_anchor(row), 'under', 'half', priority=20))
        return
    if 'taklel' in tags:
        out.append(RawMark('P', row.wordindex, '#8B4510', _style_for(row), circ_c if has_c else circ_y, _imala_anchor(row), 'under', 'half', priority=22))
        return
    if 'idgham' in tags:
        out.append(RawMark('P', row.wordindex, '#0000FF', _style_for(row), '' if (has_c and has_y) else (circ_c or circ_y), 'between' if row.is_two_words else 'full', 'under', 'word', priority=24))
        return
    if has_y and (tags & {'yaaend', 'yaaend1', 'yaaendw'}) and not has_c:
        out.append(RawMark('P', row.wordindex, '#4B0082', _style_for(row), circ_y, 'end', 'under', 'word', priority=26))
        return
    if 'marsom' in tags:
        out.append(RawMark('P', row.wordindex, '#FF6820', 'S', '4', 'end', 'above', 'dot', priority=28))
        return
    if has_y and 'serat' in tags:
        out.append(RawMark('P', row.wordindex, '#00FFFF', 'S', '1', 'full', 'under', 'word', priority=29))
        return

    anchor = 'between' if (row.is_two_words and '2hamz2' in tags) else ('end' if bool(tags & END_ANCHOR_TAGS) else 'full')
    if has_c and has_y:
        out.append(RawMark('P', row.wordindex, '#8000FF', _style_for(row), '', anchor, 'under', 'word', priority=36))
    elif has_c:
        out.append(RawMark('P', row.wordindex, '#FF0000', _style_for(row), circ_c, anchor, 'under', 'word', priority=38))
    else:
        out.append(RawMark('P', row.wordindex, '#A52A2A', _style_for(row), circ_y, anchor, 'under', 'word', priority=40))


def _eval_asem_amer(row: QiraatRow, out: List[RawMark]) -> None:
    """
    O: عاصم وابن عامر (شعبة S + ابن عامر I) — matches shmrly O color legend:
      - وقف هشام: #808000 S '1'
      - إمالة ابن ذكوان/هشام: #00FFFF S '2'/'1'
      - إدغام: #0000FF
      - إشمام: #FF8040
      - فرش شعبة (S): #32CD32
      - فرش ابن عامر (I): #FF0000
    """
    if row.r5_2:
        return
    has_s = row.r5_1
    has_i = row.r4_1 or row.r4_2
    if not (has_s or has_i):
        return
    tags = row.tags
    circ_i = _rawi_circle(row.r4_1, row.r4_2) if has_i else ''

    if has_i and ('waqfhesham' in tags or 'waqfhesha' in tags):
        out.append(RawMark('O', row.wordindex, '#808000', 'S', '1', 'end', 'under', 'half', priority=50 if not row.is_waqf_position else 16))
        if _is_waqf_hamza_only(row):
            return
    if 'imala' in tags:
        if has_i:
            out.append(RawMark('O', row.wordindex, '#00FFFF', _style_for(row), circ_i, _imala_anchor(row), 'under', 'half', priority=18))
        if has_s:
            out.append(RawMark('O', row.wordindex, '#32CD32', _style_for(row), '', _imala_anchor(row), 'under', 'half', priority=20))
        return
    if 'idgham' in tags:
        out.append(RawMark('O', row.wordindex, '#0000FF', _style_for(row), '' if (has_s and has_i) else circ_i, 'between' if row.is_two_words else 'full', 'under', 'word', priority=24))
        return
    if 'ishmam' in tags and has_i:
        out.append(RawMark('O', row.wordindex, '#FF8040', _style_for(row), circ_i, 'full', 'under', 'word', priority=26))
        return

    anchor = 'end' if bool(tags & END_ANCHOR_TAGS) else 'full'
    if has_i:
        out.append(RawMark('O', row.wordindex, '#FF0000', _style_for(row), circ_i, anchor, 'under', 'word', priority=36))
    if has_s:
        out.append(RawMark('O', row.wordindex, '#32CD32', _style_for(row), '', anchor, 'under', 'word', priority=40))


def _eval_tawasot(row: QiraatRow, out: List[RawMark]) -> None:
    """
    L: أصحاب التوسط (ابن عامر I + عاصم S + الكسائي E + خلف العاشر F) — matches shmrly L:
      - إمالة الكسائي: #00FF00 (و '2' للدوري)
      - إمالة هاء التأنيث للكسائي: #32CD32 S '4' (أو #00FFFF S '4' بخلف)
      - إمالة خلف / ابن ذكوان: #808000 S '4'
      - وقف هشام: #FFD700
      - إسكان الهاء للكسائي: #FFC0CB
      - إدغام: #0000FF
      - فرش شعبة: #008800 | فرش ابن عامر: #A52A2A | فرش خلف: #8000FF | فرش الكسائي/مشترك: #FF0000
    """
    if row.r5_2:
        return
    has_i = row.r4_1 or row.r4_2
    has_s = row.r5_1
    has_e = row.r7_1 or row.r7_2
    has_f = row.r10_1 or row.r10_2
    if not (has_i or has_s or has_e or has_f):
        return
    tags = row.tags
    circ_e = _rawi_circle(row.r7_1, row.r7_2) if has_e else ''
    circ_i = _rawi_circle(row.r4_1, row.r4_2) if has_i else ''

    if has_i and ('waqfhesham' in tags or 'waqfhesha' in tags):
        out.append(RawMark('L', row.wordindex, '#FFD700', 'S', '', 'end', 'under', 'half', priority=50 if not row.is_waqf_position else 16))
        if _is_waqf_hamza_only(row):
            return
    if has_e and 'imalah' in tags:
        col = '#00FFFF' if row.has_khulf else '#32CD32'
        out.append(RawMark('L', row.wordindex, col, 'S', '4', 'end', 'center', 'dot', priority=12))
        if not (tags - {'imalah', 'shahid', 'nochange'}):
            return
    if 'imala' in tags:
        if has_e:
            out.append(RawMark('L', row.wordindex, '#00FF00', _style_for(row), circ_e, _imala_anchor(row), 'under', 'half', priority=15))
        elif has_f or has_i:
            out.append(RawMark('L', row.wordindex, '#808000', 'S', '4', _imala_anchor(row), 'center', 'dot', priority=16))
        elif has_s:
            out.append(RawMark('L', row.wordindex, '#008800', 'S', '', _imala_anchor(row), 'under', 'half', priority=17))
        return
    if has_e and 'haasokon' in tags:
        out.append(RawMark('L', row.wordindex, '#FFC0CB', 'S', '', 'full', 'under', 'word', priority=20))
        return
    if 'idgham' in tags:
        out.append(RawMark('L', row.wordindex, '#0000FF', _style_for(row), '', 'between' if row.is_two_words else 'full', 'under', 'word', priority=24))
        return

    anchor = 'end' if bool(tags & END_ANCHOR_TAGS) else 'full'
    n_groups = sum([bool(has_i), bool(has_s), bool(has_e), bool(has_f)])
    if n_groups >= 2 or has_e:
        out.append(RawMark('L', row.wordindex, '#FF0000', _style_for(row), '', anchor, 'under', 'word', priority=34))
    elif has_i:
        out.append(RawMark('L', row.wordindex, '#A52A2A', _style_for(row), circ_i, anchor, 'under', 'word', priority=36))
    elif has_s:
        out.append(RawMark('L', row.wordindex, '#008800', _style_for(row), '', anchor, 'under', 'word', priority=38))
    elif has_f:
        out.append(RawMark('L', row.wordindex, '#8000FF', _style_for(row), '', anchor, 'under', 'word', priority=40))


def _eval_tayseer10(row: QiraatRow, out: List[RawMark]) -> None:
    """
    T: تيسير العشر (الشاطبية بخطوط + الدرة بدوائر) — matches tayseer10.json official legend:
      Lines (السبع قراءات - الشاطبية):
        - #3CB371 (Green): إمالة، تقليل، إمالة هاء التأنيث، إشمام، وإفرادات الكسائي
        - #000000 (Black): ترقيق وتغليظ ورش، إدغام السوسي الكبير، إبدال الهمز الساكن (ورش/السوسي)
        - #0000FF (Blue) : إفرادات ابن كثير (صلة هاء الضمير/قرآن/صراط)، وحمزة (ترك الغنة/ضم الهاء)، وشعبة
        - #FF0000 (Red)  : باقي الخلافات الفرشية والأصولية بين القراء السبعة
      Circles (الثلاث المتمات - الدرة, circ='4' above word):
        - #FF0000 (Red)  : أبو جعفر — 'S' (مصمتة) إن خالف أصله نافعاً، 'H' (مفرغة) إن وافقه على خلاف حفص
        - #000000 (Black): يعقوب    — 'S' (مصمتة) إن خالف أصله أبا عمرو، 'H' (مفرغة) إن وافقه على خلاف حفص
        - #32CD32 (Green): خلف العاشر — 'S' (مصمتة) إن خالف أصله حمزة، 'H' (مفرغة) إن وافقه على خلاف حفص
    """
    if row.r5_2 or _is_meem_sela_only(row):
        return
    if _is_waqf_hamza_only(row) and not row.is_ayah_end:
        return
    tags = row.tags

    # --- Part A: Shatibiyyah (Seven Qarees) underline ---
    has_q1 = row.r1_1 or row.r1_2
    has_q2 = row.r2_1 or row.r2_2
    has_q3 = row.r3_1 or row.r3_2
    has_q4 = row.r4_1 or row.r4_2
    has_q5s = row.r5_1
    has_q6 = row.r6_1 or row.r6_2
    has_q7 = row.r7_1 or row.r7_2
    any_seven = has_q1 or has_q2 or has_q3 or has_q4 or has_q5s or has_q6 or has_q7

    if any_seven:
        # Avoid cluttering T with Warsh's 3,500 nakl or 6,000 Hamza sakt alone unless paired with other rules
        pure_skip_seven = tags - {'nakl', 'sakt', 'waqfhamza', 'waqfhesham', 'waqfhesha', 'badal', 'leenhamz', 'shahid', 'nochange'}
        if tags & {'imala', 'imalah', 'taklel', 'ishmam'}:
            out.append(RawMark('T', row.wordindex, '#3CB371', 'S', '', _imala_anchor(row) if ('imala' in tags or 'taklel' in tags) else 'full', 'under', 'word', priority=14))
        elif tags & {'raatarkek', 'lamtaghlez', 'idghamk', 'ibdal'}:
            out.append(RawMark('T', row.wordindex, '#000000', 'S', '', 'between' if (row.is_two_words and 'idghamk' in tags) else 'full', 'under', 'word', priority=16))
        elif ('idghamn' in tags and has_q6) or ('haasela' in tags and has_q2) or ('hoomoo' in tags and has_q6):
            out.append(RawMark('T', row.wordindex, '#0000FF', 'S', '', 'between' if row.is_two_words else 'full', 'under', 'word', priority=18))
        elif pure_skip_seven:
            # Exclusive Ibn Kathir / Hamza / Shoba -> blue; Exclusive Kisai -> green; general -> red
            only_b_m_s = (has_q2 or has_q6 or has_q5s) and not (has_q1 or has_q3 or has_q4 or has_q7)
            only_e = has_q7 and not (has_q1 or has_q2 or has_q3 or has_q4 or has_q5s or has_q6)
            if only_b_m_s:
                col = '#0000FF'
            elif only_e:
                col = '#3CB371'
            else:
                col = '#FF0000'
            anchor = 'between' if (row.is_two_words and bool(tags & {'idgham', '2hamz2'})) else 'full'
            out.append(RawMark('T', row.wordindex, col, 'S', '', anchor, 'under', 'word', priority=22))

    # --- Part B: Durrah (Three Complementary Qarees) circles above word ---
    # Per tayseer10.json legend: hollow circles ('H', agrees with Asl) are shown on all
    # non-repetitive Farsh rules and in Juz 1 (aya_index <= 148), skipping repetitive usul
    # (ibdal, imala, taklel, haasokon, sakt, waqfhamza) after Juz 1 to prevent visual clutter.
    repetitive_durrah_usul = {
        'ibdal', 'imala', 'imalah', 'taklel', 'haasokon', 'sakt',
        'waqfhamza', 'waqfhesham', 'waqfhesha', 'nakl', 'badal', 'idghamn',
    }
    is_juz1 = row.aya_index <= 148
    is_repetitive_only = bool(tags) and (tags - {'shahid', 'nochange'}).issubset(repetitive_durrah_usul)

    has_q8 = row.r8_1 or row.r8_2
    has_q9 = row.r9_1 or row.r9_2
    has_q10 = row.r10_1 or row.r10_2

    if has_q8:
        # Abu Jafar vs asl Nafi (Q1)
        st = 'H' if has_q1 else 'S'
        if st == 'S' or is_juz1 or not is_repetitive_only:
            out.append(RawMark('T', row.wordindex, '#FF0000', st, '4', 'start', 'above', 'dot', priority=30))
    if has_q9:
        # Yaqoob vs asl Abu Amr (Q3)
        st = 'H' if has_q3 else 'S'
        if st == 'S' or is_juz1 or not is_repetitive_only:
            out.append(RawMark('T', row.wordindex, '#000000', st, '4', 'center', 'above', 'dot', priority=32))
    if has_q10:
        # Khalaf 10 vs asl Hamza (Q6)
        st = 'H' if has_q6 else 'S'
        if st == 'S' or is_juz1 or not is_repetitive_only:
            out.append(RawMark('T', row.wordindex, '#32CD32', st, '4', 'end', 'above', 'dot', priority=34))


def evaluate_row_for_qarees(row: QiraatRow, qarees: Set[str]) -> List[RawMark]:
    """Evaluate one `quran_data` row across all requested Qarees."""
    if not row.tags or row.tags.issubset(SKIP_TAGS_GLOBAL):
        return []
    if 'basmala' in row.tags:
        return []

    marks: List[RawMark] = []
    if 'K' in qarees:
        _eval_qalon(row, marks)
    if 'A' in qarees:
        _eval_warsh_family(row, 'A', marks)
    if 'R' in qarees:
        _eval_warsh_family(row, 'R', marks)
    if 'W' in qarees:
        _eval_warsh_family(row, 'W', marks)
    if 'B' in qarees:
        _eval_ibn_katheer(row, marks)
    if 'C' in qarees:
        _eval_abu_amro_family(row, 'C', marks)
    if 'D' in qarees:
        _eval_abu_amro_family(row, 'D', marks)
    if 'G' in qarees:
        _eval_abu_amro_family(row, 'G', marks)
    if 'I' in qarees:
        _eval_ibn_amer_family(row, 'I', marks)
    if 'H' in qarees:
        _eval_ibn_amer_family(row, 'H', marks)
    if 'Z' in qarees:
        _eval_ibn_amer_family(row, 'Z', marks)
    if 'S' in qarees:
        _eval_shoba(row, marks)
    if 'M' in qarees:
        _eval_hamza(row, marks)
    if 'E' in qarees:
        _eval_kisai(row, marks)
    if 'J' in qarees:
        _eval_abu_jafar(row, marks)
    if 'Y' in qarees:
        _eval_yaqoob(row, marks)
    if 'F' in qarees:
        _eval_khalaf10(row, marks)
    if 'U' in qarees:
        _eval_ashab_sela(row, marks)
    if 'X' in qarees:
        _eval_kisai_khalaf(row, marks)
    if 'P' in qarees:
        _eval_basryan(row, marks)
    if 'O' in qarees:
        _eval_asem_amer(row, marks)
    if 'L' in qarees:
        _eval_tawasot(row, marks)
    if 'T' in qarees:
        _eval_tayseer10(row, marks)
    return marks


# =============================================================================
# Geometry Placement, Character-Proportional Slotting & Anti-Collision Engine
# =============================================================================

def _find_letter_rtl_fraction(rawword: str, target_chars: str) -> float:
    """
    Find the RTL fractional position [0..1] (0 = right/start of Arabic word, 1 = left/end)
    of the best matching letter from `target_chars` inside `rawword`.
    Returns 0.5 if not found.
    """
    if not rawword:
        return 0.5
    clean = ''.join(ch for ch in rawword if '\u0621' <= ch <= '\u064a' or ch in ('آ', 'أ', 'إ', 'ؤ', 'ئ', 'ى', 'ة'))
    n = len(clean)
    if n <= 1:
        return 0.5
    # Prefer later occurrence for final letters like ى/ا/ر, earlier for hamza/lam
    prefer_last = any(c in target_chars for c in ('ى', 'ر'))
    indices = range(n - 1, -1, -1) if prefer_last else range(n)
    for i in indices:
        if clean[i] in target_chars:
            return (i + 0.5) / n
    return 0.5


def resolve_mark_geometry(
    mark: RawMark,
    wb: WordBox,
    next_wb: Optional[WordBox],
    rawword: str,
) -> Dict[str, Any]:
    """
    Convert a logical `RawMark` + target edition `WordBox` (and optional `next_wb` for wasl)
    into a concrete Farsh item `{q, c, x, y, w, s, circ}` in normalized [0..1] page coordinates.
    """
    wx, wy_bot, ww, wh = wb.x, wb.y_bottom, max(0.012, wb.w), max(0.025, wb.h)
    is_dot_or_badge = ('4' in mark.circle) or (
        bool(mark.circle) and not any(d in mark.circle for d in ('1', '2', '3', '4'))
    )

    # --- 1. Determine horizontal segment width ---
    if is_dot_or_badge or mark.width_mode == 'dot':
        seg_w = 0.05
    elif mark.width_mode == 'fixed':
        seg_w = min(max(0.028, ww * 0.48), 0.052)
    elif mark.width_mode == 'third':
        seg_w = min(max(0.026, ww * 0.36), 0.055)
    elif mark.width_mode == 'half':
        seg_w = min(max(0.030, ww * 0.52), 0.085)
    else:  # 'word'
        seg_w = max(0.024, ww * 0.94)

    # --- 2. Determine horizontal x (left edge for line, center for circle/badge) ---
    anchor = mark.anchor
    same_line_next = (
        next_wb is not None
        and next_wb.page == wb.page
        and abs(next_wb.y_bottom - wy_bot) <= wh * 0.65
        and next_wb.x < wx
    )

    if anchor == 'between':
        if same_line_next and next_wb is not None:
            # Junction between left edge of `wb` and right edge of `next_wb`
            junction_x = 0.5 * (wx + next_wb.x_right)
        else:
            # Word wraps at end of line -> place at left edge of `wb`
            junction_x = wx
        if is_dot_or_badge:
            x = junction_x
        else:
            # Bridge equally across the junction between both words
            span_w = min(0.11, max(0.045, seg_w * 0.85))
            seg_w = span_w
            x = junction_x - span_w * 0.5
    elif anchor == 'end':
        # End of Arabic word = left edge `wx` in LTR coordinates
        if is_dot_or_badge:
            x = wx + min(0.015, ww * 0.15)
        else:
            x = wx
    elif anchor == 'start':
        # Beginning of Arabic word = right edge `wx + ww` in LTR coordinates
        if is_dot_or_badge:
            x = wx + ww - min(0.015, ww * 0.15)
        else:
            x = wx + max(0.0, ww - seg_w)
    elif anchor == 'center':
        if is_dot_or_badge:
            x = wx + ww * 0.5
        else:
            x = wx + max(0.0, (ww - seg_w) * 0.5)
    elif anchor.startswith('letter:'):
        chars = anchor.split(':', 1)[1]
        rtl_frac = _find_letter_rtl_fraction(rawword, chars)
        # Convert RTL fraction (0=right, 1=left) to LTR x center
        ltr_center = wx + ww * (1.0 - rtl_frac)
        if is_dot_or_badge:
            x = ltr_center
        else:
            x = max(wx, min(wx + ww - seg_w, ltr_center - seg_w * 0.5))
    else:  # 'full'
        if is_dot_or_badge:
            x = wx + ww * 0.5
        else:
            x = wx + max(0.0, (ww - seg_w) * 0.5)

    # --- 3. Determine vertical y ---
    if mark.vpos == 'above':
        y = wy_bot - wh * 0.72 + mark.dy_extra
    elif mark.vpos == 'center':
        y = wy_bot - wh * 0.08 + mark.dy_extra
    else:  # 'under'
        # Matches Madina/Shmrly baseline (just below word bottom edge)
        y = wy_bot + min(0.0045, wh * 0.06) + mark.dy_extra

    # Clamp safely inside [0.002, 0.996]
    x = max(0.002, min(0.994, x))
    y = max(0.004, min(0.996, y))
    if not is_dot_or_badge:
        seg_w = max(0.012, min(0.998 - x, seg_w))

    item: Dict[str, Any] = {
        'q': mark.qaree,
        'c': mark.color,
        'x': round(x, 5),
        'y': round(y, 5),
        'w': round(seg_w, 5),
        '_wi': mark.wordindex,
        '_prio': mark.priority,
        '_dot': is_dot_or_badge,
    }
    if mark.style:
        item['s'] = mark.style
    if mark.circle:
        item['circ'] = mark.circle
    return item


def decollide_page_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    For each Qaree on a page:
      1. Deduplicate identical `(q, c, s, circ, wi)` marks on the same word.
      2. Stack overlapping horizontal lines on the same word/line slightly downward (+0.0062)
         and shift overlapping dots slightly horizontally so multi-rule words stay crisp & legible!
    """
    by_q: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_q.setdefault(it['q'], []).append(it)

    final_items: List[Dict[str, Any]] = []
    for q in sorted(by_q.keys()):
        qlist = by_q[q]
        # 1. Deduplicate by (wordindex, color, style, circle)
        seen: Set[Tuple[int, str, str, str]] = set()
        deduped: List[Dict[str, Any]] = []
        qlist.sort(key=lambda d: (d['_wi'], d['_prio'], d['c']))
        for it in qlist:
            sig = (it['_wi'], it['c'].upper(), it.get('s', 'S'), it.get('circ', ''))
            if sig in seen:
                continue
            seen.add(sig)
            deduped.append(it)

        # 2. Anti-collision per Qaree on this page
        placed_lines: List[Tuple[float, float, float]] = []  # (x1, x2, y)
        placed_dots: List[Tuple[float, float]] = []          # (x, y)

        for it in deduped:
            if it['_dot']:
                cx, cy = it['x'], it['y']
                for _ in range(4):
                    clash = any(abs(cx - px) < 0.014 and abs(cy - py) < 0.012 for px, py in placed_dots)
                    if not clash:
                        break
                    cx = max(0.005, cx - 0.016)
                it['x'] = round(cx, 5)
                placed_dots.append((cx, cy))
            else:
                x1 = it['x']
                x2 = x1 + it['w']
                y = it['y']
                for _ in range(4):
                    clash = any(
                        abs(y - py) < 0.0045 and (min(x2, px2) - max(x1, px1)) > 0.008
                        for px1, px2, py in placed_lines
                    )
                    if not clash:
                        break
                    y = min(0.996, y + 0.0062)
                it['y'] = round(y, 5)
                placed_lines.append((x1, x2, y))

            # Strip internal metadata keys
            clean: Dict[str, Any] = {
                'q': it['q'],
                'c': it['c'],
                'x': it['x'],
                'y': it['y'],
                'w': it['w'],
            }
            if it.get('s'):
                clean['s'] = it['s']
            if it.get('circ'):
                clean['circ'] = it['circ']
            final_items.append(clean)

    return final_items

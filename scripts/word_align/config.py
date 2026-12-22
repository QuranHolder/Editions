from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import os

EDITIONS_ROOT = r'D:\editions'
DEFAULT_WORDS_DB = r'D:\Qeraat\QuranData\words.db'
DEFAULT_QERAAT_DB = r'D:\Qeraat\QeraatFasrhTools\QeraatSearch\qeraat_data_simple.db'
DEFAULT_QURAN_TEXT = r'D:\Qeraat\wathkro\public\data\quran_text.json'

# Empirically measured vertical centers (cy / H) for the 15-line grid of Shmrlyut (std ~0.003)
SHMRLYUT_LINE_CY: Tuple[float, ...] = (
    0.0432, 0.1097, 0.1758, 0.2420, 0.3077,
    0.3744, 0.4402, 0.5064, 0.5728, 0.6385,
    0.7051, 0.7711, 0.8368, 0.9031, 0.9745,
)

# Ornamental pages 2 & 3 of Shmrlyut (880x1368 oval frames) have slightly different
# line breaks than classic Shamrly; map (wordindex, wordsno) -> 1-based visual line (1..7)
SHMRLYUT_ORNAMENTAL_LINE_OVERRIDES: Dict[int, Dict[Tuple[int, int], int]] = {
    2: {
        # Line 1: بسم الله الرحمن الرحيم (1)
        (1, 1): 1, (2, 2): 1, (3, 3): 1, (4, 4): 1, (4, 999): 1,
        # Line 2: الحمد لله رب العالمين (2)
        (5, 1): 2, (6, 2): 2, (7, 3): 2, (8, 4): 2, (8, 999): 2,
        # Line 3: الرحمن الرحيم (3) مالك يوم الدين (4)
        (9, 1): 3, (10, 2): 3, (10, 999): 3, (11, 1): 3, (12, 2): 3, (13, 3): 3, (13, 999): 3,
        # Line 4: إياك نعبد وإياك نستعين (5) اهدنا
        (14, 1): 4, (15, 2): 4, (16, 3): 4, (17, 4): 4, (17, 999): 4, (18, 1): 4,
        # Line 5: الصراط المستقيم (6) صراط الذين أنعمت
        (19, 2): 5, (20, 3): 5, (20, 999): 5, (21, 1): 5, (22, 2): 5, (23, 3): 5,
        # Line 6: عليهم غير المغضوب عليهم
        (24, 4): 6, (25, 5): 6, (26, 6): 6, (27, 7): 6,
        # Line 7: ولا الضالين (7)
        (28, 8): 7, (29, 9): 7, (29, 999): 7,
    },
    3: {
        # Line 1: بسم الله الرحمن الرحيم
        (30, 1): 1, (31, 2): 1, (32, 3): 1, (33, 4): 1,
        # Line 2: الم (1) ذلك الكتاب لا ريب فيه
        (34, 5): 2, (34, 999): 2, (35, 1): 2, (36, 2): 2, (37, 3): 2, (38, 4): 2, (39, 5): 2,
        # Line 3: هدى للمتقين (2) الذين يؤمنون
        (40, 6): 3, (41, 7): 3, (41, 999): 3, (42, 1): 3, (43, 2): 3,
        # Line 4: بالغيب ويقيمون الصلاة ومما رزقناهم
        (44, 3): 4, (45, 4): 4, (46, 5): 4, (47, 6): 4, (48, 7): 4,
        # Line 5: ينفقون (3) والذين يؤمنون بما أنزل إليك
        (49, 8): 5, (49, 999): 5, (50, 1): 5, (51, 2): 5, (52, 3): 5, (53, 4): 5, (54, 5): 5,
        # Line 6: وما أنزل من قبلك وبالآخرة
        (55, 6): 6, (56, 7): 6, (57, 8): 6, (58, 9): 6, (59, 10): 6,
        # Line 7: هم يوقنون (4)
        (60, 11): 7, (61, 12): 7, (61, 999): 7,
    },
}


@dataclass
class EditionConfig:
    edition_id: str
    name: str
    pages_dir: str
    pages_from: int
    pages_to: int
    output_dir: str
    words_db_path: str = DEFAULT_WORDS_DB
    quran_text_path: str = DEFAULT_QURAN_TEXT
    # Columns in source DB (set prior cols to None for editions without prior coords)
    page_col: str = 'page_number2'
    line_col: Optional[str] = None
    mshfword_col: Optional[str] = None
    x_col: Optional[str] = 'x'
    y_col: Optional[str] = 'y'
    w_col: Optional[str] = 'width'
    use_prior_x: bool = True
    # Column prefix when syncing aligned coordinates back into Wordsall
    # Creates x_<prefix>, y_<prefix>, w_<prefix>, h_<prefix> (with y = bottom edge matching y/y1/y2)
    db_col_prefix: Optional[str] = None
    # Ink classification thresholds (RGBA)
    black_max_rgb: int = 95
    alpha_min: int = 128
    # When True, include colored Tajweed/Qeraat text words (red/green/blue/magenta) as foreground ink
    include_colored_text: bool = False
    # Optional normalized inner text crop box (x0, y0, x1, y1) to mask out outer ornamental page frames
    crop_box: Optional[Tuple[float, float, float, float]] = None
    # Edition-specific visual detector modes
    banner_mask_mode: Optional[str] = None          # None | 'teal'
    medallion_mode: str = 'black_ring'              # 'black_ring' | 'red_petals'
    sajdah_mode: str = 'red_cc'                     # 'red_cc' | 'black_arch'
    rub_mode: str = 'black_star'                    # 'black_star' | 'black_star_ut'
    # Reference pages to auto-extract canonical marker templates
    rub_template_page: Optional[int] = 6
    sajdah_template_page: Optional[int] = 206
    # Line detection geometry (at reference height ~2189px; auto-scaled by H/ref_height)
    ref_height: int = 2189
    ref_width: int = 1409
    min_line_dist_px: int = 85
    line_y_centers: Optional[Tuple[float, ...]] = None
    # Medallion (999) expected size range at reference scale
    medallion_min_px: int = 48
    medallion_max_px: int = 105
    medallion_min_hole_px: int = 650
    # Ornamental frame pages (e.g., pages 2 & 3 with oval borders)
    ornamental_pages: Tuple[int, ...] = ()
    ornamental_line_overrides: Dict[int, Dict[Tuple[int, int], int]] = field(default_factory=dict)


EDITIONS = {
    'warshkf': EditionConfig(
        edition_id='warshkf',
        name='مصحف ورش عن نافع - مجمع الملك فهد',
        pages_dir=os.path.join(EDITIONS_ROOT, 'warshkf', 'assets', 'edition', 'pages'),
        pages_from=1,
        pages_to=604,
        output_dir=os.path.join(EDITIONS_ROOT, 'words', 'warshkf'),
        words_db_path=DEFAULT_QERAAT_DB,
        quran_text_path=DEFAULT_QURAN_TEXT,
        page_col='page_number1',
        line_col='lineno2',
        mshfword_col='mshfword',
        x_col='x1',
        y_col='y1',
        w_col='width1',
        use_prior_x=False,
        black_max_rgb=105,
        include_colored_text=False,
        crop_box=None,
        medallion_mode='colored_petals',
        sajdah_mode='black_arch',
        rub_mode='black_star',
        rub_template_page=11,
        sajdah_template_page=176,
        ornamental_pages=(1, 2),
    ),
    'shmrly': EditionConfig(
        edition_id='shmrly',
        name='مصحف الشمرلي',
        pages_dir=os.path.join(EDITIONS_ROOT, 'shmrly', 'assets', 'edition', 'pages'),
        pages_from=2,
        pages_to=522,
        output_dir=os.path.join(EDITIONS_ROOT, 'words', 'shmrly'),
        words_db_path=DEFAULT_WORDS_DB,
        page_col='page_number2',
        x_col='x',
        y_col='y',
        w_col='width',
        use_prior_x=True,
        rub_template_page=6,
        sajdah_template_page=206,
    ),
    'shmrlyut': EditionConfig(
        edition_id='shmrlyut',
        name='مصحف عثمان طه الموافق للشمرلي',
        pages_dir=os.path.join(EDITIONS_ROOT, 'Shmrlyut', 'assets', 'edition', 'pages'),
        pages_from=2,
        pages_to=522,
        output_dir=os.path.join(EDITIONS_ROOT, 'words', 'shmrlyut'),
        words_db_path=DEFAULT_QERAAT_DB,
        page_col='page_number2',
        line_col='lineno',
        mshfword_col='mshfword',
        x_col='x',
        y_col='y',
        w_col='width',
        use_prior_x=False,
        db_col_prefix='shmrlyut',
        banner_mask_mode='teal',
        medallion_mode='red_petals',
        sajdah_mode='black_arch',
        rub_mode='black_star_ut',
        rub_template_page=6,
        sajdah_template_page=206,
        line_y_centers=SHMRLYUT_LINE_CY,
        ornamental_pages=(2, 3),
        ornamental_line_overrides=SHMRLYUT_ORNAMENTAL_LINE_OVERRIDES,
    ),
}

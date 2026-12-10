# إحداثيات الكلمات وحدود الآيات لجميع طبعات المصحف (`coordinates/`)

هذا المجلد هو **المصدر الموحّد للإحداثيات** داخل مستودع `QuranHolder/Editions`، ومصمّم ليقرأ منه تطبيق **«واذكروا»** مباشرة بنظام **الوراثة ثلاثي المستويات** بدون تكرار ملفات للطبعات المتشابهة هندسياً.

---

## 1. البنية التنظيمية للمجلد

```text
coordinates/
├── manifest.json            # السجل المركزي للوراثة + افتراضيات التصنيف dialect + نتائج التشابه والجودة
├── README.md                # هذا الملف
├── batch.log                # سجل تشغيل الباتش التلقائي
├── madina/                  # طبعة مخصصة (مصدّرة من الإحداثيات الموجودة)
│   ├── bounds.json          # حدود الآيات (توافق مباشر مع AyahBoundsService)
│   ├── geometry.json        # معاملات الهندسة (gridY0, gridStep, boxHeight, ...)
│   ├── meta.json            # مصدر البيانات وإحصاءات الجودة
│   └── words/
│       └── 1.json .. 604.json  # إحداثيات الكلمات مضغوطة (Tuple Array)
├── oldMadina/
├── tjwid/
├── libya/
├── shmrly/
├── shmrlyut/
└── <custom_edition>/        # يُنشأ فقط للطبعات التي يثبت فحص التشابه اختلافها الهندسي!
```

---

## 2. صيغة الملفات (متوافقة مباشرة مع «واذكروا»)

### أ) إحداثيات كلمات الصفحة (`<edition>/words/<page>.json`)
مصفوفة مضغوطة بدون تكرار النص العربي أو الصرف أو الإعراب (لأنها محفوظة مرة واحدة في `Books/words/surah/1..114.json`):
```json
[[id, s, a, n, x, y_bottom, w, h], ...]
```
- `id`: `wordindex` (1..83927)
- `s`, `a`: رقم السورة والآية
- `n`: ترتيب الكلمة في الآية، أو `999` (رأس آية)، `1000` (سجدة)، `1001` (ربع حزب)
- `x`: الحافة اليسرى (`0..1`)
- `y_bottom`: **الحافة السفلية** (`0..1` — متوافقة مباشرة مع `PageWordCoord` في «واذكروا»)
- `w`, `h`: العرض والارتفاع (`0..1`)

### ب) حدود الآيات (`<edition>/bounds.json`)
```json
{
  "4": [[ayaIdx, s, a, xEndRatio, yEndTopRatio, xStartRatio, yStartTopRatio], ...]
}
```

---

## 3. قواعد الوراثة (Resolution Order لتطبيق «واذكروا»)

عند طلب إحداثيات طبعة `editionId` (التي ينتمي تصنيفها إلى `dialect` مثل `madina` / `oldmadina` / `shmrly`):

1. **مخصّص للطبعة (`mode === "dedicated"`):** إذا كانت الطبعة مسجّلة في `manifest.json` بوضع `dedicated`، تُحمَّل ملفاتها من `coordinates/<editionId>/`.
2. **وراثة ذكية (`mode === "inherits"`):** إذا كانت الطبعة مسجّلة بوضع `inherits`، يُتبع `inheritsFrom` (مثال: `shmrly_qalon -> shmrlyDoc`، `shmrly_nahas_basri -> shmrly_nahas_hafs_qasr`، `madina10 -> madina`، `qalon -> hafs`).
3. **الوراثة الافتراضية بالتصنيف (`dialectDefaults`):** إذا لم تكن الطبعة مسجّلة في `manifest.json` (مثل طبعة محلية أضافها المستخدم)، يرجع التطبيق إلى `manifest.dialectDefaults[edition.dialect]`.

---

## 4. تشغيل الباتش المستقل من خارج الشات (PowerShell)

يمكن تشغيل الباتش من أي نافذة PowerShell؛ وهو **قابل للاستئناف التلقائي (Resumable)** ويحفظ `manifest.json` بعد كل طبعة حتى لا يضيع أي تقدم عند الإيقاف:

```powershell
# 1) تصدير الأساسات الموجودة + فحص التشابه لكل الطبعات فقط (بدون محاذاة كاملة):
D:\editions\scripts\run_coordinates_batch.ps1 -ScanOnly

# 2) تشغيل الباتش الكامل لجميع الطبعات المختلفة هندسياً فقط (8 أنوية):
D:\editions\scripts\run_coordinates_batch.ps1 -Workers 8

# 3) تشغيل محاذاة طبعات محددة بالاسم فقط:
D:\editions\scripts\run_coordinates_batch.ps1 -Editions "hafs,shmrly_nahas_hafs_qasr,shmrlyDoc" -Workers 8

# 4) استخدام عينات صفحات عشوائية في فحص التشابه:
D:\editions\scripts\run_coordinates_batch.ps1 -ScanOnly -Force -RandomSample
```

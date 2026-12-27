# XCS Heart Disease Classifier

پیش‌بینی بیماری قلبی با الگوریتم **XCS** (eXtended Classifier System، از خانواده‌ی Learning Classifier Systems) و یک رابط گرافیکی Tkinter.

## ۱. پیش‌نیازها

| مورد | نسخه | توضیح |
|---|---|---|
| Python | 3.8 یا بالاتر (تست‌شده با 3.12) | |
| numpy | ≥ 1.23 | |
| pandas | ≥ 1.5 | |
| scikit-learn | ≥ 1.0 | `joblib` همراه آن نصب می‌شود |
| openpyxl | ≥ 3.0 | **اختیاری**؛ فقط برای خواندن فایل `.xlsx` |
| tkinter | همراه پایتون | برای رابط گرافیکی (توضیح پایین) |

نسخه‌هایی که برنامه با آن‌ها تست شد: Python 3.12.3، numpy 2.5.4، pandas 3.0.6، scikit-learn 1.9.1، openpyxl 3.1.5.

### نصب کتابخانه‌ها

```bash
pip install -r requirements.txt
```

یا به‌صورت دستی:

```bash
pip install numpy pandas scikit-learn openpyxl
```

### نصب tkinter
در ویندوز و macOS (نصب‌کننده‌ی رسمی python.org) همراه پایتون است. در لینوکس باید جدا نصب شود:

```bash
# Ubuntu / Debian
sudo apt install python3-tk
```

اگر هنگام اجرا خطای `No module named 'tkinter'` دیدید، یعنی tkinter نصب نیست. برای اجرای بدون GUI (بخش ۴) tkinter لازم نیست.

## ۲. ساختار پوشه

همه‌ی فایل‌ها کنار هم باشند. فایل داده یا در پوشه‌ی `data/` یا کنار فایل‌های برنامه قرار گیرد:

```
xcs_heart_fixed/
├── main.py                 # رابط گرافیکی (برنامه‌ی اصلی)
├── xcs.py                  # الگوریتم XCS
├── rule.py                 # تعریف قانون (classifier)
├── genetic_algorithm.py    # الگوریتم ژنتیک (انتخاب، crossover، جهش)
├── data_loader.py          # بارگذاری و پیش‌پردازش داده
├── utils.py                # نمایش قوانین و محاسبه‌ی معیارها
├── evaluate.py             # ارزیابی بدون GUI (holdout و CV)
├── test_xcs.py             # تست‌ها
├── requirements.txt
└── heart.csv               # یا data/heart.csv
```

## ۳. اجرای رابط گرافیکی

```bash
python main.py
```

در شروع، `data/heart.csv` یا `heart.csv` به‌طور خودکار بارگذاری می‌شود؛ اگر نبود، پنجره‌ی انتخاب فایل باز می‌شود. وضعیت تشخیص‌داده‌شده‌ی دیتاست در نوار وضعیت (بالای پنجره) نمایش داده می‌شود.

| دکمه | کار |
|---|---|
| 🧠 **Train** | آموزش یک مدل XCS تازه (۷۰ epoch). فقط دقت روی داده‌ی آموزش نمایش داده می‌شود و دقت روی داده‌ی تست در پایان، یک بار. |
| 📊 **Evaluate** | معیارهای کامل روی مجموعه‌ی تست: accuracy، precision، recall، specificity، F1 و confusion matrix، به‌همراه چند مدل مرجع برای مقایسه |
| 📈 **CV (5×2)** | اعتبارسنجی متقاطع روی همه‌ی بیماران، با میانگین ± انحراف. **این عدد را برای گزارش دقت مدل استفاده کنید.** حدود ۱ دقیقه طول می‌کشد. |
| 📋 **Rules** | بهترین قوانین هر کلاس به‌صورت خوانا |
| 🔍 **Predict** | پیش‌بینی برای یک بیمار جدید (با دکمه‌های نمونه‌ی سالم/بیمار) |
| 📂 **Load CSV** | بارگذاری فایل دیگر (`.csv`، `.xlsx` یا `.xls`) |
| 🗑 **Clear** | پاک کردن خروجی |

ترتیب پیشنهادی: Load (خودکار) ← Train ← Evaluate ← CV.

## ۴. اجرا بدون رابط گرافیکی

```bash
# ارزیابی روی مجموعه‌ی تست با ۱۰ seed مختلف
python evaluate.py holdout

# اعتبارسنجی متقاطع 5×2 + مقایسه با مدل‌های مرجع (حدود ۲ دقیقه)
python evaluate.py cv

# همان دستورها روی فایل دلخواه
python evaluate.py cv path/to/your_file.csv
```

## ۵. اجرای تست‌ها

```bash
python test_xcs.py
```

باید در پایان `26/26 tests passed` چاپ شود. (با `pytest -q test_xcs.py` هم قابل اجراست.)

## ۶. دیتاست‌های پشتیبانی‌شده

برنامه کدگذاری دیتاست را از خود داده تشخیص می‌دهد:

- **`heart.csv`** (۱۰۲۵ ردیف که فقط ۳۰۲ بیمار یکتا هستند؛ ردیف‌های تکراری خودکار حذف می‌شوند). در این فایل `target = 0` یعنی بیمار.
- **`heart_cleveland_upload.csv`** (۲۹۷ ردیف، ستون هدف: `target` یا `condition`). در این فایل `target = 1` یعنی بیمار.
- **کدگذاری ناشناخته:** در «حالت عمومی» اجرا می‌شود (هیچ کدی گمشده فرض نمی‌شود و نام دسته‌ها به‌صورت عدد نمایش داده می‌شود).

ستون هدف می‌تواند `target`، `condition`، `num` یا `output` باشد. ستون‌های ویژگی باید عددی باشند.

جهت برچسب (کدام مقدار یعنی بیمار) از چهار شاخص بالینی (`thalach`، `oldpeak`، `exang`، `ca`) تشخیص داده می‌شود. اگر تشخیص برای فایل شما اشتباه بود، در `data_loader.py` مقدار زیر را دستی بگذارید:

```python
DISEASE_TARGET_VALUE = 1   # مقدار خام ستون هدف که «بیمار» را نشان می‌دهد؛ None = تشخیص خودکار
```

## ۷. تنظیمات مهم

| تنظیم | فایل | پیش‌فرض |
|---|---|---|
| تعداد epoch | `main.py` (`EPOCHS`) | 70 |
| اندازه‌ی جمعیت قوانین | `main.py` (`POP_SIZE`) | 300 |
| seed آموزش در GUI | `main.py` (`SEED`) | 42 |
| نسبت تست و seed تقسیم | `data_loader.py` (`TEST_SIZE`, `SPLIT_SEED`) | 0.2 و 42 |
| هایپرپارامترهای XCS | بالای `xcs.py` و `rule.py` | `EPSILON_0=100`, `WILDCARD_PROB=0.5`, `COVERING_RADIUS=0.5` |

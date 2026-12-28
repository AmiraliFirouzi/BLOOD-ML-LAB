# آزمایشگاه ML بلاد

پیاده‌سازی از صفر الگوریتم‌های یادگیری ماشین با زبان [Blood](https://github.com/anomalyco/blood) (پیش‌آلفای اولیه)، همراه با مقایسه‌ای صادقانه و بازتولیدپذیر با Python، NumPy و C.

> **وضعیت:** اکتشافی. Blood پیش‌آلفای اولیه است (`0.0.25`، دسامبر ۲۰۲۶): نحو و API بدون اطلاع قبلی عوض می‌شوند و پشتیبانی ویندوز آزمایشی است. همه‌چیز به نسخهٔ کامپایلر پین‌شده در `workspace.blood` گره خورده است.

مخاطب انگلیسی‌زبان: [README.md](README.md)

## چرا این مخزن وجود دارد

زبان Blood یک زبان تازهٔ کامپایل‌شونده به کد بومی است (مالکیت بدون نوشتن lifetime، افکت‌های صریح، کتابخانهٔ استاندارد و پکیج‌های همراه). هنوز کسی نمی‌داند کار با این زبان برای علم داده و کد عددی چه حسی دارد. این مخزن قرار است همان را در ملأعام کشف کند: هر بار یک الگوریتم کوچک، با تست، با بنچمارک در برابر زبان‌های دیگر و با ثبت صادقانهٔ دردسرها.

## نتایج تا اینجا

دستگاه: Intel Core i7-1065G7 (چهار هستهٔ فیزیکی، هشت رشته)، ۱۵٫۷ گیگابایت رم، ویندوز ۱۰ (۱۹۰۴۵)، ۲۰۲۶-۱۲-۲۸. فقط بازهٔ fit زمان‌گیری شده، ۵ اجرا، میانه.

| گام | الگوریتم | Blood | C (`-O3`) | Python + NumPy | Python | هم‌خوانی عددی | گزارش |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| ۱ | رگرسیون خطی، گرادیان نزولی دسته‌ای (۱۰۰ هزار نقطه × ۲۰۰ epoch) | ۲۹٫۴ میلی‌ثانیه (۱٫۰x) | ۲۹٫۷ میلی‌ثانیه (۱٫۰x) | ۴۷۸٫۳ میلی‌ثانیه (۱۶٫۲x) | ۲۲۵۲٫۸ میلی‌ثانیه (۷۶٫۵x) | یکسان بیت‌به‌بیت در `w`، `b` و `mse` | [docs/results/linear-regression.md](docs/results/linear-regression.md) |

## ساختار

```text
workspace.blood        ورک‌اسپیس پین‌شدهٔ Blood (اعضا: ml و benchmarks/blood/*)
ml/                    پکیج کتابخانه‌ای ml: هر الگوریتم یک <algorithm>.blood و یک <algorithm>_tests.blood
benchmarks/blood/      هر بنچمارک Blood یک عضو جدا (bench.<name>)
benchmarks/python/     مرجع Python خالص و NumPy
benchmarks/c/          مرجع C
scripts/               env.ps1 و blood.cmd، build-benchmarks.ps1، compare.py
docs/                  PROJECT.md (قوانین)، ROADMAP.md، notes/، results/
.tools/                ابزارهای محلی (LLVM 23.1.7، کپی مرجع مخزن Blood، پروژه‌های آزمایشی)؛ در گیت نیست
results/tmp/           باینری‌های بنچمارک؛ در گیت نیست
```

## شروع سریع (ویندوز)

پیش‌نیازها: ویندوز ۱۰ یا ۱۱ (x64)، Visual Studio Build Tools با بار کاری C++ x64 و Windows SDK، نصب کاربری Blood 0.0.25 با نصب‌کنندهٔ رسمی، و LLVM 23.1.7 در `.tools/llvm/`. گزارش کامل نصب: [docs/notes/2026-12-28-blood-setup-windows.md](docs/notes/2026-12-28-blood-setup-windows.md).

```powershell
# راه اول: بارگذاری محیط در همین نشست PowerShell
. .\scripts\env.ps1
blood check
blood test                 # تست native با clang
blood test --engine vm     # تست با VM، بدون نیاز به clang
blood lint

# راه دوم: پوشش یک‌بارمصرف
.\scripts\blood.cmd test

# ساخت و مقایسهٔ بنچمارک رگرسیون خطی
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py linear_regression --runs 5
```

## مستندات

- قوانین پروژه، ساختار و روش‌شناسی بنچمارک: [docs/PROJECT.md](docs/PROJECT.md)
- نردبان الگوریتم‌ها و برنامهٔ مقایسه: [docs/ROADMAP.md](docs/ROADMAP.md)
- گزارش نصب، نکات نحو و مشکلات: [docs/notes/2026-12-28-blood-setup-windows.md](docs/notes/2026-12-28-blood-setup-windows.md)
- گزارش اول رگرسیون خطی: [docs/results/linear-regression.md](docs/results/linear-regression.md)
- قوانین کار برای عامل‌های کدنویس (انگلیسی): [AGENTS.md](AGENTS.md)

## مجوز

هنوز انتخاب نشده؛ پیشنهاد MIT است. تصمیم‌های باز در پایان [docs/PROJECT.md](docs/PROJECT.md) آمده‌اند.

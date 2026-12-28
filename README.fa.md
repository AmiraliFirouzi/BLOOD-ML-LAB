# آزمایشگاه ML بلاد

پیاده‌سازی از صفر الگوریتم‌های یادگیری ماشین با زبان [Blood](https://github.com/anomalyco/blood) (پیش‌آلفای اولیه)، همراه با مقایسه‌ای صادقانه و بازتولیدپذیر با Python، NumPy و C.

> **وضعیت:** اکتشافی. Blood پیش‌آلفای اولیه است (`0.0.25`، دسامبر ۲۰۲۶): نحو و API بدون اطلاع قبلی عوض می‌شوند و پشتیبانی ویندوز آزمایشی است. همه‌چیز به نسخهٔ کامپایلر پین‌شده در `workspace.blood` گره خورده است.

مخاطب انگلیسی‌زبان: [README.md](README.md)

## چرا این مخزن وجود دارد

زبان Blood یک زبان تازهٔ کامپایل‌شونده به کد بومی است (مالکیت بدون نوشتن lifetime، افکت‌های صریح، کتابخانهٔ استاندارد و پکیج‌های همراه). هنوز کسی نمی‌داند کار با این زبان برای علم داده و کد عددی چه حسی دارد. این مخزن قرار است همان را در ملأعام کشف کند: هر بار یک الگوریتم کوچک، با تست، با بنچمارک در برابر زبان‌های دیگر، با نمودار و با ثبت صادقانهٔ دردسرها.

## نتایج تا اینجا

دستگاه: Intel Core i7-1065G7 (چهار هستهٔ فیزیکی، هشت رشته)، ۱۵٫۷ گیگابایت رم، ویندوز ۱۰ (۱۹۰۴۵)، ۲۰۲۶-۱۲-۲۸. فقط بازهٔ fit زمان‌گیری شده، ۵ اجرا، میانه.

| گام | الگوریتم | Blood | C (`-O3`) | Python + NumPy | Python | هم‌خوانی عددی | گزارش |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| ۱ | رگرسیون خطی، گرادیان نزولی دسته‌ای (۱۰۰ هزار نقطه × ۲۰۰ epoch) | ۳۴٫۷ میلی‌ثانیه (۱٫۱x) | ۳۲٫۰ میلی‌ثانیه (۱٫۰x) | ۴۷۱٫۲ میلی‌ثانیه (۱۴٫۷x) | ۲۳۱۵٫۳ میلی‌ثانیه (۷۲٫۳x) | یکسان در `w`، `b` و `mse` | [docs/results/linear-regression.md](docs/results/linear-regression.md) |

نوسان بین اجراها چند درصد است: در اجرای قبلی روی همین دستگاه Blood و C تقریباً برابر بودند (۲۹٫۴ در برابر ۲۹٫۷ میلی‌ثانیه). پس این دو را هم‌سطح بدان، نه یک رتبه‌بندی دقیق.

![منحنی MSE در طول آموزش](docs/results/figures/linear_regression_loss.png)

## تست‌ها

۱۰ تست داریم که همه در [docs/TESTS.md](docs/TESTS.md) ثبت شده‌اند: ۶ تست `@tag("unit")`، ۳ تست `@tag("comprehensive")` و ۱ تست `@tag("integration")` (خط لولهٔ نویزی با تقسیم ۱۴۰/۶۰ آموزش و آزمون). همه در حالت native و `--engine vm` پاس می‌شوند و `blood lint` صفر هشدار دارد.

## ساختار

```text
workspace.blood        ورک‌اسپیس پین‌شدهٔ Blood (اعضا: ml، benchmarks/blood/*، tests/integration)
requirements.txt       وابستگی‌های پایتون با نسخهٔ دقیق (numpy، matplotlib)
ml/                    پکیج کتابخانه‌ای ml: هر الگوریتم یک <algorithm>.blood و یک <algorithm>_tests.blood
tests/integration/     تست یکپارچگی خط لوله (داده، تقسیم train/test، آموزش، ارزیابی)
benchmarks/blood/      هر بنچمارک Blood یک عضو جدا (bench.<name>)
benchmarks/python/     مرجع Python خالص و NumPy
benchmarks/c/          مرجع C قابل حمل (C11)
scripts/               env.ps1 و env.sh و blood.cmd، build-benchmarks.*، compare.py، plot_*.py
docs/                  PROJECT.md (قوانین)، ROADMAP.md، SETUP.md، TESTS.md، HANDOFF.md، notes/، results/
.github/workflows/     CI برای لینوکس، مک و ویندوز (آزمایشی)
results/tmp/           باینری‌های بنچمارک و JSON مقایسه؛ در گیت نیست
```

ابزارها بیرون از مخزن‌اند: Blood در `%LOCALAPPDATA%\Programs\Blood` (ویندوز) یا `~/.local/blood` (لینوکس و مک)، و LLVM در `%LOCALAPPDATA%\blood-lab\llvm` یا هر جایی که `BLOOD_LLVM_BIN` نشان می‌دهد. راهنمای کامل: [docs/SETUP.md](docs/SETUP.md).

## شروع سریع (ویندوز)

پیش‌نیازها: ویندوز ۱۰ یا ۱۱ (x64)، Visual Studio Build Tools با بار کاری C++ x64 و Windows SDK، نصب کاربری Blood 0.0.25 با نصب‌کنندهٔ رسمی، LLVM 23.1.7 و `pip install -r requirements.txt`.

```powershell
. .\scripts\env.ps1
blood check
blood test                 # تست native با clang
blood test --engine vm     # تست با VM، بدون نیاز به clang
blood lint

.\scripts\blood.cmd test   # پوشش یک‌بارمصرف با همان محیط

powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py linear_regression --runs 5
python scripts\plot_linear_regression.py
```

روی لینوکس و مک به‌جای آن‌ها از `. ./scripts/env.sh` و `sh scripts/build-benchmarks.sh` استفاده کن؛ دستورهای پایتون یکی است.

## مستندات

- قوانین پروژه، ساختار، سیاست تست و روش‌شناسی بنچمارک: [docs/PROJECT.md](docs/PROJECT.md)
- وضعیت زندهٔ پروژه برای ادامه در چت تازه: [docs/HANDOFF.md](docs/HANDOFF.md)
- فهرست ثبت‌شدهٔ تست‌ها با شناسه و سطح: [docs/TESTS.md](docs/TESTS.md)
- راه‌اندازی روی سیستم تازه (ویندوز، لینوکس، مک): [docs/SETUP.md](docs/SETUP.md)
- نردبان الگوریتم‌ها و برنامهٔ مقایسه: [docs/ROADMAP.md](docs/ROADMAP.md)
- گزارش نصب، نکات نحو و مشکلات: [docs/notes/2026-12-28-blood-setup-windows.md](docs/notes/2026-12-28-blood-setup-windows.md)
- گزارش اول رگرسیون خطی همراه با نمودارها: [docs/results/linear-regression.md](docs/results/linear-regression.md)
- قوانین کار برای عامل‌های کدنویس (انگلیسی): [AGENTS.md](AGENTS.md)

## مجوز

هنوز انتخاب نشده؛ پیشنهاد MIT است. تصمیم‌های باز در پایان [docs/PROJECT.md](docs/PROJECT.md) آمده‌اند.

# وضعیت زندهٔ پروژه برای ادامهٔ کار

آخرین به‌روزرسانی: ۲۰۲۶-۱۲-۲۸

این سند برای این است که هر جلسهٔ بعدی، در همین چت یا چت تازه، بدون خواندن تاریخچهٔ گفتگو بتواند کار را ادامه دهد. در پایان هر جلسهٔ کاری این فایل را به‌روز کن.

## در یک نگاه

- گام ۱ از نقشه راه (رگرسیون خطی ساده) کامل است: کتابخانه، تست‌های تکی و جامع، تست یکپارچگی، بنچمارک Blood و مرجع‌های Python، NumPy و C، اسکریپت مقایسه و نمودارها.
- زیرساخت‌ها آماده است: سه سطح تست و ثبت آن‌ها در `docs/TESTS.md`، نمودارها، CI سه‌سکویی، راهنمای نصب `docs/SETUP.md`.
- قدم بعدی پیشنهادی: گام ۲ از [ROADMAP.md](ROADMAP.md) یعنی آمار توصیفی و متریک‌ها (میانگین، واریانس، کوواریانس، همبستگی، MSE، MAE، R²)، مگر اینکه صاحب پروژه تصمیم دیگری بگیرد.

## شروع سریع

ترتیب خواندن: `AGENTS.md`، بعد همین فایل، بعد `docs/PROJECT.md`، بعد `docs/TESTS.md` و گزارش آخر در `docs/results/linear-regression.md`.

```powershell
# ویندوز
. .\scripts\env.ps1
blood check
blood test
blood test --engine vm
blood lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py linear_regression --runs 5
python scripts\plot_linear_regression.py
```

```sh
# لینوکس و مک
. ./scripts/env.sh
blood check && blood test && blood test --engine vm && blood lint
sh scripts/build-benchmarks.sh
python scripts/compare.py linear_regression --runs 5
python scripts/plot_linear_regression.py
```

## محیط این دستگاه (ویندوز)

| مورد | مقدار |
| --- | --- |
| سیستم‌عامل | Windows 10 (19045) x64 |
| پردازنده و حافظه | Intel Core i7-1065G7، ۴ هسته و ۸ رشته، ۱۵٫۷ گیگابایت رم |
| Blood | 0.0.25 (`#02fef4fd`)، در `%LOCALAPPDATA%\Programs\Blood\bin` |
| LLVM | clang 23.1.7 در `%LOCALAPPDATA%\blood-lab\llvm\clang+llvm-23.1.7-x86_64-pc-windows-msvc\bin` |
| MSVC / SDK | Visual Studio Build Tools 2022 (۱۴.۴۳) و ۲۰۲۶ (۱۴.۵۱)، Windows SDK 10.0.22621.0 |
| پایتون | 3.11.9، NumPy 2.4.6، matplotlib 3.11.2 |

پوشهٔ `.tools` قبلاً داخل مخزن بود و حالا حذف شده است؛ ابزارها بیرون از مخزن‌اند و `scripts/env.ps1` آن‌ها را پیدا می‌کند.

## چه چیزی ساخته شده است

| مسیر | نقش |
| --- | --- |
| `ml/linear_regression.blood` | رگرسیون خطی با جواب بسته و گرادیان نزولی دسته‌ای؛ خطاها با enum `FitError` |
| `ml/linear_regression_tests.blood` | ۹ تست (۶ تکی، ۳ جامع) با برچسب `@tag` |
| `tests/integration/linear_regression_pipeline_tests.blood` | تست یکپارچگی: دادهٔ نویزی، تقسیم ۱۴۰/۶۰، آموزش و ارزیابی روی دادهٔ آزمون |
| `benchmarks/blood/linear_regression/` | بنچمارک Blood؛ فقط `fit_gradient_descent` را زمان می‌گیرد |
| `benchmarks/python/linear_regression.py` | مرجع Python خالص |
| `benchmarks/python/linear_regression_numpy.py` | مرجع NumPy |
| `benchmarks/c/linear_regression.c` | مرجع C با زمان‌سنجی قابل حمل `timespec_get` |
| `scripts/compare.py` | ۵ اجرا از هر پیاده‌سازی، جدول مارک‌داون، بررسی هم‌خوانی عددی و ذخیرهٔ JSON در `results/tmp/` |
| `scripts/plot_linear_regression.py` | سه نمودار: برازش، منحنی MSE و مقایسهٔ زمان |
| `scripts/env.ps1`، `scripts/env.sh`، `scripts/blood.cmd` | بارگذاری ابزارها روی ویندوز، لینوکس و مک |
| `scripts/build-benchmarks.ps1`، `scripts/build-benchmarks.sh` | ساخت باینری بنچمارک‌ها |
| `.github/workflows/ci.yml` | CI سه‌سکویی (هنوز پس از push اجرا نشده است) |
| `docs/` | `PROJECT.md`، `ROADMAP.md`، `TESTS.md`، `HANDOFF.md`، `SETUP.md`، `notes/` و `results/` |

## آخرین نتایج (خلاصه)

جزئیات و نمودارها در `docs/results/linear-regression.md`:

- پیاده‌سازی‌ها: `w = 1.9999999999999996`، `b = 1.5`، `mse = 7.857954410471296e-32` در هر چهار زبان یکسان است (بررسی `|diff| <= 1e-12` در `compare.py`).
- در آخرین اجرای ۵ تایی: میانهٔ Blood حدود ۳۴٫۷ میلی‌ثانیه، C حدود ۳۲٫۰ میلی‌ثانیه، NumPy حدود ۴۷۱ میلی‌ثانیه و Python خالص حدود ۲۳۱۵ میلی‌ثانیه. در اجرای قبلی Blood و C تقریباً برابر بودند (۲۹٫۴ در برابر ۲۹٫۷)؛ اختلاف چند درصدی نوسان دستگاه است و ادعای برتری دقیق از آن درنمی‌آید.
- تست‌ها: ۱۰ از ۱۰ در حالت native و VM پاس، `blood check` سالم، `blood lint` صفر هشدار.

## چه چیزی هنوز تأیید نشده است

- پایپ‌لاین CI هنوز روی گیت‌هاب اجرا نشده چون ریموت تعریف نشده است.
- کد روی لینوکس و مک به‌صورت محلی اجرا نشده؛ فقط از روی مستندات Blood برای CI آماده شده است.
- اندازه‌گیری حافظه و اندازهٔ باینری هنوز به بنچمارک اضافه نشده است.

## تصمیم‌های باز (منتظر صاحب پروژه)

- نام و نشانی مخزن گیت‌هاب و روش انتشار.
- مجوز پروژه (پیشنهاد: MIT).
- افزودن Rust، Go یا JavaScript/TypeScript به مرجع‌های مقایسه.
- اینکه گزارش‌ها نسخهٔ انگلیسی هم بگیرند یا نه.
- هویت گیت فعلاً جایگزین است (`Blood ML Lab <blood-ml@localhost>`) و پیش از انتشار باید با `git commit --amend --reset-author` اصلاح شود.

## قدم بعدی پیشنهادی

گام ۲ از `docs/ROADMAP.md`: پکیج `ml` با آمار توصیفی و متریک‌ها (`mean`، `variance`، `std`، `covariance`، `correlation`، `mse`، `mae`، `r2`)، با همان «تعریف انجام‌شده»: تست‌های تکی و جامع و یکپارچگی ثبت‌شده در `docs/TESTS.md`، بنچمارک Blood و مرجع‌های Python، NumPy و C، نمودار، گزارش در `docs/results/` و به‌روزرسانی همین فایل.

## دام‌های شناخته‌شده

جزئیات در `AGENTS.md` و `docs/notes/2026-12-28-blood-setup-windows.md`:

- پیوند native روی ویندوز بدون متغیرهای `vcvars64.bat` شکست می‌خورد؛ از `scripts/env.ps1` استفاده کن.
- در `catch` باید نام نوع خطا بیاید (`FitError.Empty`)، `_ =>` هشدار `silent_catch` می‌دهد و برای تبدیل خطا به `bool` باید از `try { let _ = f()?; ... } catch { ... }` استفاده کرد.
- واژهٔ `test` کلیدواژه است و نام متغیر نمی‌شود.
- دستور `blood test` وقتی تستی رد یا اجرا نشود خروج ۲ می‌دهد.
- دستور `blood build` برای ساخت release به `--release` صریح نیاز دارد.

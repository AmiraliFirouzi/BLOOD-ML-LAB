# یادداشت راه‌اندازی: Blood 0.0.25 روی ویندوز

تاریخ: ۲۰۲۶-۱۲-۲۸

## خلاصهٔ زبان از روی مخزن رسمی

- زبان Blood زبانی همه‌منظوره است که به کد بومی و WebAssembly کامپایل می‌شود و کامپایلر آن خودمیزبان است (با Blood نوشته شده).
- در README و صفحهٔ انتشارها صریحاً نوشته شده که زبان «پیش‌آلفای اولیه» است و تا نسخهٔ ۱.۰ هیچ سازگاری عقب‌رو ندارد. رمزنگاری و TLS هم بازبینی نشده و برای تولید توصیه نشده است.
- پشتیبانی ویندوز (x86-64) آزمایشی است. برای ساخت بومی روی ویندوز به Clang نسخهٔ ۱۶ یا جدیدتر، `lld-link`، Visual Studio Build Tools با بار کاری C++ و Windows SDK نیاز است.
- اولین انتشار عمومی `v0.0.19` در ۲۲ دسامبر ۲۰۲۶ بود و نسخهٔ `v0.0.25` در ۲۷ دسامبر ۲۰۲۶ منتشر شد. یعنی زبان هنوز چند روزه است و باید انتظار تغییرهای پیاپی را داشت.
- امکاناتی که در README برجسته شده‌اند: بررسی افزایشی، سیستم افکت با `needs` و `fails` و `provide`، مالکیت بدون نوشتن lifetime، هم‌روندی ساخت‌یافته، `@derive`، و پکیج‌های همراه مثل `ui`، `sql`، `http`، `csv`، `arrow`، `kmeans`، `math` و `blas`.

## محیط تست

| مورد | مقدار |
| --- | --- |
| سیستم‌عامل | Windows 10 (19045) x64 |
| پردازنده | Intel Core i7-1065G7، چهار هستهٔ فیزیکی و هشت رشته |
| حافظه | ۱۵٫۷ گیگابایت |
| Build Tools | Visual Studio Build Tools 2022 (MSVC 14.43.34808) و 2026 (MSVC 14.51.36231) |
| Windows SDK | 10.0.22621.0 |
| LLVM | clang 23.1.7 (بستهٔ پرتابل) |
| Python | 3.11.9، NumPy 2.4.6 |
| چیزهایی که از قبل نبود | clang، Rust و Go روی PATH نبودند |

## نصب

۱. **کامپایلر Blood:** اسکریپت رسمی `tools/install/install.ps1` از مخزن، همراه با `blood-0.0.25-windows-x86_64.zip` و `SHA256SUMS.txt` از صفحهٔ انتشار `v0.0.25`. نصب‌کننده اول چک‌سام SHA-256 را بررسی کرد و بعد در مسیر `C:\Users\ASUS\AppData\Local\Programs\Blood` نصب کرد و مسیر `bin` را به PATH کاربر اضافه کرد. خروجی `blood --version`:

   ```text
   blood 0.0.25 (#02fef4fd, store vintage #e480e909)
   ```

۲. **بستهٔ LLVM:** چون اجازهٔ نصب administrator نبود، بستهٔ پرتابل `clang+llvm-23.1.7-x86_64-pc-windows-msvc.tar.xz` (حدود ۸۶۰ مگابایت) از انتشارهای `llvm-project` روی گیت‌هاب دانلود و در `.tools\llvm\clang+llvm-23.1.7-x86_64-pc-windows-msvc` باز شد. `tar.exe` ویندوز برای فیلتر xz به برنامهٔ جدا نیاز داشت و گیر کرد؛ با باز کردن با کتابخانهٔ `lzma` پایتون و بعد `tar -xf` روی فایل tar درست شد.

۳. **محیط:** اسکریپت `scripts/env.ps1` سه کار می‌کند: مسیر Blood و LLVM را به PATH اضافه می‌کند، `BLOOD_CC` را به `clang.exe` تنظیم می‌کند و متغیرهای محیطی `vcvars64.bat` (مثل `LIB`، `INCLUDE` و `LIBPATH`) را وارد نشست PowerShell می‌کند.

## اولین بررسی سلامت

- پروژهٔ آزمایشی `hello` ساخته شد: `blood check` سالم، `blood test --engine vm` سالم، و بعد از بارگذاری محیط `blood test` (native)، `blood run`، `blood build` و `blood lint` همه سالم.
- در همین مخزن: `blood check` سالم است، ۹ تست `ml.linear_regression` هم در حالت native و هم با `--engine vm` پاس می‌شوند و `blood lint` صفر هشدار دارد.

## نکات زبان که یاد گرفتیم

- هر فایل `.blood` به یک پکیج تعلق دارد؛ `namespace ml` تا آخر فایل یا `namespace` بعدی ادامه دارد. import وجود ندارد و نام‌ها با مسیر کامل می‌آیند (`ml.Point`، `ml.fit_closed_form`).
- متد روی نوع خودمان این‌طور نوشته می‌شود: `pub fn LinearRegression.predict(m: LinearRegression, x: f64) -> f64` و به شکل `m.predict(x)` صدا زده می‌شود.
- حلقهٔ حالت‌دار: `loop (epoch: u64 = 0, w: f64 = 0.0, b: f64 = 0.0) { ... continue(...) ... break ... }`. هر مسیر باید به `continue` یا `break` یا خروج ختم شود.
- خطا: `fails { FitError }` در امضای تابع، `fail .Empty` برای برگرداندن واریانت، `?` برای انتشار خودکار.
- در Blood، `catch` روی یک تابع فقط وقتی به کار می‌آید که بخواهیم همان نوع موفقیت را برگردانیم. برای تبدیل خطا به `bool` در تست‌ها الگوی `try { let _ = f()?; false } catch { FitError.Empty => true, ... }` لازم است.
- هر بازوی `catch` باید نام نوع خطا را داشته باشد (`FitError.Empty`)، نه `.Empty` خالی. نوشتن `_ =>` هم هشدار `silent_catch` در `blood lint` می‌دهد؛ پس همهٔ واریانت‌ها را صریح نام می‌بریم.
- دستورهای `blood check` و `blood test --engine vm` به clang نیاز ندارند، ولی `blood test` (native)، `blood run` و `blood build` به clang و پیونددهنده نیاز دارند.
- توضیح `///` روی آیتم‌های عمومی، `@derive(Copy, Eq, Show)`، رشته‌های `"$N"` و `"${model.w}"`، و توابع `std.f64.is_finite`، `std.f64.abs`، `std.f64.NAN`، `std.perf.now_ns()` و `i.to_f64()` همه همان‌طور کار کردند که در `blood guide` آمده بود.

## مشکل‌ها و راه‌حل‌ها

| مشکل | پیام دقیق | راه‌حل |
| --- | --- | --- |
| پیوند native بدون محیط MSVC | `lld-link: error: could not open 'msvcrt.lib': no such file or directory` (و `vcruntime.lib` و `legacy_stdio_definitions.lib`) | بارگذاری متغیرهای `vcvars64.bat` با `scripts/env.ps1` |
| بازوی `catch` با واریانت خالی | `unsupported_pattern: a catch arm must name its error type` | نوشتن `FitError.Empty => ...` |
| نوع بازوی `catch` | `type_mismatch: expected ml.LinearRegression, found bool` | پیچیدن در `try { let _ = f()?; false } catch { ... }` |
| هشدار `_ =>` در `catch` | `lint[silent_catch]: catch-all arm drops the failure` | نام بردن همهٔ واریانت‌های خطا در بازوها |
| خروج ۲ در تست بدون اجرا | `refused ... [lower] rejected emit` یا صفر تست | رفع خطای کامپایل یا بررسی الگو؛ خروج ۲ یعنی شکست |
| پارامتر `-o` در پوشش PowerShell | `Parameter cannot be processed because the parameter name 'o' is ambiguous` | حذف بلوک `param` و استفاده از `$args` در `scripts/blood-run.ps1` |
| واگرایی بنچمارک پایتون | خروجی `w=nan b=nan` | نرخ یادگیری ۰٫۰۵ برای `x` در بازهٔ `[0, 100)` ناپایدار بود؛ داده به `[-1, 1)` و نرخ ۰٫۵ تغییر کرد |

## چیزهایی که در استاندارد و پکیج‌ها دیدیم

- توابع عددی `std`: `std.f64.sqrt`، `exp`، `ln`، `pow`، `fma`، `abs`، `is_finite`، `std.f64.NAN` و ثابت‌هایی مثل `std.f64.PI`. نوع برداری `std.simd.f64x4` هم وجود دارد.
- تصادف قطعی: `std.rand.seeded(seed: u64) -> Rng` با متدهایی مثل `unit`، `normal` و `range_f64`. برای k-Means در گام‌های بعد به کار می‌آید.
- پکیج‌های آمادهٔ خود Blood در مخزن: `pkg/kmeans`، `pkg/math`، `pkg/blas`، `pkg/csv`، `pkg/arrow`، `pkg/parquet`، `pkg/gguf` و بیشتر. در `ml/` از هیچ‌کدام استفاده نمی‌کنیم تا الگوریتم‌ها از صفر باشند، ولی برای مقایسه در گام‌های بعد سراغ `pkg/kmeans` و `pkg/blas` می‌رویم.

## به‌روزرسانی‌های بعد از راه‌اندازی

- پوشهٔ `.tools` از داخل مخزن حذف شد تا ریشهٔ پروژه تمیز بماند. LLVM به `%LOCALAPPDATA%\blood-lab\llvm\clang+llvm-23.1.7-x86_64-pc-windows-msvc` منتقل شد و `scripts/env.ps1` حالا مسیرها را از `BLOOD_LLVM_BIN`، `%LOCALAPPDATA%\blood-lab\llvm`، `.tools\llvm`، `C:\Program Files\LLVM\bin` و PATH پیدا می‌کند. برای لینوکس و مک `scripts/env.sh` اضافه شد.
- تگ‌گذاری تست‌ها با `@tag("unit")`، `@tag("comprehensive")` و `@tag("integration")` کار می‌کند و `blood test --tag ...` فقط همان سطح را اجرا می‌کند.
- واژهٔ `test` در Blood کلیدواژه است و نمی‌شود نام متغیر کرد (`let test = ...` خطای `syntax_error` می‌دهد)؛ به‌جایش `holdout` یا نام دیگری بنویس.
- کد C مرجع از `<windows.h>` به `timespec_get` استاندارد C11 تغییر کرد تا روی لینوکس و مک هم بدون تغییر کامپایل شود.
- در اجرای دوبارهٔ بنچمارک، میانهٔ Blood ۳۴٫۶۹ و C ۳۲٫۰۲ میلی‌ثانیه شد؛ در اجرای اول ۲۹٫۴۴ در برابر ۲۹٫۷۴ بود. نتیجه در گزارش با ذکر نوسان نوشته شد.
- تست یکپارچگی در `tests/integration/` اضافه شد: ۲۰۰ نقطهٔ نویزی، تقسیم ۱۴۰/۶۰، برازش با جواب بسته و گرادیان نزولی، ارزیابی روی دادهٔ آزمون.
- نمودارها با `scripts/plot_linear_regression.py` ساخته می‌شوند و وابستگی‌های پایتون در `requirements.txt` پین شده‌اند: `numpy==2.4.6` و `matplotlib==3.11.2`.

## منابع

- مخزن Blood: <https://github.com/anomalyco/blood>
- صفحهٔ انتشارها: <https://github.com/anomalyco/blood/releases>
- راهنمای ویندوز: `docs/windows-bootstrap.md` در همان مخزن
- فایل راهنمای عامل‌ها: `skills/blood/SKILL.md` در همان مخزن
- وب‌سایت: <https://blood-lang.org>

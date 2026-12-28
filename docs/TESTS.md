# فهرست ثبت‌شدهٔ تست‌ها

آخرین به‌روزرسانی: ۲۰۲۶-۱۲-۲۸، Blood 0.0.25

این سند مرجع رسمی تست‌های پروژه است. هر تست تازه باید همین‌جا ثبت شود و نام آن دقیقاً با خروجی `blood test --list` یکی باشد. سه سطح داریم: `unit` (تکی)، `comprehensive` (جامع) و `integration` (یکپارچگی). قواعد کامل در بخش ۵ از [PROJECT.md](PROJECT.md) آمده است.

## خلاصهٔ وضعیت

| سطح | تعداد | دستور اجرا | وضعیت |
| --- | ---: | --- | --- |
| تکی (`unit`) | ۶ | `blood test --tag unit` | همه پاس |
| جامع (`comprehensive`) | ۳ | `blood test --tag comprehensive` | همه پاس |
| یکپارچگی (`integration`) | ۱ | `blood test --tag integration` | پاس |
| کل | ۱۰ | `blood test` و `blood test --engine vm` | ۱۰ از ۱۰ در هر دو حالت، `blood lint` صفر هشدار |

## رگرسیون خطی (`LR`)

فایل تست‌های تکی و جامع: `ml/linear_regression_tests.blood`

| شناسه | نام تست | سطح | چه چیزی را تضمین می‌کند |
| --- | --- | --- | --- |
| LR-U1 | `closed form recovers y = 2x + 1` | unit | جواب بسته روی پنج نقطهٔ بدون نویز دقیقاً `w = 2` و `b = 1` می‌دهد و `predict(10) = 21` است (تلورانس `1e-12`). |
| LR-U2 | `closed form matches hand-computed least squares` | unit | جواب بسته روی چهار نقطه با جواب دستی `w = 0.8` و `b = 1.5` یکی است و `predict(5) = 5.5` می‌شود. |
| LR-U3 | `mse is zero on a perfect fit and exact on the zero model` | unit | `mse` روی برازش کامل صفر است، روی مدل صفر روی دادهٔ `y = 2x + 1` دقیقاً ۳۳ می‌شود و روی برش خالی صفر برمی‌گرداند. |
| LR-U4 | `empty data is refused by both fitters` | unit | هر دو تابع برازش روی دادهٔ خالی خطای `FitError.Empty` می‌دهند. |
| LR-U5 | `bad options are refused` | unit | گرادیان نزولی برای `epochs = 0`، نرخ صفر، نرخ منفی و نرخ `NaN` خطای `FitError.BadOption` می‌دهد. |
| LR-U6 | `overflowing descent is reported, not returned` | unit | با نرخ `1e308` و ۱۰ دور، خطای `FitError.Overflow` برمی‌گردد و مدل نامعتبر تحویل داده نمی‌شود. |
| LR-C1 | `gradient descent converges to the closed form on clean data` | comprehensive | گرادیان نزولی (۲۰۰۰ دور، نرخ `0.05`) روی دادهٔ تمیز به جواب بسته و به `w = 2` و `b = 1` تا تلورانس `1e-6` می‌رسد. |
| LR-C2 | `gradient descent converges to the closed form on noisy data` | comprehensive | روی دادهٔ نویزی چهارنقطه‌ای (۵۰۰۰ دور، نرخ `0.05`) به جواب بستهٔ `w = 0.8` و `b = 1.5` تا تلورانس `1e-6` می‌رسد. |
| LR-C3 | `constant x is degenerate for the closed form but predictable by descent` | comprehensive | برای `x` ثابت، جواب بسته خطای `FitError.Degenerate` می‌دهد ولی گرادیان نزولی میانگین `y` را پیش‌بینی می‌کند (تلورانس `1e-6`). |

فایل تست یکپارچگی: `tests/integration/linear_regression_pipeline_tests.blood`

| شناسه | نام تست | سطح | چه چیزی را تضمین می‌کند |
| --- | --- | --- | --- |
| LR-I1 | `train/test pipeline: closed form and descent generalize to the held-out slice` | integration | روی ۲۰۰ نقطهٔ نویزی قطعی با تقسیم ۱۴۰ آموزش و ۶۰ آزمون: جواب بسته `w = 2.002853644136363` و `b = 1.4997989328901622` می‌دهد، گرادیان نزولی (۳۰۰۰ دور، نرخ `0.5`) تا `1e-6` با آن یکی می‌شود، `mse` آموزش `0.008978236324531342` و `mse` آزمون `0.009142985041602781` است و شکاف تعمیم کمتر از `0.001` می‌ماند. |

## نحوهٔ افزودن تست تازه

۱. تست را در فایل `*_tests.blood` همان الگوریتم (یا `tests/integration/` برای یکپارچگی) بنویس و بالای آن برچسب بگذار: `@tag("unit")`، `@tag("comprehensive")` یا `@tag("integration")`.
۲. شناسه‌ای با پیشوند اختصار الگوریتم و شمارهٔ بعدی انتخاب کن (مثلاً `LR-U7`).
۳. ردیف آن را با نام دقیق تست در جدول همین سند اضافه کن.
۴. دستور `blood test --list` را اجرا کن و مطمئن شو نام تست در فهرست آمده است.
۵. دستورهای `blood test`، `blood test --engine vm` و `blood lint` را اجرا کن و وضعیت را در همین سند به‌روز کن.

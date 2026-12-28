# راه‌اندازی روی سیستم تازه

این راهنما می‌گوید چطور روی یک سیستم تازه (ویندوز، لینوکس یا مک) ابزارها را نصب کنی و مطمئن شوی همه‌چیز درست کار می‌کند. نسخه‌های پین‌شده: Blood 0.0.25، LLVM 23.1.7 (clang نسخهٔ ۱۶ یا جدیدتر هم کافی است)، Python نسخهٔ ۳٫۱۱ به بالا.

## پیش‌نیازهای مشترک

- ابزارهای Git و Python نسخهٔ ۳٫۱۱ یا جدیدتر.
- پکیج‌های پایتون با نسخهٔ دقیق: `pip install -r requirements.txt` (برای نمودارها و مرجع‌های NumPy).

## ویندوز (پشتیبانی Blood آزمایشی است)

۱. **Visual Studio Build Tools:** بستهٔ «Visual Studio Build Tools نسخهٔ ۲۰۲۲» را با بار کاری «Desktop development with C++» و Windows SDK نصب کن. وجود `vswhere.exe` و `clang` بعداً توسط `scripts/env.ps1` بررسی می‌شود.

۲. **کامپایلر Blood:** اسکریپت رسمی نصب و آرشیو نسخهٔ 0.0.25 را دانلود و با بررسی SHA-256 نصب کن:

   ```powershell
   $tmp = "$env:TEMP\blood-setup"; New-Item -ItemType Directory -Force $tmp | Out-Null
   curl.exe -fsSL "https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1" -o "$tmp\install.ps1"
   curl.exe -fsSL "https://github.com/anomalyco/blood/releases/download/v0.0.25/blood-0.0.25-windows-x86_64.zip" -o "$tmp\blood-0.0.25-windows-x86_64.zip"
   curl.exe -fsSL "https://github.com/anomalyco/blood/releases/download/v0.0.25/SHA256SUMS.txt" -o "$tmp\SHA256SUMS.txt"
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$tmp\install.ps1" -ArchivePath "$tmp\blood-0.0.25-windows-x86_64.zip" -ChecksumsPath "$tmp\SHA256SUMS.txt"
   ```

   نصب‌کننده چک‌سام را اول بررسی می‌کند، Blood را در `%LOCALAPPDATA%\Programs\Blood` می‌ریزد و `bin` را به PATH کاربر اضافه می‌کند. یک پنجرهٔ تازه باز کن و `blood --version` را امتحان کن.

۳. **بستهٔ LLVM:** آرشیو پرتابل `clang+llvm-23.1.7-x86_64-pc-windows-msvc.tar.xz` را از انتشارهای مخزن `llvm-project` روی گیت‌هاب دانلود و در `%LOCALAPPDATA%\blood-lab\llvm\` باز کن؛ طوری که این فایل وجود داشته باشد:

   ```text
   %LOCALAPPDATA%\blood-lab\llvm\clang+llvm-23.1.7-x86_64-pc-windows-msvc\bin\clang.exe
   ```

   اگر `tar.exe` ویندوز در باز کردن xz گیر کرد، اول با هفت‌زیپ باز کن، یا با پایتون از حالت فشرده خارج کن و بعد `tar -xf` بگیر:

   ```powershell
   python -c "import lzma,shutil; i=lzma.open(r'C:\path\llvm-23.1.7.tar.xz','rb'); o=open(r'C:\path\llvm-23.1.7.tar','wb'); shutil.copyfileobj(i,o,1<<23); o.close(); i.close()"
   tar -xf C:\path\llvm-23.1.7.tar -C "$env:LOCALAPPDATA\blood-lab\llvm"
   ```

   اگر LLVM را جای دیگری گذاشتی، `BLOOD_LLVM_BIN` را به پوشهٔ `bin` آن تنظیم کن. `scripts/env.ps1` این ترتیب را بررسی می‌کند: `BLOOD_LLVM_BIN`، `%LOCALAPPDATA%\blood-lab\llvm`، `.tools\llvm` داخل مخزن، `C:\Program Files\LLVM\bin` و در آخر `clang.exe` روی PATH.

۴. **بررسی:**

   ```powershell
   . .\scripts\env.ps1
   blood --version
   blood check
   blood test
   blood test --engine vm
   blood lint
   ```

## لینوکس (x86-64-v3 یا arm64)

- پیش‌نیازها: glibc نسخهٔ ۲٫۲۷ یا جدیدتر، Clang نسخهٔ ۱۶ یا جدیدتر، و روی x86-64 پردازنده‌ای با AVX2 (Haswell یا Zen به بعد؛ برای CPU قدیمی‌تر `BLOOD_CPU=generic`). روی اوبونتو: `sudo apt-get install -y clang lld`.
- نصب Blood با نصب‌کنندهٔ رسمی: `curl -fsSL https://blood-lang.org/install.sh | sh` (در `~/.blood/bin` نصب می‌شود) یا آرشیو دستی `blood-0.0.25-linux-x86_64.tar.gz` همراه با `SHA256SUMS.txt` در `~/.local/blood`.
- بعد از نصب:

  ```sh
  . ./scripts/env.sh
  blood --version
  blood check && blood test && blood test --engine vm && blood lint
  sh scripts/build-benchmarks.sh
  python scripts/compare.py linear_regression --runs 5
  python scripts/plot_linear_regression.py
  ```

## مک (macOS نسخهٔ ۱۵ یا جدیدتر روی Apple Silicon)

- پیش‌نیازها: Xcode Command Line Tools (`xcode-select --install`).
- نصب Blood با همان نصب‌کنندهٔ رسمی `install.sh` یا آرشیو `blood-0.0.25-macos-arm64.tar.gz`.
- بعد:

  ```sh
  . ./scripts/env.sh
  blood --version
  blood check && blood test && blood test --engine vm && blood lint
  sh scripts/build-benchmarks.sh
  ```

## CI

فایل `.github/workflows/ci.yml` روی push به شاخهٔ `main` و روی pull requestها اجرا می‌شود: لینوکس و مک اجباری‌اند و ویندوز چون در نسخه‌های پیش از ۱٫۰ Blood آزمایشی است با `continue-on-error: true` اجرا می‌شود. این فایل هنوز روی گیت‌هاب اجرا نشده است چون مخزن ریموت ندارد.

## چک‌لیست سلامت

- خروجی `blood --version` باید `blood 0.0.25` را نشان دهد.
- `blood check` باید `ok: check` بدهد.
- دستور `blood test` و `blood test --engine vm` هر دو باید ۱۰ تست پاس بدهند.
- دستور `blood lint` باید صفر هشدار بدهد.
- اسکریپت `python scripts/plot_linear_regression.py` باید سه فایل PNG در `docs/results/figures/` بسازد.

## رفع اشکال

| نشانه | علت | راه‌حل |
| --- | --- | --- |
| `lld-link: error: could not open 'msvcrt.lib'` | متغیرهای MSVC در محیط نیست | `scripts/env.ps1` را بارگذاری کن (از `vcvars64.bat` استفاده می‌کند) |
| `clang.exe not found` | LLVM نصب یا پیدا نشده | LLVM را در مسیر گفته‌شده بگذار یا `BLOOD_LLVM_BIN` را تنظیم کن |
| `blood: command not found` | PATH نشست تازه نیست | پنجرهٔ تازه باز کن یا `env.ps1` / `env.sh` را بارگذاری کن |
| `blood test` با کد ۲ خارج می‌شود | تستی رد شده یا هیچ تستی اجرا نشده | متن خطا را بخوان؛ معمولاً خطای کامپایل یا الگوی اشتباه است |
| `tar.exe: Can't initialize filter; unable to run program "xz"` | `tar` ویندوز ابزار xz ندارد | از 7-Zip یا روش پایتونی بالا استفاده کن |
| `ModuleNotFoundError: numpy` یا `matplotlib` | وابستگی‌های پایتون نصب نیست | `pip install -r requirements.txt` |

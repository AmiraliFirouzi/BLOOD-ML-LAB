#!/bin/sh
# Loads the Blood toolchain into the current shell on Linux / macOS.
# Usage:  . ./scripts/env.sh   (or: source scripts/env.sh)
#
# Blood installer locations are added to PATH when present. If LLVM is not already on PATH,
# point BLOOD_LLVM_BIN at the folder that holds clang:
#     BLOOD_LLVM_BIN=/opt/llvm/bin . ./scripts/env.sh

for blood_dir in "$HOME/.local/blood" "$HOME/.blood/bin" "$HOME/.blood"; do
    if [ -d "$blood_dir" ]; then
        case ":$PATH:" in
            *":$blood_dir:"*) ;;
            *) PATH="$blood_dir:$PATH" ;;
        esac
    fi
done

# Optional Rust toolchain (rustup default location outside the repository).
if [ -d "$HOME/.cargo/bin" ]; then
    case ":$PATH:" in
        *":$HOME/.cargo/bin:"*) ;;
        *) PATH="$HOME/.cargo/bin:$PATH" ;;
    esac
fi

if [ -n "${BLOOD_LLVM_BIN:-}" ]; then
    PATH="$BLOOD_LLVM_BIN:$PATH"
    if [ -x "$BLOOD_LLVM_BIN/clang" ]; then
        export BLOOD_CC="$BLOOD_LLVM_BIN/clang"
    fi
fi

export PATH

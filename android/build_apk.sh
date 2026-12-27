#!/usr/bin/env bash
# Build & sign Khmer TTS & AFK Android APK directly using Android SDK build-tools (no Gradle downloads!)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_DIR="${ANDROID_HOME:-/opt/android-sdk}"
BUILD_TOOLS="$SDK_DIR/build-tools/35.0.0"
PLATFORM_JAR="$SDK_DIR/platforms/android-35/android.jar"

OUT_DIR="$SCRIPT_DIR/build"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/gen" "$OUT_DIR/obj" "$OUT_DIR/dex" "$OUT_DIR/compiled_res"

echo "1/6 Compiling resources with aapt2..."
"$BUILD_TOOLS/aapt2" compile --dir "$SCRIPT_DIR/res" -o "$OUT_DIR/compiled_res/res.zip"

echo "2/6 Linking manifest, resources, and assets..."
"$BUILD_TOOLS/aapt2" link \
  -I "$PLATFORM_JAR" \
  --manifest "$SCRIPT_DIR/AndroidManifest.xml" \
  -A "$SCRIPT_DIR/assets" \
  --java "$OUT_DIR/gen" \
  -o "$OUT_DIR/unsigned.apk" \
  "$OUT_DIR/compiled_res/res.zip" \
  --auto-add-overlay

echo "3/6 Compiling Java sources..."
javac -source 8 -target 8 \
  -bootclasspath "$PLATFORM_JAR:$BUILD_TOOLS/core-lambda-stubs.jar" \
  -cp "$PLATFORM_JAR" \
  -d "$OUT_DIR/obj" \
  "$OUT_DIR/gen/com/khmer/ttsafk/R.java" \
  "$SCRIPT_DIR/src/com/khmer/ttsafk/MainActivity.java"

echo "4/6 Converting bytecode to classes.dex with d8..."
find "$OUT_DIR/obj" -name '*.class' > "$OUT_DIR/classes.txt"
"$BUILD_TOOLS/d8" --lib "$PLATFORM_JAR" --min-api 24 --output "$OUT_DIR/dex" $(cat "$OUT_DIR/classes.txt")

echo "5/6 Packaging classes.dex & aligning APK..."
cp "$OUT_DIR/unsigned.apk" "$OUT_DIR/with_dex.apk"
(cd "$OUT_DIR/dex" && zip -q -u "$OUT_DIR/with_dex.apk" classes.dex)
"$BUILD_TOOLS/zipalign" -f 4 "$OUT_DIR/with_dex.apk" "$OUT_DIR/aligned.apk"

echo "6/6 Signing debug APK..."
KEYSTORE="$SCRIPT_DIR/debug.keystore"
if [[ ! -f "$KEYSTORE" ]]; then
  keytool -genkeypair -v \
    -keystore "$KEYSTORE" \
    -storepass android \
    -alias androiddebugkey \
    -keypass android \
    -keyalg RSA \
    -keysize 2048 \
    -validity 10000 \
    -dname "CN=Khmer TTS AFK,O=Dev,C=KH" >/dev/null 2>&1
fi

FINAL_APK="$OUT_DIR/khmer-tts-afk-debug.apk"
"$BUILD_TOOLS/apksigner" sign \
  --ks "$KEYSTORE" \
  --ks-pass pass:android \
  --ks-key-alias androiddebugkey \
  --key-pass pass:android \
  --out "$FINAL_APK" \
  "$OUT_DIR/aligned.apk"

"$BUILD_TOOLS/apksigner" verify "$FINAL_APK"
ls -lh "$FINAL_APK"
echo "✅ Built & verified APK: $FINAL_APK"

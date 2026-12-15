#!/usr/bin/env bash
# Build Lipflow.app and dist/Lipflow.dmg. Runs on a Mac or a GitHub macOS runner (Xcode 16+;
# Xcode 26 to include Apple Intelligence cleanup and Liquid Glass).
#
# Usage:
#   native/scripts/build-app.sh [--universal] <models-dir>
#
#   <models-dir>   folder with LipflowEncoder.mlpackage, LipflowDecoder.mlpackage and
#                  LipflowLM.mlpackage (or already compiled .mlmodelc) plus tokens.txt, as written
#                  by native/export/export_coreml.py
#   --universal    build for Apple Silicon and Intel (default: arm64 only)
#
# Environment (all optional):
#   LIPFLOW_VERSION    version string; default `git describe --tags` (v0.4.0-3-gabc → 0.4.0)
#   LIPFLOW_BUILD      build number; default the number of commits
#   DEVELOPER_ID_APP   codesign identity, e.g. "Developer ID Application: Name (TEAMID)".
#                      Unset: ad-hoc signature (runs on this Mac; Gatekeeper blocks it elsewhere).
#   NOTARY_PROFILE     notarytool keychain profile (made once with `xcrun notarytool
#                      store-credentials`): notarize and staple the DMG. Used on a Mac.
#   NOTARY_KEY_ID, NOTARY_ISSUER_ID, NOTARY_KEY_PATH
#                      App Store Connect API key (.p8 path): notarize and staple the DMG (CI).
#   DIST_DIR           output folder (default: <repo>/dist)
#   LIPFLOW_USAGE_URL  Lipflow's usage receiver (infra/usage), e.g. https://lipflow-usage.vercel.app.
#                      Unset: the app sends no usage counts at all.
#
# Output: dist/Lipflow.app and dist/Lipflow.dmg (the DMG is always made).
set -euo pipefail

die() { echo "error: $*" >&2; exit 1; }
step() { printf '\n==> %s\n' "$*"; }

[[ "$(uname -s)" == "Darwin" ]] || die "build-app.sh runs on macOS (it needs swift, xcrun, codesign and hdiutil)"

UNIVERSAL=0
MODELS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --universal) UNIVERSAL=1 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) [[ -z "$MODELS" ]] || die "give one models folder"; MODELS="$1" ;;
  esac
  shift
done
[[ -n "$MODELS" ]] || die "usage: $0 [--universal] <models-dir>"
[[ -d "$MODELS" ]] || die "models folder not found: $MODELS"
MODELS="$(cd "$MODELS" && pwd)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="$(cd "$NATIVE/.." && pwd)"
PKG="$NATIVE/App"
RES_SRC="$PKG/Resources"
ENTITLEMENTS="$RES_SRC/Lipflow.entitlements"
DIST="${DIST_DIR:-$REPO/dist}"
APP="$DIST/Lipflow.app"
DMG="$DIST/Lipflow.dmg"
PLIST_BUDDY=/usr/libexec/PlistBuddy
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
shopt -s nullglob

# -- version ------------------------------------------------------------------------------------
DESCRIBE="${LIPFLOW_VERSION:-$(git -C "$REPO" describe --tags 2>/dev/null || echo 0.0.0)}"
SHORT_VERSION="$(printf '%s' "$DESCRIBE" | sed -E 's/^[vV]//' | grep -Eo '^[0-9]+(\.[0-9]+){0,2}' || true)"
[[ -n "$SHORT_VERSION" ]] || SHORT_VERSION="0.0.0"
BUILD_NUMBER="${LIPFLOW_BUILD:-$(git -C "$REPO" rev-list --count HEAD 2>/dev/null || echo 1)}"
echo "Lipflow $SHORT_VERSION ($BUILD_NUMBER)"

# -- compile ------------------------------------------------------------------------------------
if [[ "$UNIVERSAL" == 1 ]]; then
  ARCH_FLAGS=(--arch arm64 --arch x86_64)
  ARCH_DESC="arm64 + x86_64"
else
  ARCH_FLAGS=(--arch arm64)
  ARCH_DESC="arm64"
fi
step "Building Lipflow (release, $ARCH_DESC)"
swift build -c release --package-path "$PKG" "${ARCH_FLAGS[@]}"
BIN_DIR="$(swift build -c release --package-path "$PKG" "${ARCH_FLAGS[@]}" --show-bin-path)"
BIN="$BIN_DIR/Lipflow"
[[ -x "$BIN" ]] || die "no executable at $BIN"
lipo -info "$BIN"

# -- bundle -------------------------------------------------------------------------------------
step "Assembling $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/Models"
cp "$BIN" "$APP/Contents/MacOS/Lipflow"
cp "$RES_SRC/Info.plist" "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"
"$PLIST_BUDDY" -c "Set :CFBundleShortVersionString $SHORT_VERSION" "$APP/Contents/Info.plist"
"$PLIST_BUDDY" -c "Set :CFBundleVersion $BUILD_NUMBER" "$APP/Contents/Info.plist"
if [[ -n "${LIPFLOW_USAGE_URL:-}" ]]; then
  [[ "$LIPFLOW_USAGE_URL" == https://* ]] || die "LIPFLOW_USAGE_URL must be an https:// address"
  "$PLIST_BUDDY" -c "Add :LipflowUsageURL string $LIPFLOW_USAGE_URL" "$APP/Contents/Info.plist"
  echo "Usage counts go to $LIPFLOW_USAGE_URL"
else
  echo "No LIPFLOW_USAGE_URL: this build sends no usage counts"
fi
# SwiftPM resource bundles, if a dependency ships any.
# VERIFY: Bundle.module finds them under Contents/Resources (LipflowKit loads its models from the app).
for bundle in "$BIN_DIR"/*.bundle; do
  cp -R "$bundle" "$APP/Contents/Resources/"
done

# -- models -------------------------------------------------------------------------------------
step "Compiling Core ML models from $MODELS"
MODELS_OUT="$APP/Contents/Resources/Models"
for name in LipflowEncoder LipflowDecoder LipflowLM; do
  if [[ -d "$MODELS/$name.mlmodelc" ]]; then
    cp -R "$MODELS/$name.mlmodelc" "$MODELS_OUT/"
  elif [[ -d "$MODELS/$name.mlpackage" ]]; then
    echo "  $name.mlpackage"
    xcrun coremlcompiler compile "$MODELS/$name.mlpackage" "$MODELS_OUT" >/dev/null
  else
    die "missing $name.mlpackage in $MODELS"
  fi
  [[ -d "$MODELS_OUT/$name.mlmodelc" ]] || die "compiling $name produced no $name.mlmodelc"
done
[[ -f "$MODELS/tokens.txt" ]] || die "missing tokens.txt in $MODELS"
cp "$MODELS/tokens.txt" "$MODELS_OUT/"
# The model is non-commercial research use only; its terms travel with the app.
cp "$REPO/THIRD_PARTY_NOTICES" "$REPO/LICENSE" "$APP/Contents/Resources/"
du -sh "$MODELS_OUT"

# -- icon ---------------------------------------------------------------------------------------
ICON_PNG="$RES_SRC/AppIcon.png"
if [[ ! -f "$ICON_PNG" ]]; then  # draw the default icon (pink squircle, white mouth)
  ICON_PNG="$WORK/AppIcon.png"
  swift "$(dirname "$0")/make-icon.swift" "$ICON_PNG" >/dev/null || true
fi
if [[ -f "$ICON_PNG" ]]; then
  step "Making AppIcon.icns from $ICON_PNG"
  ICONSET="$WORK/AppIcon.iconset"
  mkdir -p "$ICONSET"
  for size in 16 32 128 256 512; do
    sips -z "$size" "$size" "$ICON_PNG" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
    sips -z $((size * 2)) $((size * 2)) "$ICON_PNG" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
  done
  iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"
  "$PLIST_BUDDY" -c "Add :CFBundleIconFile string AppIcon" "$APP/Contents/Info.plist" 2>/dev/null \
    || "$PLIST_BUDDY" -c "Set :CFBundleIconFile AppIcon" "$APP/Contents/Info.plist"
else
  echo "(could not draw an icon: the app gets the generic one)"
fi

# -- weak link check ----------------------------------------------------------------------------
# FoundationModels exists only on macOS 26: a strong link would stop the app launching on 14/15.
LOAD_COMMANDS="$(otool -l "$APP/Contents/MacOS/Lipflow")"
if grep -q "FoundationModels.framework" <<<"$LOAD_COMMANDS"; then
  WEAK_LOADS="$(grep -A2 "LC_LOAD_WEAK_DYLIB" <<<"$LOAD_COMMANDS" || true)"
  if grep -q "FoundationModels.framework" <<<"$WEAK_LOADS"; then
    echo "FoundationModels is weak-linked: OK on macOS 14 and 15"
  else
    die "FoundationModels is strongly linked: the app would not launch before macOS 26"
  fi
fi

# -- sign ---------------------------------------------------------------------------------------
if [[ -n "${DEVELOPER_ID_APP:-}" ]]; then
  step "Signing with \"$DEVELOPER_ID_APP\" (hardened runtime)"
  codesign --force --deep --options runtime --timestamp \
    --entitlements "$ENTITLEMENTS" --sign "$DEVELOPER_ID_APP" "$APP"
else
  step "Signing ad hoc (set DEVELOPER_ID_APP for a Developer ID signature)"
  codesign --force --deep --entitlements "$ENTITLEMENTS" --sign - "$APP"
fi
codesign --verify --deep --strict --verbose=2 "$APP"

# -- DMG ----------------------------------------------------------------------------------------
step "Creating $DMG"
STAGE="$WORK/dmg"
mkdir -p "$STAGE/.background"
ditto "$APP" "$STAGE/Lipflow.app"
ln -s /Applications "$STAGE/Applications"
# The window: a background saying what to do, Lipflow on the left, Applications on the right.
swift "$SCRIPT_DIR/make-dmg-background.swift" "$WORK/bg.png" "$WORK/bg@2x.png" >/dev/null
tiffutil -cathidpicheck "$WORK/bg.png" "$WORK/bg@2x.png" -out "$STAGE/.background/background.tiff" >/dev/null 2>&1
RW="$WORK/rw.dmg"
hdiutil create -volname "Lipflow" -srcfolder "$STAGE" -ov -format UDRW -fs HFS+ "$RW" >/dev/null
MOUNT="$(hdiutil attach -readwrite -noverify -noautoopen "$RW" | awk -F'\t' '/\/Volumes\//{print $NF}')"
[[ -d "$MOUNT" ]] || die "could not mount the DMG to lay it out"
VOLUME="$(basename "$MOUNT")"
# Finder writes the window's layout (.DS_Store). It needs Automation permission for Finder the
# first time; without it, or on a timeout, the DMG keeps Finder's default layout.
if perl -e 'alarm 90; exec @ARGV' osascript >/dev/null <<APPLESCRIPT
tell application "Finder"
  tell disk "$VOLUME"
    open
    set current view of container window to icon view
    set toolbar visible of container window to false
    set statusbar visible of container window to false
    set the bounds of container window to {200, 120, 840, 548}
    set viewOptions to the icon view options of container window
    set arrangement of viewOptions to not arranged
    set icon size of viewOptions to 128
    set text size of viewOptions to 13
    set background picture of viewOptions to file ".background:background.tiff"
    set position of item "Lipflow.app" of container window to {160, 200}
    set position of item "Applications" of container window to {480, 200}
    close
    open
    update without registering applications
    delay 2
    close
  end tell
end tell
APPLESCRIPT
then
  echo "Laid out the DMG window"
else
  echo "(could not lay out the DMG window with Finder: it opens with Finder's default layout)"
fi
chmod -Rf go-w "$MOUNT" || true
sync
# Right after the layout, Finder (or Spotlight) can still hold the volume for a few seconds, and a
# detach then fails with "resource busy": retry with a growing pause, then force it, showing why.
DETACHED=false
for ATTEMPT in 1 2 3 4 5; do
  if hdiutil detach "$MOUNT" >/dev/null 2>&1; then DETACHED=true; break; fi
  echo "(the DMG volume is busy, detach attempt $ATTEMPT; retrying in $((ATTEMPT * 2)) s)"
  sleep $((ATTEMPT * 2))
done
if [[ "$DETACHED" != true ]]; then
  hdiutil detach "$MOUNT" -force || die "could not detach $MOUNT"
fi
rm -f "$DMG"
hdiutil convert "$RW" -format UDZO -imagekey zlib-level=9 -o "$DMG" >/dev/null
if [[ -n "${DEVELOPER_ID_APP:-}" ]]; then
  codesign --force --timestamp --sign "$DEVELOPER_ID_APP" "$DMG"
fi

# -- notarize -----------------------------------------------------------------------------------
NOTARY_AUTH=()
if [[ -n "${NOTARY_PROFILE:-}" ]]; then
  NOTARY_AUTH=(--keychain-profile "$NOTARY_PROFILE")
elif [[ -n "${NOTARY_KEY_ID:-}" && -n "${NOTARY_ISSUER_ID:-}" && -n "${NOTARY_KEY_PATH:-}" ]]; then
  [[ -f "$NOTARY_KEY_PATH" ]] || die "NOTARY_KEY_PATH is not a file: $NOTARY_KEY_PATH"
  NOTARY_AUTH=(--key "$NOTARY_KEY_PATH" --key-id "$NOTARY_KEY_ID" --issuer "$NOTARY_ISSUER_ID")
fi
if [[ ${#NOTARY_AUTH[@]} -gt 0 ]]; then
  [[ -n "${DEVELOPER_ID_APP:-}" ]] || die "notarizing needs a Developer ID signature: set DEVELOPER_ID_APP"
  step "Notarizing (usually a few minutes)"
  RESULT="$WORK/notary.json"
  xcrun notarytool submit "$DMG" "${NOTARY_AUTH[@]}" --wait --output-format json >"$RESULT" || true
  cat "$RESULT"; echo
  # VERIFY: plutil reads notarytool's JSON output (`raw` needs macOS 12+).
  STATUS="$(/usr/bin/plutil -extract status raw -o - "$RESULT" 2>/dev/null || echo unknown)"
  if [[ "$STATUS" != "Accepted" ]]; then
    SUBMISSION="$(/usr/bin/plutil -extract id raw -o - "$RESULT" 2>/dev/null || true)"
    if [[ -n "$SUBMISSION" ]]; then
      xcrun notarytool log "$SUBMISSION" "${NOTARY_AUTH[@]}" || true
    fi
    die "notarization status: $STATUS"
  fi
  step "Stapling the notarization ticket"
  xcrun stapler staple "$DMG"
  xcrun stapler validate "$DMG"
else
  echo
  echo "(not notarized: set NOTARY_PROFILE, or NOTARY_KEY_ID + NOTARY_ISSUER_ID + NOTARY_KEY_PATH, to notarize)"
fi

step "Done"
echo "  $APP"
echo "  $DMG ($(du -h "$DMG" | cut -f1))"

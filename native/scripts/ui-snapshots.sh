#!/usr/bin/env bash
# Pictures of every Lipflow screen, for reviewing the design: setup pages, Settings, About and the
# menu in light and dark mode, the HUD states, the app icon at every size, and (with --dmg) the
# DMG window. Each picture is of that one window only (`screencapture -l`), never the screen.
#
# Usage: native/scripts/ui-snapshots.sh <out-folder> [--dmg path/to/Lipflow.dmg]
#
# It runs a debug build as a separate app (bundle id com.lipflow.app.uisnapshot, its own data
# folder), so your real Lipflow's settings and permissions are untouched, and deletes that app's
# settings afterwards. The windows show up on screen for a few seconds each. The terminal running
# this needs Screen Recording permission.
set -euo pipefail

die() { echo "error: $*" >&2; exit 1; }
[[ $# -ge 1 ]] || die "usage: $0 <out-folder> [--dmg Lipflow.dmg]"
OUT="$1"; shift
DMG=""
if [[ "${1:-}" == "--dmg" ]]; then DMG="${2:-}"; [[ -f "$DMG" ]] || die "no DMG at $DMG"; fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$SCRIPT_DIR/../App"
ID=com.lipflow.app.uisnapshot
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"; defaults delete "$ID" >/dev/null 2>&1 || true' EXIT
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

echo "==> Debug build"
swift build --package-path "$PKG" >/dev/null
BIN="$(swift build --package-path "$PKG" --show-bin-path)/Lipflow"

echo "==> App icon at every size"
ICON_PNG="$PKG/Resources/AppIcon.png"
[[ -f "$ICON_PNG" ]] || { ICON_PNG="$WORK/AppIcon.png"; swift "$SCRIPT_DIR/make-icon.swift" "$ICON_PNG" >/dev/null; }
ICONSET="$WORK/AppIcon.iconset"; mkdir -p "$ICONSET"
for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$ICON_PNG" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
  sips -z $((size * 2)) $((size * 2)) "$ICON_PNG" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$WORK/AppIcon.icns"
swift "$SCRIPT_DIR/icon-sheet.swift" "$ICON_PNG" "$OUT/icon-sizes.png" >/dev/null

echo "==> Snapshot app"
APP="$WORK/Lipflow Snapshots.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/Lipflow"
cp "$PKG/Resources/Info.plist" "$APP/Contents/Info.plist"
cp "$WORK/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $ID" "$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString ${LIPFLOW_VERSION:-0.1.0}" "$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Add :CFBundleIconFile string AppIcon" "$APP/Contents/Info.plist"
codesign --force --sign - "$APP" >/dev/null 2>&1

echo "==> Screens (windows open and close by themselves)"
LIPFLOW_UI_SNAPSHOTS="$OUT" LIPFLOW_HOME="$WORK/home" "$APP/Contents/MacOS/Lipflow" >"$WORK/run.log" 2>&1 &
PID=$!
for _ in $(seq 1 120); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$PID" 2>/dev/null; then kill "$PID"; die "the snapshot app didn't finish in 2 minutes"; fi

if [[ -n "$DMG" ]]; then
  echo "==> DMG window"
  MNT="$WORK/mnt"; mkdir -p "$MNT"
  hdiutil attach -readonly -mountpoint "$MNT" "$DMG" >/dev/null
  open "$MNT"
  sleep 3
  WID="$(swift "$SCRIPT_DIR/window-id.swift" Finder Lipflow 2>/dev/null || true)"
  if [[ -n "$WID" ]]; then screencapture -x -o -l "$WID" "$OUT/dmg-window.png"; else echo "  (no Finder window found)"; fi
  hdiutil detach "$MNT" -quiet || true  # closes the Finder window too
fi

echo "==> Saved to $OUT"
ls "$OUT"

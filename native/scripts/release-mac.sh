#!/usr/bin/env bash
# Build a Developer ID signed, notarized and stapled dist/Lipflow.dmg on a Mac, then run the
# checks to do before a release. It never tags or publishes anything.
#
# Usage:
#   native/scripts/release-mac.sh [--universal] <models-dir>
#
#   <models-dir>   as for build-app.sh: the three Core ML models (.mlpackage or .mlmodelc) and
#                  tokens.txt
#
# One-time setup on the Mac:
#   1. A "Developer ID Application" certificate for the team in the login keychain
#      (Xcode > Settings > Accounts > Manage Certificates > + > Developer ID Application).
#   2. A notarytool keychain profile. It asks for an app-specific password, which you make at
#      account.apple.com > Sign-In and Security > App-Specific Passwords:
#        xcrun notarytool store-credentials lipflow-notary --apple-id <apple id> --team-id <team>
#
# Environment (all optional):
#   LIPFLOW_TEAM_ID    Apple team id (default JUBFND4JUY)
#   NOTARY_PROFILE     notarytool keychain profile (default lipflow-notary)
#   LIPFLOW_USAGE_URL  usage receiver (default https://lipflow-usage.vercel.app; empty: none)
#   LIPFLOW_VERSION, LIPFLOW_BUILD, DIST_DIR   passed to build-app.sh
set -euo pipefail

die() { echo "error: $*" >&2; exit 1; }
step() { printf '\n==> %s\n' "$*"; }

[[ "$(uname -s)" == "Darwin" ]] || die "release-mac.sh runs on macOS"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
DIST="${DIST_DIR:-$REPO/dist}"
TEAM="${LIPFLOW_TEAM_ID:-JUBFND4JUY}"
export NOTARY_PROFILE="${NOTARY_PROFILE:-lipflow-notary}"
# Release builds send usage counts to Lipflow's receiver (infra/usage); set it empty to send none.
export LIPFLOW_USAGE_URL="${LIPFLOW_USAGE_URL-https://lipflow-usage.vercel.app}"

# -- preflight ----------------------------------------------------------------------------------
step "Checking the signing identity and notary credentials"
IDENTITY="$(security find-identity -v -p codesigning \
  | grep -o "\"Developer ID Application: [^\"]*($TEAM)\"" | head -1 | tr -d '"' || true)"
[[ -n "$IDENTITY" ]] || die "no \"Developer ID Application\" identity for team $TEAM in the keychain.
  Xcode > Settings > Accounts > (team) > Manage Certificates > + > Developer ID Application"
echo "  $IDENTITY"
xcrun notarytool history --keychain-profile "$NOTARY_PROFILE" >/dev/null 2>&1 \
  || die "no working notarytool keychain profile \"$NOTARY_PROFILE\". Make one with:
  xcrun notarytool store-credentials $NOTARY_PROFILE --apple-id <apple id> --team-id $TEAM"
echo "  notary profile: $NOTARY_PROFILE"

# -- build, sign, DMG, notarize, staple ---------------------------------------------------------
DEVELOPER_ID_APP="$IDENTITY" DIST_DIR="$DIST" "$SCRIPT_DIR/build-app.sh" "$@"
DMG="$DIST/Lipflow.dmg"
[[ -f "$DMG" ]] || die "no DMG at $DMG"

# -- checks -------------------------------------------------------------------------------------
step "Checking the DMG"
xcrun stapler validate "$DMG"
spctl --assess --type open --context context:primary-signature --verbose=2 "$DMG"

# Check the app as a user gets it: copied out of the mounted DMG into a fresh folder.
MNT="$(mktemp -d)"
CLEAN="$(mktemp -d)"
trap 'hdiutil detach "$MNT" -quiet 2>/dev/null || true; rm -rf "$CLEAN"' EXIT
hdiutil attach -nobrowse -readonly -mountpoint "$MNT" "$DMG" >/dev/null
ditto "$MNT/Lipflow.app" "$CLEAN/Lipflow.app"
APP="$CLEAN/Lipflow.app"
PLIST="$APP/Contents/Info.plist"

step "Checking the app copied out of the DMG"
codesign --verify --deep --strict --verbose=2 "$APP"
SIG="$(codesign -dvvv "$APP" 2>&1)"
grep -q "TeamIdentifier=$TEAM" <<<"$SIG" || die "app is not signed by team $TEAM"
grep -Eq "flags=.*runtime" <<<"$SIG" || die "app is not signed with the hardened runtime"
grep -q "Timestamp=" <<<"$SIG" || die "app signature has no secure timestamp"
ENT="$(codesign -d --entitlements - --xml "$APP" 2>/dev/null)"
grep -q "com.apple.security.device.camera" <<<"$ENT" || die "camera entitlement missing"
spctl --assess --type execute --verbose=4 "$APP" 2>&1 | tee /dev/stderr | grep -q "Notarized Developer ID" \
  || die "Gatekeeper does not see the app as notarized"

CAMERA_TEXT="$(/usr/libexec/PlistBuddy -c "Print :NSCameraUsageDescription" "$PLIST" 2>/dev/null || true)"
[[ -n "$CAMERA_TEXT" ]] || die "NSCameraUsageDescription is missing"
echo "  camera prompt: $CAMERA_TEXT"
VERSION="$(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$PLIST")"
BUILD="$(/usr/libexec/PlistBuddy -c "Print :CFBundleVersion" "$PLIST")"
[[ "$VERSION" != "0.0.0" ]] || die "version is 0.0.0: tag the commit or set LIPFLOW_VERSION"
echo "  version $VERSION ($BUILD)"
echo "  usage counts go to: $(/usr/libexec/PlistBuddy -c "Print :LipflowUsageURL" "$PLIST" 2>/dev/null || echo "nowhere")"
for name in LipflowEncoder LipflowDecoder LipflowLM; do
  [[ -d "$APP/Contents/Resources/Models/$name.mlmodelc" ]] || die "$name.mlmodelc missing from the app"
done
[[ -f "$APP/Contents/Resources/Models/tokens.txt" ]] || die "tokens.txt missing from the app"
grep -q "non-commercial research use only" "$APP/Contents/Resources/THIRD_PARTY_NOTICES" \
  || die "THIRD_PARTY_NOTICES missing from the app"

step "Ready for release (nothing was tagged or published)"
echo "  $DMG ($(du -h "$DMG" | cut -f1)), Lipflow $VERSION ($BUILD)"
echo "  Still to do by hand: open it on a Mac, grant Camera, Input Monitoring and Accessibility,"
echo "  and dictate one sentence."

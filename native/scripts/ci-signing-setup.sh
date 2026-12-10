#!/usr/bin/env bash
# CI helper (GitHub Actions, macOS runner): turn the signing secrets into what build-app.sh needs.
#
# Usage, as a workflow step before build-app.sh:
#   - run: native/scripts/ci-signing-setup.sh
#     env:
#       DEVELOPER_ID_P12_BASE64: ${{ secrets.DEVELOPER_ID_P12_BASE64 }}
#       DEVELOPER_ID_P12_PASSWORD: ${{ secrets.DEVELOPER_ID_P12_PASSWORD }}
#       NOTARY_KEY_P8_BASE64: ${{ secrets.NOTARY_KEY_P8_BASE64 }}
#
# Imports the Developer ID certificate into a temporary keychain and writes the App Store Connect
# key to a file, then exports DEVELOPER_ID_APP and NOTARY_KEY_PATH through $GITHUB_ENV.
# NOTARY_KEY_ID and NOTARY_ISSUER_ID go straight from secrets to build-app.sh's environment.
# Without the secrets (forks, pull requests) it does nothing and the build is signed ad hoc.
set -euo pipefail

: "${RUNNER_TEMP:?run this on a GitHub Actions runner}"
: "${GITHUB_ENV:?run this on a GitHub Actions runner}"

if [[ -z "${DEVELOPER_ID_P12_BASE64:-}" ]]; then
  echo "No DEVELOPER_ID_P12_BASE64 secret: the app will be signed ad hoc and not notarized."
  exit 0
fi

KEYCHAIN="$RUNNER_TEMP/lipflow-signing.keychain-db"
KEYCHAIN_PASSWORD="$(uuidgen)"
P12="$RUNNER_TEMP/developer-id.p12"
printf '%s' "$DEVELOPER_ID_P12_BASE64" | base64 --decode >"$P12"

security create-keychain -p "$KEYCHAIN_PASSWORD" "$KEYCHAIN"
security set-keychain-settings -lut 21600 "$KEYCHAIN"
security unlock-keychain -p "$KEYCHAIN_PASSWORD" "$KEYCHAIN"
security import "$P12" -k "$KEYCHAIN" -P "${DEVELOPER_ID_P12_PASSWORD:-}" -f pkcs12 -T /usr/bin/codesign
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$KEYCHAIN_PASSWORD" "$KEYCHAIN" >/dev/null
# Put it in the search list (keeping the existing keychains) so codesign finds the identity.
EXISTING="$(security list-keychains -d user | tr -d '"' | xargs)"
# shellcheck disable=SC2086  # the keychain paths have no spaces on runners
security list-keychains -d user -s "$KEYCHAIN" $EXISTING
rm -f "$P12"

IDENTITY="$(security find-identity -v -p codesigning "$KEYCHAIN" \
  | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -n 1)"
[[ -n "$IDENTITY" ]] || { echo "error: no \"Developer ID Application\" identity in the .p12" >&2; exit 1; }
echo "DEVELOPER_ID_APP=$IDENTITY" >>"$GITHUB_ENV"
echo "Signing identity: $IDENTITY"

if [[ -n "${NOTARY_KEY_P8_BASE64:-}" ]]; then
  KEY_PATH="$RUNNER_TEMP/notary-key.p8"
  printf '%s' "$NOTARY_KEY_P8_BASE64" | base64 --decode >"$KEY_PATH"
  chmod 600 "$KEY_PATH"
  echo "NOTARY_KEY_PATH=$KEY_PATH" >>"$GITHUB_ENV"
  echo "Notary key written (notarization on)."
else
  echo "No NOTARY_KEY_P8_BASE64 secret: the DMG will be signed but not notarized."
fi

# Lipflow for Mac (native app)

Hold a key, silently mouth words at the webcam, let go, and the text is pasted at your cursor.
This is the native menu-bar app: a signed DMG, drag to Applications, open, allow three
permissions, dictate. No Python, no terminal, no training step.

It is a port of the Python app in `lipflow/` (still the Windows/Linux version and the reference)
on top of `native/LipflowKit` (Core ML models, Vision face tracking, beam search). See
`native/DESIGN.md` for the pipeline.

## What it does

- **Menu bar only** (no Dock icon). The menu shows Loading/Ready, the key to hold, the cleanup
  choice, Copy last dictation, Open history, Edit custom words…, Settings…, Quit.
- **Push-to-talk:** hold Right Option (or Left Option, Right Command, Right Control, Fn) and
  mouth your words; release to paste. Double-tap for hands-free (up to 60 s), tap again to finish.
  Esc cancels; any other key while holding cancels too (Option+letter shortcuts keep working).
- **Camera:** the Mac's built-in camera by default (never an iPhone), opened when you press the
  key and closed after 45 s idle, so the green light isn't on all day. Each frame keeps only a
  grayscale crop of the face (as the Python app does).
- **HUD:** a floating pill at the top centre of the screen with a mirrored close-up of your lips,
  the tracked lip contour, a lip-motion meter and the live words (Liquid Glass on macOS 26).
  *Show Lip Preview* in the menu hides the close-up; the pill, meter and live words stay.
- **Cleanup** of the raw lip-reading guesses, in Settings:
  - *Automatic:* Apple Intelligence (macOS 26, on device) → Claude if you saved an API key → offline rules.
  - *Apple Intelligence*, *Claude* (your Anthropic API key, kept in the Keychain), or *Off* (offline rules).
  - Only text is ever sent to Claude, never video. Any error falls back to the offline rules.
- **Your data** lives in `~/Library/Application Support/Lipflow/`: `history.jsonl` (same format as
  the Python app), `words.txt` (custom names and terms), and, only if you turn it on,
  `clips/dictations/` (the last 100 mouth-crop clips as `.npy`, for measuring accuracy).

## Layout

```
native/App/
  Package.swift                 executable product "Lipflow" (macOS 14+), depends on ../LipflowKit
  Sources/LipflowAppCore/       pure Swift, no AppKit: push-to-talk timing, cleanup rules and
                                prompts, clip checks, pixel helpers, history/npy records,
                                preview pacing, the face-tracking throttle
  Sources/Lipflow/              the app
    LipflowApp.swift            @main, MenuBarExtra, app delegate, menu
    AppController.swift         wiring: start / stop / cancel, previews, final read, paste
    Hotkey.swift                CGEvent tap (Input Monitoring)
    Camera.swift                AVCaptureSession, Vision anchors, gray face crops, HUD thumbnails
    Dictation.swift             the model queue: load, paced previews, final read
    Cleaner.swift               Apple Intelligence, Claude over HTTPS, Keychain, offline rules
    HUD.swift                   the floating panel (NSPanel + SwiftUI)
    Paster.swift                clipboard + ⌘V, then restore the clipboard (Accessibility)
    Onboarding.swift            Welcome → Permissions → Try it → Done
    SettingsView.swift          Settings window
    Permissions.swift           permission status/requests, launch at login, relaunch
    Storage.swift               UserDefaults keys, files under Application Support
  Tests/LipflowAppCoreTests/    parity tests against the Python functions
  Resources/Info.plist          bundle id com.lipflow.app, LSUIElement, camera usage string
  Resources/Lipflow.entitlements  hardened runtime: camera + network client, no sandbox
  Resources/AppIcon.png         optional 1024 px icon (build-app.sh makes AppIcon.icns from it)
native/scripts/
  build-app.sh                  build, bundle models, sign, DMG, notarize
  ci-signing-setup.sh           GitHub Actions: secrets → keychain + key file for build-app.sh
```

The app is not sandboxed on purpose: a sandboxed app can't install the global key tap or paste
into other apps.

## Build it on a Mac

You need Xcode 16 or later (Xcode 26 to include Apple Intelligence cleanup and Liquid Glass) and
the exported Core ML models (`native/export/export_coreml.py` writes `LipflowEncoder.mlpackage`,
`LipflowDecoder.mlpackage`, `LipflowLM.mlpackage` and `tokens.txt`).

```sh
native/scripts/build-app.sh path/to/models              # Apple Silicon
native/scripts/build-app.sh --universal path/to/models  # Apple Silicon + Intel
open dist/Lipflow.app
```

Without signing secrets the app is signed ad hoc: it runs on the Mac that built it. Permissions
(Camera, Input Monitoring, Accessibility) are tied to the signature, so after rebuilding an
ad-hoc app macOS may ask again; use **Settings → Run setup again** or remove Lipflow from the
lists in System Settings → Privacy & Security.

Tests for the pure-Swift core (parity with the Python functions):

```sh
swift test --package-path native/App
```

During development, `LIPFLOW_MODELS=/path/to/compiled/models` points the app at a folder of
`.mlmodelc` + `tokens.txt` instead of the bundle, and `LIPFLOW_HOME` moves the data folder (as in
the Python app). Logs: `log stream --info --predicate 'subsystem BEGINSWITH "com.lipflow"'`.

Where the time goes, from the log:
- After each dictation, one line splits the final read into its steps: waiting behind a live preview,
  crops, encode (with the encoder length and compute units), beam, cleanup (and which one), total.
  The same line gives Vision's time per tracked frame.
- "text ready … s after letting go of the key" adds the 0.4 s tail.
- "first frame … s after the key" (category camera) is how much of the start of a dictation the
  camera missed: short when it was already open, longer when it had closed after 45 s idle.
- Once per app version, after the encoder lengths are prewarmed, the log says where Core ML plans
  to run the encoder, e.g. "Neural Engine 97%, CPU 3%".

## Signed and notarized releases: GitHub secrets

So that anyone can download the DMG and open it without Gatekeeper warnings, the release build is
signed with a Developer ID certificate and notarized by Apple. That needs five repository secrets,
which only the Apple Developer account holder (Amy) can create. Add them in GitHub under
**Settings → Secrets and variables → Actions → New repository secret**, or with the GitHub CLI as
shown. Never paste them into issues, pull requests, commits or chat.

| Secret | What it is |
| --- | --- |
| `DEVELOPER_ID_P12_BASE64` | The Developer ID Application certificate and its private key, exported as .p12, base64-encoded |
| `DEVELOPER_ID_P12_PASSWORD` | The password chosen when exporting the .p12 |
| `NOTARY_KEY_ID` | The App Store Connect API key's Key ID (e.g. `ABC123DEFG`) |
| `NOTARY_ISSUER_ID` | The App Store Connect Issuer ID (a UUID) |
| `NOTARY_KEY_P8_BASE64` | The API key file `AuthKey_<KeyID>.p8`, base64-encoded |

### 1. Developer ID certificate → `DEVELOPER_ID_P12_BASE64`, `DEVELOPER_ID_P12_PASSWORD`

1. On your Mac, open Xcode → Settings → Accounts, select your Apple ID and team, click
   **Manage Certificates…**, then **+** → **Developer ID Application**. (Or create it at
   developer.apple.com → Certificates, Identifiers & Profiles → Certificates → **+** →
   Developer ID Application, with a certificate signing request from Keychain Access.)
2. Open Keychain Access → login keychain → **My Certificates**, find
   "Developer ID Application: *Your Name* (*TEAMID*)", right-click → **Export…**, save as
   `DeveloperID.p12` and choose a strong password. That password is `DEVELOPER_ID_P12_PASSWORD`.
3. Store both without copying the file's contents around:

   ```sh
   base64 -i DeveloperID.p12 | gh secret set DEVELOPER_ID_P12_BASE64
   gh secret set DEVELOPER_ID_P12_PASSWORD    # prompts for the value
   ```

   Then delete `DeveloperID.p12` (the certificate stays in your keychain).

### 2. App Store Connect API key → `NOTARY_KEY_ID`, `NOTARY_ISSUER_ID`, `NOTARY_KEY_P8_BASE64`

1. Go to App Store Connect → **Users and Access** → **Integrations** → **App Store Connect API**
   → **Team Keys**, click **+**, name it "Lipflow notarization", role **Developer**, then
   **Generate**.
2. **Download** the key (`AuthKey_<KeyID>.p8`). Apple lets you download it only once.
3. The **Key ID** is in the key's row; the **Issuer ID** is shown above the list.

   ```sh
   gh secret set NOTARY_KEY_ID       # paste the Key ID when prompted
   gh secret set NOTARY_ISSUER_ID    # paste the Issuer ID when prompted
   base64 -i AuthKey_XXXXXXXXXX.p8 | gh secret set NOTARY_KEY_P8_BASE64
   ```

   Keep the .p8 somewhere safe (a password manager) or delete it; you can revoke and recreate
   keys in App Store Connect.

### How CI uses them

```yaml
- name: Signing setup
  run: native/scripts/ci-signing-setup.sh
  env:
    DEVELOPER_ID_P12_BASE64: ${{ secrets.DEVELOPER_ID_P12_BASE64 }}
    DEVELOPER_ID_P12_PASSWORD: ${{ secrets.DEVELOPER_ID_P12_PASSWORD }}
    NOTARY_KEY_P8_BASE64: ${{ secrets.NOTARY_KEY_P8_BASE64 }}
- name: Build, sign, notarize
  run: native/scripts/build-app.sh --universal models-coreml
  env:
    NOTARY_KEY_ID: ${{ secrets.NOTARY_KEY_ID }}
    NOTARY_ISSUER_ID: ${{ secrets.NOTARY_ISSUER_ID }}
- uses: actions/upload-artifact@v4
  with: { name: Lipflow.dmg, path: dist/Lipflow.dmg }
```

`ci-signing-setup.sh` imports the certificate into a temporary keychain and exports
`DEVELOPER_ID_APP` (the identity name) and `NOTARY_KEY_PATH` for `build-app.sh`, which then signs
with the hardened runtime, builds the DMG, submits it with `notarytool --wait` and staples the
ticket. Without the secrets (forks, pull requests from forks) everything still builds, signed ad hoc.

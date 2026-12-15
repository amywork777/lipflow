"""lipflow [run] | lipflow file VIDEO | lipflow doctor | lipflow bench"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("GLOG_minloglevel", "2")  # quiet MediaPipe
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# OpenCV would ask for camera access from its capture thread, which silently fails; the app
# asks on the main thread instead (app.request_camera).
os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")


def _desktop_tray() -> bool:
    return sys.platform in ("win32", "linux")


def _app():
    """Menu bar on macOS, system tray on Windows and Linux."""
    if _desktop_tray():
        from .win.app import Options, run
    else:
        from .app import Options, run
    return Options, run


def main(argv=None):
    if _desktop_tray():
        for stream in (sys.stdout, sys.stderr):  # ✓ and → in a cp1252 console or a pipe
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        from .win.hotkey import DEFAULT_KEY, KEYS
    else:
        from .hotkey import KEYS
        DEFAULT_KEY = "right_option"

    p = argparse.ArgumentParser(prog="lipflow", description="Silent dictation by lip reading.")
    sub = p.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="start the dictation app in the menu bar / system tray (default)")
    r.add_argument("--key", default=DEFAULT_KEY, choices=list(KEYS), help="push-to-talk key")
    r.add_argument("--beam", type=int, default=4, help="beam size (higher = slower, about the same accuracy)")
    r.add_argument("--cleanup", default="auto", choices=["auto", "claude", "codex", "local", "ollama", "basic"])
    r.add_argument("--camera", default="auto",
                   help="'auto' (the built-in camera), a camera number, part of a camera's name (Mac), "
                        "or a video file")
    r.add_argument("--copy-only", action="store_true", help="copy to the clipboard instead of pasting")
    r.add_argument("--no-preview", action="store_true", help="don't show live words while you talk")

    f = sub.add_parser("file", help="lip-read a video file")
    f.add_argument("video")
    f.add_argument("--start", type=float, default=0.0)
    f.add_argument("--end", type=float, default=None)
    f.add_argument("--beam", type=int, default=10)
    f.add_argument("--cleanup", default="auto", choices=["auto", "claude", "codex", "local", "ollama", "basic", "none"])

    from .languages import LANGUAGES
    doctor_parser = sub.add_parser("doctor", help="check permissions, camera and model files")
    for parser in (r, f, doctor_parser):
        parser.add_argument("--lang", choices=LANGUAGES, default="en",
                            help="experimental camera-only packs for Windows/Linux and video files")
    b = sub.add_parser("bench", help="measure accuracy and speed on the sample sentences (needs --samples)")
    b.add_argument("--beam", type=int, default=4, help="beam size (the app's default is 4)")
    b.add_argument("--limit", type=int, default=0, help="only the first N sentences")
    b.add_argument("--personal", action="store_true", help="include your face and phrase models")
    sub.add_parser("onboard", help="open the setup window (permissions, Wispr import, train on your face)")
    sub.add_parser("train-lm", help="fine-tune the language model on your imported phrases")
    w = sub.add_parser("import-wispr", help="learn your phrasing from your Wispr Flow history (stays local)")
    w.add_argument("--from-text", help="import a plain-text file of your writing instead (one phrase per line)")

    # IPC triggers for Linux Wayland/X11 shortcuts
    sub.add_parser("trigger-toggle", help="toggle recording (hands-free start / stop on Linux)")
    sub.add_parser("trigger-start", help="start recording (push-to-talk press on Linux)")
    sub.add_parser("trigger-stop", help="stop recording (push-to-talk release on Linux)")
    sub.add_parser("trigger-cancel", help="cancel recording on Linux")
    trig = sub.add_parser("trigger", help="send trigger action to running Lipflow (Linux)")
    trig.add_argument("action", choices=["toggle", "start", "stop", "cancel"])

    TRIGGERS = {"trigger-toggle", "trigger-start", "trigger-stop", "trigger-cancel", "trigger"}
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ({"run", "file", "doctor", "bench", "import-wispr", "onboard", "train-lm", "-h", "--help"} | TRIGGERS):
        argv.insert(0, "run")
    args = p.parse_args(argv)
    cmd = args.cmd

    if cmd in TRIGGERS:
        if sys.platform != "linux":
            print(f"Error: {cmd} is only supported on Linux", file=sys.stderr)
            sys.exit(1)
        action = args.action if cmd == "trigger" else cmd.split("-", 1)[1]
        from .linux.ipc import send_trigger
        if not send_trigger(action):
            print(f"Error: could not send '{action}' to running Lipflow (is 'lipflow run' active?)", file=sys.stderr)
            sys.exit(1)
        sys.exit(0)

    if cmd in ("run", "file") and args.lang != "en":
        if cmd == "run" and not _desktop_tray():
            p.error("Live language packs require Windows or Linux. Use lipflow file on Mac.")
        if args.cleanup not in ("auto", "none"):
            p.error("Language packs return raw text only. Omit --cleanup.")
        from .languages import pack_config
        from .vsr import MODELS
        try:
            pack_config(MODELS, args.lang)
        except (OSError, ValueError) as exc:
            p.error(str(exc))

    if cmd == "file":
        from .offline import transcribe_file
        from .vsr import LipReader
        raw = transcribe_file(args.video, LipReader(beam_size=args.beam, lang=args.lang), args.start, args.end)
        print("raw:  ", raw)
        if args.lang == "en" and args.cleanup != "none":
            from .cleanup import Cleaner
            c = Cleaner(args.cleanup)
            print(f"text:  {c([raw])}   [{c.describe()}]")
    elif cmd == "import-wispr":
        from .personal import PHRASES, import_wispr, save_phrases
        from .vocab import PATH as WORDS
        if args.from_text:
            stats = save_phrases(open(args.from_text, encoding="utf-8").read().splitlines()) | {"source": args.from_text}
        else:
            stats = import_wispr()
        print(f"Imported {stats['phrases']:,} phrases ({stats['words']:,} words) from {stats['source']}")
        print(f"  saved to {PHRASES}")
        if stats["new_names"]:
            print(f"  added {len(stats['new_names'])} names/terms to {WORDS}. Review them: "
                  "Lipflow menu → Edit custom words")
        print("Restart Lipflow to use them.")
    elif cmd == "train-lm":
        from .train_lm import train
        r = train()
        print(f"Your held-out phrases: perplexity {r['before']['yours']:.1f} → {r['after']['yours']:.1f}; "
              f"general text {r['before']['general']:.1f} → {r['after']['general'] or r['before']['general']:.1f}"
              f" ({'saved' if r['saved'] else 'not better, not saved'})")
    elif cmd == "onboard":
        Options, run = _app()
        run(Options(onboard=True))
    elif cmd == "doctor":
        from .doctor import doctor
        sys.exit(doctor(args.lang))
    elif cmd == "bench":
        from .bench import run as bench
        try:
            bench(beam=args.beam, limit=args.limit, personal=args.personal)
        except FileNotFoundError as e:
            print(e, file=sys.stderr)
            sys.exit(1)
    else:
        Options, run = _app()
        camera = int(args.camera) if args.camera.isdigit() else args.camera
        run(Options(key=args.key, beam=args.beam, backend=args.cleanup, camera=camera,
                    paste=not args.copy_only, live_preview=not args.no_preview,
                    **({"lang": args.lang} if _desktop_tray() else {})))


if __name__ == "__main__":
    main()

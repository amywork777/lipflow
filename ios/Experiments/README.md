# Evaluation experiments

Run from repository root with the iOS Python environment. `convert.py --precision fp16|int8|palette4 --output PATH` exports model packages. palette4 needs scikit-learn (tested 1.9.1; Core ML's unrelated sklearn converter emits a version warning).

`evaluate.py` uses assets in the sibling `lipflow-ios` checkout by default; override `EVAL_ASSETS` to a repository root. Set `EVAL_MODEL` and `EVAL_OUTPUT` for each model. It runs one warm-up and three timed predictions per configuration. `evaluate_decoder.py` uses this checkout's models and bundled sample. Run `report_evaluation.py` after collecting results. JSON preserves transcripts and all latency samples. These scripts are smoke tests, not a held-out benchmark.

HeadphoneTrigger.swift is deliberately outside the app target. Include it in an experimental target and add NSMotionUsageDescription. Call start only following explicit opt-in with a foreground camera ready. Wire onCapture(true) to begin and false to finish/cancel; call stop on backgrounding and disconnect. Log onRate for actual delivery rate. Manual capture remains the fallback. The acceleration heuristic detects motion, not verified speaking. Real-device testing is required.

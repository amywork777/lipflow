import Foundation

/// Word errors as `lipflow/bench.py` counts them.
public enum WordErrorRate {
    /// `lipflow/personal.py` `words_of`: runs of `[a-z0-9']` in the lowercased text.
    public static func words(_ text: String) -> [String] {
        var out: [String] = [], cur = ""
        for ch in text.lowercased().unicodeScalars {
            let v = ch.value
            if (v >= 97 && v <= 122) || (v >= 48 && v <= 57) || v == 39 {
                cur.unicodeScalars.append(ch)
            } else if !cur.isEmpty {
                out.append(cur)
                cur = ""
            }
        }
        if !cur.isEmpty { out.append(cur) }
        return out
    }

    /// `bench.wer(hyp, ref)`: (word-level Levenshtein distance, reference word count).
    public static func errors(hypothesis: String, reference: String) -> (errors: Int, words: Int) {
        let h = words(hypothesis), r = words(reference)
        var d = Array(0...r.count)
        for (i, a) in h.enumerated() {
            var prev = d[0]
            d[0] = i + 1
            for (j, b) in r.enumerated() {
                let cur = d[j + 1]
                d[j + 1] = min(d[j + 1] + 1, d[j] + 1, prev + (a != b ? 1 : 0))
                prev = cur
            }
        }
        return (d[r.count], r.count)
    }
}

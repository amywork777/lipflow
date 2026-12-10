import Foundation

/// CTC best path for the live preview. Mirrors `lipflow/vsr.py` `LipReader.greedy`.
public enum CTCGreedy {
    /// The arg-max token of each of `frames` rows of `logp` (`frames x vocab`, row-major); the
    /// first maximum on ties, like `torch.argmax`.
    public static func bestPath(logp: [Float], frames: Int, vocab: Int) -> [Int] {
        precondition(logp.count >= frames * vocab)
        var out = [Int](repeating: 0, count: frames)
        logp.withUnsafeBufferPointer { p in
            for t in 0..<frames {
                let row = t * vocab
                var best = 0, bestValue = p[row]
                for v in 1..<vocab where p[row + v] > bestValue || (bestValue.isNaN && !p[row + v].isNaN) {
                    best = v
                    bestValue = p[row + v]
                }
                out[t] = best
            }
        }
        return out
    }

    /// Collapse repeats, then drop blanks.
    public static func collapse(_ path: [Int], blank: Int = 0) -> [Int] {
        var out: [Int] = []
        var prev: Int?
        for i in path {
            if i != prev && i != blank { out.append(i) }
            prev = i
        }
        return out
    }

    /// The preview text. Like `LipReader.greedy`, an eos label in the path is dropped (its
    /// `<eos>` text is removed by `_clean`) and the text goes on after it.
    public static func decode(logp: [Float], frames: Int, tokens: Tokens) -> String {
        let ids = collapse(bestPath(logp: logp, frames: frames, vocab: tokens.count), blank: tokens.blank)
        return tokens.text(for: ids.filter { $0 != tokens.eos })
    }
}

import Foundation

/// The model vocabulary (`tokens.txt`): `<blank>`, the 5047 sentencepiece units, then `<eos>`.
///
/// blank = 0 and sos = eos = the last index, as in `lipflow/vsr.py` (`token_list`).
public struct Tokens: Sendable {
    public let list: [String]
    public var count: Int { list.count }
    public let blank: Int
    /// Start and end of sequence share the last index (ESPnet `sos = eos = odim - 1`).
    public var eos: Int { list.count - 1 }
    public var sos: Int { list.count - 1 }

    public init(_ list: [String], blank: Int = 0) {
        precondition(list.count >= 2, "a vocabulary needs at least blank and eos")
        self.list = list
        self.blank = blank
    }

    /// One token per line. A line may also be `token id` (the format of `unigram5000_units.txt`):
    /// only the first whitespace-separated field is kept. Trailing empty lines are ignored.
    public init(contentsOf url: URL) throws {
        let text = try String(contentsOf: url, encoding: .utf8)
        try self.init(text: text)
    }

    public init(text: String) throws {
        // Character.isNewline also covers "\r\n", which Swift treats as one Character
        var lines = text.split(omittingEmptySubsequences: false, whereSeparator: { $0.isNewline }).map(String.init)
        while let last = lines.last, last.trimmingCharacters(in: .whitespaces).isEmpty { lines.removeLast() }
        var list: [String] = []
        list.reserveCapacity(lines.count)
        for (i, line) in lines.enumerated() {
            guard let first = line.split(whereSeparator: { $0 == " " || $0 == "\t" }).first else {
                throw LipflowError.badTokens("empty line \(i + 1)")
            }
            list.append(String(first))
        }
        guard list.count >= 2 else { throw LipflowError.badTokens("only \(list.count) tokens") }
        self.init(list)
    }

    /// The text of a hypothesis (DESIGN.md: the tokens after sos up to eos, `▁` -> space,
    /// whitespace collapsed).
    ///
    /// Mirrors `espnet/asr/asr_utils.py` `parse_hypothesis` (join the tokens of `yseq[1:]`,
    /// `<space>` -> space) followed by `lipflow/vsr.py` `LipReader._clean` (`▁` -> space, drop
    /// `<eos>`, collapse whitespace), and `native/export/reference.py` `text`. A leading sos is
    /// skipped; the text stops at the next eos (a beam-search hypothesis only has one, at the end).
    public func text<S: Sequence>(for ids: S) -> String where S.Element: BinaryInteger {
        var joined = ""
        var first = true
        for id in ids.lazy.map({ Int($0) }) {
            defer { first = false }
            if first && id == sos { continue }
            if id == eos { break }
            if id >= 0 && id < list.count { joined += list[id] }
        }
        return Tokens.clean(joined)
    }

    /// `parse_hypothesis`'s `<space>` replacement plus `LipReader._clean`.
    public static func clean(_ text: String) -> String {
        let s = text.replacingOccurrences(of: "<space>", with: " ")
            .replacingOccurrences(of: "\u{2581}", with: " ")  // ▁
            .replacingOccurrences(of: "<eos>", with: "")
        return s.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }
}

public enum LipflowError: Error, CustomStringConvertible {
    case badTokens(String)
    case badInput(String)
    case model(String)

    public var description: String {
        switch self {
        case .badTokens(let s): return "tokens.txt: \(s)"
        case .badInput(let s): return "bad input: \(s)"
        case .model(let s): return "model: \(s)"
        }
    }
}

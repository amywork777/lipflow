import AppKit
import LipflowAppCore
import SwiftUI

/// The floating pill near the top of the screen, plus the live mouth view under it.
/// Port of `lipflow/hud.py`. States: listening (mouth view, lip-motion meter, live words),
/// reading (travelling wave), done (the pasted text, fades out), error (fades out).
enum HUDMode {
    case listening, reading, done, error

    var symbol: String {
        switch self {
        case .listening: return "mouth.fill"
        case .reading: return "waveform"
        case .done: return "checkmark"
        case .error: return "exclamationmark.triangle.fill"
        }
    }

    var tint: Color {
        switch self {
        case .listening: return Palette.accent
        case .reading: return .white
        case .done: return Palette.green
        case .error: return Palette.amber
        }
    }

    var isLive: Bool { self == .listening || self == .reading }
}

enum HUDMetrics {
    static let pill = CGSize(width: 400, height: 56)
    static let mouth = CGSize(width: 224, height: 136)
    static let panel = CGSize(width: 440, height: 240)
    static let bars = 16
    static let restartingCamera = "Restarting camera…"
    static let startingCamera = "Starting camera…"
}

@MainActor
final class HUDModel: ObservableObject {
    @Published var mode: HUDMode = .reading
    @Published var title = ""
    @Published var text = ""
    @Published var frame: MouthFrame?
    @Published var levels = Array(repeating: 0.0, count: HUDMetrics.bars)
    @Published var visible = false
}

/// Never takes focus from the app you're typing into, ignores the mouse, shows on every Space.
final class HUDPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

@MainActor
final class HUD {
    private let model = HUDModel()
    private var generation = 0  // bumps on every show/hide, so an old fade-out can't hide a new pill

    private lazy var panel: HUDPanel = {
        let panel = HUDPanel(contentRect: NSRect(origin: .zero, size: HUDMetrics.panel),
                             styleMask: [.borderless, .nonactivatingPanel],
                             backing: .buffered, defer: false)
        panel.level = .statusBar
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.ignoresMouseEvents = true
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false  // SwiftUI draws the shadow (the window shadow ignores the rounded shape)
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        panel.appearance = NSAppearance(named: .darkAqua)
        let host = NSHostingView(rootView: HUDView(model: self.model))
        host.sizingOptions = []  // fixed panel size; don't let SwiftUI resize the window
        host.frame = NSRect(origin: .zero, size: HUDMetrics.panel)
        panel.contentView = host
        return panel
    }()

    var text: String { model.text }

    func show(_ mode: HUDMode, _ title: String, _ text: String = "", hideAfter: Double? = nil) {
        generation += 1
        let wasVisible = panel.isVisible && model.visible
        if mode != .listening {
            model.frame = nil
            model.levels = Array(repeating: 0, count: HUDMetrics.bars)
        }
        model.mode = mode
        model.title = title
        model.text = text
        if !wasVisible { place() }  // don't jump between screens mid-dictation
        model.visible = true
        panel.alphaValue = 1
        panel.orderFrontRegardless()
        if let hideAfter {
            let shown = generation
            onMain(after: hideAfter) { [weak self] in self?.fadeOut(ifStill: shown) }
        }
    }

    func setText(_ text: String) {
        model.text = text
    }

    func setFrame(_ frame: MouthFrame) {
        guard model.mode == .listening else { return }
        model.frame = frame
        var levels = model.levels
        levels.removeFirst()
        levels.append(frame.level)
        model.levels = levels
    }

    func hide() {
        generation += 1
        model.visible = false
        model.frame = nil
        panel.orderOut(nil)
    }

    private func fadeOut(ifStill shown: Int) {
        guard generation == shown else { return }
        withAnimation(.easeOut(duration: 0.3)) { model.visible = false }
        onMain(after: 0.35) { [weak self] in
            guard let self, self.generation == shown else { return }
            self.model.frame = nil
            self.panel.orderOut(nil)
        }
    }

    /// Top centre of the screen you're working on (the one with the focused window), just under
    /// the menu bar.
    private func place() {
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }
        let visible = screen.visibleFrame
        let size = HUDMetrics.panel
        let origin = NSPoint(x: visible.midX - size.width / 2, y: visible.maxY - size.height - 6)
        panel.setFrame(NSRect(origin: origin, size: size), display: false)
    }
}

// MARK: - SwiftUI

struct HUDView: View {
    @ObservedObject var model: HUDModel
    @AppStorage(PrefKey.showLipPreview) private var showLipPreview = true

    var body: some View {
        VStack(spacing: Space.xs) {
            PillView(model: model)
            if showLipPreview, model.mode == .listening, let frame = model.frame {
                MouthView(frame: frame)
                    .transition(.opacity)
            }
        }
        .padding(.top, Space.xs)
        .frame(width: HUDMetrics.panel.width, height: HUDMetrics.panel.height, alignment: .top)
        .opacity(model.visible ? 1 : 0)
        .environment(\.colorScheme, .dark)
    }
}

private struct PillView: View {
    @ObservedObject var model: HUDModel

    var body: some View {
        HStack(spacing: Space.s - Space.xxs) {
            Image(systemName: model.mode.symbol)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(model.mode.tint)
                .frame(width: 32, height: 32)
                .background(model.mode.tint.opacity(0.18), in: Circle())
            VStack(alignment: .leading, spacing: 2) {
                Text(model.title)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.6))
                    .lineLimit(1)
                Text(model.text.isEmpty ? " " : model.text)
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.95))
                    .lineLimit(1)
                    // live words grow at the end: keep the newest visible
                    .truncationMode(model.mode.isLive ? .head : .tail)
            }
            Spacer(minLength: 0)
            if model.mode.isLive {
                MeterView(mode: model.mode, levels: model.levels)
            }
        }
        .padding(.leading, Space.s - Space.xxs)
        .padding(.trailing, Space.s + Space.xxs)
        .frame(width: HUDMetrics.pill.width, height: HUDMetrics.pill.height)
        .hudSurface(Capsule(), cornerRadius: HUDMetrics.pill.height / 2)
    }
}

/// Lip-motion meter while listening; a travelling wave while reading.
private struct MeterView: View {
    let mode: HUDMode
    let levels: [Double]

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30)) { context in
            let phase = context.date.timeIntervalSinceReferenceDate * 5.4
            HStack(spacing: 2.5) {
                ForEach(0..<HUDMetrics.bars, id: \.self) { i in
                    bar(i, phase: phase)
                }
            }
            .frame(width: CGFloat(HUDMetrics.bars) * 5, height: 28)
        }
    }

    private func bar(_ i: Int, phase: Double) -> some View {
        let wave = sin(phase * 2 - Double(i) * 0.5)
        let level: Double
        let color: Color
        if mode == .reading {
            level = 0.22 + 0.22 * wave
            color = Color.white.opacity(0.55 + 0.35 * max(0, wave))
        } else {
            level = i < levels.count ? levels[i] : 0
            color = Palette.accent.opacity(0.45 + 0.55 * level)
        }
        return Capsule()
            .fill(color)
            .frame(width: 2.5, height: 3 + level * 22)
    }
}

/// Mirrored close-up of your lips with the tracked contour, so you can see you're in frame.
private struct MouthView: View {
    let frame: MouthFrame

    var body: some View {
        ZStack(alignment: .topLeading) {
            Group {
                if let image = frame.image {
                    Image(decorative: image, scale: 1)
                        .resizable()
                        .interpolation(.medium)
                } else {
                    Color.black.opacity(0.35)
                }
            }
            .frame(width: HUDMetrics.mouth.width, height: HUDMetrics.mouth.height)

            if frame.hasFace {
                LipContour(points: frame.lips,
                           source: CGSize(width: MouthThumbnail.width, height: MouthThumbnail.height))
                    .stroke(Palette.accent.opacity(0.85), style: StrokeStyle(lineWidth: 1.5, lineJoin: .round))
                    .frame(width: HUDMetrics.mouth.width, height: HUDMetrics.mouth.height)
            } else {
                Text("Looking for your face…")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.9))
                    .frame(width: HUDMetrics.mouth.width, height: HUDMetrics.mouth.height - 12, alignment: .bottom)
            }

            RecTag().padding(Space.xs)
        }
        .frame(width: HUDMetrics.mouth.width, height: HUDMetrics.mouth.height)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(Color.white.opacity(0.18), lineWidth: 1)
        )
        .shadow(color: .black.opacity(0.3), radius: 10, y: 3)
    }
}

private struct RecTag: View {
    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 15)) { context in
            let t = context.date.timeIntervalSinceReferenceDate
            HStack(spacing: 4) {
                Circle()
                    .fill(Palette.accent)
                    .frame(width: 6, height: 6)
                    .opacity(0.55 + 0.45 * (0.5 + 0.5 * sin(t * 7.56)))  // breathes, as in Python
                Text("REC")
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(Color.white.opacity(0.9))
            }
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(Color.black.opacity(0.55), in: Capsule())
        }
    }
}

private struct LipContour: Shape {
    var points: [CGPoint]
    var source: CGSize

    func path(in rect: CGRect) -> Path {
        var path = Path()
        guard points.count > 2, source.width > 0, source.height > 0 else { return path }
        let sx = rect.width / source.width
        let sy = rect.height / source.height
        path.addLines(points.map { CGPoint(x: rect.minX + $0.x * sx, y: rect.minY + $0.y * sy) })
        path.closeSubpath()
        return path
    }
}

// MARK: - Surface: Liquid Glass on macOS 26, frosted HUD material before

private struct HUDSurface<S: Shape>: ViewModifier {
    let shape: S
    let cornerRadius: CGFloat

    @ViewBuilder
    func body(content: Content) -> some View {
        #if compiler(>=6.2)
        if #available(macOS 26.0, *) {
            // Liquid Glass turns light over a white page, so text keeps its own dark scrim.
            // VERIFY: .glassEffect(_:in:) renders the desktop behind a transparent borderless panel.
            content
                .background(Color.black.opacity(0.45), in: shape)
                .glassEffect(.regular, in: shape)
                .shadow(color: .black.opacity(0.3), radius: 10, y: 3)
        } else {
            frosted(content)
        }
        #else
        frosted(content)
        #endif
    }

    private func frosted(_ content: Content) -> some View {
        content
            .background(Color.black.opacity(0.35), in: shape)
            .background(FrostedMaterial(cornerRadius: cornerRadius))
            .shadow(color: .black.opacity(0.35), radius: 12, y: 4)
    }
}

extension View {
    fileprivate func hudSurface<S: Shape>(_ shape: S, cornerRadius: CGFloat) -> some View {
        modifier(HUDSurface(shape: shape, cornerRadius: cornerRadius))
    }
}

/// The HUD material blurring what's behind the window (what SwiftUI's .ultraThinMaterial is meant
/// to give, but reliably so in a transparent panel). Behind-window blur is composited by the
/// window server, so SwiftUI's clipping doesn't round it: it needs its own mask image.
private struct FrostedMaterial: NSViewRepresentable {
    let cornerRadius: CGFloat

    func makeNSView(context: Context) -> NSVisualEffectView {
        let view = NSVisualEffectView()
        view.material = .hudWindow
        view.blendingMode = .behindWindow
        view.state = .active
        view.maskImage = FrostedMaterial.mask(radius: cornerRadius)
        return view
    }

    func updateNSView(_ view: NSVisualEffectView, context: Context) {
        view.maskImage = FrostedMaterial.mask(radius: cornerRadius)
    }

    /// A stretchable rounded-rect mask (cap insets keep the corners round at any size).
    static func mask(radius: CGFloat) -> NSImage {
        let edge = radius * 2 + 1
        let image = NSImage(size: NSSize(width: edge, height: edge), flipped: false) { rect in
            NSColor.black.setFill()
            NSBezierPath(roundedRect: rect, xRadius: radius, yRadius: radius).fill()
            return true
        }
        image.capInsets = NSEdgeInsets(top: radius, left: radius, bottom: radius, right: radius)
        image.resizingMode = .stretch
        return image
    }
}

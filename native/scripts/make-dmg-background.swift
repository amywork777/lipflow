// Draws the DMG window's background (640 × 400 pt, at 1x and 2x): a quiet light backdrop, a line
// telling you what to do, and an arrow from where Lipflow sits to where Applications sits
// (build-app.sh puts the icons at x 160 and 480, y 200 from the top).
//   swift native/scripts/make-dmg-background.swift OUT_1x.png OUT_2x.png
import AppKit

let args = CommandLine.arguments
guard args.count == 3 else { exit(2) }
let points = NSSize(width: 640, height: 400)

func draw(scale: CGFloat, to path: String) throws {
    let pixels = NSSize(width: points.width * scale, height: points.height * scale)
    guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(pixels.width),
                                     pixelsHigh: Int(pixels.height), bitsPerSample: 8, samplesPerPixel: 4,
                                     hasAlpha: true, isPlanar: false, colorSpaceName: .calibratedRGB,
                                     bytesPerRow: 0, bitsPerPixel: 0) else { exit(1) }
    rep.size = points  // so the 2x file is 640 × 400 pt
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let bounds = NSRect(origin: .zero, size: points)

    NSGradient(starting: NSColor(srgbRed: 0.985, green: 0.985, blue: 0.99, alpha: 1),
               ending: NSColor(srgbRed: 0.94, green: 0.94, blue: 0.955, alpha: 1))?.draw(in: bounds, angle: -90)

    let center = NSMutableParagraphStyle()
    center.alignment = .center
    let title = NSAttributedString(string: "Drag Lipflow to Applications", attributes: [
        .font: NSFont.systemFont(ofSize: 17, weight: .semibold),
        .foregroundColor: NSColor(white: 0.2, alpha: 1),
        .paragraphStyle: center,
    ])
    title.draw(in: NSRect(x: 0, y: points.height - 72, width: points.width, height: 24))
    let note = NSAttributedString(string: "Then open Lipflow from your Applications folder.", attributes: [
        .font: NSFont.systemFont(ofSize: 12),
        .foregroundColor: NSColor(white: 0.45, alpha: 1),
        .paragraphStyle: center,
    ])
    note.draw(in: NSRect(x: 0, y: 48, width: points.width, height: 18))

    // Arrow between the icons (their centres are 200 pt from the top: y 200 from the bottom too).
    let y: CGFloat = points.height - 200
    let arrow = NSBezierPath()
    arrow.move(to: NSPoint(x: 256, y: y))
    arrow.line(to: NSPoint(x: 376, y: y))
    arrow.move(to: NSPoint(x: 364, y: y + 12))
    arrow.line(to: NSPoint(x: 378, y: y))
    arrow.line(to: NSPoint(x: 364, y: y - 12))
    arrow.lineWidth = 3
    arrow.lineCapStyle = .round
    arrow.lineJoinStyle = .round
    NSColor(white: 0.62, alpha: 1).setStroke()
    arrow.stroke()

    NSGraphicsContext.restoreGraphicsState()
    guard let png = rep.representation(using: .png, properties: [:]) else { exit(1) }
    try png.write(to: URL(fileURLWithPath: path))
}

try draw(scale: 1, to: args[1])
try draw(scale: 2, to: args[2])

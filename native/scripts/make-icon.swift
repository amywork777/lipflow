// Draws Lipflow's app icon (pink squircle, white SF Symbols mouth) as a 1024 px PNG.
// The same drawing as draw_icon in scripts/make_app.py, without Python.
//   swift native/scripts/make-icon.swift OUT.png
import AppKit

let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "AppIcon.png"
let size: CGFloat = 1024

guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size), pixelsHigh: Int(size),
                                 bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                 colorSpaceName: .calibratedRGB, bytesPerRow: 0, bitsPerPixel: 0),
      let context = NSGraphicsContext(bitmapImageRep: rep) else {
    FileHandle.standardError.write("make-icon: no bitmap context\n".data(using: .utf8)!)
    exit(1)
}

NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = context

let inset = size * 0.1
let rect = NSRect(x: inset, y: inset, width: size - 2 * inset, height: size - 2 * inset)
let shape = NSBezierPath(roundedRect: rect, xRadius: size * 0.18, yRadius: size * 0.18)
NSGradient(starting: NSColor(srgbRed: 1.0, green: 0.45, blue: 0.55, alpha: 1),
           ending: NSColor(srgbRed: 0.78, green: 0.16, blue: 0.38, alpha: 1))?.draw(in: shape, angle: -90)
NSColor(white: 1, alpha: 0.25).setStroke()
shape.lineWidth = size * 0.006
shape.stroke()

let config = NSImage.SymbolConfiguration(pointSize: size * 0.36, weight: .semibold)
if let symbol = NSImage(systemSymbolName: "mouth.fill", accessibilityDescription: nil)?
    .withSymbolConfiguration(config) {
    let tinted = NSImage(size: symbol.size)
    tinted.lockFocus()
    let bounds = NSRect(origin: .zero, size: symbol.size)
    symbol.draw(in: bounds)
    NSColor.white.set()
    bounds.fill(using: .sourceAtop)
    tinted.unlockFocus()
    tinted.draw(in: NSRect(x: (size - symbol.size.width) / 2, y: (size - symbol.size.height) / 2,
                           width: symbol.size.width, height: symbol.size.height))
}

NSGraphicsContext.restoreGraphicsState()
guard let png = rep.representation(using: .png, properties: [:]) else { exit(1) }
try png.write(to: URL(fileURLWithPath: out))
print("wrote \(out)")

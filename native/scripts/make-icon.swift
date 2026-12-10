// Draws Lipflow's app icon as a 1024 px PNG: a pink squircle with a white SF Symbols mouth, on
// Apple's macOS icon grid (an 824 px body centred on the 1024 px canvas, continuous corners and
// the standard soft drop shadow), so it sits right next to other Mac apps in the Dock and Finder.
//   swift native/scripts/make-icon.swift OUT.png
import AppKit
import SwiftUI

let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "AppIcon.png"
let size: CGFloat = 1024
let body: CGFloat = 824

guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size), pixelsHigh: Int(size),
                                 bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                 colorSpaceName: .calibratedRGB, bytesPerRow: 0, bitsPerPixel: 0),
      let context = NSGraphicsContext(bitmapImageRep: rep) else {
    FileHandle.standardError.write("make-icon: no bitmap context\n".data(using: .utf8)!)
    exit(1)
}

/// Apple's icon shape: a rounded square with continuous corners, radius 22.37% of the side.
func squircle(in rect: NSRect) -> NSBezierPath {
    let path = Path(roundedRect: rect, cornerRadius: rect.width * 0.2237, style: .continuous)
    return NSBezierPath(cgPath: path.cgPath)
}

NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = context

let inset = (size - body) / 2
let rect = NSRect(x: inset, y: inset + 8, width: body, height: body)  // a touch high, for the shadow
let shape = squircle(in: rect)

// Shadow, as on Apple's template: soft, slightly below.
NSGraphicsContext.saveGraphicsState()
let shadow = NSShadow()
shadow.shadowColor = NSColor(white: 0, alpha: 0.28)
shadow.shadowBlurRadius = 20
shadow.shadowOffset = NSSize(width: 0, height: -10)
shadow.set()
NSColor(srgbRed: 0.85, green: 0.22, blue: 0.40, alpha: 1).setFill()
shape.fill()
NSGraphicsContext.restoreGraphicsState()

// Body: a calm top-to-bottom gradient, lighter at the top.
NSGradient(colors: [NSColor(srgbRed: 1.00, green: 0.47, blue: 0.56, alpha: 1),
                    NSColor(srgbRed: 0.91, green: 0.29, blue: 0.45, alpha: 1),
                    NSColor(srgbRed: 0.76, green: 0.15, blue: 0.36, alpha: 1)])?.draw(in: shape, angle: -90)

// A faint inner edge, so the shape holds on dark and on pink backgrounds.
NSGraphicsContext.saveGraphicsState()
shape.addClip()
NSColor(white: 1, alpha: 0.18).setStroke()
shape.lineWidth = 6
shape.stroke()
NSGraphicsContext.restoreGraphicsState()

let config = NSImage.SymbolConfiguration(pointSize: body * 0.36, weight: .semibold)
if let symbol = NSImage(systemSymbolName: "mouth.fill", accessibilityDescription: nil)?
    .withSymbolConfiguration(config) {
    let tinted = NSImage(size: symbol.size)
    tinted.lockFocus()
    let bounds = NSRect(origin: .zero, size: symbol.size)
    symbol.draw(in: bounds)
    NSColor.white.set()
    bounds.fill(using: .sourceAtop)
    tinted.unlockFocus()
    NSGraphicsContext.saveGraphicsState()
    let glyphShadow = NSShadow()
    glyphShadow.shadowColor = NSColor(srgbRed: 0.45, green: 0.05, blue: 0.18, alpha: 0.35)
    glyphShadow.shadowBlurRadius = 12
    glyphShadow.shadowOffset = NSSize(width: 0, height: -6)
    glyphShadow.set()
    tinted.draw(in: NSRect(x: rect.midX - symbol.size.width / 2, y: rect.midY - symbol.size.height / 2,
                           width: symbol.size.width, height: symbol.size.height))
    NSGraphicsContext.restoreGraphicsState()
}

NSGraphicsContext.restoreGraphicsState()
guard let png = rep.representation(using: .png, properties: [:]) else { exit(1) }
try png.write(to: URL(fileURLWithPath: out))
print("wrote \(out)")

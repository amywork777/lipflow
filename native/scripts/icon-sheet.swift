// Draws the app icon at every size macOS uses (16 to 512 pt), each at 1x and 2x, on a light and a
// dark strip, to check it reads at each size.
//   swift native/scripts/icon-sheet.swift AppIcon.png OUT.png
import AppKit

let args = CommandLine.arguments
guard args.count == 3, let icon = NSImage(contentsOfFile: args[1]) else { exit(2) }
let sizes: [CGFloat] = [16, 32, 64, 128, 256, 512]
let pad: CGFloat = 24
let width = sizes.reduce(pad) { $0 + $1 + pad }
let rowHeight = 512 + 2 * pad
let canvas = NSSize(width: width, height: rowHeight * 2)
let image = NSImage(size: canvas, flipped: false) { _ in
    for (row, background) in [NSColor(white: 0.96, alpha: 1), NSColor(white: 0.14, alpha: 1)].enumerated() {
        background.setFill()
        NSRect(x: 0, y: CGFloat(row) * rowHeight, width: width, height: rowHeight).fill()
        var x = pad
        for size in sizes {
            NSGraphicsContext.current?.imageInterpolation = .high
            icon.draw(in: NSRect(x: x, y: CGFloat(row) * rowHeight + pad, width: size, height: size))
            x += size + pad
        }
    }
    return true
}
guard let tiff = image.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
      let png = rep.representation(using: .png, properties: [:]) else { exit(1) }
try png.write(to: URL(fileURLWithPath: args[2]))

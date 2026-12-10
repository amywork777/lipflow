// Prints the window id of an on-screen window by owner and title, for `screencapture -l`.
//   swift native/scripts/window-id.swift <owner> <title>
import CoreGraphics
import Foundation

let args = CommandLine.arguments
guard args.count == 3 else { exit(2) }
let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
    as? [[String: Any]] ?? []
let match = list.first {
    ($0[kCGWindowOwnerName as String] as? String) == args[1]
        && ($0[kCGWindowName as String] as? String) == args[2]
        && ($0[kCGWindowLayer as String] as? Int) == 0
}
guard let id = match?[kCGWindowNumber as String] as? Int else { exit(1) }
print(id)

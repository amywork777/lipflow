import XCTest
final class LipflowUITests: XCTestCase {
    func capture(_ name: String) {
        let attachment = XCTAttachment(screenshot: XCUIApplication().screenshot())
        attachment.name = name; attachment.lifetime = .keepAlways; add(attachment)
    }
    func testAppFlow() {
        let app = XCUIApplication()
        app.launch()
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let allow = springboard.buttons["Allow"]
        if allow.waitForExistence(timeout: 3) { allow.tap() }
        XCTAssertTrue(app.buttons["Hold to mouth"].waitForExistence(timeout: 10))
        capture("01-home")
        app.buttons["Calibration and model"].tap()
        XCTAssertTrue(app.buttons["Import personalized model"].waitForExistence(timeout: 5))
        capture("02-setup")
        app.buttons["Done"].tap()
        let sample = app.buttons["Decode bundled public sample"]
        for _ in 0..<4 { if sample.isHittable { break }; app.swipeUp() }
        XCTAssertTrue(sample.isHittable)
        sample.tap()
        let transcript = app.textViews["transcript"]
        let predicate = NSPredicate(format: "value CONTAINS %@", "NEW YORK CITY")
        expectation(for: predicate, evaluatedWith: transcript)
        waitForExpectations(timeout: 30)
        capture("03-sample-transcript")
    }
}

// Reads every text token on broadcast overlay crops with Apple Vision (local, no API).
// Usage: swift read_overlay_tokens.swift DIR X0 Y0 FULL_W FULL_H
//   DIR holds crops cut from full frames at (X0, Y0); prints one JSON object per image:
//   {"file": "o_00012.jpg", "tokens": [{"t": "2:11", "x": 960.0, "y": 97.0, "h": 40.0}, ...]}
// x, y are token centers and h its height, all in full-frame pixels (origin top-left).
import AppKit
import Foundation
import Vision

let args = CommandLine.arguments
let dir = args[1]
let x0 = Double(args[2]) ?? 0, y0 = Double(args[3]) ?? 0
let files = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".jpg") }.sorted()
for f in files {
    let url = URL(fileURLWithPath: dir).appendingPathComponent(f)
    guard let img = NSImage(contentsOf: url)?.cgImage(forProposedRect: nil, context: nil, hints: nil) else { continue }
    let w = Double(img.width), h = Double(img.height)
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    try? VNImageRequestHandler(cgImage: img).perform([req])
    var tokens: [[String: Any]] = []
    for obs in req.results ?? [] {
        guard let cand = obs.topCandidates(1).first else { continue }
        let b = obs.boundingBox
        tokens.append(["t": cand.string, "c": Double(cand.confidence),
                       "x": x0 + b.midX * w, "y": y0 + (1 - b.midY) * h, "h": b.height * h, "w": b.width * w])
    }
    let line: [String: Any] = ["file": f, "tokens": tokens]
    if let data = try? JSONSerialization.data(withJSONObject: line), let s = String(data: data, encoding: .utf8) {
        print(s)
        fflush(stdout)
    }
}

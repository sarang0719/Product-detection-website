import Foundation
import ImageIO
import Vision

guard CommandLine.arguments.count == 2 else { exit(2) }
let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard
    let source = CGImageSourceCreateWithURL(url as CFURL, nil),
    let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: 2000
    ] as CFDictionary)
else { exit(1) }

var observations: [(text: String, confidence: Float)] = []
for orientation: CGImagePropertyOrientation in [.up, .left, .right] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(cgImage: image, orientation: orientation)
    guard (try? handler.perform([request])) != nil else { continue }
    for observation in request.results ?? [] {
        guard let candidate = observation.topCandidates(1).first,
              candidate.confidence >= 0.5,
              candidate.string.count >= 3 else { continue }
        observations.append((candidate.string, candidate.confidence))
    }
}
var seen = Set<String>()
let strings = observations.sorted { $0.confidence > $1.confidence }
    .compactMap { seen.insert($0.text.lowercased()).inserted ? $0.text : nil }
let encoded = try JSONEncoder().encode(Array(strings.prefix(8)))
FileHandle.standardOutput.write(encoded)

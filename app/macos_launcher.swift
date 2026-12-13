// Native launcher for "Auto Scout.app" (built by app/build_macos.sh).
// A compiled app (not a shell script) is what macOS privacy controls recognize: on first launch it
// asks once for access to the folder holding the project (for example Documents), then runs
// app/main.py with the project's .venv as a child process that shares that permission.
import AppKit
import Foundation

let repo = Bundle.main.object(forInfoDictionaryKey: "AutoScoutRepo") as? String ?? ""
let python = repo + "/.venv/bin/python"

func fail(_ message: String) -> Never {
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)
    let alert = NSAlert()
    alert.messageText = "Auto Scout could not start"
    alert.informativeText = message
    alert.runModal()
    exit(1)
}

// Touch the project first so macOS shows its folder-access prompt for this app.
guard (try? FileManager.default.contentsOfDirectory(atPath: repo)) != nil else {
    fail("It cannot open the project folder:\n\(repo)\n\nIf macOS asked about folder access, allow it in System Settings › Privacy & Security › Files and Folders, then open Auto Scout again. If you moved the project, run app/build_macos.sh again.")
}
guard FileManager.default.isExecutableFile(atPath: python) else {
    fail("The Python environment is missing:\n\(python)\n\nSet it up as described in DETAILS.md, then run app/build_macos.sh again.")
}

try? FileManager.default.createDirectory(atPath: repo + "/logs", withIntermediateDirectories: true)
let logPath = repo + "/logs/app.log"
if !FileManager.default.fileExists(atPath: logPath) { FileManager.default.createFile(atPath: logPath, contents: nil) }
let log = FileHandle(forWritingAtPath: logPath)
log?.seekToEndOfFile()

let child = Process()
child.executableURL = URL(fileURLWithPath: python)
child.arguments = [repo + "/app/main.py"]
child.currentDirectoryURL = URL(fileURLWithPath: repo)
child.standardOutput = log
child.standardError = log
do { try child.run() } catch { fail("Python did not start: \(error.localizedDescription)") }

// Quit together: forward termination to the Python window process.
for sig in [SIGTERM, SIGINT, SIGHUP] {
    signal(sig) { _ in kill(child.processIdentifier, SIGTERM); exit(0) }
}
child.waitUntilExit()
exit(child.terminationStatus)

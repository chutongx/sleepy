import SwiftUI
import CoreML
import UniformTypeIdentifiers
import UIKit

struct ContentView: View {
    @State private var showDocumentPicker = false
    @State private var predictionResult: String = "No prediction yet"
    @State private var errorMessage: String = ""

    var body: some View {
        VStack {
            Text("Sleepios EEG Prediction")
                .font(.headline)
            
            Button("Upload CSV") {
                showDocumentPicker = true
            }
            .padding()
            .background(Color.blue)
            .foregroundColor(.white)
            .cornerRadius(8)
            
            Button("Test with nick_1hr_sample.csv") {
                loadBundledCSV()
            }
            .padding()
            .background(Color.green)
            .foregroundColor(.white)
            .cornerRadius(8)
            
            Text(predictionResult)
                .padding()
            
            if !errorMessage.isEmpty {
                Text(errorMessage)
                    .foregroundColor(.red)
                    .padding()
            } else {
                EmptyView()
            }
        }
        .sheet(isPresented: $showDocumentPicker) {
            DocumentPicker { url in
                processCSV(url: url)
            }
        }
    }
    
    func loadBundledCSV() {
        guard let url = Bundle.main.url(forResource: "nick_1hr_sample", withExtension: "csv") else {
            errorMessage = "nick_1hr_sample.csv not found in bundle"
            print("Bundle error: File nick_1hr_sample.csv not found")
            return
        }
        print("Loading bundled CSV: \(url.path)")
        processCSV(url: url)
    }
    
    func processCSV(url: URL) {
        do {
            print("Processing CSV at: \(url.path)")
            let data = try Data(contentsOf: url)
            print("CSV data size: \(data.count) bytes")
            guard let csvString = String(data: data, encoding: .utf8) else {
                errorMessage = "Failed to read CSV file"
                print("CSV read failed")
                return
            }
            
            let lines = csvString.components(separatedBy: .newlines).filter { !$0.isEmpty }
            print("CSV lines count: \(lines.count)")
            guard lines.count >= 3841 else {
                errorMessage = "CSV must have at least 3841 lines (header + 3840 data rows), found \(lines.count)"
                print("CSV line count error: \(lines.count)")
                return
            }
            
            let header = lines[0].components(separatedBy: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            print("CSV header: \(header)")
            guard header == ["eeg1", "eeg2", "eeg3", "eeg4"] else {
                errorMessage = "CSV header must be eeg1,eeg2,eeg3,eeg4, found \(header)"
                print("CSV header error: \(header)")
                return
            }
            
            var tp9: [Float] = []
            var af7: [Float] = []
            var af8: [Float] = []
            var tp10: [Float] = []
            
            // Extract only the first 3840 data rows (or all if less)
            let dataLines = lines.dropFirst().prefix(3840)
            for (index, line) in dataLines.enumerated() {
                let values = line.components(separatedBy: ",").map { $0.trimmingCharacters(in: .whitespaces) }
                guard values.count == 4,
                      let v1 = Float(values[0]),
                      let v2 = Float(values[1]),
                      let v3 = Float(values[2]),
                      let v4 = Float(values[3]) else {
                    errorMessage = "Invalid data in CSV at line \(index + 2): \(line)"
                    print("Invalid CSV line \(index + 2): \(line)")
                    return
                }
                tp9.append(v1)
                af7.append(v2)
                af8.append(v3)
                tp10.append(v4)
            }
            print("Parsed data rows: \(tp9.count)")
            
            // Compute bipolar re-referencing
            var af7_tp10: [Float] = []
            var af8_tp9: [Float] = []
            for i in 0..<tp9.count {
                af7_tp10.append(af7[i] - tp10[i])
                af8_tp9.append(af8[i] - tp9[i])
            }
            
            // New data: AF8-TP9, AF8-TP9, AF8-TP9, AF7-TP10
            var newData: [[Float]] = [[], [], [], []]
            for i in 0..<tp9.count {
                newData[0].append(af8_tp9[i])
                newData[1].append(af8_tp9[i])
                newData[2].append(af8_tp9[i])
                newData[3].append(af7_tp10[i])
            }
            print("newData sizes: \(newData.map { $0.count })")
            print("newData first sample: \(newData.map { $0.prefix(5) })")
            
            // Create MLMultiArray for batch=1, channels=4, seq=count
            let shape: [NSNumber] = [1, 4, NSNumber(value: tp9.count)]
            guard let multiArray = try? MLMultiArray(shape: shape, dataType: .float32) else {
                errorMessage = "Failed to create MLMultiArray"
                print("MLMultiArray creation failed")
                return
            }
            print("MLMultiArray shape: \(multiArray.shape), dataType: \(multiArray.dataType)")
            
            // Fill the array with newData for a single batch
            for channel in 0..<4 {
                for time in 0..<tp9.count {
                    let index = channel * tp9.count + time
                    multiArray[index] = NSNumber(value: newData[channel][time])
                }
            }
            // Print a sample of MLMultiArray
            for channel in 0..<4 {
                var sample: [Float] = []
                for time in 0..<min(10, tp9.count) {
                    let index = channel * tp9.count + time
                    sample.append(Float(multiArray[index].floatValue))
                }
                print("Channel \(channel) sample: \(sample)")
            }
            
            // Load model with CPU-only config
            let config = MLModelConfiguration()
            config.computeUnits = .cpuOnly
            guard let model = try? sleepios(configuration: config) else {
                errorMessage = "Failed to load Sleepios model"
                print("Model loading failed")
                return
            }
            print("Compute units: \(config.computeUnits.rawValue)")
            
            let input = sleepiosInput(input: multiArray)
            do {
                let output = try model.prediction(input: input)
                if let outputArray = output.featureValue(for: "var_360")?.multiArrayValue {
                    print("Output shape: \(outputArray.shape)")
                    var sample: [Float] = []
                    for i in 0..<min(10, outputArray.count) {
                        sample.append(Float(outputArray[i].floatValue))
                    }
                    print("Output sample: \(sample)")
                    predictionResult = "Prediction: \(sample)"
                } else {
                    predictionResult = "No output data"
                }
                errorMessage = ""
            } catch {
                errorMessage = "Prediction failed: \(error.localizedDescription)"
                print("Prediction error details: \(error)")
            }
        } catch {
            errorMessage = "Error: \(error.localizedDescription)"
            print("CSV processing error: \(error)")
        }
    }
}

struct DocumentPicker: UIViewControllerRepresentable {
    typealias UIViewControllerType = UIDocumentPickerViewController
    
    var onPick: (URL) -> Void
    
    func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }
    
    func makeUIViewController(context: UIViewControllerRepresentableContext<DocumentPicker>) -> UIDocumentPickerViewController {
        print("Creating document picker")
        let picker = UIDocumentPickerViewController(forOpeningContentTypes: [UTType.commaSeparatedText])
        picker.delegate = context.coordinator
        print("Document picker created: \(picker)")
        return picker
    }
    
    func updateUIViewController(_ uiViewController: UIDocumentPickerViewController, context: UIViewControllerRepresentableContext<DocumentPicker>) {}
    
    class Coordinator: NSObject, UIDocumentPickerDelegate {
        var parent: DocumentPicker
        
        init(_ parent: DocumentPicker) {
            self.parent = parent
        }
        
        func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
            guard let url = urls.first else { return }
            print("Picked CSV: \(url.path)")
            parent.onPick(url)
        }
    }
}

class SleepiosInput: NSObject, MLFeatureProvider {
    var input: MLMultiArray
    var featureNames: Set<String> { ["input"] }
    func featureValue(for featureName: String) -> MLFeatureValue? {
        if featureName == "input" { return MLFeatureValue(multiArray: input) }
        return nil
    }
    
    init(input: MLMultiArray) {
        self.input = input
        super.init()
    }
}

#Preview {
    ContentView()
}

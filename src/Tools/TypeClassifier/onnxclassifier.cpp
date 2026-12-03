#include "onnxclassifier.h"
#include <QFile>
#include <QTextStream>
#include <stdexcept>
OnnxClassifier::OnnxClassifier(const QString& modelPath,
                               const QString& classesPath)
{
    // Use the real default options. Ort::SessionOptions{nullptr} builds an
    // *empty* options object (null pointer), which CreateSession rejects.
    Ort::SessionOptions sessionOptions;

    // The network lives in the Qt resource (resource.qrc), i.e. compiled into
    // Holter.exe, so it is never shipped as a readable file next to the exe.
    // QFile handles both ":/res/ecg_cnn.onnx" and a plain filesystem path.
    QByteArray modelData;
    {
        QFile modelFile(modelPath);
        if (!modelFile.open(QIODevice::ReadOnly))
            throw std::runtime_error("Cannot open model file or resource");
        modelData = modelFile.readAll();
    }
    if (modelData.isEmpty())
        throw std::runtime_error("Model file or resource is empty");

    // ORT only needs the buffer while creating the session (it builds its own
    // copy of the graph), so modelData can be released right after this call.
    m_session = Ort::Session(m_env, modelData.constData(),
                             size_t(modelData.size()), sessionOptions);
    // Accept either the single-lead export (Lead II) or the two-lead export
    // (Lead II, Lead V1). The rest of the classifier still preprocesses both
    // available leads; predict() selects the channels this model expects.
    const std::vector<int64_t> inShape =
        m_session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const bool shapeOk =
        inShape.size() == 3 &&
        (inShape[2] == 1 || inShape[2] == Preprocessor::N_LEADS) &&
        (inShape[1] == Preprocessor::WINDOW_MITBIH || inShape[1] == -1);
    if (!shapeOk) {
        std::string got;
        for (size_t i = 0; i < inShape.size(); ++i) {
            if (i) got += "x";
            got += std::to_string(inShape[i]);
        }
        throw std::runtime_error(
            "model input is [" + got + "], expected [batch x " +
            std::to_string(Preprocessor::WINDOW_MITBIH) + " x " +
            "1 (Lead II) or 2 (Lead II, Lead V1)]");
    }
    m_inputLeads = static_cast<int>(inShape[2]);
    // Load classes file (one label per line)
    QFile f(classesPath);
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text))
        throw std::runtime_error("Cannot open classes file");
    QTextStream in(&f);
    while (!in.atEnd()) {
        QString line = in.readLine().trimmed();
        if (!line.isEmpty()) m_classes.push_back(line.toStdString());
    }

    Ort::AllocatorWithDefaultOptions alloc;
    size_t nIn  = m_session.GetInputCount();
    size_t nOut = m_session.GetOutputCount();
    for (size_t i = 0; i < nIn; ++i) {
        auto name = m_session.GetInputNameAllocated(i, alloc);
        m_inputNameStore.emplace_back(name.get());
    }
    for (size_t i = 0; i < nOut; ++i) {
        auto name = m_session.GetOutputNameAllocated(i, alloc);
        m_outputNameStore.emplace_back(name.get());
    }
    for (auto& s : m_inputNameStore)  m_inputNames.push_back(s.c_str());
    for (auto& s : m_outputNameStore) m_outputNames.push_back(s.c_str());
}

std::vector<OnnxClassifier::Prediction>
OnnxClassifier::predict(
    const std::vector<Preprocessor::Window>& windows)
{
    std::vector<Prediction> out;
    if (windows.empty()) return out;

    const int N   = int(windows.size());
    const int LEN = Preprocessor::WINDOW_MITBIH;
    const int CH  = m_inputLeads;

    // [N, samples, leads] - channels last, Lead II then Lead V1.
    std::vector<float> flat;
    flat.reserve(size_t(N) * LEN * CH);
    for (const auto& w : windows)
        for (int t = 0; t < LEN; ++t)
            for (int c = 0; c < CH; ++c)
                flat.push_back(w[c][t]);

    std::vector<int64_t> shape = { N, LEN, CH };
    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value input = Ort::Value::CreateTensor<float>(
        memInfo, flat.data(), flat.size(),
        shape.data(), shape.size());

    auto outputs = m_session.Run(
        Ort::RunOptions{nullptr},
        m_inputNames.data(), &input, 1,
        m_outputNames.data(), m_outputNames.size());

    auto info   = outputs[0].GetTensorTypeAndShapeInfo();
    auto oshape = info.GetShape();
    const int numClasses = int(oshape.back());
    const float* probs = outputs[0].GetTensorData<float>();

    for (int i = 0; i < N; ++i) {
        int   best  = 0;
        float bestP = probs[i * numClasses];
        for (int c = 1; c < numClasses; ++c) {
            float p = probs[i * numClasses + c];
            if (p > bestP) { bestP = p; best = c; }
        }
        out.push_back({ best, bestP });
    }
    return out;
}

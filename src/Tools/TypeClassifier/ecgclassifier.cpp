// ecgclassifier.cpp
#include "ecgclassifier.h"
#include "preprocessor.h"
#include "onnxclassifier.h"
#include "utils/Arrythmia/ecgcodes.h"

#include <QDir>
#include <QCoreApplication>
#include <QDebug>
#include <algorithm>
#include <cctype>
#include <cmath>

#include <onnxruntime_cxx_api.h>   // for Ort::Exception

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

EcgClassifier::EcgClassifier()
{
    // Model + class list are embedded in Holter.exe through resource.qrc
    // (prefix "/" -> ":/res/..."), so they are not exposed as files in the
    // installation folder. Nothing has to be copied next to the exe.
    m_modelPath   = QStringLiteral(":/res/ecg_cnn.onnx");
    m_classPath   = QStringLiteral(":/res/classes.txt");
}

EcgClassifier::EcgClassifier(const QString& modelPath, const QString& classPath)
    : m_modelPath(modelPath), m_classPath(classPath)
{
}

EcgClassifier::~EcgClassifier() = default;   // unique_ptr<OnnxClassifier> needs
// complete type here

// ---------------------------------------------------------------------------
// Pre-flight check
// ---------------------------------------------------------------------------

bool EcgClassifier::canClassify(const std::vector<float>& leadII,
                                const std::vector<float>& leadV1,
                                QString* why)
{
    const double ratio  = double(Preprocessor::MITBIH_FS) /
                         double(Preprocessor::STM32_FS);
    const int    needed = int(std::ceil(double(Preprocessor::WINDOW_MITBIH) / ratio));
    const int    n      = int(std::min(leadII.size(), leadV1.size()));

    if (n < needed) {
        if (why)
            *why = QString("signal too short: %1 < %2 samples (need %3 ms at %4 Hz)")
                       .arg(n).arg(needed)
                       .arg(1000.0 * needed / Preprocessor::STM32_FS, 0, 'f', 1)
                       .arg(Preprocessor::STM32_FS);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Core: classify one beat from Lead II + Lead V1
// ---------------------------------------------------------------------------

int EcgClassifier::classifyBeat(const std::vector<float>& leadI,
                                const std::vector<float>& leadII,
                                const std::vector<float>& leadV1)
{
    const double ratio  = double(Preprocessor::MITBIH_FS) /
                         double(Preprocessor::STM32_FS);
    const size_t needed = size_t(std::ceil(
        double(Preprocessor::WINDOW_MITBIH) / ratio));

    // Exactly one 1-second window per lead: [0, 178) at 178 Hz.
    std::array<std::vector<float>, Preprocessor::N_LEADS> leads{leadI, leadII, leadV1};
    for (size_t l = 0; l < leads.size(); ++l) {
        std::vector<float>& signal = leads[l];
        if (signal.empty()) {
            qWarning() << "[classifyBeat] empty lead" << int(l);
            return UNKNOWN;
        }
        if (signal.size() < needed) {
            qInfo() << "[classifyBeat] padding lead" << int(l) << signal.size()
            << "->" << needed << "samples";
            const float last = signal.back();
            signal.resize(needed, last);
        } else if (signal.size() > needed) {
            signal.resize(needed);   // the model window is 1 s
        }
    }

    if (!m_clf) {
        try {
            m_clf = std::make_unique<OnnxClassifier>(m_modelPath, m_classPath);
        } catch (const std::exception& e) {
            m_loadFailed = true;   // missing/broken model: stop retrying
            qCritical() << "[classifyBeat] model load failed:" << e.what();
            return UNKNOWN;
        }
    }

    if (m_loadFailed)
        return UNKNOWN;


    auto windows = Preprocessor::process(leads);
    if (windows.empty()) {
        qWarning() << "[classifyBeat] no windows; lead len =" << leads[0].size();
        return UNKNOWN;
    }

    std::vector<OnnxClassifier::Prediction> preds;
    try {
        preds = m_clf->predict(windows);
    }
    catch (const Ort::Exception& e) {
        qCritical() << "[classifyBeat] ORT error:" << e.what();
        return UNKNOWN;
    }
    catch (const std::exception& e) {
        qCritical() << "[classifyBeat] predict error:" << e.what();
        return UNKNOWN;
    }

    if (preds.empty())
        return UNKNOWN;

    // The 2-lead model already fused both leads: take its decision directly.
    const OnnxClassifier::Prediction& p = preds.front();
    qInfo() << "[classifyBeat] label" << p.label
            << "confidence" << p.confidence;


    return convrt2BeatType(p.label);
}

// ---------------------------------------------------------------------------
// 0-based class index -> BeatType
// ---------------------------------------------------------------------------

int EcgClassifier::convrt2BeatType(int domIdx) const
{
    // classes.txt is sorted alphabetically (F, N, Q, S, V), which is NOT the
    // clinical N, S, V, F, Q order this function used to assume. Map by label
    // name so either ordering is correct.
    if (!m_clf)
        return UNKNOWN;

    const std::vector<std::string>& cls = m_clf->classes();
    if (domIdx < 0 || domIdx >= int(cls.size()))
        return UNKNOWN;

    const std::string& name = cls[size_t(domIdx)];
    if (!name.empty()) {
        switch (std::toupper(static_cast<unsigned char>(name[0]))) {
        case 'N': return NORMALBEAT;   // N
        case 'S': return SVPB;         // S / SVEB
        case 'V': return PVC;          // V
        case 'F': return FUSION;       // F
        case 'Q': return PACE;         // Q / paced
        default:  break;
        }
    }
    return UNKNOWN;
}

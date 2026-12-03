#ifndef ECGCLASSIFIER_H
#define ECGCLASSIFIER_H

#pragma once

#include <QString>
#include <vector>
#include <memory>

class OnnxClassifier;

class EcgClassifier
{
public:
    // Resolve model + classes from the embedded resource (:/res/...)
    EcgClassifier();

    // Explicit paths (useful for tests / non-Qt callers)
    EcgClassifier(const QString& modelPath, const QString& classPath);

    ~EcgClassifier();

    // Classify one beat from Lead II + Lead V1 (the MIT-BIH MLII/V1 order the
    // model was trained on). The 2-lead model makes the decision itself.
    // Returns UNKNOWN if the signal is too short, windows are empty, the model
    // is missing, or an ORT error occurs. Never throws.
    int classifyBeat(const std::vector<float> &leadI,
                     const std::vector<float>& leadII,
                     const std::vector<float>& leadV1);

    // Optional: pre-check before spending a predict() call.
    static bool canClassify(const std::vector<float>& leadII,
                            const std::vector<float>& leadV1,
                            QString* why = nullptr);

private:
    int convrt2BeatType(int domIdx) const;   // 0-based class index -> BeatType

    std::unique_ptr<OnnxClassifier> m_clf;    // lazily built, reused
    bool m_loadFailed = false;                // do not retry a broken model every beat
    QString m_modelPath;
    QString m_classPath;
};


#endif // ECGCLASSIFIER_H

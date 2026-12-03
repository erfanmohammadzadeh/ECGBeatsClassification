# TypeClassifier — 2-lead ECG beat classifier

Implementation notes for the ONNX-based beat-type classifier used by the
Arrhythmia plugin. Lead **II** and lead **V1** are fed to the network together,
and the network's decision is applied directly to the beat.

---

## 1. Purpose

`TypeClassifier/` replaces the "classify each lead separately, then vote" logic
with a single model call per beat:

```
beat buffer (7 leads × 178 samples, 178 Hz)
        │
        ├── row 1  = Lead II  ─┐
        └── row 6  = Lead V1  ─┤
                               ▼
                    resample 178 Hz → 360 Hz, z-score per lead
                               ▼
                    tensor [1, 360, 2]  (samples × leads)
                               ▼
                    ONNX model  →  5 probabilities
                               ▼
                    argmax → classes.txt label → BeatType
                               ▼
                    CClassify::Classify() applies it to the beat
```

There is no per-lead loop, no majority vote and no confidence threshold: one
beat = one inference = one decision.

---

## 2. Files

| File | Responsibility |
|---|---|
| `preprocessor.h` / `.cpp` | 178 → 360 Hz resampling, per-lead normalisation, window building |
| `onnxclassifier.h` / `.cpp` | ONNX Runtime session, input-shape validation, class list, argmax |
| `ecgclassifier.h` / `.cpp` | Public API: `classifyBeat(leadII, leadV1)`, model lifetime, error handling, label mapping |
| `thirdparty/onnxruntime-win-x64-1.31.0/` | ONNX Runtime 1.31.0 headers + `onnxruntime.lib` / `.dll` |
| `../../classify.cpp` | Call site inside `CClassify::Classify()` |
| `../../arrhythmia_plugin.pri` | Build wiring (sources, include path, libs) |

Build-time assets (embedded into `Holter.exe` via `resource.qrc`, prefix `/`):

```
res/ecg_cnn.onnx     ← the 2-lead network     → ":/res/ecg_cnn.onnx"
res/classes.txt      ← one label per line, in model output order
```

Nothing is deployed next to the exe: the classifier opens the `:/res/…`
resource paths and creates the ORT session from that in-memory buffer.

---

## 3. Timing and window maths

| Constant | Value | Meaning |
|---|---|---|
| `Preprocessor::STM32_FS` | 178 | Holter sample rate |
| `Preprocessor::MITBIH_FS` | 360 | MIT-BIH sample rate (training rate) |
| `Preprocessor::WINDOW_MITBIH` | 360 | 1.00 s at 360 Hz |
| `Preprocessor::N_LEADS` | 2 | Lead II + Lead V1 |
| `BEAT_LENGTH` | 178 | `BEAT_MS1000` = 1.00 s at 178 Hz |
| `FIDMARK` | 72 | `BEAT_MS400`; R peak at 40.4 % of the row |

Key identity:

```
178 samples @ 178 Hz  ==  1.000 s  ==  360 samples @ 360 Hz
```

So **one beat row is already exactly one model window**. `classifyBeat()`
computes `needed = ceil(360 / (360/178)) = 178` and requires one full row.

> Do **not** crop to `[start_of_beat, end_of_beat]`. That window is an
> RR-dependent 75…116 samples, not 178, and it moves the R peak away from the
> 40 % position seen in training. Earlier code did exactly that and then padded
> the short slice to 360 samples, which stretched the beat and produced
> garbage/UNKNOWN labels.

---

## 4. Which rows are Lead II and Lead V1

`Arrhythmia::AddEcg()` builds the 7 internal leads from **3 input channels**
(`data[0]`, `data[1]`, `data[2]`):

| Internal row | Source | `General::lead_name()` |
|---|---|---|
| 0 | `data[0]` | I |
| 1 | `data[1]` | **II** |
| 2 | `data[1] − data[0]` | III |
| 3 | `−(data[0] + data[1]) / 2` | aVR |
| 4 | `data[0] − data[1]/2` | aVL |
| 5 | `data[1] − data[0]/2` | aVF |
| 6 | `data[2]` | **V1** |

> Row **2** is lead **III** (`II − I`), not Lead II — a common mix-up. Lead II
> is row **1**.

`classify.cpp` therefore passes rows `1` and `6`, in that order:

```cpp
const std::vector<float> leadII =
    toFloatVec(newBeat + 1 * BEAT_LENGTH, 0, BEAT_LENGTH);
const std::vector<float> leadV1 =
    toFloatVec(newBeat + 6 * BEAT_LENGTH, 0, BEAT_LENGTH);

const int type = ecg.classifyBeat(leadII, leadV1);
```

The order is fixed: **channel 0 = II, channel 1 = V1** (same as MIT-BIH
`MLII, V1`). `MAX_LEAD` is 7, so row 6 always exists in the buffer. If the
plugin is ever initialised with `leadCount < 7`, row 6 is stale/zero and the
classifier should be disabled for that configuration.

---

## 5. Model contract

The `.onnx` file must expose:

```
input   float32  [batch, 360, 2]     channels last, (Lead II, Lead V1)
output  float32  [batch, 5]          probabilities / logits for 5 classes
```

* `batch` may be dynamic (`-1`); the code always runs `batch = 1`.
* The input shape is validated when the session is created
  (`onnxclassifier.cpp`). A mismatch throws, is caught by `classifyBeat()`, and
  is logged once — the classifier then returns `UNKNOWN` for every beat instead
  of silently feeding the wrong tensor.
* The class list is read from `classes.txt`, one label per line, in the model's
  output order.

Current `classes.txt` (sorted alphabetically — this is a `LabelEncoder`
export, **not** the clinical N,S,V,F,Q order):

```
F
N
Q
S
V
```

Output index → `BeatType` code (mapped by label string, so re-ordering the file
is enough):

| idx | label | `BeatType` |
|---|---|---|
| 0 | F | `FUSION` (6) |
| 1 | N | `NORMALBEAT` (1) |
| 2 | Q | `PACE` (12) |
| 3 | S | `SVPB` (9) |
| 4 | V | `PVC` (5) |

Because the decision is now applied directly, `FUSION` and `PACE` reach the
downstream code as real beat types. The old voting layer used to collapse both
into `UNKNOWN`.

---

## 6. Preprocessing

Per lead, per beat (`preprocessor.cpp`):

1. **Centre** — subtract `ADC_BASELINE` (currently `0`).
2. **Resample** 178 → 360 Hz with linear interpolation, duration preserved
   (`n360 = n * 360 / 178`; 178 → exactly 360).
3. **Window** — 360 samples with 50 % overlap (`step = 180`). With the 178-sample
   input this yields exactly **one** window.
4. **Normalise** — per lead, per window: `(x − mean) / (stddev + 1e-8)`.

Normalisation is *per lead*: Lead II and V1 keep their independent offsets and
gains. Training must have used the same convention.

---

## 7. Inference and decision

`EcgClassifier::classifyBeat(leadII, leadV1)`:

1. Copy both leads, check they are non-empty.
2. Pad with the last sample if shorter than 178, truncate if longer → exactly
   178 samples each (guarantees one window).
3. Lazily create `OnnxClassifier` (model + `classes.txt`); on failure set
   `m_loadFailed` so the load is not retried every beat.
4. `Preprocessor::process()` → `std::vector<Window>` (1 element).
5. `OnnxClassifier::predict()` → flatten to `[N, 360, 2]`, run, argmax per row.
6. Return `convrt2BeatType(preds.front().label)` — **the first (only) window's
   result, used as is**. No confidence cut-off.

`UNKNOWN` is returned only for: empty lead, model load failure, empty window
list, `Ort::Exception`, or an empty prediction list.

---

## 8. Integration in `CClassify::Classify()`

`classify.cpp`, guarded by `#define ECG_CNN true`:

```cpp
static thread_local EcgClassifier ecg;

const std::vector<float> leadII = toFloatVec(newBeat + 1 * BEAT_LENGTH, 0, BEAT_LENGTH);
const std::vector<float> leadV1 = toFloatVec(newBeat + 6 * BEAT_LENGTH, 0, BEAT_LENGTH);

const int type = ecg.classifyBeat(leadII, leadV1);

if (type != UNKNOWN)
    max_class_cnt = type;                                   // direct decision
else if (CRhythm::is_wider_than_normal(tmp_wii) && !p_exist)
    max_class_cnt = PVC;                                    // model-unavailable fallback
```

* `max_class_cnt` is the value passed on to `add_beat_to_complex_vector()` and
  the template bookkeeping.
* If the model is missing or broken, the previous rule-based behaviour is kept
  (`wide QRS + no P → PVC`), so the plugin still works without the network.
* `ECG_CNN` can be set to `false` to compile the model path out entirely.

---

## 9. Threading and performance

* `static thread_local EcgClassifier` — one ONNX session per worker thread,
  created on first use, reused for every beat in that thread. The old code
  constructed a classifier per call and reloaded the model for every beat.
* One inference per beat (not one per lead), batch size 1.
* `m_loadFailed` prevents a missing/incorrect model from being reopened on
  every beat. Restart the application after fixing the model file.

---

## 10. Deployment

The network and the class list are **compiled into `Holter.exe`** through
`resource.qrc`, so they are not shipped as readable files in the installation
folder:

```
:/res/ecg_cnn.onnx     (input [batch, 360, 2], output [batch, 5])
:/res/classes.txt      (one label per line, model output order F,N,Q,S,V)
```

1. Put the **2-lead** export at `<repo>/res/ecg_cnn.onnx` and its class list at
   `<repo>/res/classes.txt`. These are **build inputs**, not runtime assets.
2. Build `Holter` (see §11). `rcc` embeds both files into the binary.
3. Ship `Holter.exe` + `onnxruntime*.dll`. Nothing is copied next to the exe
   and `bin/res/` is unused by the classifier — an empty or missing folder is
   fine.

How it works: `EcgClassifier` opens `":/res/ecg_cnn.onnx"` through `QFile`, and
`OnnxClassifier` creates the session from that buffer
(`Ort::Session(env, data, size, opts)`) instead of from a file path. Passing a
normal filesystem path to the explicit constructor still works for tests.

> **Embedding is obfuscation, not protection.** A Qt resource is compiled into
> the binary but is *not* encrypted — anyone with the exe can extract it with a
> resource dumper. It only stops the model being a loose, copyable file.
>
> The files must exist **at build time**: a fresh clone without
> `res/ecg_cnn.onnx` fails to build. Since `.gitignore` has `*.onnx`, add an
> exception such as `!res/ecg_cnn.onnx` if the model should travel with the
> sources.

---

## 11. Build

The sources are wired in `utils/Arrythmia/arrhythmia_plugin.pri` (included by
`Holter.pro`): `TypeClassifier/*.cpp` are in `SOURCES`, the ONNX Runtime
`include` directory is on `INCPATH`, and `onnxruntime` /
`onnxruntime_providers_shared` are linked.

From the build directory (`build/Desktop_Qt_6_8_2_MinGW_64_bit_Debug`), with
`C:\Qt\6.8.2\mingw_64\bin` and `C:\Qt\Tools\mingw1310_64\bin` on `PATH`:

```
mingw32-make -f Makefile.Debug -j4
```

Or simply build `Holter.pro` in Qt Creator. `onnxruntime.dll` must be next to
`Holter.exe` at runtime (already deployed in `bin/`).

---

## 12. Verification checklist

* The exe contains the model: `Holter.exe` embeds `:/res/ecg_cnn.onnx`
  (input `[-1, 360, 2]`) and `:/res/classes.txt`; `bin/res/` may be empty.
* Startup log has **no** `model load failed`.
* Per beat, exactly one line `[classifyBeat] label <n> confidence <p>` and one
  `type *-*-*` line — not seven.
* No `[classifyBeat] padding lead` lines for normal beats (rows are already 178).
* `classes.txt` order matches the model's output order.
* Spot-check: normal beats → `NORMALBEAT`, wide premature beats → `PVC`.

---

## 13. Known limitations / notes

* **MLII vs II.** MIT-BIH's MLII is a modified chest lead II; the Holter's true
  lead II is close but not identical, so accuracy on real recordings will be a
  little below the MIT-BIH test score.
* **`classes.txt` order.** The mapping trusts that `classes.txt` is in model
  output order. If it is only a legend, re-export it in training order — labels
  are mapped by name, so no code change is needed.
* **No confidence gating.** A low-confidence prediction is still applied. If
  that proves noisy, reintroduce a threshold in `classifyBeat()` before
  returning.
* **`FIDMARK_PERCENT`** (`constant.h`) is still `FIDMARK/BEAT_LENGTH` = 72/178
  = **0** due to integer division (intended 0.4). This affects
  `start_of_beat`/`end_of_beat` and the P/QRS/T analysis windows, but **not**
  this classifier, which uses the full 178-sample row. Left unchanged on
  purpose; changing it alters detector morphology behaviour.
* **`leadCount < 7`.** Row 6 (V1) is only valid with the 7-lead layout.
* **Model file not in this directory.** Only code lives here; the `.onnx` is a
  build input at `<repo>/res/ecg_cnn.onnx`, embedded into the exe by
  `resource.qrc` (accessed as `:/res/ecg_cnn.onnx`).

---

## 14. History of this implementation

Problems found and fixed while moving to the 2-lead model:

1. **Window was cropped and padded.** `[start_of_beat, end_of_beat]` (75…116
   samples) was padded to 360 samples with `signal[-1]` (out-of-bounds read),
   producing 3 windows with the beat near the left edge and two flat windows.
   → Feed the full 178-sample row; pad/truncate only to `needed = 178` using
   `signal.back()`.
2. **Per-lead voting.** 7 inferences and a priority vote. → One inference on
   Lead II + V1, direct result.
3. **Wrong class order.** Index mapping assumed `N,S,V,F,Q` while
   `classes.txt` is `F,N,Q,S,V`. → Map by label string with
   `convrt2BeatType()`.
4. **Invalid ONNX options.** `Ort::SessionOptions{nullptr}` is an *empty*
   options object (null pointer). → Default-constructed `Ort::SessionOptions`.
5. **Model rebuilt per beat.** `EcgClassifier` was a local in `Classify()`.
   → `static thread_local`, created once per thread.
6. **Missing include / disabled flag.** `classify.cpp` did not include
   `ecgclassifier.h`, and `ECG_CNN` was `false`. → Include added, flag enabled,
   rule-based fallback preserved for the no-model case.

---

## 15. API reference

```cpp
// preprocessor.h
class Preprocessor {
public:
    static constexpr int STM32_FS      = 178;
    static constexpr int MITBIH_FS     = 360;
    static constexpr int WINDOW_MITBIH = 360;
    static constexpr int N_LEADS       = 2;

    using Window = std::array<std::array<float, WINDOW_MITBIH>, N_LEADS>;

    // leads[0] = Lead II, leads[1] = Lead V1 (same length)
    static std::vector<Window>
    process(const std::array<std::vector<float>, N_LEADS>& leads);
};

// onnxclassifier.h
class OnnxClassifier {
public:
    struct Prediction { int label; float confidence; };

    OnnxClassifier(const QString& modelPath, const QString& classesPath);
    std::vector<Prediction>
    predict(const std::vector<Preprocessor::Window>& windows);
    const std::vector<std::string>& classes() const;
};

// ecgclassifier.h
class EcgClassifier {
public:
    EcgClassifier();                                    // :/res/ecg_cnn.onnx + :/res/classes.txt
    EcgClassifier(const QString& modelPath,
                  const QString& classPath);            // explicit paths (tests)

    int classifyBeat(const std::vector<float>& leadII,
                     const std::vector<float>& leadV1); // one beat, one decision

    static bool canClassify(const std::vector<float>& leadII,
                            const std::vector<float>& leadV1,
                            QString* why = nullptr);    // length pre-check (unused internally)
};
```

`Prediction::confidence` is informational only; the decision uses `label`
alone.


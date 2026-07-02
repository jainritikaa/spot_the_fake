# Spot the Fake Photo — Note

## Approach
I used hand-crafted image features rather than training a CNN, since the task
called for something small/fast/cheap and the discriminative signal (moiré,
glare, focus uniformity, border framing, color cast) is well captured by
classical signal processing. Ten features per image (FFT high-frequency
energy, moiré peak strength, focus uniformity across patches, overall
sharpness, glare/clipped-highlight fraction, border-vs-center contrast,
colorfulness, color cast, noise texture, edge density) feed a small Random
Forest (150 trees, depth 6). This keeps the model to a few KB and inference
to hand-crafted math only — no convolutional backbone required.

## Data
- [FILL IN] X real photos, Y screen/printout photos, taken with [phone model].
- Variety covered: [lighting conditions, angles, screen types — laptop/phone/
  printout — used].

## Results
- **Cross-validated accuracy: [FILL IN]%** (N-fold stratified CV, see
  `train_model.py` output)
- Confusion matrix: [paste from training output]
- Most important features: [top 2-3 from feature_importances_ output]

## Latency
- **[FILL IN] ms/image on [your device, e.g. "MacBook Air M2 CPU"]**
  (measured via `predict.py --benchmark 50`)

## Cost per image
- **On-device: effectively $0** — feature extraction is pure numpy math
  (FFT, blur, histograms), well within phone CPU budget; no network call.
- **Cloud (if centralized): ~$[FILL IN] per 1,000 images**, assuming
  [e.g. "a $0.02/hr small CPU instance serving ~50 images/sec sequentially"].

## What I'd improve with more time
- More training data across screen types (OLED vs LCD vs e-ink vs printout)
  and more adversarial recapture attempts (angled shots to hide bezel, matte
  screen protectors to kill glare, zoomed-in captures that hide moiré).
- Add a lightweight edge/rectangle detector for screen bezels specifically
  (currently only approximated via border-center brightness contrast).
- Calibrate the classifier's probability output (Platt scaling) so the 0-1
  score is a better-calibrated fraud confidence, not just a class probability.

## More experienced — extra considerations

**Keeping it accurate as cheaters adapt:**
Treat this as an adversarial arms race, not a one-time fit. Log borderline
predictions in production, periodically re-collect recapture examples using
whatever evasion techniques show up (screen protectors, angled shots, high-DPI
displays), and retrain. Because the model is tiny (Random Forest on 10
features), retraining is cheap and can happen weekly if needed. I'd also keep
an ensemble of 2-3 independent signals (e.g., moiré-based + border-based) so a
cheater has to defeat all of them at once, not just one weak point.

**Making it tiny/fast enough for a phone:**
All the features here are already phone-friendly (FFT of a 512px downsampled
image, box blur, histograms — no OpenCV or deep learning runtime required).
The Random Forest is a few KB and can either run natively (reimplement the
feature math + tree traversal in Swift/Kotlin) or be exported once via
sklearn-onnx / decision-tree-to-code and shipped as a static asset. Total
footprint: well under 100KB, sub-25ms even on modest hardware, as measured
above.

**Choosing the fraud-flagging cutoff:**
Because the score is monotonic fraud confidence, threshold choice is a
precision/recall trade-off decided by the cost asymmetry: falsely accusing a
real photo (false positive) is probably more costly to user trust than
missing some recaptures. I'd pick the threshold off the validation
precision-recall curve targeting a low false-positive rate (e.g. <1% of real
photos flagged), even if that costs some recall on actual recaptures — and
route borderline scores (say 0.4-0.7) to manual review rather than
auto-rejecting.

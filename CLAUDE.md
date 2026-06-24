# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the app

**Double-click launcher (no console window):**
```
digit_recognizer.bat
```

**From terminal:**
```
python digit_recognizer.py
```

The launcher uses `C:\Python314\pythonw.exe` (no console window). On first run, scikit-learn downloads the MNIST dataset (~12 MB) and caches it in `~/scikit_learn_data/`.

## Environment

- Python 3.14.6 at `C:\Python314\`
- Key packages: `scikit-learn 1.9.0`, `numpy 2.5.0`, `pillow 12.2.0`
- tkinter is bundled with the Python installation

## Architecture

Everything lives in a single file (`digit_recognizer.py`) with four distinct layers that run sequentially:

1. **`SplashScreen` (tk.Tk)** — First window shown. Owns a `queue.Queue`; its `_poll()` loop (via `after(100, ...)`) drains messages from the worker thread every 100 ms and updates the progress bar and status label. Destroys itself when it receives a `("done", None)` message.

2. **`worker()` function (background thread)** — Downloads MNIST via `fetch_openml`, fits a `StandardScaler`, then trains an `MLPClassifier` (256→128, ReLU) using `partial_fit` in a loop so it can post per-iteration progress back to the splash screen via `splash.post(...)`. Writes finished `scaler` and `mlp` objects into the shared `result` dict.

3. **`canvas_to_vector(pil_image, scaler)`** — Converts the off-screen PIL image to the 28×28 MNIST format: resize with LANCZOS, convert to grayscale, flatten to 784 values, apply the same `StandardScaler` used during training.

4. **`DigitApp` (tk.Tk)** — Second (main) window. Maintains two parallel drawing surfaces: a `tk.Canvas` for display and a PIL `Image` (black background, white ink) for pixel data. Prediction fires on `<ButtonRelease-1>`: calls `canvas_to_vector` then `mlp.predict_proba`, and updates the prediction label, confidence bar, and the 10 per-class vertical progress bars.

**Threading note:** tkinter is not thread-safe. All UI updates from the worker thread go through `SplashScreen._queue` and are consumed on the main thread by `_poll()`. After `splash.mainloop()` returns, `t.join()` ensures the worker is done before `DigitApp` is constructed.

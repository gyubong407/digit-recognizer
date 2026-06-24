"""
Handwritten Digit Recognizer
- Shows a splash screen while training the MLP on MNIST
- Provides a Tkinter canvas to draw digits with the mouse
- Predicts the digit in real time after each stroke
"""

import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageDraw
import threading
import queue

CANVAS_SIZE  = 400
BRUSH_RADIUS = 14


# ---------------------------------------------------------------------------
# Splash screen shown during model training
# ---------------------------------------------------------------------------

class SplashScreen(tk.Tk):
    """Minimal window that reports training progress via a message queue."""

    def __init__(self):
        super().__init__()
        self.title("Loading…")
        self.resizable(False, False)
        self._center(360, 160)
        self.configure(bg="#1e1e2e")

        tk.Label(self, text="Handwritten Digit Recognizer",
                 font=("Helvetica", 14, "bold"),
                 bg="#1e1e2e", fg="white").pack(pady=(20, 6))

        self.status_var = tk.StringVar(value="Initialising…")
        tk.Label(self, textvariable=self.status_var,
                 font=("Helvetica", 10), bg="#1e1e2e", fg="#aaaacc").pack()

        self.progress = ttk.Progressbar(self, length=300,
                                        mode="determinate", maximum=100)
        self.progress.pack(pady=(10, 20))

        self._queue = queue.Queue()
        self._poll()

    def _center(self, w, h):
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _poll(self):
        """Pull messages from the worker thread and update the UI."""
        try:
            while True:
                msg = self._queue.get_nowait()
                if msg[0] == "status":
                    self.status_var.set(msg[1])
                elif msg[0] == "progress":
                    self.progress["value"] = msg[1]
                elif msg[0] == "done":
                    self.destroy()
                    return
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def post(self, *args):
        self._queue.put(args)


# ---------------------------------------------------------------------------
# Model training (runs in a background thread)
# ---------------------------------------------------------------------------

def train_model(splash):
    """Train an MLP on MNIST and signal progress through the splash screen."""
    from sklearn.datasets import fetch_openml
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    splash.post("status", "Downloading MNIST dataset…")
    splash.post("progress", 10)

    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X, y = mnist.data, mnist.target.astype(int)
    X_train, y_train = X[:60000], y[:60000]
    X_test,  y_test  = X[60000:], y[60000:]

    splash.post("status", "Scaling features…")
    splash.post("progress", 20)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    splash.post("status", "Training neural network (this takes ~30 sec)…")

    # Wrap MLPClassifier so we can report per-iteration progress
    MAX_ITER = 30

    class ProgressMLP(MLPClassifier):
        def _fit(self, X, y, incremental=False):
            return super()._fit(X, y, incremental=incremental)

    mlp = ProgressMLP(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        max_iter=1,            # we call partial_fit in a loop ourselves
        warm_start=True,
        random_state=42,
    )

    classes = np.arange(10)
    for i in range(MAX_ITER):
        mlp.partial_fit(X_train_s, y_train, classes=classes)
        pct = 20 + int(75 * (i + 1) / MAX_ITER)
        splash.post("progress", pct)
        splash.post("status", f"Training… iteration {i+1}/{MAX_ITER}")

    from sklearn.pipeline import Pipeline
    model = Pipeline([("scaler", scaler), ("mlp", mlp)])
    # patch predict_proba to work on raw (un-scaled) input
    model._scaler = scaler
    model._mlp    = mlp

    acc = mlp.score(X_test_s, y_test)
    splash.post("status", f"Done! Test accuracy: {acc*100:.1f}%")
    splash.post("progress", 100)
    splash.post("done", model)
    return model


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def canvas_to_vector(pil_image: Image.Image, scaler) -> np.ndarray:
    img = pil_image.resize((28, 28), Image.LANCZOS).convert("L")
    arr = np.array(img, dtype=np.float32).flatten().reshape(1, -1)
    return scaler.transform(arr)


# ---------------------------------------------------------------------------
# Main application window
# ---------------------------------------------------------------------------

class DigitApp(tk.Tk):
    def __init__(self, scaler, mlp):
        super().__init__()
        self.scaler = scaler
        self.mlp    = mlp
        self.title("Handwritten Digit Recognizer")
        self.resizable(False, False)

        self.pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.pil_draw  = ImageDraw.Draw(self.pil_image)

        self._build_ui()
        self._bind_events()

    def _build_ui(self):
        pad = {"padx": 10, "pady": 10}

        self.canvas = tk.Canvas(self, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="black", cursor="crosshair")
        self.canvas.grid(row=0, column=0, columnspan=2, **pad)

        tk.Label(self, text="Prediction:", font=("Helvetica", 14)).grid(
            row=1, column=0, sticky="e", padx=(10, 4), pady=4)
        self.pred_var = tk.StringVar(value="—")
        tk.Label(self, textvariable=self.pred_var,
                 font=("Helvetica", 48, "bold"), fg="#00cc44",
                 width=3, anchor="w").grid(row=1, column=1, sticky="w", pady=4)

        tk.Label(self, text="Confidence:", font=("Helvetica", 11)).grid(
            row=2, column=0, sticky="e", padx=(10, 4))
        self.conf_var = tk.DoubleVar(value=0)
        ttk.Progressbar(self, variable=self.conf_var,
                        maximum=100, length=200).grid(
            row=2, column=1, sticky="w", pady=4)
        self.conf_label_var = tk.StringVar(value="0%")
        tk.Label(self, textvariable=self.conf_label_var,
                 font=("Helvetica", 11)).grid(row=2, column=1, sticky="e", padx=10)

        tk.Label(self, text="Class probabilities:",
                 font=("Helvetica", 11)).grid(
            row=3, column=0, columnspan=2, pady=(8, 0))
        frame = tk.Frame(self)
        frame.grid(row=4, column=0, columnspan=2, padx=10, pady=(0, 6))
        self.prob_bars   = []
        self.prob_labels = []
        for digit in range(10):
            tk.Label(frame, text=str(digit),
                     font=("Helvetica", 10, "bold"), width=2).grid(
                row=0, column=digit, padx=2)
            var = tk.DoubleVar(value=0)
            ttk.Progressbar(frame, variable=var, maximum=100,
                            length=120, orient="vertical").grid(
                row=1, column=digit, padx=2)
            lbl = tk.StringVar(value="0%")
            tk.Label(frame, textvariable=lbl,
                     font=("Helvetica", 8)).grid(row=2, column=digit, padx=2)
            self.prob_bars.append(var)
            self.prob_labels.append(lbl)

        tk.Button(self, text="Clear", font=("Helvetica", 13),
                  command=self._clear, width=10,
                  bg="#444", fg="white", activebackground="#666").grid(
            row=5, column=0, columnspan=2, pady=(4, 10))

    def _bind_events(self):
        self.canvas.bind("<B1-Motion>",       self._on_draw)
        self.canvas.bind("<ButtonPress-1>",   self._on_draw)
        self.canvas.bind("<ButtonRelease-1>", lambda e: self._predict())

    def _on_draw(self, event):
        x, y, r = event.x, event.y, BRUSH_RADIUS
        self.canvas.create_oval(x-r, y-r, x+r, y+r,
                                fill="white", outline="white")
        self.pil_draw.ellipse([x-r, y-r, x+r, y+r], fill=255)

    def _predict(self):
        vec   = canvas_to_vector(self.pil_image, self.scaler)
        proba = self.mlp.predict_proba(vec)[0]
        digit = int(np.argmax(proba))
        conf  = float(proba[digit]) * 100

        self.pred_var.set(str(digit))
        self.conf_var.set(conf)
        self.conf_label_var.set(f"{conf:.1f}%")
        for i, p in enumerate(proba):
            self.prob_bars[i].set(p * 100)
            self.prob_labels[i].set(f"{p*100:.0f}%")

    def _clear(self):
        self.canvas.delete("all")
        self.pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.pil_draw  = ImageDraw.Draw(self.pil_image)
        self.pred_var.set("—")
        self.conf_var.set(0)
        self.conf_label_var.set("0%")
        for i in range(10):
            self.prob_bars[i].set(0)
            self.prob_labels[i].set("0%")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    result = {"model": None, "scaler": None, "mlp": None}

    splash = SplashScreen()

    def worker():
        from sklearn.datasets import fetch_openml
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        import numpy as np

        splash.post("status", "Downloading MNIST dataset…")
        splash.post("progress", 10)

        mnist = fetch_openml("mnist_784", version=1,
                             as_frame=False, parser="auto")
        X, y = mnist.data, mnist.target.astype(int)
        X_train, y_train = X[:60000], y[:60000]
        X_test,  y_test  = X[60000:], y[60000:]

        splash.post("status", "Scaling features…")
        splash.post("progress", 20)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train)
        X_te = scaler.transform(X_test)

        MAX_ITER = 30
        mlp = MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu",
                            max_iter=1, warm_start=True, random_state=42)
        classes = np.arange(10)
        for i in range(MAX_ITER):
            mlp.partial_fit(X_tr, y_train, classes=classes)
            pct = 20 + int(75 * (i + 1) / MAX_ITER)
            splash.post("progress", pct)
            splash.post("status", f"Training… iteration {i+1}/{MAX_ITER}")

        acc = mlp.score(X_te, y_test)
        splash.post("status", f"Done!  Accuracy: {acc*100:.1f}%")
        splash.post("progress", 100)

        result["scaler"] = scaler
        result["mlp"]    = mlp
        splash.post("done", None)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    splash.mainloop()
    t.join()

    app = DigitApp(result["scaler"], result["mlp"])
    app.mainloop()

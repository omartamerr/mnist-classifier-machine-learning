import tkinter as tk
import numpy as np
import pickle
import os
from PIL import Image, ImageDraw

from models import LogisticRegression

# Tkinter drawing GUI for the trained MNIST classifier.
# Loads the pickled model + scaler + PCA and predicts the drawn digit on click.

CANVAS_SIZE = 280     # 280 px = 10x the MNIST resolution, downsampled before predicting
BRUSH_SIZE  = 18      # white brush thickness on the black canvas
MODEL_PATH  = 'saved_model.pkl'

class DigitClassifierApp:

    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"{MODEL_PATH} not found. Please run 'python main.py' first to train and save the model.")

        with open(MODEL_PATH, 'rb') as f:
            saved = pickle.load(f)

        self.model  = saved['model']
        self.scaler = saved['scaler']
        self.pca    = saved['pca']

        self.last_x = None
        self.last_y = None

        self.root = tk.Tk()
        self.root.title("MNIST Digit Classifier - Phase 2 Demo")
        self.root.resizable(False, False)

        self.canvas = tk.Canvas(self.root, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg='black', highlightthickness=1, highlightbackground='gray')
        self.canvas.grid(row=0, column=0, columnspan=3, padx=10, pady=10)

        self.image = Image.new('L', (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw  = ImageDraw.Draw(self.image)

        self.canvas.bind('<Button-1>',        self.start_draw)
        self.canvas.bind('<B1-Motion>',       self.paint)
        self.canvas.bind('<ButtonRelease-1>', self.end_draw)

        predict_btn = tk.Button(self.root, text='Predict', width=10, command=self.predict)
        predict_btn.grid(row=1, column=0, padx=5, pady=8)

        clear_btn   = tk.Button(self.root, text='Clear',   width=10, command=self.clear)
        clear_btn.grid(row=1, column=1, padx=5, pady=8)

        self.result_label = tk.Label(self.root, text='Draw a digit (0-9)',
                                     font=('Arial', 14, 'bold'), width=20)
        self.result_label.grid(row=1, column=2, padx=5, pady=8)

        info_label = tk.Label(self.root,
                              text='Model: Softmax Regression (L2)  |  Features: PCA-50',
                              font=('Arial', 9), fg='gray')
        info_label.grid(row=2, column=0, columnspan=3, pady=4)

    def start_draw(self, event):
        self.last_x = event.x
        self.last_y = event.y

    def end_draw(self, event):
        self.last_x = None
        self.last_y = None

    # Mouse drag: draw a white line segment on both the visible canvas and the
    # off-screen PIL image (which is what we read for prediction).
    def paint(self, event):
        x, y = event.x, event.y
        if self.last_x is not None:
            self.canvas.create_line(self.last_x, self.last_y, x, y,
                                    fill='white', width=BRUSH_SIZE,
                                    capstyle=tk.ROUND, smooth=True)
            self.draw.line([self.last_x, self.last_y, x, y], fill=255, width=BRUSH_SIZE)
        self.last_x = x
        self.last_y = y

    def clear(self):
        self.canvas.delete('all')
        self.image = Image.new('L', (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw  = ImageDraw.Draw(self.image)
        self.result_label.config(text='Draw a digit (0-9)')

    # Replicate the original MNIST preprocessing on the canvas drawing:
    #   1) crop to the bounding box of non-zero pixels
    #   2) resize so the longer side fits in 20 pixels (preserve aspect ratio)
    #   3) paste centered into a 28x28 frame
    #   4) shift so the center of mass lands at pixel (14, 14)
    # Without this step, off-center or wrong-sized drawings would not match the
    # training distribution and accuracy would collapse.
    def preprocess_like_mnist(self):
        arr = np.array(self.image)
        ys, xs = np.nonzero(arr)
        if len(xs) == 0:
            return None

        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        cropped = arr[y0:y1 + 1, x0:x1 + 1]

        h, w  = cropped.shape
        scale = 20.0 / max(h, w)
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        resized = Image.fromarray(cropped).resize((new_w, new_h), Image.LANCZOS)
        resized = np.array(resized).astype(np.float32)

        out = np.zeros((28, 28), dtype=np.float32)
        pad_y = (28 - new_h) // 2
        pad_x = (28 - new_w) // 2
        out[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        total = out.sum()
        if total > 0:
            ys_grid, xs_grid = np.indices(out.shape)
            cy = (ys_grid * out).sum() / total
            cx = (xs_grid * out).sum() / total
            shift_y = int(round(14 - cy))
            shift_x = int(round(14 - cx))
            out = np.roll(out, shift_y, axis=0)
            out = np.roll(out, shift_x, axis=1)

        return out / 255.0

    # Apply the same normalization, scaler, and PCA used at training time,
    # then return the model's predicted class.
    def predict(self):
        normalized = self.preprocess_like_mnist()
        if normalized is None:
            self.result_label.config(text='Canvas is empty')
            return

        flat   = normalized.reshape(1, -1)
        scaled = self.scaler.transform(flat)
        feat   = self.pca.transform(scaled)
        pred   = int(self.model.predict(feat)[0])

        self.result_label.config(text=f'Prediction: {pred}')

    def run(self):
        self.root.mainloop()

if __name__ == '__main__':
    app = DigitClassifierApp()
    app.run()

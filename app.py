import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
from tensorflow.keras.models import load_model
import pyttsx3

# ================= LOAD MODEL =================
model = load_model("emnist_letter_digit_model.h5")

# ================= LABELS (EMNIST BALANCED) =================
labels = [
 '0','1','2','3','4','5','6','7','8','9',
 'A','B','C','D','E','F','G','H','I','J','K','L','M',
 'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
 'a','b','d','e','f','g','h','n','q','r','t'
]

# ================= SPEECH =================
engine = pyttsx3.init()

# ================= CANVAS =================
SIZE = 280
image = Image.new("L", (SIZE, SIZE), 0)
draw = ImageDraw.Draw(image)

def draw_paint(event):
    x1, y1 = event.x - 12, event.y - 12
    x2, y2 = event.x + 12, event.y + 12
    canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
    draw.ellipse([x1, y1, x2, y2], fill=255)

def clear():
    canvas.delete("all")
    draw.rectangle([0,0,SIZE,SIZE], fill=0)
    result.config(text="Draw a character")

def predict():
    img = image.resize((28,28))
    arr = np.array(img) / 255.0
    arr = arr.reshape(1,28,28,1)

    pred = model.predict(arr)
    char = labels[np.argmax(pred)]

    result.config(text=f"Prediction: {char}")
    engine.say(char)
    engine.runAndWait()

# ================= GUI =================
root = tk.Tk()
root.title("Offline Letter & Number Recognition")
root.resizable(False, False)

canvas = tk.Canvas(root, width=SIZE, height=SIZE, bg="black")
canvas.pack(pady=10)
canvas.bind("<B1-Motion>", draw_paint)

btns = tk.Frame(root)
btns.pack()

tk.Button(btns, text="Predict", width=12, command=predict).grid(row=0, column=0, padx=10)
tk.Button(btns, text="Clear", width=12, command=clear).grid(row=0, column=1)

result = tk.Label(root, text="Draw a character", font=("Arial", 16))
result.pack(pady=10)

root.mainloop()

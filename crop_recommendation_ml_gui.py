"""Tkinter GUI for an ML-based crop recommendation system."""
import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd
from crop_ml_utils import FEATURES, load_or_train_model, train_model, DATA_FILE

DISPLAY = {
    "rice": "Paddy (Rice)", "maize": "Maize", "chickpea": "Chickpea",
    "kidneybeans": "Kidney Beans", "pigeonpeas": "Pigeon Peas",
    "mothbeans": "Moth Beans", "mungbean": "Mung Bean", "blackgram": "Black Gram",
    "lentil": "Lentil", "pomegranate": "Pomegranate", "banana": "Banana",
    "mango": "Mango", "grapes": "Grapes", "watermelon": "Watermelon",
    "muskmelon": "Muskmelon", "apple": "Apple", "orange": "Orange",
    "papaya": "Papaya", "coconut": "Coconut", "cotton": "Cotton",
    "jute": "Jute", "coffee": "Coffee",
}
FIELDS = [
    ("Nitrogen (N)", "N", "90"),
    ("Phosphorus (P)", "P", "42"),
    ("Potassium (K)", "K", "43"),
    ("Temperature (°C)", "temperature", "25"),
    ("Humidity (%)", "humidity", "80"),
    ("Soil pH", "ph", "6.5"),
    ("Rainfall (mm)", "rainfall", "200"),
]

root = tk.Tk()
root.title("ML Crop Recommendation System")
root.geometry("760x700")
root.minsize(690, 650)
root.configure(bg="#f2f7f0")

style = ttk.Style()
try:
    style.theme_use("clam")
except tk.TclError:
    pass
style.configure("Title.TLabel", font=("Arial", 20, "bold"), foreground="#245c35", background="#f2f7f0")
style.configure("Subtitle.TLabel", font=("Arial", 10), foreground="#4b604f", background="#f2f7f0")
style.configure("TLabel", font=("Arial", 10), background="#f2f7f0")
style.configure("TButton", padding=7)

main = ttk.Frame(root, padding=22)
main.pack(fill="both", expand=True)
ttk.Label(main, text="🌱 ML Crop Recommendation System", style="Title.TLabel").pack()
ttk.Label(
    main,
    text="Enter soil nutrients and climate measurements. A trained Random Forest model predicts suitable crops.",
    style="Subtitle.TLabel", wraplength=650, justify="center"
).pack(pady=(5, 14))

content = ttk.Frame(main)
content.pack(fill="x", padx=28)
input_vars = {}
for row, (label, key, default) in enumerate(FIELDS):
    ttk.Label(content, text=label).grid(row=row, column=0, sticky="w", padx=(0, 24), pady=6)
    variable = tk.StringVar(value=default)
    input_vars[key] = variable
    ttk.Entry(content, textvariable=variable, width=22).grid(row=row, column=1, sticky="ew", pady=6)
content.columnconfigure(1, weight=1)

status_var = tk.StringVar(value="First prediction may take a little longer while the model trains.")
ttk.Label(main, textvariable=status_var, style="Subtitle.TLabel", wraplength=650).pack(pady=(12, 6))

result = tk.Frame(main, bg="white", highlightbackground="#cbdcc9", highlightthickness=1)
result.pack(fill="both", expand=True, padx=10, pady=(5, 10))
tk.Label(result, text="Top Crop Recommendations", font=("Arial", 12, "bold"), fg="#245c35", bg="white").pack(pady=(12, 5))
result_text = tk.Label(
    result, text="Enter the values and click Recommend Crop.", font=("Arial", 11),
    fg="#344b39", bg="white", justify="left", anchor="w", wraplength=620
)
result_text.pack(fill="both", expand=True, padx=20, pady=(4, 14))


def parse_inputs():
    values = []
    for label, key, _ in FIELDS:
        raw = input_vars[key].get().strip()
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"Enter a valid number for {label}.") from None
        if key in ("N", "P", "K") and value < 0:
            raise ValueError(f"{label} cannot be negative.")
        if key == "ph" and not 0 <= value <= 14:
            raise ValueError("Soil pH must be between 0 and 14.")
        if key in ("humidity",) and not 0 <= value <= 100:
            raise ValueError("Humidity must be between 0 and 100 percent.")
        if key == "rainfall" and value < 0:
            raise ValueError("Rainfall cannot be negative.")
        values.append(value)
    return values


def recommend_crop():
    try:
        values = parse_inputs()
        status_var.set("Checking the model and preparing prediction…")
        root.update_idletasks()
        model, metrics = load_or_train_model()
        sample = pd.DataFrame([values], columns=FEATURES)
        scores = model.predict_proba(sample)[0]
        ranked = sorted(zip(model.classes_, scores), key=lambda item: item[1], reverse=True)[:3]

        lines = []
        for position, (crop, score) in enumerate(ranked, start=1):
            name = DISPLAY.get(str(crop).lower(), str(crop).replace("_", " ").title())
            lines.append(f"{position}. {name} — model score: {score:.1%}")
        result_text.config(text="\n\n".join(lines) + "\n\nScores are model outputs, not guarantees of crop success.")

        outside = []
        for (_, key, _), value in zip(FIELDS, values):
            low, high = metrics["feature_ranges"][key]
            if value < low or value > high:
                outside.append(key)
        note = f"Model trained on {metrics['dataset_rows']:,} rows; held-out accuracy: {metrics['accuracy']:.1%}."
        if outside:
            note += " Input outside training range: " + ", ".join(outside) + ". Results may be unreliable."
        status_var.set(note)
    except Exception as exc:
        messagebox.showerror("Could not make a prediction", str(exc))
        status_var.set("Prediction failed. Check inputs, dataset file and internet connection.")


def retrain_model():
    try:
        status_var.set("Training Random Forest and evaluating a held-out test set…")
        root.update_idletasks()
        _, metrics = train_model()
        status_var.set(
            f"Training complete: {metrics['dataset_rows']:,} rows, "
            f"{metrics['number_of_crops']} crop classes, test accuracy {metrics['accuracy']:.1%}."
        )
        messagebox.showinfo("Training complete", "Model training and evaluation are complete.")
    except Exception as exc:
        messagebox.showerror("Training failed", str(exc))
        status_var.set("Training failed. Check the dataset and internet connection.")


def clear_form():
    for variable in input_vars.values():
        variable.set("")
    result_text.config(text="Enter the values and click Recommend Crop.")
    status_var.set("Form cleared.")

buttons = ttk.Frame(main)
buttons.pack(pady=(2, 0))
ttk.Button(buttons, text="Recommend Crop", command=recommend_crop).grid(row=0, column=0, padx=5)
ttk.Button(buttons, text="Train / Retrain Model", command=retrain_model).grid(row=0, column=1, padx=5)
ttk.Button(buttons, text="Clear", command=clear_form).grid(row=0, column=2, padx=5)

ttk.Label(
    main,
    text="Educational project. Predictions reflect the training dataset, not personalized agricultural advice.",
    style="Subtitle.TLabel", wraplength=650, justify="center"
).pack(pady=(10, 0))

root.mainloop()

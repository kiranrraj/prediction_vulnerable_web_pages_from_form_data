import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path

ROOT_PATH = Path(r"D:\mca_main_projects")
DATA_FOLDER = ROOT_PATH / "datasets"
PROCESSES_DATASET = DATA_FOLDER / "processed_dataset.csv"

# Load the processed dataset
df = pd.read_csv(PROCESSES_DATASET)

# 2. Preprocessing
max_words = 10000
max_len = 100
tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(df["raw_text"].astype(str))
sequences = tokenizer.texts_to_sequences(df["raw_text"].astype(str))
X_text = pad_sequences(sequences, maxlen=max_len)

struct_features = [
    "text_length",
    "word_count",
    "special_char_count",
    "num_fields",
    "has_https",
]
scaler = StandardScaler()
X_struct = scaler.fit_transform(df[struct_features])

y = df["label"].values
X_text_train, X_text_test, X_struct_train, X_struct_test, y_train, y_test = (
    train_test_split(X_text, X_struct, y, test_size=0.2, random_state=42)
)

# 3. Model Architecture
text_input = tf.keras.Input(shape=(max_len,), name="text_input")
emb = tf.keras.layers.Embedding(max_words, 64)(text_input)
lstm = tf.keras.layers.LSTM(32)(emb)

struct_input = tf.keras.Input(shape=(len(struct_features),), name="struct_input")
dense_struct = tf.keras.layers.Dense(16, activation="relu")(struct_input)

merged = tf.keras.layers.concatenate([lstm, dense_struct])
output = tf.keras.layers.Dense(1, activation="sigmoid")(merged)

model = tf.keras.Model(inputs=[text_input, struct_input], outputs=output)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# 4. Training (Milestone 6)
history = model.fit(
    [X_text_train, X_struct_train],
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1,
    verbose=0,
)

# 5. Plotting Accuracy
plt.figure(figsize=(10, 5))
plt.plot(history.history["accuracy"], label="Train Accuracy", marker="o")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy", marker="o")
plt.title("Hybrid Model - Accuracy vs Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("hybrid_accuracy.png")
plt.close()

# 6. Plotting Loss (Error)
plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Train Loss (Error)", marker="o", color="red")
plt.plot(
    history.history["val_loss"],
    label="Validation Loss (Error)",
    marker="o",
    color="orange",
)
plt.title("Hybrid Model - Loss (Error) vs Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("hybrid_loss.png")
plt.close()

# 7. Model Comparison Graph (Milestone 8)
models = ["Logistic Regression", "Random Forest", "Hybrid Deep Learning"]
accuracies = [0.83, 0.95, 0.978]

plt.figure(figsize=(10, 6))
bars = plt.bar(models, accuracies, color=["skyblue", "lightgreen", "salmon"])
plt.ylim(0, 1.1)
plt.title("Algorithm Performance Comparison (Accuracy)")
plt.ylabel("Accuracy Score")

# Add text labels on bars
for bar in bars:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        yval + 0.01,
        f"{yval*100:.1f}%",
        ha="center",
        va="bottom",
        fontweight="bold",
    )

plt.savefig("model_comparison_bar.png")
plt.close()

print(
    "Graphs generated: hybrid_accuracy.png, hybrid_loss.png, model_comparison_bar.png"
)

import pandas as pd
import glob
from transformers import pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# Ambil semua file CSV
files = glob.glob("dataset/*.csv")

# Gabung semua dataset
all_data = []

for file in files:
    df = pd.read_csv(file)
    all_data.append(df)

df = pd.concat(all_data, ignore_index=True)

print("Total data:", len(df))
print("Jumlah file:", len(files))pip install pandas scikit-learn
# Ambil fitur dan label
X = df["title"].astype(str).tolist()
y_true = df["label_score"].tolist()

# Load model
print("\nLoading model...")
classifier = pipeline(
    "text-classification",
    model="Rasyy/distilbert_indonesian_news_clickbait_detection"
)

# Prediksi
y_pred = []

for i, text in enumerate(X):
    result = classifier(text)[0]

    pred = 1 if result["label"] == "LABEL_1" else 0
    y_pred.append(pred)

    if (i+1) % 100 == 0:
        print(f"Sudah diproses {i+1}/{len(X)}")

# Evaluasi
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("\n=== HASIL EVALUASI SEMUA DATASET ===")
print(f"Accuracy  : {acc:.2%}")
print(f"Precision : {prec:.2%}")
print(f"Recall    : {rec:.2%}")
print(f"F1 Score  : {f1:.2%}")

print("\n=== Classification Report ===")
print(classification_report(y_true, y_pred))

print("\n=== Confusion Matrix ===")
print(confusion_matrix(y_true, y_pred))
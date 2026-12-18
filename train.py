
import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

print("Loading customer support dataset...")

DATA_PATH = (
    Path("Bitext-customer-support-llm-chatbot-training-dataset")
    / "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["instruction", "response"])
df["instruction"] = df["instruction"].astype(str)
df["response"] = df["response"].astype(str)

print("Total records:", len(df))

print("Preparing TF-IDF model...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=50000
)

question_vectors = vectorizer.fit_transform(df["instruction"])

print("Saving model files...")

joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(question_vectors, "question_vectors.pkl")
df.to_pickle("customer_support_data.pkl")

print("================================")
print("MODEL PREPARATION COMPLETED!")
print("Total records:", len(df))
print("================================")

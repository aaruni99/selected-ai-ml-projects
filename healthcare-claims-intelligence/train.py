import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

rows = [
("Physician consultation and outpatient clinic visit","outpatient"),
("Follow-up appointment with specialist","outpatient"),
("Emergency room treatment after accident","emergency"),
("Ambulance transport and urgent stabilization","emergency"),
("Hospital admission for surgical procedure","inpatient"),
("Overnight hospital room and board charges","inpatient"),
("Prescription medicine reimbursement","pharmacy"),
("Retail pharmacy prescription receipt","pharmacy"),
("Blood test and pathology laboratory service","diagnostics"),
("MRI scan and radiology imaging","diagnostics"),
("X-ray imaging procedure","diagnostics"),
("Specialist outpatient evaluation","outpatient"),
("Emergency department trauma care","emergency"),
("Inpatient discharge summary","inpatient"),
("Medication dispensing fee","pharmacy"),
]
df = pd.DataFrame(rows, columns=["text","category"])
Xtr, Xte, ytr, yte = train_test_split(df.text, df.category,
    test_size=0.33, stratify=df.category, random_state=7)
model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
model.fit(Xtr, ytr)
print(classification_report(yte, model.predict(Xte), zero_division=0))
examples = ["Hospital admission for overnight surgery",
            "Prescription medicine receipt", "Unclear service with missing details"]
for text, probs in zip(examples, model.predict_proba(examples)):
    i = probs.argmax()
    label = model.classes_[i] if probs[i] >= 0.55 else "REVIEW"
    print(f"{text} => {label} (confidence={probs[i]:.3f})")

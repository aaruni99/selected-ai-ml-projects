from transformers import pipeline

labels = ["outpatient", "emergency", "inpatient", "pharmacy", "diagnostics"]
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
for claim in ["Patient admitted for two nights.", "Reimbursement for prescribed antibiotics.",
              "MRI scan requested by a specialist."]:
    result = classifier(claim, candidate_labels=labels)
    print("\n", claim)
    print(list(zip(result["labels"], [round(x, 3) for x in result["scores"]])))

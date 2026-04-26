from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

emails = [
    "Win money now",
    "Free lottery offer",
    "Claim your prize",
    "Congratulations you won cash",
    "Hello, how are you",
    "Meeting scheduled tomorrow",
    "Please submit your assignment",
    "Can we discuss the project"
]

labels = [
    "Spam",
    "Spam",
    "Spam",
    "Spam",
    "Not Spam",
    "Not Spam",
    "Not Spam",
    "Not Spam"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

predictions = model.predict(X)

print("Experiment 6: Spam Email Detection")
print("----------------------------------")
print("Accuracy:", accuracy_score(labels, predictions))
print("\nClassification Report:\n", classification_report(labels, predictions))

new_email = ["Win free cash prize now"]
new_email_vector = vectorizer.transform(new_email)

prediction = model.predict(new_email_vector)

print("\nNew Email:", new_email[0])
print("Prediction:", prediction[0])
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

reviews = [
    "I love this movie",
    "This product is amazing",
    "The experience was very good",
    "I am happy with the service",
    "This is the worst product",
    "I hate this movie",
    "The service was bad",
    "Very poor experience"
]

labels = [
    "Positive",
    "Positive",
    "Positive",
    "Positive",
    "Negative",
    "Negative",
    "Negative",
    "Negative"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(reviews)

model = MultinomialNB()
model.fit(X, labels)

predictions = model.predict(X)

print("Experiment 5: Sentiment Analysis")
print("--------------------------------")
print("Accuracy:", accuracy_score(labels, predictions))
print("\nClassification Report:\n", classification_report(labels, predictions))

new_review = ["I love the service"]
new_review_vector = vectorizer.transform(new_review)

prediction = model.predict(new_review_vector)

print("\nNew Review:", new_review[0])
print("Predicted Sentiment:", prediction[0])
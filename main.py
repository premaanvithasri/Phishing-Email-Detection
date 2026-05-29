import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Read dataset
data = pd.read_csv("dataset.csv")

# Remove empty values
data['Email Text'] = data['Email Text'].fillna('')

# Input and Output
X = data['Email Text']
y = data['Email Type']

# Convert labels into numbers
y = y.map({
    'Safe Email': 0,
    'Phishing Email': 1
})

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert text into numbers
tfidf = TfidfVectorizer()

x_train = tfidf.fit_transform(x_train)

# Train model
model = LogisticRegression()

model.fit(x_train, y_train)

# User input
email = input("Enter Email: ")

# Convert input
email_data = tfidf.transform([email])

# Predict
result = model.predict(email_data)

# Output
if result[0] == 1:
    print("Phishing Email")
else:
    print("Safe Email")
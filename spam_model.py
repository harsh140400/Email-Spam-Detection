import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string
import joblib
import os
import warnings
import re

warnings.filterwarnings('ignore')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class SpamDetectorModel:
    def __init__(self, model_path='models'):
        self.model_path = model_path
        self.model = None
        self.vectorizer = None
        self.stop_words = set(stopwords.words('english'))
        if not os.path.exists(model_path):
            os.makedirs(model_path)

    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\d+', '', text)
        tokens = word_tokenize(text)
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        return ' '.join(tokens)

    def create_sample_dataset(self):
        spam_emails = [
            "Click here to win FREE MONEY NOW! Limited time offer!!!",
            "Congratulations! You've won a FREE iPhone! Claim your prize today!",
            "Get rich quick! Invest in our amazing opportunity. 100% guaranteed returns!",
            "URGENT: Your account has been compromised. Click here to verify.",
            "Buy cheap medications online. No prescription needed. Act fast!",
            "You have inherited $5,000,000 from a wealthy relative. Contact us immediately.",
            "FREE VIAGRA PILLS! Order now and get 50% OFF! Discreet delivery!",
            "Amazing weight loss pills! Lose 30 pounds in 30 days GUARANTEED!",
            "Work from home and earn $5000 per week! Easy money! No experience needed!",
            "Hot singles in your area want to meet you NOW! Click here!",
            "FLASH SALE! 90% OFF everything! Today only! LIMITED STOCK!",
            "Your package delivery failed. Click here to reschedule. URGENT!",
            "Casino Royale! Play now and WIN BIG! Free bonus chips!",
            "Refinance your mortgage TODAY and save thousands! Apply now!",
            "Meet beautiful women online. Join our dating site FREE!",
            "SPAM: Get followers and likes for your Instagram account!",
            "Business opportunity! Be your own boss and earn $$$$!",
            "Your credit score is low. Improve it NOW with our service!",
            "ALERT: Suspicious activity detected. Verify your account immediately!",
            "Buy real estate with NO MONEY DOWN! Start today!"
        ]

        ham_emails = [
            "Hi John, can you review the quarterly report? It's due tomorrow.",
            "Team meeting scheduled for 3 PM in the conference room.",
            "Your Amazon order has been delivered. Thank you for shopping!",
            "Weekly project status: All tasks on track for completion.",
            "Reminder: Project deadline is next Friday. Please submit updates.",
            "Meeting notes from today's standup are attached.",
            "Can you send me the presentation slides from the conference?",
            "Welcome to our company! Here's your onboarding documentation.",
            "Project approval: Your proposal has been accepted. Great work!",
            "Follow-up: Did you get a chance to review the document?",
            "Team lunch tomorrow at 12:30 PM. Let me know if you can attend.",
            "Performance review scheduled for next month. See calendar invite.",
            "Budget approval for Q4 has been finalized. Attached is the breakdown.",
            "Your training certification is now available. Download here.",
            "Client feedback on the project deliverables was very positive.",
            "Please update the project timeline in the shared spreadsheet.",
            "New company policy effective next month. Read attached document.",
            "Coffee chat scheduled for Friday? Looking forward to catching up.",
            "Congratulations on your promotion! Well deserved!",
            "Invoice #12345 is due by end of month. Payment details attached."
        ]

        data = []
        for email in spam_emails:
            data.append({'email': email, 'label': 1})
        for email in ham_emails:
            data.append({'email': email, 'label': 0})

        return pd.DataFrame(data)

    def train(self, save_model=True):
        print("Creating sample dataset...")
        df = self.create_sample_dataset()

        print("Preprocessing emails...")
        df['processed_email'] = df['email'].apply(self.preprocess_text)

        X = df['processed_email']
        y = df['label']

        print("Splitting dataset...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        print("Vectorizing text using TF-IDF...")
        self.vectorizer = TfidfVectorizer(max_features=1000, min_df=1, max_df=0.8)
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        print("Training Naive Bayes model...")
        self.model = MultinomialNB(alpha=1.0)
        self.model.fit(X_train_vec, y_train)

        y_pred = self.model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)

        print("\n" + "="*50)
        print("MODEL TRAINING COMPLETE")
        print("="*50)
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
        print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=['HAM', 'SPAM'])}")

        if save_model:
            self.save_model()

        return accuracy

    def save_model(self):
        try:
            joblib.dump(self.model, os.path.join(self.model_path, 'spam_classifier_model.pkl'))
            joblib.dump(self.vectorizer, os.path.join(self.model_path, 'tfidf_vectorizer.pkl'))
            print(f"\nModel saved to {self.model_path}/")
        except Exception as e:
            print(f"Error saving model: {e}")

    def load_model(self):
        try:
            self.model = joblib.load(os.path.join(self.model_path, 'spam_classifier_model.pkl'))
            self.vectorizer = joblib.load(os.path.join(self.model_path, 'tfidf_vectorizer.pkl'))
            print("Model loaded successfully!")
            return True
        except FileNotFoundError:
            print("Model files not found. Please train the model first.")
            return False

    def predict(self, email_text):
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not loaded. Please train or load the model first.")

        processed_email = self.preprocess_text(email_text)
        email_vec = self.vectorizer.transform([processed_email])
        prediction = self.model.predict(email_vec)[0]
        confidence = self.model.predict_proba(email_vec)[0]

        return {
            'prediction': 'SPAM' if prediction == 1 else 'HAM',
            'confidence': max(confidence) * 100,
            'spam_probability': confidence[1] * 100,
            'ham_probability': confidence[0] * 100
        }

if __name__ == '__main__':
    spam_detector = SpamDetectorModel()
    accuracy = spam_detector.train()
    print("\n" + "="*50)
    print("TESTING MODEL")
    print("="*50)
    test_emails = ["Click here to win FREE MONEY NOW!!!", "Hi, can you review the report? Thanks!"]
    for email in test_emails:
        result = spam_detector.predict(email)
        print(f"\nEmail: {email}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2f}%")

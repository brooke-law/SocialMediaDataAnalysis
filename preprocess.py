import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import subprocess
import sys

def install_package(package_name):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])

# Install the contractions package
install_package("contractions")

import contractions

data = pd.read_csv('chat_data.csv')
print("Columns in the dataset:", data.columns)


'''
Name: clean_text
Purpose: Cleans inputted text from URLs, punctuation, numbers, converts it to lowercase, and removes extra whitespace
Input: Text
'''

def clean_text(text):
    #text = re.sub(r"http\S+", "", text) 
    text = re.sub(r"[^a-zA-Z\s]", "", text) 
    text = text.lower() 
    text = re.sub(r'\s+', ' ', text).strip() 
    return text

'''
Name: preprocess_text
Purpose: Expands contractions, lemmatizes words, returns a processed chat
Input: Text
'''

def preprocess_text(text):
    if isinstance(text, float):
        text = "" 
    text = contractions.fix(text)  
    text = clean_text(text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

# Replace NaN values in 'message' column with an empty string
data['message'] = data['message'].fillna('')
print("Step 1 Work")

processed_texts = []
for index, row in data.iterrows():
    processed_text = preprocess_text(row['message'])
    processed_texts.append(processed_text)
    print(f"Processed chat {index + 1}/{len(data)}: {processed_text}")

data['cleaned_text'] = processed_texts
print("Step 2 Work")

tfidf_vectorizer = TfidfVectorizer(max_features=500)  # Reduce the number of features
X_tfidf = tfidf_vectorizer.fit_transform(data['cleaned_text'])
print("Step 3 Work")

# Save preprocessed data
data.to_csv('processed_twitch_chats.csv', index=False)
print("Preprocessing completed and data saved.")

import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import subprocess
import sys
from nltk.sentiment import SentimentIntensityAnalyzer
import numpy as np

def install_package(package_name):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])

# Install necessary packages
print("Installing required packages...")
install_package("contractions")
install_package("nltk")
import contractions

print("Reading data from CSV file...")
data = pd.read_csv('chat_data.csv')
print("Columns in the dataset:", data.columns)

def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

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
print("Replacing NaN values in 'message' column...")
data['message'] = data['message'].fillna('')
print("Step 1 complete: NaN values replaced")

processed_texts = []
print("Processing text data...")
for index, row in data.iterrows():
    processed_text = preprocess_text(row['message'])
    processed_texts.append(processed_text)
    if (index + 1) % 1000 == 0:
        print(f"Processed chat {index + 1}/{len(data)}")

data['cleaned_text'] = processed_texts
print("Step 2 complete: Text data processed")

# TF-IDF Vectorizer
print("Applying TF-IDF Vectorizer...")
tfidf_vectorizer = TfidfVectorizer(max_features=50000)  # Adjust the number of features if needed
X_tfidf = tfidf_vectorizer.fit_transform(data['cleaned_text'])
print("TF-IDF Vectorizer applied")

# Convert TF-IDF matrix to DataFrame
print("Converting TF-IDF matrix to DataFrame...")
tfidf_df = pd.DataFrame(X_tfidf.toarray(), columns=tfidf_vectorizer.get_feature_names_out())
print("TF-IDF matrix converted to DataFrame")

# Lexical Diversity
print("Calculating lexical diversity...")
data['lexical_diversity'] = data['cleaned_text'].apply(lambda x: len(set(word_tokenize(x))) / len(word_tokenize(x)) if len(word_tokenize(x)) > 0 else 0)
print("Lexical diversity calculated")

# Sentiment Analysis
print("Performing sentiment analysis...")
sia = SentimentIntensityAnalyzer()
data['sentiment'] = data['cleaned_text'].apply(lambda x: sia.polarity_scores(x)['compound'])
print("Sentiment analysis complete")

# Message Length
print("Calculating message length...")
data['message_length'] = data['cleaned_text'].apply(len)
print("Message length calculated")

# Repeated Messages
print("Calculating repeated messages...")
data['repeated_messages'] = data.groupby('username')['cleaned_text'].transform(lambda x: x.duplicated().sum())
print("Repeated messages calculated")

# Username Characteristics
print("Analyzing username characteristics...")
data['username_length'] = data['username'].apply(len)
data['username_has_numbers'] = data['username'].apply(lambda x: int(bool(re.search(r'\d', x))))
print("Username characteristics analyzed")

# Check if 'dt' column exists
if 'dt' in data.columns:
    print("Analyzing time-related features...")
    data['dt'] = pd.to_datetime(data['dt'])
    data.sort_values(by=['username', 'dt'], inplace=True)
    data['time_diff'] = data.groupby('username')['dt'].diff().dt.total_seconds().fillna(0)
    data['message_frequency'] = data.groupby('username')['message'].transform('count')

    # Active Hours
    data['hour'] = data['dt'].dt.hour
    print("Time-related features analyzed")

# Combine TF-IDF features with additional features
print("Combining TF-IDF features with additional features...")

# Print the shapes of the DataFrames to be concatenated
print(f"TF-IDF DataFrame shape: {tfidf_df.shape}")
additional_features = data[['lexical_diversity', 'sentiment', 'message_length', 'repeated_messages',
                            'username_length', 'username_has_numbers', 'time_diff', 'message_frequency', 'hour']]
print(f"Additional features DataFrame shape: {additional_features.shape}")

# Ensure DataFrames are aligned
tfidf_df.index = data.index
additional_features.index = data.index

# Your existing code up to the concatenation step...

# Define a function to concatenate features in batches
def concatenate_in_batches(features_list, batch_size):
    combined_chunks = []
    for i in range(0, len(features_list), batch_size):
        batch = pd.concat(features_list[i:i+batch_size], axis=0)
        combined_chunks.append(batch)
    return pd.concat(combined_chunks, axis=0)

# Your existing code up to the concatenation step...

# Your existing code up to the concatenation step...

# Define the batch size for concatenation
batch_size = 1000  # Adjust the batch size as needed

# List of features to be concatenated
features_to_concatenate = [tfidf_df, additional_features]

# Iterate over each feature and attempt concatenation
for i, feature in enumerate(features_to_concatenate):
    print(f"Attempting concatenation without feature {i + 1}/{len(features_to_concatenate)}...")
    
    # Remove the current feature from the list
    reduced_features = features_to_concatenate[:i] + features_to_concatenate[i+1:]
    
    # Concatenate remaining features
    combined_features = concatenate_in_batches(reduced_features, batch_size)
    
    # Check if concatenation succeeds
    if combined_features is not None:
        print(f"Concatenation successful without feature {i + 1}/{len(features_to_concatenate)}")
        print(f"Combined features shape: {combined_features.shape}")
        # Save the feature-rich dataset
        print("Saving the feature-rich dataset...")
        combined_features.to_csv(f'processed_twitch_chats_without_feature_{i+1}.csv', index=False)
        print("Feature extraction completed and data saved.")
    else:
        print(f"Failed to concatenate without feature {i + 1}/{len(features_to_concatenate)}")

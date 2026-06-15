import os
import re
import pickle
import json
import urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "dataset.csv")
DATASET_URL = "https://raw.githubusercontent.com/abbylmm/fake_job_posting/main/data/fake_job_postings.csv"
MODEL_PATH = "model.pkl"
STATS_PATH = os.path.join("static", "data", "stats.json")

def download_dataset():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory: {DATA_DIR}")
        
    if not os.path.exists(DATA_PATH):
        print(f"Downloading dataset from {DATASET_URL}...")
        try:
            # Add headers to avoid potential blockings
            req = urllib.request.Request(
                DATASET_URL, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req) as response, open(DATA_PATH, 'wb') as out_file:
                # Copy file in chunks to show progress
                chunk_size = 1024 * 1024  # 1 MB
                downloaded = 0
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    downloaded += len(chunk)
                    print(f"Downloaded {downloaded / (1024 * 1024):.2f} MB...", end='\r')
            print("\nDataset downloaded successfully!")
        except Exception as e:
            print(f"\nError downloading dataset: {e}")
            print("Please ensure internet connection is active.")
            raise e
    else:
        print("Dataset already exists locally.")

def clean_html(text):
    if not isinstance(text, str):
        return ""
    # Remove basic HTML tags
    clean = re.compile('<.*?>')
    text = re.sub(clean, '', text)
    # Replace common HTML character codes
    text = text.replace('&nbsp;', ' ').replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
    # Normalize whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_data(df):
    print("Preprocessing data...")
    # Fill nulls in categorical and text columns
    text_cols = ['title', 'location', 'department', 'company_profile', 'description', 
                 'requirements', 'benefits', 'employment_type', 'required_experience', 
                 'required_education', 'industry', 'function']
    
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str)
        
    # Clean HTML out of texts
    for col in ['company_profile', 'description', 'requirements', 'benefits']:
        df[col] = df[col].apply(clean_html)
        
    # Fill nulls in numeric columns
    numeric_cols = ['telecommuting', 'has_company_logo', 'has_questions']
    for col in numeric_cols:
        df[col] = df[col].fillna(0).astype(int)
        
    # Combine text fields into a single column
    df['text'] = (
        df['title'] + " " + 
        df['location'] + " " + 
        df['department'] + " " + 
        df['company_profile'] + " " + 
        df['description'] + " " + 
        df['requirements'] + " " + 
        df['benefits'] + " " + 
        df['employment_type'] + " " + 
        df['required_experience'] + " " + 
        df['required_education'] + " " + 
        df['industry'] + " " + 
        df['function']
    )
    
    # Fill targets and convert
    df['fraudulent'] = df['fraudulent'].fillna(0).astype(int)
    
    return df

def generate_and_save_stats(df, pipeline, feature_names):
    print("Generating analytics statistics for frontend dashboard...")
    
    # 1. Real vs Fake distribution
    total = len(df)
    fake_count = int(df['fraudulent'].sum())
    real_count = total - fake_count
    
    # 2. Company logo correlation
    # We want % of real jobs that have logo vs % of fake jobs that have logo
    real_jobs = df[df['fraudulent'] == 0]
    fake_jobs = df[df['fraudulent'] == 1]
    
    real_with_logo = int(real_jobs['has_company_logo'].sum())
    real_no_logo = len(real_jobs) - real_with_logo
    
    fake_with_logo = int(fake_jobs['has_company_logo'].sum())
    fake_no_logo = len(fake_jobs) - fake_with_logo
    
    # 3. Telecommuting correlation
    real_telecommute = int(real_jobs['telecommuting'].sum())
    fake_telecommute = int(fake_jobs['telecommuting'].sum())
    
    # 4. Questions correlation
    real_has_questions = int(real_jobs['has_questions'].sum())
    fake_has_questions = int(fake_jobs['has_questions'].sum())
    
    # 5. Extract top predictive words for fake job listings
    # Retrieve Logistic Regression coefficients
    classifier = pipeline.named_steps['classifier']
    coef = classifier.coef_[0]
    
    # Map coefficients to feature names
    feature_coefficients = list(zip(feature_names, coef))
    
    # Sort by coefficient values
    # Higher positive coefficient means stronger predictor of fraud (1)
    # Highly negative coefficient means stronger predictor of real job (0)
    sorted_features = sorted(feature_coefficients, key=lambda x: x[1], reverse=True)
    
    # Extract top 15 words predicting fake and top 15 predicting real
    top_fake_words = [{"word": item[0], "score": float(item[1])} for item in sorted_features[:20] if not item[0].startswith('meta_')]
    top_real_words = [{"word": item[0], "score": float(item[1])} for item in sorted_features[-20:] if not item[0].startswith('meta_')]
    
    # Top industries for fake job postings (where count > 5)
    fake_industries = fake_jobs['industry'].value_counts()
    if "" in fake_industries:
        fake_industries = fake_industries.drop("")
    top_fake_industries = [{"industry": ind, "count": int(count)} for ind, count in fake_industries.head(8).items()]
    
    stats = {
        "summary": {
            "total_records": total,
            "real_count": real_count,
            "fake_count": fake_count,
            "fake_percentage": round((fake_count / total) * 100, 2)
        },
        "logo_stats": {
            "real_with_logo_pct": round((real_with_logo / len(real_jobs)) * 100, 2),
            "fake_with_logo_pct": round((fake_with_logo / len(fake_jobs)) * 100, 2)
        },
        "telecommute_stats": {
            "real_telecommute_pct": round((real_telecommute / len(real_jobs)) * 100, 2),
            "fake_telecommute_pct": round((fake_telecommute / len(fake_jobs)) * 100, 2)
        },
        "questions_stats": {
            "real_questions_pct": round((real_has_questions / len(real_jobs)) * 100, 2),
            "fake_questions_pct": round((fake_has_questions / len(fake_jobs)) * 100, 2)
        },
        "top_fake_words": top_fake_words,
        "top_real_words": top_real_words,
        "top_fake_industries": top_fake_industries
    }
    
    # Create static/data directory if it doesn't exist
    os.makedirs(os.path.dirname(STATS_PATH), exist_ok=True)
    with open(STATS_PATH, 'w') as f:
        json.dump(stats, f, indent=4)
    print(f"Dashboard stats saved to {STATS_PATH}")

def main():
    # 1. Download data
    download_dataset()
    
    # 2. Load dataset
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
    
    # 3. Preprocess
    df = preprocess_data(df)
    
    # 4. Split data
    X = df[['text', 'telecommuting', 'has_company_logo', 'has_questions']]
    y = df['fraudulent']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set size: {X_train.shape[0]}, Testing set size: {X_test.shape[0]}")
    
    # 5. Define ML Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', TfidfVectorizer(
                max_features=8000, 
                stop_words='english', 
                ngram_range=(1, 2),
                sublinear_tf=True
            ), 'text'),
            ('meta', 'passthrough', ['telecommuting', 'has_company_logo', 'has_questions'])
        ]
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            max_iter=1000, 
            class_weight='balanced', 
            C=1.0, 
            random_state=42
        ))
    ])
    
    # 6. Train pipeline
    print("Training model (TF-IDF + Logistic Regression with Class Balancing)...")
    pipeline.fit(X_train, y_train)
    print("Model training complete!")
    
    # 7. Evaluate
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 8. Extract feature names for coefficients
    vectorizer = pipeline.named_steps['preprocessor'].named_transformers_['text']
    vocab = vectorizer.get_feature_names_out()
    meta_features = ['meta_telecommuting', 'meta_has_company_logo', 'meta_has_questions']
    feature_names = list(vocab) + meta_features
    
    # Generate stats for frontend dashboard
    generate_and_save_stats(df, pipeline, feature_names)
    
    # 9. Save model pipeline
    print(f"Saving model to {MODEL_PATH}...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(pipeline, f)
    print("Model saved successfully!")

if __name__ == "__main__":
    main()

import os
import pickle
import json
import re
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__, static_folder='static', static_url_path='')

MODEL_PATH = "model.pkl"
USERS_FILE = "users.json"
STATS_PATH = os.path.join("static", "data", "stats.json")

# Global variables
model = None
suspicious_words_list = []

# Load model pipeline
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            print("Successfully loaded trained classification model.")
        except Exception as e:
            print(f"Error loading model: {e}")
    else:
        print("Model file not found. Please run train.py first.")

# Load suspicious words list from stats.json
def load_suspicious_words():
    global suspicious_words_list
    if os.path.exists(STATS_PATH):
        try:
            with open(STATS_PATH, 'r') as f:
                stats = json.load(f)
                suspicious_words_list = [item['word'] for item in stats.get('top_fake_words', [])]
            print(f"Loaded {len(suspicious_words_list)} predictive suspicious words.")
        except Exception as e:
            print(f"Error loading stats.json: {e}")
            # Fallback words
            suspicious_words_list = ["wire transfer", "bank account", "postage", "earn money", "investment", "work from home", "fee", "package handler"]
    else:
        # Default fallback words
        suspicious_words_list = ["wire transfer", "bank account", "postage", "earn money", "investment", "work from home", "fee", "package handler"]

# Load users database
def load_users():
    if not os.path.exists(USERS_FILE):
        default_users = {
            "admin": {"password": "password123", "name": "System Administrator"},
            "user": {"password": "secure123", "name": "Demo User"}
        }
        with open(USERS_FILE, 'w') as f:
            json.dump(default_users, f, indent=4)
        return default_users
    
    with open(USERS_FILE, 'r') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}

# Save users database
def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=4)

# Basic HTML tag cleaner
def clean_text(text):
    if not text:
        return ""
    clean = re.compile('<.*?>')
    text = re.sub(clean, '', str(text))
    return re.sub(r'\s+', ' ', text).strip()

# Initialize model and suspicious words list
load_model()
load_suspicious_words()

# --- ROUTES ---

@app.route('/')
def serve_index():
    return send_from_directory('static', 'index.html')

# Authentication APIs
@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json() or {}
    username = data.get('username', '').strip()
    password = data.get('password', '')
    
    if not username or not password:
        return jsonify({"success": False, "message": "Username and password are required."}), 400
        
    users = load_users()
    if username in users and users[username]['password'] == password:
        return jsonify({
            "success": True,
            "message": "Login successful!",
            "user": {
                "username": username,
                "name": users[username]['name']
            }
        })
    
    return jsonify({"success": False, "message": "Invalid username or password."}), 401

@app.route('/api/register', methods=['POST'])
def api_register():
    data = request.get_json() or {}
    username = data.get('username', '').strip()
    password = data.get('password', '')
    name = data.get('name', '').strip()
    
    if not username or not password or not name:
        return jsonify({"success": False, "message": "All fields are required."}), 400
        
    users = load_users()
    if username in users:
        return jsonify({"success": False, "message": "Username already exists."}), 400
        
    users[username] = {
        "password": password,
        "name": name
    }
    save_users(users)
    return jsonify({"success": True, "message": "Registration successful! You can now log in."})

# Prediction API
@app.route('/api/predict', methods=['POST'])
def api_predict():
    global model
    if model is None:
        # Try reloading the model if it wasn't loaded
        load_model()
        if model is None:
            return jsonify({"success": False, "message": "Machine learning model is currently offline. Please train it first."}), 503
            
    data = request.get_json() or {}
    
    # Extract inputs and fill defaults
    title = clean_text(data.get('title', ''))
    location = clean_text(data.get('location', ''))
    department = clean_text(data.get('department', ''))
    company_profile = clean_text(data.get('company_profile', ''))
    description = clean_text(data.get('description', ''))
    requirements = clean_text(data.get('requirements', ''))
    benefits = clean_text(data.get('benefits', ''))
    employment_type = clean_text(data.get('employment_type', ''))
    required_experience = clean_text(data.get('required_experience', ''))
    required_education = clean_text(data.get('required_education', ''))
    industry = clean_text(data.get('industry', ''))
    function = clean_text(data.get('function', ''))
    
    telecommuting = int(data.get('telecommuting', 0))
    has_company_logo = int(data.get('has_company_logo', 0))
    has_questions = int(data.get('has_questions', 0))
    
    # Check if we have enough text to make a prediction
    combined_len = len(title) + len(description) + len(requirements) + len(company_profile)
    if combined_len < 15:
        return jsonify({
            "success": False, 
            "message": "Please provide more job details (e.g. job description, title, etc.) for analysis."
        }), 400
        
    # Build the single text representation
    text_content = (
        f"{title} {location} {department} {company_profile} {description} "
        f"{requirements} {benefits} {employment_type} {required_experience} "
        f"{required_education} {industry} {function}"
    )
    
    # Create DataFrame for model input
    input_df = pd.DataFrame([{
        'text': text_content,
        'telecommuting': telecommuting,
        'has_company_logo': has_company_logo,
        'has_questions': has_questions
    }])
    
    try:
        # Run classification
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        risk_probability = float(probabilities[1])
        
        # Analyze suspicious keywords
        detected_suspicious_words = []
        lower_text = text_content.lower()
        
        # Refresh suspicious words from stats if available
        if not suspicious_words_list:
            load_suspicious_words()
            
        for word in suspicious_words_list:
            # Word boundary matching
            pattern = r'\b' + re.escape(word.lower()) + r'\b'
            if re.search(pattern, lower_text):
                detected_suspicious_words.append(word)
                
        # Risk factors list
        risk_factors = []
        if has_company_logo == 0:
            risk_factors.append("No official company logo provided (highly correlated with fraudulent posts).")
        if not company_profile or len(company_profile) < 20:
            risk_factors.append("Missing or extremely short company profile.")
        if has_questions == 0:
            risk_factors.append("No screening questions included in the application.")
        if any(w in detected_suspicious_words for w in ["wire transfer", "bank account", "fee", "payment", "western union"]):
            risk_factors.append("Suspicious financial keywords detected (e.g. wire transfer, fees, bank accounts).")
            
        return jsonify({
            "success": True,
            "prediction": prediction, # 1 for Fake, 0 for Real
            "risk_percentage": round(risk_probability * 100, 2),
            "detected_keywords": list(set(detected_suspicious_words))[:8],
            "risk_factors": risk_factors
        })
        
    except Exception as e:
        return jsonify({"success": False, "message": f"Error running prediction model: {str(e)}"}), 500

# Chatbot API
@app.route('/api/chat', methods=['POST'])
def api_chat():
    data = request.get_json() or {}
    message = data.get('message', '').strip().lower()
    
    if not message:
        return jsonify({"success": False, "message": "Message content is empty."}), 400
        
    response_text = ""
    
    # Simple rule-based/keyword-matching NLP intent detector
    if any(greet in message for greet in ["hello", "hi", "hey", "greetings", "good morning", "good afternoon"]):
        response_text = (
            "Hello! I am your Job Safety AI assistant. 🛡️\n\n"
            "My goal is to help you spot fraudulent job postings and navigate your job hunt safely. "
            "How can I help you today? You can ask me things like:\n"
            "- *How do I identify a fake job post?*\n"
            "- *What are common job scams?*\n"
            "- *What should I do if I get scammed?*\n"
            "- *How does the ML detection model work?*"
        )
    elif "how to identify" in message or "how to spot" in message or "red flag" in message or "clue" in message or "signs" in message or "suspicious" in message:
        response_text = (
            "### 🚩 Key Red Flags of Fake Job Postings\n\n"
            "To identify fraudulent job offers, look out for these indicators:\n\n"
            "1. **No Company Logo or Profile**: Over **90% of fake jobs** in our dataset do not provide a company logo or description.\n"
            "2. **Suspicious Email Domains**: Legit companies write from their own domain (`recruitment@google.com`), not free accounts like `@gmail.com` or `@outlook.com`.\n"
            "3. **Upfront Payment Requests**: If they ask you to pay for training, software, background checks, or 'starter kits', it's a **100% scam**.\n"
            "4. **Vague Job Details**: Requirements that are extremely broad (e.g., 'Must be 18+ and have internet connection') and high pay for simple work.\n"
            "5. **Overly Fast Hiring**: Offers sent without an interview or immediately after a short text chat (e.g., via Telegram or WhatsApp)."
        )
    elif "scam" in message or "common types" in message or "examples of scams" in message:
        response_text = (
            "### 📁 Common Types of Job Scams\n\n"
            "Here are the most frequent scams targeting job seekers today:\n\n"
            "*   **The Check Cashing / Wire Transfer Scam**: They send you a fake check to buy 'home office equipment'. They ask you to wire back the leftover funds. The check eventually bounces, and you owe the bank the wired money.\n"
            "*   **Reshipping / Package Handling**: Fake companies hire you to receive packages at home, inspect them, and mail them elsewhere. These are usually stolen goods, and you are acting as a money-mule or fence.\n"
            "*   **Mystery Shopping / Virtual Assistant**: They ask you to complete tasks that involve buying gift cards, depositing checks, or sharing banking details.\n"
            "*   **Data Harvesting**: Fake job posts created solely to collect your resume, full name, address, SSN, and date of birth to commit identity theft."
        )
    elif "scammed" in message or "report" in message or "what should i do" in message or "what to do" in message:
        response_text = (
            "### 🚨 What to Do If You've Been Scammed\n\n"
            "If you have shared sensitive information or money with a scammer, act quickly:\n\n"
            "1. **Contact Your Bank**: If you shared bank details, credit cards, or deposited a check, call your financial institution immediately to freeze your accounts.\n"
            "2. **Report to Authorities**:\n"
            "   - **In the US**: File a complaint with the **FTC** (Federal Trade Commission) at [reportfraud.ftc.gov](https://reportfraud.ftc.gov) and the **IC3** (Internet Crime Complaint Center) at [ic3.gov](https://www.ic3.gov).\n"
            "   - **In the UK**: Contact **Action Fraud**.\n"
            "3. **Protect Your Identity**: If you shared your SSN/ID, monitor your credit report. You can flag a fraud alert on credit bureaus (Experian, TransUnion, Equifax).\n"
            "4. **Report the Job Board**: Notify the platform (LinkedIn, Indeed, Kaggle, etc.) where you saw the listing so they can take it down."
        )
    elif "model" in message or "accuracy" in message or "algorithm" in message or "train" in message or "work" in message:
        response_text = (
            "### 🤖 How the Machine Learning Model Works\n\n"
            "This application uses a Natural Language Processing (NLP) classification pipeline:\n\n"
            "1. **Data Sourcing**: Trained on 17,880 historical job listings from Kaggle, consisting of real and fraudulent postings.\n"
            "2. **Feature Engineering**: We combine the job title, description, requirements, benefits, and company metadata. Text is vectorized using **TF-IDF (Term Frequency-Inverse Document Frequency)** with unigrams and bigrams.\n"
            "3. **Model Classifier**: We use a **Logistic Regression** model, which is optimized with balanced class weights to handle the skew (since fake jobs represent only ~5% of the total dataset).\n"
            "4. **Explainability**: The model is highly interpretable, enabling us to extract features with the highest mathematical weights (coefficients) to identify suspicious words in real-time."
        )
    else:
        response_text = (
            "I'm here to help! I didn't quite catch that. You can ask me:\n\n"
            "- *How to identify fake jobs?*\n"
            "- *What are common job scams?*\n"
            "- *What to do if I get scammed?*\n"
            "- *How does the ML detection model work?*\n\n"
            "Or feel free to greet me with a *'Hello'*!"
        )
        
    return jsonify({
        "success": True,
        "reply": response_text
    })

# URL Safety verification helpers
from urllib.parse import urlparse

def check_lookalike(hostname):
    hostname = hostname.lower()
    brands = ["google", "microsoft", "apple", "amazon", "netflix", "facebook", "meta", "linkedin", "indeed", "glassdoor", "ziprecruiter"]
    
    official_suffixes = {
        "google": ["google.com", "google.co.in", "google.co.uk", "google.ca", "google.de", "googleblog.com"],
        "microsoft": ["microsoft.com", "microsoftonline.com", "office.com", "live.com"],
        "apple": ["apple.com"],
        "amazon": ["amazon.com", "amazon.jobs", "amazon.co.uk", "amazon.ca", "amazon.in"],
        "netflix": ["netflix.com", "netflix.jobs"],
        "facebook": ["facebook.com", "meta.com"],
        "meta": ["meta.com", "facebook.com"],
        "linkedin": ["linkedin.com"],
        "indeed": ["indeed.com"],
        "glassdoor": ["glassdoor.com"],
        "ziprecruiter": ["ziprecruiter.com"]
    }
    
    for brand in brands:
        if brand in hostname:
            is_official = False
            for suffix in official_suffixes[brand]:
                if hostname == suffix or hostname.endswith("." + suffix):
                    is_official = True
                    break
            if not is_official:
                return brand
    return None

def analyze_url(url_string):
    url_string = url_string.strip()
    if not url_string:
        return None
        
    if not url_string.startswith("http://") and not url_string.startswith("https://"):
        url_string = "https://" + url_string
        
    try:
        parsed = urlparse(url_string)
        hostname = parsed.netloc.lower()
        if ":" in hostname:
            hostname = hostname.split(":")[0]
            
        if not hostname:
            return {
                "risk_percentage": 50.0,
                "verdict": "Caution",
                "findings": ["Could not extract a valid host name from the URL."],
                "hostname": ""
            }
            
        risk = 10.0
        findings = []
        
        if parsed.scheme == "http":
            risk += 20.0
            findings.append("HTTP Unencrypted Protocol: The link does not use secure encryption (HTTPS).")
            
        shorteners = ["bit.ly", "tinyurl.com", "t.co", "cutt.ly", "is.gd", "buff.ly", "ow.ly", "db.tt"]
        is_shortener = False
        for s in shorteners:
            if hostname == s or hostname.endswith("." + s):
                is_shortener = True
                break
                
        if is_shortener:
            risk += 35.0
            findings.append("Shortened URL: The link uses a redirection shortener which hides the final destination.")
            
        free_platforms = {
            "docs.google.com": "Google Forms",
            "forms.gle": "Google Forms",
            "jotform.com": "Jotform Form builder",
            "typeform.com": "Typeform Form builder",
            "blogspot.com": "Blogger free hosting",
            "wordpress.com": "WordPress free hosting",
            "wixsite.com": "Wix free hosting",
            "weebly.com": "Weebly free hosting",
            "000webhostapp.com": "000webhost free hosting"
        }
        
        is_free_platform = None
        for plat, name in free_platforms.items():
            if hostname == plat or hostname.endswith("." + plat) or plat in parsed.path:
                is_free_platform = name
                break
                
        if is_free_platform:
            risk += 40.0
            findings.append(f"Generic Free Host: The job post is hosted directly on a free tool ({is_free_platform}) rather than an official corporate site.")
            
        suspicious_tlds = [".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".gq", ".club", ".work", ".click", ".info", ".online", ".support", ".vip", ".loan", ".win", ".bid"]
        has_suspicious_tld = False
        for tld in suspicious_tlds:
            if hostname.endswith(tld):
                has_suspicious_tld = True
                break
                
        if has_suspicious_tld:
            risk += 25.0
            findings.append("Suspicious TLD: The domain uses a high-risk Top-Level Domain frequently associated with spam and phishing.")
            
        spoofed_brand = check_lookalike(hostname)
        if spoofed_brand:
            risk += 65.0
            findings.append(f"Domain Spoofing: The link contains the name '{spoofed_brand}' but does not belong to the official corporate domain (potential lookalike phishing link).")
            
        verified_ats = ["greenhouse.io", "lever.co", "myworkdayjobs.com", "smartrecruiters.com", "bamboohr.com", "successfactors.com", "talentlyft.com", "recruitee.com"]
        is_ats = False
        for ats in verified_ats:
            if hostname == ats or hostname.endswith("." + ats):
                is_ats = True
                break
                
        if is_ats:
            risk -= 20.0
            findings.append("Verified ATS: The link belongs to an official, verified Applicant Tracking System (ATS).")
            
        official_platforms = ["linkedin.com", "indeed.com", "glassdoor.com", "ziprecruiter.com", "simplyhired.com"]
        is_official_platform = False
        for plat in official_platforms:
            if hostname == plat or hostname.endswith("." + plat):
                is_official_platform = True
                break
                
        if is_official_platform:
            risk -= 15.0
            findings.append("Verified Job Platform: The link belongs to a reputable, mainstream job search site.")
            
        risk = max(0.0, min(100.0, risk))
        
        if risk < 30.0:
            verdict = "Safe"
        elif risk < 65.0:
            verdict = "Caution"
        else:
            verdict = "Danger"
            
        if not findings:
            findings.append("The domain reputation looks healthy and no major risk factors were detected in the URL structure.")
            
        return {
            "risk_percentage": round(risk, 2),
            "verdict": verdict,
            "findings": findings,
            "hostname": hostname
        }
    except Exception as e:
        return {
            "risk_percentage": 50.0,
            "verdict": "Caution",
            "findings": [f"Error parsing URL structure: {str(e)}"],
            "hostname": ""
        }

# URL verification API endpoint
@app.route('/api/predict-url', methods=['POST'])
def api_predict_url():
    data = request.get_json() or {}
    url = data.get('url', '').strip()
    
    if not url:
        return jsonify({"success": False, "message": "Job link URL is required."}), 400
        
    analysis = analyze_url(url)
    if not analysis:
        return jsonify({"success": False, "message": "Failed to analyze URL."}), 500
        
    return jsonify({
        "success": True,
        "prediction": 1 if analysis["verdict"] == "Danger" else (0 if analysis["verdict"] == "Safe" else -1),
        "risk_percentage": analysis["risk_percentage"],
        "verdict": analysis["verdict"],
        "detected_keywords": [analysis["hostname"]],
        "risk_factors": analysis["findings"]
    })

if __name__ == '__main__':
    # Load model and words on startup
    load_model()
    load_suspicious_words()
    app.run(host='127.0.0.1', port=5000, debug=True)

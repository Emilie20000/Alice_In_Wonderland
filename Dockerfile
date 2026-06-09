FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

RUN python -c "import nltk; \
nltk.download('punkt'); \
nltk.download('stopwords'); \
nltk.download('wordnet'); \
nltk.download('omw-1.4'); \
nltk.download('averaged_perceptron_tagger_eng')"
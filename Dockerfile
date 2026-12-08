FROM python:3.11-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Download the embedding model now, while building, so the first upload on the
# live server does not have to wait for it.
RUN python -m src.embeddings

RUN mkdir -p data/pdfs data/images vectorstore

EXPOSE 8000

# Render tells the app which port to use through the PORT variable.
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000}"]

# Vantara Customer Intelligence Platform

A FastAPI + SQLite + Random Forest web application for customer churn prediction, Customer Lifetime Value (CLV) estimation, and RFM segmentation.

## Project Structure

- `app.py` — FastAPI application serving the REST API (`/api/*`) and Tailwind dashboard (`/`), loading `model.joblib` once at startup.
- `train_model.py` — One-time script to train and export `model.joblib`.
- `model.joblib` — Serialized `RandomForestClassifier` model artifact.
- `requirements.txt` — Minimal Python dependencies.
- `vantara_fullstack_app.ipynb` — Original full-stack notebook.

## Run Locally

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Generate `model.joblib` if it is not already present:
   ```bash
   python train_model.py
   ```

4. Start the server:
   ```bash
   uvicorn app:app --reload
   ```

5. Open `http://127.0.0.1:8000` in your browser (Swagger API docs at `http://127.0.0.1:8000/docs`).

## Deploy on Render

1. Push this repository to GitHub/GitLab (make sure `model.joblib` is committed).
2. Create a new **Web Service** on [Render](https://render.com) connected to your repo.
3. Configure:
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`

## Deploy on Hugging Face Spaces

1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces) and select **Docker** as the SDK.
2. Add a `Dockerfile` to the repository root:
   ```dockerfile
   FROM python:3.11-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install --no-cache-dir -r requirements.txt
   COPY . .
   EXPOSE 7860
   CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
   ```
3. Push your files (including `model.joblib`) to the Space repository. Hugging Face will build and serve the app on port `7860`.

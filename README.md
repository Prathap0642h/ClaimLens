# ClaimLens — Flask + PostgreSQL Edition

A server-side insurance claim-occurrence prediction web application. The browser provides the interface; Flask handles authentication, authorization, prediction requests and CSV processing; PostgreSQL stores users, predictions, audit events and server-side sessions.

> **Educational prototype only.** The model predicts whether a historical motor-insurance policy may have a recorded claim. It does not predict fraud, claim approval, claim amount, eligibility or premium. The sample data is historical French motor third-party liability insurance data and is not validated for Indian insurance decisions.

## Features

- User registration and login with Werkzeug password hashing.
- Server-side sessions persisted in PostgreSQL through Flask-Session.
- User and administrator roles with protected admin routes.
- Dashboard statistics backed by PostgreSQL.
- Server-side Random Forest inference; the trained model is not sent to the browser.
- Single prediction, batch CSV prediction (up to 10,000 rows / 5 MB), history and CSV export.
- Model test metrics, user management and audit history.
- Change-password flow, account activation/deactivation and same-origin checks.

## Project structure

```text
ClaimLens_Flask_Postgres/
├── app.py                    # Flask routes and API
├── config.py                 # PostgreSQL and session configuration
├── extensions.py             # SQLAlchemy and Flask-Session
├── models.py                 # User, Prediction and AuditEvent tables
├── train.py                  # Downloads OpenML data and trains Random Forest
├── wsgi.py                   # Gunicorn entry point
├── requirements.txt
├── render.yaml               # Render web service + PostgreSQL blueprint
├── insurance/
│   ├── schema.py              # Feature contract and validation
│   └── predict.py             # Server-side model loader/inference
├── static/index.html          # ClaimLens responsive frontend
└── artifacts/                 # Model/metrics created by train.py (not committed)
```

## Run locally on Windows 11

1. Install Python 3.11+ and PostgreSQL 15+.
2. Create a PostgreSQL database named `claimlens` and a database user/password.
3. Open this folder in VS Code or Command Prompt.
4. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```

5. Install dependencies and train the model (requires internet to fetch OpenML dataset 41214):

   ```powershell
   pip install -r requirements.txt
   python train.py
   ```

6. Copy `.env.example` to `.env` and update `DATABASE_URL`, `SECRET_KEY`, and `ADMIN_EMAIL`. Load environment variables in your terminal (or use `python-dotenv` via your IDE) before starting Flask.

   ```powershell
   $env:DATABASE_URL="postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/claimlens"
   $env:SECRET_KEY="replace-with-a-long-random-secret"
   $env:ADMIN_EMAIL="your-admin-email@example.com"
   $env:COOKIE_SECURE="false"
   ```

7. Start the server:

   ```powershell
   flask --app app run --debug
   ```

8. Open http://127.0.0.1:5000. Register using the exact `ADMIN_EMAIL` address to create the administrator account. Other registrations receive the user role.

For local quick UI testing only, you may omit `DATABASE_URL`; the app falls back to a local SQLite file. The production deployment instructions below use PostgreSQL.

## GitHub upload

1. Create a GitHub repository named `ClaimLens`.
2. Upload the contents of this folder (not the parent folder itself if GitHub creates a nested directory).
3. Do **not** commit `.env`, database passwords, secret keys or generated model binaries. `.gitignore` excludes these.
4. The Render build command trains and writes the model artifact during deployment.

## Deploy on Render

### Option A — Blueprint (recommended)

1. Push the project to GitHub.
2. In Render, choose **New → Blueprint** and select the repository.
3. Render reads `render.yaml` and proposes one web service plus a PostgreSQL database.
4. Confirm creation. Set `ADMIN_EMAIL` to the email address you will use for the first admin registration.
5. Wait for build and deploy to complete. The build command installs requirements and runs `python train.py`; the training step downloads OpenML data and creates `artifacts/claim_model.joblib` plus `artifacts/metrics.json`.
6. Open the generated `https://...onrender.com` URL and register using `ADMIN_EMAIL`.

### Option B — Create services manually

- Create a PostgreSQL database in Render.
- Create a **Web Service** connected to the GitHub repository.
- Runtime: Python.
- Build command: `pip install -r requirements.txt && python train.py`
- Start command: `gunicorn wsgi:app --workers 2 --threads 4 --timeout 120`
- Add environment variables:
  - `DATABASE_URL`: Render PostgreSQL **Internal Database URL**.
  - `SECRET_KEY`: a long random secret (do not share it).
  - `COOKIE_SECURE`: `true`.
  - `ADMIN_EMAIL`: email for the first administrator account.
- Health check path: `/api/health`.

## Administrator setup

Set `ADMIN_EMAIL` before creating the first account. Register with that exact email; the app assigns the admin role. Other users are regular users. If you already registered the account before setting the variable, set `ADMIN_EMAIL` and run `flask --app app promote-admin` from a shell with the production environment configured, or update the user's role through a controlled database admin session.

## Important deployment notes

- PostgreSQL is the persistent source of truth. The Render filesystem is not used for user data.
- Flask-Session stores session records in the configured SQL database; the browser receives a signed, HttpOnly session cookie.
- Never use the development `SECRET_KEY` in production.
- Model training downloads OpenML data during build, so the Render build needs outbound internet access and sufficient build time/memory. If the build times out, train locally and use a private artifact store or a prebuilt artifact attached through a secure deployment process; do not commit secrets.
- Free Render web services sleep after inactivity and cold-start on the next request. Render currently states that its free Postgres databases expire after 30 days; do not use a free database for important or long-term data. Check the current plan terms before deployment.
- The model is an educational baseline and is not approved for real customer, underwriting, pricing or claim decisions.

## API routes

`POST /api/register`, `POST /api/login`, `POST /api/logout`, `GET /api/me`, `GET /api/config`, `GET /api/dashboard`, `POST /api/predict`, `POST /api/batch`, `GET /api/history`, `GET /api/metrics`, `GET /api/export/history`, `POST /api/change-password`, `GET /api/admin/users`, `PATCH /api/admin/users/<id>`, `GET /api/admin/predictions`, `GET /api/admin/audit`, `GET /api/health`.

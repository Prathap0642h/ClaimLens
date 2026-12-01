# ClaimLens server-side architecture

```text
Browser (static/index.html)
  │ same-origin JSON / CSV requests + HttpOnly session cookie
  ▼
Flask application (app.py)
  ├── Registration, login, logout, password change
  ├── Session and role checks
  ├── Dashboard, history, export and admin API
  ├── Single and batch prediction endpoints
  ▼
PostgreSQL (SQLAlchemy)
  ├── users
  ├── predictions
  ├── audit_events
  └── Flask-Session session table

Flask prediction service
  └── artifacts/claim_model.joblib (trained Random Forest pipeline)
```

The browser does not receive password hashes or the serialized model. It submits form data to Flask. Flask validates the values, loads the saved pipeline, performs inference, stores the result in PostgreSQL and returns a compact result. Each protected request checks the active user and, for admin routes, the role.

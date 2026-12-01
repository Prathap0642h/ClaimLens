# Deployment checklist

- [ ] PostgreSQL database is provisioned.
- [ ] `DATABASE_URL` uses the PostgreSQL internal connection string.
- [ ] `SECRET_KEY` is a long random secret.
- [ ] `COOKIE_SECURE=true` on HTTPS hosting.
- [ ] `ADMIN_EMAIL` is set before the first admin registration.
- [ ] Render build completed `python train.py` successfully.
- [ ] `/api/health` returns `status: ok` and `database: connected`.
- [ ] Register a user and verify the account appears in the database.
- [ ] Sign in, make one prediction, and verify it appears in history after refresh.
- [ ] Register a second account and verify it cannot access `/api/admin/users`.
- [ ] Sign in as admin and verify user management and audit log.
- [ ] Test batch CSV with the template downloaded from the app.
- [ ] Verify secrets and `.env` are not committed to GitHub.

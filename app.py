
from __future__ import annotations

import csv
import io
import os
import re
import hmac

from functools import wraps, lru_cache
from pathlib import Path

from flask import Flask, jsonify, request, session, send_file, abort
from sqlalchemy import func, text

from config import Config
from extensions import db, session_ext
from models import User, Prediction, AuditEvent
from insurance.schema import (
    FEATURES, NUMERIC, CATEGORICAL, LABELS,
    DISCLAIMER, read_input_csv
)
from insurance.predict import load_artifacts, predict_one

BASE = Path(__file__).resolve().parent


def create_app(test_config=None):
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config.from_object(Config)

    if test_config:
        app.config.update(test_config)

    db.init_app(app)

    app.config["SESSION_SQLALCHEMY"] = db
    session_ext.init_app(app)

    with app.app_context():
        db.create_all()

    # --------------------------------------------------
    # AUDIT LOG
    # --------------------------------------------------

    def audit(action, details="", user_id=None):
        db.session.add(
            AuditEvent(
                user_id=user_id,
                action=action,
                details=str(details)[:500]
            )
        )
        db.session.commit()

    # --------------------------------------------------
    # AUTHENTICATION DECORATORS
    # --------------------------------------------------

    def user_required(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            uid = session.get("user_id")
            user = db.session.get(User, uid) if uid else None

            if not user or not user.is_active:
                session.clear()
                return jsonify(
                    detail="Please sign in or your account is inactive."
                ), 401

            request.current_user = user
            return fn(*args, **kwargs)

        return wrapper

    def admin_required(fn):
        @wraps(fn)
        @user_required
        def wrapper(*args, **kwargs):
            if request.current_user.role != "admin":
                return jsonify(
                    detail="Administrator access required."
                ), 403

            return fn(*args, **kwargs)

        return wrapper

    # --------------------------------------------------
    # SECURITY: SAME ORIGIN
    # --------------------------------------------------

    @app.before_request
    def same_origin_guard():
        if (
            request.method in {"POST", "PUT", "PATCH", "DELETE"}
            and request.path.startswith("/api/")
        ):
            origin = request.headers.get("Origin")

            if origin:
                from urllib.parse import urlparse

                if urlparse(origin).netloc != request.host:
                    return jsonify(
                        detail="Cross-origin request blocked."
                    ), 403

    # --------------------------------------------------
    # SECURITY HEADERS
    # --------------------------------------------------

    @app.after_request
    def security_headers(response):
        response.headers.setdefault(
            "X-Content-Type-Options", "nosniff"
        )
        response.headers.setdefault(
            "X-Frame-Options", "DENY"
        )
        response.headers.setdefault(
            "Referrer-Policy",
            "strict-origin-when-cross-origin"
        )
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=()"
        )

        if request.is_secure:
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=31536000; includeSubDomains"
            )

        return response

    # --------------------------------------------------
    # ERROR HANDLING
    # --------------------------------------------------

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(
            detail="Upload exceeds the 5 MB limit."
        ), 413

    # --------------------------------------------------
    # HOME
    # --------------------------------------------------

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    # --------------------------------------------------
    # FRONTEND CONFIGURATION
    # --------------------------------------------------

    @app.get("/api/config")
    def config():
        return jsonify(
            features=FEATURES,
            numeric=NUMERIC,
            categorical=CATEGORICAL,
            labels=LABELS,
            disclaimer=DISCLAIMER
        )

    # --------------------------------------------------
    # USER REGISTRATION
    # --------------------------------------------------

    @app.post("/api/register")
    def register():
        data = request.get_json(silent=True) or {}

        name = str(data.get("name", "")).strip()
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))

        if len(name) < 2 or len(name) > 100:
            return jsonify(
                detail="Name must contain 2–100 characters."
            ), 422

        if (
            not re.fullmatch(
                r"[^\s@]+@[^\s@]+\.[^\s@]+",
                email
            )
            or len(email) > 254
        ):
            return jsonify(
                detail="Enter a valid email address."
            ), 422

        if (
            len(password) < 10
            or len(password) > 128
            or not (
                re.search(r"[A-Z]", password)
                and re.search(r"[a-z]", password)
                and re.search(r"\d", password)
            )
        ):
            return jsonify(
                detail=(
                    "Password must be 10–128 characters "
                    "and include uppercase, lowercase and a number."
                )
            ), 422

        if User.query.filter_by(email=email).first():
            return jsonify(
                detail="An account with this email already exists."
            ), 409

        admin_email = os.getenv(
            "ADMIN_EMAIL", ""
        ).strip().lower()

        role = (
            "admin"
            if admin_email and email == admin_email
            else "user"
        )

        user = User(
            name=name,
            email=email,
            role=role,
            is_active=True
        )

        user.set_password(password)

        db.session.add(user)

        try:
            db.session.commit()

        except Exception:
            db.session.rollback()

            return jsonify(
                detail="Could not create account. Please try again."
            ), 409

        audit(
            "register",
            f"New account created ({role})",
            user.id
        )

        return jsonify(
            message="Account created. Please sign in."
        ), 201

    # --------------------------------------------------
    # USER LOGIN
    # --------------------------------------------------

    @app.post("/api/login")
    def login():
        data = request.get_json(silent=True) or {}

        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))

        user = User.query.filter_by(email=email).first()

        if (
            not user
            or not user.is_active
            or not user.check_password(password)
        ):
            return jsonify(
                detail="Invalid credentials or inactive account."
            ), 401

        session.clear()
        session["user_id"] = user.id
        session.permanent = True

        audit(
            "login",
            "Successful sign in",
            user.id
        )

        return jsonify(user=user.public())

    # --------------------------------------------------
    # USER LOGOUT
    # --------------------------------------------------

    @app.post("/api/logout")
    @user_required
    def logout():
        uid = request.current_user.id

        audit(
            "logout",
            "Signed out",
            uid
        )

        session.clear()

        return jsonify(message="Signed out.")

    # --------------------------------------------------
    # CURRENT USER
    # --------------------------------------------------

    @app.get("/api/me")
    @user_required
    def me():
        return jsonify(
            user=request.current_user.public()
        )

    # --------------------------------------------------
    # DASHBOARD
    # --------------------------------------------------

    @app.get("/api/dashboard")
    @user_required
    def dashboard():
        user = request.current_user

        q = (
            Prediction.query
            if user.role == "admin"
            else Prediction.query.filter_by(user_id=user.id)
        )

        total = q.count()

        avg = db.session.query(
            func.avg(Prediction.probability)
        ).filter(
            *(
                []
                if user.role == "admin"
                else [Prediction.user_id == user.id]
            )
        ).scalar() or 0

        high = q.filter_by(
            risk_band="High"
        ).count()

        users_count = (
            User.query.count()
            if user.role == "admin"
            else 0
        )

        recent = (
            q.order_by(Prediction.created_at.desc())
            .limit(8)
            .all()
        )

        return jsonify(
            stats={
                "total": total,
                "avg": float(avg),
                "high": high,
                "users": users_count
            },
            recent=[p.public() for p in recent]
        )

    # --------------------------------------------------
    # SINGLE PREDICTION
    # --------------------------------------------------

    @app.post("/api/predict")
    @user_required
    def predict():
        data = request.get_json(silent=True) or {}
        inputs = data.get("inputs")

        if not isinstance(inputs, dict):
            return jsonify(
                detail="Prediction inputs are required."
            ), 422

        try:
            result = predict_one(inputs)

        except ValueError as exc:
            return jsonify(detail=str(exc)), 422

        except Exception as exc:
            app.logger.exception(
                "Prediction model unavailable"
            )

            return jsonify(
                detail=f"Prediction model unavailable: {exc}"
            ), 503

        record = Prediction(
            user_id=request.current_user.id,
            inputs=result["inputs"],
            probability=result["probability"],
            prediction_class=result["prediction_class"],
            risk_band=result["risk_band"],
            source="manual"
        )

        db.session.add(record)
        db.session.commit()

        audit(
            "prediction",
            f"Manual prediction #{record.id}",
            request.current_user.id
        )

        return jsonify(
            id=record.id,
            probability=result["probability"],
            prediction_class=result["prediction_class"],
            risk_band=result["risk_band"],
            threshold=result["threshold"]
        )

    # --------------------------------------------------
    # BATCH PREDICTION
    # --------------------------------------------------

    @app.post("/api/batch")
    @user_required
    def batch():
        uploaded = request.files.get("file")

        if (
            not uploaded
            or not uploaded.filename.lower().endswith(".csv")
        ):
            return jsonify(
                detail="Upload a CSV file."
            ), 400

        raw = uploaded.read(
            5 * 1024 * 1024 + 1
        )

        if len(raw) > 5 * 1024 * 1024:
            return jsonify(
                detail="CSV exceeds 5 MB."
            ), 413

        try:
            frame = read_input_csv(raw)
            model, metrics = load_artifacts()

        except Exception as exc:
            return jsonify(detail=str(exc)), 422

        rows = []
        saved = 0

        for i, (_, row) in enumerate(
            frame.iterrows(),
            start=1
        ):
            try:
                result = predict_one(
                    row.to_dict(),
                    model,
                    metrics
                )

                rec = Prediction(
                    user_id=request.current_user.id,
                    inputs=result["inputs"],
                    probability=result["probability"],
                    prediction_class=result["prediction_class"],
                    risk_band=result["risk_band"],
                    source="batch"
                )

                db.session.add(rec)
                saved += 1

                rows.append({
                    "row": i,
                    "probability": result["probability"],
                    "prediction_class": result["prediction_class"],
                    "risk_band": result["risk_band"],
                    "validation_error": ""
                })

            except Exception as exc:
                rows.append({
                    "row": i,
                    "validation_error": str(exc)
                })

        db.session.commit()

        audit(
            "batch_prediction",
            f"Batch processed: {saved}/{len(rows)} valid rows",
            request.current_user.id
        )

        return jsonify(
            total=len(rows),
            saved=saved,
            rows=rows
        )

    # --------------------------------------------------
    # PREDICTION HISTORY
    # --------------------------------------------------

    @app.get("/api/history")
    @user_required
    def history():
        items = (
            Prediction.query
            .filter_by(user_id=request.current_user.id)
            .order_by(Prediction.created_at.desc())
            .limit(500)
            .all()
        )

        return jsonify(
            items=[p.public() for p in items]
        )

    # --------------------------------------------------
    # MODEL METRICS
    # --------------------------------------------------

    @app.get("/api/metrics")
    @user_required
    def metrics():
        try:
            _, m = load_artifacts()

        except Exception as exc:
            return jsonify(
                detail=f"Model metrics unavailable: {exc}"
            ), 503

        return jsonify(
            selected_model=m.get("selected_model"),
            threshold=m.get("threshold"),
            models=m.get("models", {}),
            test_claim_rate=m.get("test_claim_rate"),
            majority_baseline_accuracy=m.get(
                "majority_baseline_accuracy"
            ),
            split=m.get("split"),
            importance_rows=[]
        )

    # ==================================================
    # TEMPORARY ADMIN PROMOTION ENDPOINT
    # ==================================================

    @app.post("/api/admin/bootstrap")
    def bootstrap_admin():

        # 1. Read configured bootstrap secret.
        expected_key = os.getenv(
            "ADMIN_BOOTSTRAP_KEY", ""
        )

        supplied_key = request.headers.get(
            "X-Admin-Bootstrap-Key", ""
        )

        # 2. Disable endpoint if no secret is configured.
        if not expected_key:
            return jsonify(
                detail="Admin bootstrap is not configured."
            ), 503

        # 3. Verify the secret key.
        if not hmac.compare_digest(
            supplied_key,
            expected_key
        ):
            return jsonify(
                detail="Unauthorized."
            ), 401

        # 4. Read the configured administrator email.
        admin_email = os.getenv(
            "ADMIN_EMAIL", ""
        ).strip().lower()

        if not admin_email:
            return jsonify(
                detail="ADMIN_EMAIL is not configured."
            ), 503

        data = request.get_json(silent=True) or {}

        email = str(
            data.get("email", "")
        ).strip().lower()

        # 5. Only allow the configured admin email.
        if email != admin_email:
            return jsonify(
                detail="Email does not match ADMIN_EMAIL."
            ), 403

        # 6. Find the existing account.
        user = User.query.filter_by(
            email=admin_email
        ).first()

        if not user:
            return jsonify(
                detail="Account not found. Register first."
            ), 404

        # 7. Promote and reactivate the account.
        user.role = "admin"
        user.is_active = True

        try:
            db.session.commit()

            # 8. Record the promotion in the audit log.
            audit(
                "admin_bootstrap",
                "Administrator account promoted using bootstrap endpoint",
                user.id
            )

        except Exception:
            db.session.rollback()

            app.logger.exception(
                "Admin bootstrap failed"
            )

            return jsonify(
                detail="Could not promote administrator account."
            ), 500

        return jsonify(
            message="Admin account promoted successfully.",
            email=user.email,
            role=user.role,
            active=user.is_active
        ), 200

    # ==================================================
    # ADMIN USER MANAGEMENT
    # ==================================================

    @app.get("/api/admin/users")
    @admin_required
    def admin_users():
        return jsonify(
            items=[
                u.public()
                for u in User.query.order_by(
                    User.created_at.desc()
                ).all()
            ]
        )

    @app.patch("/api/admin/users/<int:target_id>")
    @admin_required
    def admin_toggle(target_id):
        data = request.get_json(silent=True) or {}

        target = db.session.get(
            User,
            target_id
        )

        if (
            not target
            or target.role == "admin"
            or target.id == request.current_user.id
        ):
            return jsonify(
                detail="This account cannot be changed."
            ), 400

        target.is_active = bool(
            data.get("active")
        )

        db.session.commit()

        audit(
            "account_status",
            f"User {target.email} active={target.is_active}",
            request.current_user.id
        )

        return jsonify(
            message="Account updated."
        )

    # --------------------------------------------------
    # ADMIN PREDICTIONS
    # --------------------------------------------------

    @app.get("/api/admin/predictions")
    @admin_required
    def admin_predictions():
        items = (
            Prediction.query
            .order_by(Prediction.created_at.desc())
            .limit(1000)
            .all()
        )

        return jsonify(
            items=[
                p.public(include_user=True)
                for p in items
            ]
        )

    # --------------------------------------------------
    # ADMIN AUDIT LOG
    # --------------------------------------------------

    @app.get("/api/admin/audit")
    @admin_required
    def admin_audit():
        items = (
            AuditEvent.query
            .order_by(AuditEvent.created_at.desc())
            .limit(500)
            .all()
        )

        return jsonify(
            items=[e.public() for e in items]
        )

    # --------------------------------------------------
    # CHANGE PASSWORD
    # --------------------------------------------------

    @app.post("/api/change-password")
    @user_required
    def change_password():
        data = request.get_json(silent=True) or {}

        current = str(
            data.get("current_password", "")
        )

        new = str(
            data.get("new_password", "")
        )

        user = request.current_user

        if not user.check_password(current):
            return jsonify(
                detail="Current password is incorrect."
            ), 400

        if (
            len(new) < 10
            or len(new) > 128
            or not (
                re.search(r"[A-Z]", new)
                and re.search(r"[a-z]", new)
                and re.search(r"\d", new)
            )
        ):
            return jsonify(
                detail=(
                    "New password must be 10–128 characters "
                    "and include uppercase, lowercase and a number."
                )
            ), 422

        user.set_password(new)
        db.session.commit()

        audit(
            "password_change",
            "Password changed",
            user.id
        )

        session.clear()

        return jsonify(
            message="Password changed. Please sign in again."
        )

    # --------------------------------------------------
    # EXPORT HISTORY
    # --------------------------------------------------

    @app.get("/api/export/history")
    @user_required
    def export_history():
        items = (
            Prediction.query
            .filter_by(user_id=request.current_user.id)
            .order_by(Prediction.created_at.desc())
            .limit(5000)
            .all()
        )

        out = io.StringIO()

        fields = [
            "id",
            "created_at",
            "source",
            "probability",
            "prediction_class",
            "risk_band",
            *FEATURES
        ]

        writer = csv.DictWriter(
            out,
            fieldnames=fields
        )

        writer.writeheader()

        for p in items:
            row = {
                "id": p.id,
                "created_at": p.created_at.isoformat(),
                "source": p.source,
                "probability": p.probability,
                "prediction_class": p.prediction_class,
                "risk_band": p.risk_band
            }

            row.update(p.inputs or {})
            writer.writerow(row)

        return app.response_class(
            out.getvalue(),
            mimetype="text/csv",
            headers={
                "Content-Disposition":
                "attachment; filename=claimlens_history.csv"
            }
        )

    # --------------------------------------------------
    # HEALTH CHECK
    # --------------------------------------------------

    @app.get("/api/health")
    def health():
        try:
            db.session.execute(
                text("SELECT 1")
            )

            return jsonify(
                status="ok",
                service="ClaimLens Flask",
                database="connected"
            )

        except Exception:
            return jsonify(
                status="degraded",
                service="ClaimLens Flask",
                database="unavailable"
            ), 503

    # --------------------------------------------------
    # FLASK CLI: PROMOTE ADMIN
    # --------------------------------------------------

    @app.cli.command("promote-admin")
    def promote_admin_command():
        """Promote the account specified by ADMIN_EMAIL."""

        email = os.getenv(
            "ADMIN_EMAIL", ""
        ).strip().lower()

        if not email:
            print(
                "Set ADMIN_EMAIL to the registered account email, "
                "then rerun this command."
            )
            return

        user = User.query.filter_by(
            email=email
        ).first()

        if not user:
            print(
                "User not found. Register the account first."
            )
            return

        user.role = "admin"
        user.is_active = True

        db.session.commit()

        audit(
            "admin_promote",
            "Administrator account promoted using Flask CLI",
            user.id
        )

        print(
            f"Promoted {email} to administrator."
        )

    return app


app = create_app()
app.py

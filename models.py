from datetime import datetime, timezone
from werkzeug.security import generate_password_hash, check_password_hash
from extensions import db

class User(db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(254), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="user")
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def public(self):
        return {"id": self.id, "name": self.name, "email": self.email, "role": self.role,
                "is_active": self.is_active, "created_at": self.created_at.isoformat() if self.created_at else None}

class Prediction(db.Model):
    __tablename__ = "predictions"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    inputs = db.Column(db.JSON, nullable=False)
    probability = db.Column(db.Float, nullable=False)
    prediction_class = db.Column(db.Integer, nullable=False)
    risk_band = db.Column(db.String(20), nullable=False)
    source = db.Column(db.String(20), nullable=False, default="manual")
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), index=True)
    user = db.relationship("User", backref=db.backref("predictions", lazy=True))

    def public(self, include_user=False):
        d = {"id": self.id, "user_id": self.user_id, "inputs": self.inputs,
             "probability": self.probability, "prediction_class": self.prediction_class,
             "risk_band": self.risk_band, "source": self.source,
             "created_at": self.created_at.isoformat() if self.created_at else None}
        if include_user and self.user:
            d.update({"user_name": self.user.name, "user_email": self.user.email})
        return d

class AuditEvent(db.Model):
    __tablename__ = "audit_events"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    action = db.Column(db.String(80), nullable=False)
    details = db.Column(db.String(500), nullable=False, default="")
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), index=True)
    user = db.relationship("User")

    def public(self):
        return {"id": self.id, "user_id": self.user_id,
                "name": self.user.name if self.user else None,
                "email": self.user.email if self.user else None,
                "action": self.action, "details": self.details,
                "created_at": self.created_at.isoformat() if self.created_at else None}

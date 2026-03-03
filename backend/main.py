"""
main.py — FastAPI REST API Server
===================================
This is the HTTP layer. It wires together:
  - JWT-based auth (login, register, token refresh)
  - /api/picks  → runs the EV engine on demand
  - /api/sports → lists available sports
  - /api/bets   → CRUD for user's bet log (ROI tracking)

To run:
    pip install -r requirements.txt
    cp .env.example .env     # fill in SECRET_KEY at minimum
    uvicorn main:app --reload --port 8000

Frontend calls:
    GET  /api/picks           → Authorization: Bearer <token>
    POST /auth/login          → { email, password }
    POST /auth/register       → { email, password, name }
    GET  /api/bets            → user's bet history
    POST /api/bets            → log a new bet result

Dependencies needed (add to requirements.txt):
    fastapi
    uvicorn[standard]
    python-jose[cryptography]   (JWT)
    passlib[bcrypt]             (password hashing)
    python-dotenv
    sqlalchemy                  (or use Supabase/Postgres)
"""

import os
import logging
from datetime import datetime, timedelta
from typing import Optional, Annotated

from fastapi import FastAPI, Depends, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr
from jose import JWTError, jwt
from passlib.context import CryptContext
from dotenv import load_dotenv

from odds_client import OddsClient
from ev_engine import EVEngine, Pick
from utils import decimal_to_american

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

load_dotenv()

# IMPORTANT: Set a long random string in .env — never commit the real value.
SECRET_KEY   = os.getenv("SECRET_KEY", "change-me-in-production-use-openssl-rand-hex-32")
ALGORITHM    = "HS256"
TOKEN_EXPIRE = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", 60 * 24))  # 24h default

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# AUTH UTILITIES
# ─────────────────────────────────────────────────────────────

pwd_context   = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


def hash_password(plain: str) -> str:
    return pwd_context.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a signed JWT with an expiry. Include user_id + email in payload."""
    to_encode = data.copy()
    expire    = datetime.utcnow() + (expires_delta or timedelta(minutes=TOKEN_EXPIRE))
    to_encode["exp"] = expire
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    """
    Validate and decode a JWT.
    Raises HTTPException 401 on any failure (expired, tampered, etc.).
    """
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ─────────────────────────────────────────────────────────────
# MOCK USER STORE
# Replace this with a real database (SQLAlchemy + Postgres, or
# Supabase, PlanetScale, etc.) in production.
#
# Schema hint for a real users table:
#   id, email, name, hashed_password, plan, api_key, created_at
# ─────────────────────────────────────────────────────────────

FAKE_USERS: dict[str, dict] = {}    # { email → user_record }
FAKE_BETS:  dict[str, list] = {}    # { user_id → [bet_records] }


def get_user_by_email(email: str) -> Optional[dict]:
    return FAKE_USERS.get(email.lower())


async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> dict:
    """FastAPI dependency — inject this into any protected route."""
    payload = decode_token(token)
    email   = payload.get("sub")
    if not email:
        raise HTTPException(status_code=401, detail="Invalid token payload.")
    user = get_user_by_email(email)
    if not user:
        raise HTTPException(status_code=401, detail="User not found.")
    return user


# ─────────────────────────────────────────────────────────────
# PYDANTIC SCHEMAS (request / response models)
# ─────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email:    EmailStr
    password: str
    name:     str


class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    user_id:      str
    email:        str
    name:         str
    plan:         str


class PickResponse(BaseModel):
    """Mirrors the Pick dataclass for JSON serialization."""
    sport:        str
    sport_label:  str
    game:         str
    start_et:     str
    market:       str
    selection:    str
    consensus_p:  float
    win_prob:     float
    fair_odds:    float
    fair_odds_us: str
    book_dec:     float
    book_us:      str
    ev:           float
    kelly:        float
    books_used:   list[str]
    ev_rank_game: int


class BetLogRequest(BaseModel):
    """Schema for logging a completed bet."""
    game:      str
    selection: str
    market:    str
    sport:     str
    odds_us:   str     # "+150" or "-110"
    stake:     float
    result:    str     # "win" | "loss" | "push"
    pnl:       float   # profit or loss in dollars


class BetLogResponse(BetLogRequest):
    id:   str
    date: str


# ─────────────────────────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="Due For A Win API",
    description="Positive EV sports betting engine — FanDuel consensus model",
    version="2.0.0",
)

# Allow the React frontend (running on localhost:3000) to call this API.
# In production: replace "*" with your actual frontend domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://yourdomain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# AUTH ROUTES
# ─────────────────────────────────────────────────────────────

@app.post("/auth/register", response_model=TokenResponse, status_code=201)
async def register(req: RegisterRequest):
    """
    Create a new user account.
    Returns a JWT immediately so the user is logged in after signup.
    """
    if get_user_by_email(req.email):
        raise HTTPException(status_code=409, detail="Email already registered.")

    import uuid
    user_id = str(uuid.uuid4())
    user = {
        "id":       user_id,
        "email":    req.email.lower(),
        "name":     req.name,
        "password": hash_password(req.password),
        "plan":     "free",      # new users start on free tier
        "api_key":  "",
    }
    FAKE_USERS[req.email.lower()] = user

    token = create_access_token({"sub": req.email.lower(), "uid": user_id})
    return TokenResponse(access_token=token, user_id=user_id,
                         email=req.email, name=req.name, plan="free")


@app.post("/auth/login", response_model=TokenResponse)
async def login(form: OAuth2PasswordRequestForm = Depends()):
    """
    Authenticate with email + password.
    Uses OAuth2PasswordRequestForm so it works with standard Bearer token flows.
    """
    user = get_user_by_email(form.username)  # OAuth2 form uses 'username' field
    if not user or not verify_password(form.password, user["password"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")

    token = create_access_token({"sub": user["email"], "uid": user["id"]})
    return TokenResponse(
        access_token=token,
        user_id=user["id"],
        email=user["email"],
        name=user["name"],
        plan=user["plan"],
    )


@app.get("/auth/me")
async def me(current_user: Annotated[dict, Depends(get_current_user)]):
    """Return the current user's profile (sans password)."""
    return {k: v for k, v in current_user.items() if k != "password"}


# ─────────────────────────────────────────────────────────────
# PICKS ROUTE — the main event
# ─────────────────────────────────────────────────────────────

@app.get("/api/picks", response_model=list[PickResponse])
async def get_picks(
    current_user: Annotated[dict, Depends(get_current_user)],
    sports:       Optional[str] = Query(None, description="Comma-separated sport keys, e.g. 'americanfootball_nfl,baseball_mlb'"),
    market:       Optional[str] = Query(None, description="'h2h', 'spreads', or 'totals' — omit for all"),
    min_ev:       float         = Query(0.02,  description="Minimum EV threshold (default 2%)"),
    target_book:  str           = Query("fanduel", description="Book to bet against"),
    regions:      str           = Query("us,uk,eu,au", description="Regions for consensus books"),
):
    """
    Run the EV engine and return positive-EV picks.

    The user must supply their own Odds API key (stored in their account).
    Free plan users get a limited number of requests per day (enforce in DB).
    """
    api_key = current_user.get("api_key")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="No API key on file. Add your Odds API key in Settings."
        )

    # Build client + engine
    client = OddsClient(
        api_key=api_key,
        target_book=target_book,
        regions=regions,
    )
    engine = EVEngine(
        client=client,
        min_ev_primary=min_ev,
        sport_keys=sports.split(",") if sports else None,
    )

    picks = engine.run()
    # Convert dataclasses to dicts for Pydantic serialization
    from dataclasses import asdict
    return [asdict(p) for p in picks]


# ─────────────────────────────────────────────────────────────
# BET LOG ROUTES — personal ROI tracker
# ─────────────────────────────────────────────────────────────

@app.get("/api/bets", response_model=list[BetLogResponse])
async def get_bets(current_user: Annotated[dict, Depends(get_current_user)]):
    """Return the current user's logged bet history."""
    return FAKE_BETS.get(current_user["id"], [])


@app.post("/api/bets", response_model=BetLogResponse, status_code=201)
async def log_bet(
    req:          BetLogRequest,
    current_user: Annotated[dict, Depends(get_current_user)],
):
    """
    Log a completed bet (win/loss/push) to the user's history.
    In production: INSERT into a bets table with user_id foreign key.
    """
    import uuid
    bet = {
        **req.model_dump(),
        "id":   str(uuid.uuid4()),
        "date": datetime.utcnow().strftime("%Y-%m-%d"),
    }
    uid = current_user["id"]
    if uid not in FAKE_BETS:
        FAKE_BETS[uid] = []
    FAKE_BETS[uid].append(bet)
    return bet


@app.delete("/api/bets/{bet_id}", status_code=204)
async def delete_bet(
    bet_id:       str,
    current_user: Annotated[dict, Depends(get_current_user)],
):
    """Delete a single bet from the user's history."""
    uid  = current_user["id"]
    bets = FAKE_BETS.get(uid, [])
    FAKE_BETS[uid] = [b for b in bets if b["id"] != bet_id]


# ─────────────────────────────────────────────────────────────
# UTILITY ROUTES
# ─────────────────────────────────────────────────────────────

@app.get("/api/sports")
async def list_sports(current_user: Annotated[dict, Depends(get_current_user)]):
    """
    Returns the list of sports the engine supports.
    Frontend uses this to populate the sport filter chips.
    """
    from odds_client import SUPPORTED_SPORTS
    return [{"key": k, "label": v} for k, v in SUPPORTED_SPORTS.items()]


@app.get("/health")
async def health():
    """Simple health check for load balancers / uptime monitors."""
    return {"status": "ok", "version": "2.0.0"}
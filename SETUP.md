# Due For A Win — Complete Local Setup Guide

## What you're running

Two processes, both need to be running at the same time:

| Process | Tech | Port | What it does |
|---------|------|------|-------------|
| **Backend** | Python + FastAPI | `8000` | Handles auth (JWT), fetches odds from The Odds API, runs the EV math, returns picks as JSON |
| **Frontend** | React + Vite | `3000` | The UI. In dev mode, API calls to `/api/*` are automatically forwarded to port 8000 via a proxy |

---

## Prerequisites

Install these once on your machine if you don't have them already.

### Python 3.11+
```bash
# Check your version:
python3 --version

# macOS — install via Homebrew if needed:
brew install python@3.11

# Windows — download from python.org
# Linux:
sudo apt install python3.11 python3.11-venv
```

### Node.js 18+
```bash
# Check your version:
node --version

# macOS:
brew install node

# Windows/Linux — download from nodejs.org
# Or use nvm (recommended):
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.0/install.sh | bash
nvm install 18
nvm use 18
```

---

## Step 1 — Copy the project files into a folder

Create your project folder and copy the files exactly like this:

```
due-for-a-win/
├── .gitignore
├── backend/
│   ├── .env.example
│   ├── requirements.txt
│   ├── main.py
│   ├── ev_engine.py
│   ├── odds_client.py
│   └── utils.py
└── frontend/
    ├── package.json
    ├── vite.config.js
    ├── index.html
    └── src/
        ├── main.jsx
        └── App.jsx
```

---

## Step 2 — Get a free Odds API key

1. Go to **https://the-odds-api.com**
2. Click **"Get API Key"** — free tier gives you **500 requests/month**
3. Copy your key — you'll paste it into the app's Settings page after signing in

> The app doesn't need the key to run or log in. You only need it when you click **"Refresh Odds"** to fetch live picks.

---

## Step 3 — Set up the Backend

Open a terminal, navigate to your project folder:

```bash
cd due-for-a-win/backend
```

### 3a — Create a Python virtual environment

A virtual environment keeps your project's Python packages isolated from your system Python. Always do this.

```bash
# Create the venv (only do this once)
python3 -m venv venv

# Activate it — you must do this every time you open a new terminal for the backend
# macOS / Linux:
source venv/bin/activate

# Windows (Command Prompt):
venv\Scripts\activate.bat

# Windows (PowerShell):
venv\Scripts\Activate.ps1
```

Your terminal prompt should now show `(venv)` at the start. That means it's active.

### 3b — Install Python packages

```bash
pip install -r requirements.txt
```

This installs FastAPI, the JWT auth library, password hashing, numpy, pandas, and everything else. Takes about 30 seconds.

### 3c — Create your .env file

```bash
# macOS / Linux:
cp .env.example .env

# Windows:
copy .env.example .env
```

Now open `.env` in any text editor and replace the `SECRET_KEY` value with a random string. Generate one with:

```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

Copy the output and paste it as the `SECRET_KEY` value. Your `.env` should look like:

```
SECRET_KEY=a3f8c2e1d4b7a9f0e2c3d5b8a1f4e7d0b3c6a9f2e5d8b1c4a7f0e3d6b9c2a5f8
ACCESS_TOKEN_EXPIRE_MINUTES=1440
THE_ODDS_API_KEY=your_the_odds_api_key_here
```

### 3d — Start the backend server

```bash
uvicorn main:app --reload --port 8000
```

`--reload` means the server automatically restarts when you edit a Python file. Great for development.

You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
```

**Leave this terminal open.** Open a new terminal for the frontend.

### 3e — Verify the backend is working

Open your browser and go to: **http://localhost:8000/health**

You should see: `{"status":"ok","version":"2.0.0"}`

Also check the auto-generated API docs at: **http://localhost:8000/docs**

This shows every endpoint with a built-in test UI — very useful for debugging.

---

## Step 4 — Set up the Frontend

Open a **new terminal** (keep the backend terminal running):

```bash
cd due-for-a-win/frontend
```

### 4a — Install Node packages

```bash
npm install
```

This installs React, Vite, and their dependencies into a `node_modules` folder. Takes about 20 seconds. You only need to do this once (or when `package.json` changes).

### 4b — Start the frontend dev server

```bash
npm run dev
```

You should see:
```
  VITE v5.x.x  ready in 300ms

  ➜  Local:   http://localhost:3000/
  ➜  Network: use --host to expose
```

---

## Step 5 — Open the app

Go to **http://localhost:3000** in your browser.

You should see the login screen. The demo credentials are:
- **Email:** anything (e.g. `test@test.com`)
- **Password:** any 4+ character string (e.g. `1234`)

This is the mock auth. Once you wire up the real backend (next section), registration and login will use your FastAPI server.

---

## Step 6 — Connect the frontend to the real backend

Right now the app uses mock data. Here's how to wire it up to your FastAPI backend.

### 6a — Add your Odds API key

1. Sign in to the app
2. Click **Settings** in the sidebar
3. Paste your Odds API key into the **"The Odds API Key"** field
4. Click **Save**

### 6b — Wire up auth (when you're ready)

In `frontend/src/App.jsx`, find the `AuthProvider` component (around line 60). The `login` and `signup` functions currently use `setTimeout` to fake a network call. Replace those with real fetch calls:

**Before (mock):**
```javascript
const login = async (email, password) => {
  setAuthLoading(true);
  await new Promise(r => setTimeout(r, 900)); // fake delay
  setUser({ email, name: email.split("@")[0], ... });
  setAuthLoading(false);
};
```

**After (real):**
```javascript
const login = async (email, password) => {
  setAuthLoading(true);
  setAuthError("");
  try {
    // OAuth2 form format requires URLSearchParams, not JSON
    const res = await fetch("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ username: email, password }),
    });
    if (!res.ok) {
      const err = await res.json();
      setAuthError(err.detail || "Login failed.");
      return;
    }
    const data = await res.json();
    // Store the JWT token in memory (component state)
    setToken(data.access_token);
    setUser({ id: data.user_id, email: data.email, name: data.name, plan: data.plan });
  } catch (e) {
    setAuthError("Network error — is the backend running?");
  } finally {
    setAuthLoading(false);
  }
};
```

You'll also need to add a `token` state and pass it to the `DashboardPage` so it can include `Authorization: Bearer <token>` headers when calling `/api/picks`.

### 6c — Wire up the picks fetch

In `DashboardPage`, the `handleFetch` function currently just waits and pretends. Replace it:

```javascript
const handleFetch = async () => {
  setFetching(true);
  try {
    const res = await fetch("/api/picks?min_ev=0.01", {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    setPicks(data);  // replace MOCK_PICKS with real data
    setLastFetch(new Date().toLocaleTimeString());
  } catch (e) {
    alert("Fetch failed: " + e.message);
  } finally {
    setFetching(false);
  }
};
```

---

## Running both servers — quick reference

Every time you want to work on the project, you need **two terminals**:

**Terminal 1 — Backend:**
```bash
cd due-for-a-win/backend
source venv/bin/activate      # Windows: venv\Scripts\activate
uvicorn main:app --reload --port 8000
```

**Terminal 2 — Frontend:**
```bash
cd due-for-a-win/frontend
npm run dev
```

Then open **http://localhost:3000**

---

## Troubleshooting

### "Module not found" / "No module named X"
Your venv isn't activated. Run `source venv/bin/activate` (macOS/Linux) or `venv\Scripts\activate` (Windows) in the backend terminal.

### "Port 8000 already in use"
Something else is on port 8000. Either kill it (`lsof -ti:8000 | xargs kill` on Mac/Linux) or run uvicorn on a different port: `uvicorn main:app --reload --port 8001` — and update `vite.config.js` to proxy to 8001.

### "Port 3000 already in use"
Vite will automatically try 3001 — just check the terminal output for which port it actually used.

### "Cannot find module 'react'" or npm errors
Delete `node_modules` and reinstall: `rm -rf node_modules && npm install`

### Backend shows 422 Unprocessable Entity
FastAPI validation error. Check the `/docs` endpoint to see what the route expects.

### CORS errors in the browser console
This only happens if you're accessing the frontend from a URL that isn't proxied. Make sure you're using `http://localhost:3000` (Vite's server), not opening the HTML file directly.

### "bcrypt" errors on Windows
Run: `pip install bcrypt==4.0.1 --force-reinstall`

---

## Project file reference

| File | What it does |
|------|-------------|
| `backend/main.py` | FastAPI app — all HTTP routes, auth middleware, CORS |
| `backend/ev_engine.py` | Core EV math — takes raw odds, outputs ranked picks |
| `backend/odds_client.py` | All HTTP calls to The Odds API — quota tracking, error handling |
| `backend/utils.py` | Pure math functions — devig, Kelly, EV formula |
| `backend/requirements.txt` | Python package list |
| `backend/.env` | Your secrets — JWT key, API key (never commit this) |
| `frontend/src/App.jsx` | Entire React app — all pages, auth context, components |
| `frontend/src/main.jsx` | React entry point — mounts App into index.html |
| `frontend/index.html` | HTML shell that Vite serves |
| `frontend/vite.config.js` | Dev server config + proxy rules |
| `frontend/package.json` | Node package list |

---

## What's currently mock vs real

| Feature | Status | What to do |
|---------|--------|-----------|
| Login / Signup | **Mock** (any email works) | Replace `AuthProvider` fetch calls as shown in Step 6b |
| Picks feed | **Mock** (hardcoded data) | Replace `handleFetch` in `DashboardPage` as shown in Step 6c |
| Bet history | **Mock** | Call `GET /api/bets` with your token |
| EV math | **Real** | `ev_engine.py` is fully functional — just needs your API key |
| Backend routes | **Real** | All routes exist and work — test them at `localhost:8000/docs` |
| User persistence | **In-memory** | Data resets on server restart — add a DB (SQLite is easiest to start) |

---

## Adding a simple database (SQLite — easiest next step)

When you're ready to persist users and bets across server restarts, SQLite requires zero setup — it's just a file.

Install:
```bash
pip install sqlalchemy
```

This is the only change needed to `requirements.txt`. Then replace `FAKE_USERS` and `FAKE_BETS` in `main.py` with SQLAlchemy models. The `main.py` file has comments marking every place that needs updating.
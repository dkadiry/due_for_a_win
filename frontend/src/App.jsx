/**
 * ============================================================
 * DUE FOR A WIN — Frontend Application
 * ============================================================
 * Framework:   React (hooks-based, no router needed — SPA via
 *              local state machine for page navigation)
 * Styling:     Inline styles + CSS-in-JS via <style> injection.
 *              Design system uses CSS variables for the green/black
 *              terminal theme throughout.
 * Auth:        Mock auth context — swap fetch() calls to your
 *              real FastAPI /auth endpoints when backend is live.
 * Data:        Mock picks data mirrors the exact shape that
 *              ev_engine.py will return from /api/picks.
 *
 * Pages:
 *   "landing"   → Login / Sign-up split screen
 *   "dashboard" → Main picks feed (the money page)
 *   "about"     → Product overview + how the math works
 *   "analytics" → Personal ROI tracker, win/loss history
 *   "settings"  → API key config, sport preferences, account
 *
 * TODO (future sprint):
 *   - Player props page: pull advanced player stats from a
 *     stats provider (e.g. statmuse, sportradar) and run the
 *     same EV/Kelly engine on prop lines.
 *   - Player stat analysis: shot quality (NBA), barrel rate
 *     (MLB), DVOA (NFL), Corsi/xG (NHL/soccer) as inputs to
 *     a regression model for sharper consensus probabilities.
 * ============================================================
 */

import { useState, useEffect, useCallback, createContext, useContext } from "react";

// ─────────────────────────────────────────────────────────────
// DESIGN TOKENS — single source of truth for all colors/sizing
// ─────────────────────────────────────────────────────────────
const T = {
  // Greens — primary accent family
  green900: "#0a1a0a",
  green800: "#0d200d",
  green700: "#112a11",
  green600: "#1a3e1a",
  green500: "#2db56c",   // primary CTA / positive
  green400: "#3fd47f",
  green300: "#6ee89a",
  green200: "#a8f0c0",

  // Blacks — background family
  bg0:  "#020802",       // deepest bg
  bg1:  "#060d06",       // page bg
  bg2:  "#0a140a",       // card bg
  bg3:  "#0e1a0e",       // elevated card
  bg4:  "#1a2e1a",       // borders / dividers

  // Neutrals
  text0: "#e8f5e8",      // primary text
  text1: "#8ab88a",      // secondary text
  text2: "#4a7a4a",      // muted text
  text3: "#2a4a2a",      // very muted

  // Semantic
  red:    "#e85d4a",
  yellow: "#f5c842",
  blue:   "#4a9eff",
  purple: "#9b7bff",

  // Typography
  fontMono: "'Courier New', 'Lucida Console', monospace",
  fontDisplay: "'Georgia', 'Times New Roman', serif",

  // Spacing
  radius: "6px",
  radiusLg: "10px",
};

// ─────────────────────────────────────────────────────────────
// AUTH CONTEXT
// In production: replace mockLogin/mockSignup with fetch()
// calls to POST /auth/login and POST /auth/register on your
// FastAPI backend. JWT tokens should be stored in memory
// (not localStorage — XSS risk) or httpOnly cookies.
// ─────────────────────────────────────────────────────────────
const AuthContext = createContext(null);

function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(false);
  const [authError, setAuthError] = useState("");

  // Mock login — swap this body for: await fetch("/api/auth/login", {...})
  const login = async (email, password) => {
    setAuthLoading(true);
    setAuthError("");
    await new Promise(r => setTimeout(r, 900)); // simulate network
    if (email && password.length >= 4) {
      setUser({
        id: "usr_001",
        email,
        name: email.split("@")[0],
        plan: "pro",           // "free" | "pro" — gates API key usage
        apiKey: "",            // user-stored odds API key
        joinedAt: "2025-01-15",
        totalBets: 47,
        winRate: 0.543,
        roi: 0.112,
      });
    } else {
      setAuthError("Invalid credentials. (Demo: any email + 4+ char password)");
    }
    setAuthLoading(false);
  };

  // Mock signup
  const signup = async (email, password, name) => {
    setAuthLoading(true);
    setAuthError("");
    await new Promise(r => setTimeout(r, 1000));
    if (email && password.length >= 6 && name) {
      setUser({
        id: "usr_" + Math.random().toString(36).slice(2, 7),
        email, name,
        plan: "free",
        apiKey: "",
        joinedAt: new Date().toISOString().split("T")[0],
        totalBets: 0,
        winRate: null,
        roi: null,
      });
    } else {
      setAuthError("Please fill all fields. Password must be 6+ characters.");
    }
    setAuthLoading(false);
  };

  const logout = () => setUser(null);

  const updateUser = (patch) => setUser(prev => ({ ...prev, ...patch }));

  return (
    <AuthContext.Provider value={{ user, login, signup, logout, updateUser, authLoading, authError, setAuthError }}>
      {children}
    </AuthContext.Provider>
  );
}

const useAuth = () => useContext(AuthContext);

// ─────────────────────────────────────────────────────────────
// MOCK DATA
// Shape mirrors what ev_engine.py's /api/picks endpoint returns.
// Each pick = one row from the consensus EV calculation.
// ─────────────────────────────────────────────────────────────
const MOCK_PICKS = [
  { id: "p1", sport: "nfl", game: "Chiefs @ Bills", startET: "Sun Mar 9 · 8:15 PM", market: "h2h", selection: "Kansas City Chiefs", consensusP: 0.5621, winProb: 56.2, fairOdds: 1.779, fanduelDec: 1.92, evPerDollar: 0.0812, kelly: 0.0542, booksUsed: ["betmgm","draftkings","pinnacle","pointsbet"] },
  { id: "p2", sport: "nfl", game: "Chiefs @ Bills", startET: "Sun Mar 9 · 8:15 PM", market: "spreads", selection: "Chiefs -3.5", consensusP: 0.519, winProb: 51.9, fairOdds: 1.927, fanduelDec: 2.05, evPerDollar: 0.0621, kelly: 0.0403, booksUsed: ["betmgm","draftkings","pinnacle"] },
  { id: "p3", sport: "mlb", game: "Yankees @ Red Sox", startET: "Mon Mar 10 · 1:05 PM", market: "h2h", selection: "New York Yankees", consensusP: 0.534, winProb: 53.4, fairOdds: 1.873, fanduelDec: 1.98, evPerDollar: 0.0533, kelly: 0.0352, booksUsed: ["betmgm","caesars","draftkings"] },
  { id: "p4", sport: "epl", game: "Arsenal @ Man City", startET: "Tue Mar 11 · 10:00 AM", market: "h2h", selection: "Arsenal", consensusP: 0.412, winProb: 41.2, fairOdds: 2.427, fanduelDec: 2.70, evPerDollar: 0.0466, kelly: 0.0286, booksUsed: ["bet365","betmgm","pinnacle","unibet"] },
  { id: "p5", sport: "nba", game: "Celtics @ Lakers", startET: "Mon Mar 10 · 7:30 PM", market: "spreads", selection: "Celtics -4.5", consensusP: 0.536, winProb: 53.6, fairOdds: 1.866, fanduelDec: 1.96, evPerDollar: 0.0411, kelly: 0.0268, booksUsed: ["betmgm","caesars","draftkings"] },
  { id: "p6", sport: "nhl", game: "Leafs @ Bruins", startET: "Mon Mar 10 · 7:00 PM", market: "h2h", selection: "Toronto Maple Leafs", consensusP: 0.481, winProb: 48.1, fairOdds: 2.079, fanduelDec: 2.24, evPerDollar: 0.0358, kelly: 0.0214, booksUsed: ["betmgm","draftkings","pinnacle"] },
  { id: "p7", sport: "mlb", game: "Dodgers @ Padres", startET: "Mon Mar 10 · 9:40 PM", market: "totals", selection: "Over 8.5", consensusP: 0.528, winProb: 52.8, fairOdds: 1.894, fanduelDec: 1.95, evPerDollar: 0.0282, kelly: 0.0181, booksUsed: ["betmgm","draftkings"] },
  { id: "p8", sport: "epl", game: "Chelsea @ Liverpool", startET: "Wed Mar 12 · 3:30 PM", market: "h2h", selection: "Draw", consensusP: 0.276, winProb: 27.6, fairOdds: 3.623, fanduelDec: 3.90, evPerDollar: 0.0248, kelly: 0.012, booksUsed: ["bet365","unibet","pinnacle"] },
  { id: "p9", sport: "nba", game: "Heat @ Knicks", startET: "Tue Mar 11 · 7:30 PM", market: "h2h", selection: "Miami Heat", consensusP: 0.461, winProb: 46.1, fairOdds: 2.169, fanduelDec: 2.28, evPerDollar: 0.0221, kelly: 0.013, booksUsed: ["betmgm","caesars"] },
  { id: "p10", sport: "nhl", game: "Rangers @ Penguins", startET: "Tue Mar 11 · 7:00 PM", market: "spreads", selection: "Rangers -0.5 (PL)", consensusP: 0.502, winProb: 50.2, fairOdds: 1.992, fanduelDec: 2.05, evPerDollar: 0.0171, kelly: 0.0108, booksUsed: ["betmgm","draftkings","pinnacle"] },
];

// Mock bet history for the Analytics page
const MOCK_HISTORY = [
  { date: "2025-03-01", game: "Chiefs @ Raiders", selection: "Chiefs ML", odds: "+145", stake: 50, result: "win", pnl: 72.5 },
  { date: "2025-03-02", game: "Celtics @ Nets", selection: "Celtics -7.5", odds: "-110", stake: 55, result: "win", pnl: 50 },
  { date: "2025-03-03", game: "Yankees @ Orioles", selection: "Over 7.5", odds: "-115", stake: 57.5, result: "loss", pnl: -57.5 },
  { date: "2025-03-04", game: "Arsenal @ Spurs", selection: "Arsenal ML", odds: "+120", stake: 40, result: "win", pnl: 48 },
  { date: "2025-03-05", game: "Leafs @ Habs", selection: "Leafs ML", odds: "-130", stake: 65, result: "loss", pnl: -65 },
  { date: "2025-03-06", game: "Dodgers @ Giants", selection: "Dodgers -1.5", odds: "+105", stake: 50, result: "win", pnl: 52.5 },
  { date: "2025-03-07", game: "Heat @ Bucks", selection: "Heat +5.5", odds: "-108", stake: 54, result: "win", pnl: 50 },
  { date: "2025-03-08", game: "Patriots @ Jets", selection: "Patriots ML", odds: "+180", stake: 30, result: "loss", pnl: -30 },
];

// ─────────────────────────────────────────────────────────────
// SPORT CONFIG — icons, colors, display labels for each sport
// ─────────────────────────────────────────────────────────────
const SPORTS = {
  nfl:  { label: "NFL",  icon: "🏈", color: T.red },
  nba:  { label: "NBA",  icon: "🏀", color: T.yellow },
  mlb:  { label: "MLB",  icon: "⚾", color: T.blue },
  nhl:  { label: "NHL",  icon: "🏒", color: T.purple },
  epl:  { label: "EPL",  icon: "⚽", color: T.green500 },
};

const MARKET_LABELS = {
  h2h:     "Moneyline",
  spreads: "Spread",
  totals:  "Total",
};

// ─────────────────────────────────────────────────────────────
// UTILITY FUNCTIONS
// ─────────────────────────────────────────────────────────────

/** Convert decimal odds to American format (+150, -110, etc.) */
function decToAmerican(dec) {
  if (!dec || dec <= 1) return "—";
  if (dec >= 2.0) return `+${Math.round((dec - 1) * 100)}`;
  return `${Math.round(-100 / (dec - 1))}`;
}

/** Map an EV percentage to a traffic-light color */
function evColor(ev) {
  if (ev >= 0.06) return T.green500;
  if (ev >= 0.03) return T.yellow;
  return T.red;
}

/** Cumulative P&L from history array */
function cumulativePnL(history) {
  let running = 0;
  return history.map(h => { running += h.pnl; return running; });
}

// ─────────────────────────────────────────────────────────────
// SHARED UI PRIMITIVES
// ─────────────────────────────────────────────────────────────

/** Green "pill" button */
function Btn({ children, onClick, variant = "primary", disabled, small }) {
  const styles = {
    primary: { bg: T.green500, color: "#000", border: "none" },
    ghost:   { bg: "transparent", color: T.green500, border: `1px solid ${T.green500}` },
    muted:   { bg: T.bg3, color: T.text1, border: `1px solid ${T.bg4}` },
    danger:  { bg: "transparent", color: T.red, border: `1px solid ${T.red}` },
  }[variant];
  return (
    <button onClick={onClick} disabled={disabled} style={{
      background: disabled ? T.bg3 : styles.bg,
      color: disabled ? T.text2 : styles.color,
      border: disabled ? `1px solid ${T.bg4}` : styles.border,
      borderRadius: T.radius,
      padding: small ? "5px 12px" : "9px 20px",
      cursor: disabled ? "not-allowed" : "pointer",
      fontSize: small ? 11 : 13,
      fontFamily: T.fontMono,
      fontWeight: 700,
      letterSpacing: "0.07em",
      transition: "all 0.15s",
      whiteSpace: "nowrap",
    }}>
      {children}
    </button>
  );
}

/** Monospace label above a value — used in stat cards */
function StatLabel({ children }) {
  return <div style={{ color: T.text2, fontSize: 10, letterSpacing: "0.1em", fontFamily: T.fontMono, marginBottom: 5 }}>{children}</div>;
}

/** Colored sport badge */
function SportBadge({ sport }) {
  const m = SPORTS[sport] || { label: sport, icon: "🎯", color: T.text1 };
  return (
    <span style={{
      display: "inline-flex", alignItems: "center", gap: 4,
      background: `${m.color}18`, border: `1px solid ${m.color}35`,
      color: m.color, borderRadius: 4, padding: "2px 8px",
      fontSize: 11, fontWeight: 700, letterSpacing: "0.07em",
      fontFamily: T.fontMono,
    }}>
      {m.icon} {m.label}
    </span>
  );
}

/** Market type badge (ML, Spread, Total) */
function MarketBadge({ market }) {
  const colors = { h2h: T.purple, spreads: T.blue, totals: T.yellow };
  const c = colors[market] || T.text1;
  return (
    <span style={{
      display: "inline-block",
      background: `${c}18`, border: `1px solid ${c}35`,
      color: c, borderRadius: 4, padding: "2px 8px",
      fontSize: 11, letterSpacing: "0.05em", fontFamily: T.fontMono,
    }}>
      {MARKET_LABELS[market] || market}
    </span>
  );
}

/** Horizontal EV progress bar with colored fill */
function EVBar({ ev }) {
  const pct = Math.min(Math.max(ev * 100, 0), 20);
  const c = evColor(ev);
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{ width: 60, height: 5, background: T.bg4, borderRadius: 3, overflow: "hidden" }}>
        <div style={{
          width: `${(pct / 20) * 100}%`, height: "100%",
          background: c, borderRadius: 3,
          boxShadow: `0 0 6px ${c}80`,
          transition: "width 0.5s ease",
        }} />
      </div>
      <span style={{ color: c, fontFamily: T.fontMono, fontSize: 13, fontWeight: 700 }}>
        {ev > 0 ? "+" : ""}{(ev * 100).toFixed(1)}%
      </span>
    </div>
  );
}

/** Five-dot Kelly fraction indicator */
function KellyDots({ kelly }) {
  const filled = Math.min(Math.floor((kelly * 100) / 2), 5);
  return (
    <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
      {[...Array(5)].map((_, i) => (
        <div key={i} style={{
          width: 7, height: 7, borderRadius: "50%",
          background: i < filled ? T.green500 : T.bg4,
          border: `1px solid ${i < filled ? T.green500 : T.bg4}`,
          boxShadow: i < filled ? `0 0 4px ${T.green500}60` : "none",
        }} />
      ))}
      <span style={{ color: T.text2, fontSize: 11, fontFamily: T.fontMono, marginLeft: 3 }}>
        {(kelly * 100).toFixed(1)}%
      </span>
    </div>
  );
}

/** Filter chip toggle */
function Chip({ label, active, onClick, color }) {
  const c = color || T.green500;
  return (
    <button onClick={onClick} style={{
      background: active ? `${c}20` : "transparent",
      border: `1px solid ${active ? c : T.bg4}`,
      color: active ? c : T.text2,
      borderRadius: T.radius, padding: "5px 13px",
      fontSize: 11, cursor: "pointer",
      fontFamily: T.fontMono, letterSpacing: "0.06em",
      transition: "all 0.15s",
    }}>
      {label}
    </button>
  );
}

/** Top scrolling ticker bar */
function Ticker({ picks }) {
  const items = picks
    .filter(p => p.evPerDollar > 0.02)
    .map(p => `${p.game}  ·  ${p.selection}  ·  EV +${(p.evPerDollar * 100).toFixed(1)}%`)
    .join("          ◆          ");
  if (!items) return null;
  return (
    <div style={{
      background: T.bg0, borderBottom: `1px solid ${T.bg4}`,
      overflow: "hidden", height: 26, display: "flex", alignItems: "center",
    }}>
      <div style={{
        color: T.green500, fontSize: 10, fontFamily: T.fontMono,
        letterSpacing: "0.06em", whiteSpace: "nowrap",
        animation: "ticker 50s linear infinite",
        paddingLeft: "100%",
      }}>
        {items}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────
// NAVIGATION SIDEBAR
// ─────────────────────────────────────────────────────────────
function Sidebar({ page, setPage, user, logout }) {
  const navItems = [
    { id: "dashboard", icon: "◈", label: "Picks Feed" },
    { id: "analytics", icon: "◉", label: "My Analytics" },
    { id: "about",     icon: "◎", label: "How It Works" },
    { id: "settings",  icon: "◐", label: "Settings" },
  ];

  return (
    <div style={{
      width: 200,
      background: T.bg0,
      borderRight: `1px solid ${T.bg4}`,
      display: "flex",
      flexDirection: "column",
      padding: "20px 0",
      flexShrink: 0,
    }}>
      {/* Logo */}
      <div style={{ padding: "0 20px 24px", borderBottom: `1px solid ${T.bg4}` }}>
        <div style={{
          fontSize: 14, fontWeight: 900, fontFamily: T.fontMono,
          letterSpacing: "0.12em", color: T.green500,
          textShadow: `0 0 12px ${T.green500}60`,
        }}>
          DUE_FOR_A_WIN
        </div>
        <div style={{ color: T.text2, fontSize: 9, letterSpacing: "0.1em", marginTop: 3 }}>+EV ENGINE v2.0</div>
      </div>

      {/* Nav */}
      <nav style={{ flex: 1, padding: "16px 8px" }}>
        {navItems.map(item => {
          const active = page === item.id;
          return (
            <button key={item.id} onClick={() => setPage(item.id)} style={{
              display: "flex", alignItems: "center", gap: 10,
              width: "100%", padding: "10px 12px",
              background: active ? `${T.green500}15` : "transparent",
              border: `1px solid ${active ? T.green500 + "40" : "transparent"}`,
              borderRadius: T.radius,
              color: active ? T.green500 : T.text2,
              cursor: "pointer", marginBottom: 2,
              fontFamily: T.fontMono, fontSize: 12,
              letterSpacing: "0.06em",
              transition: "all 0.15s",
              textAlign: "left",
            }}>
              <span style={{ fontSize: 14 }}>{item.icon}</span>
              {item.label}
            </button>
          );
        })}
      </nav>

      {/* User info at bottom */}
      <div style={{ padding: "16px 12px", borderTop: `1px solid ${T.bg4}` }}>
        <div style={{
          background: T.bg2, borderRadius: T.radius,
          padding: "10px 12px", marginBottom: 8,
        }}>
          <div style={{ color: T.text0, fontSize: 12, fontFamily: T.fontMono, marginBottom: 2 }}>
            {user?.name}
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span style={{
              background: user?.plan === "pro" ? `${T.green500}20` : `${T.yellow}20`,
              border: `1px solid ${user?.plan === "pro" ? T.green500 + "50" : T.yellow + "50"}`,
              color: user?.plan === "pro" ? T.green500 : T.yellow,
              fontSize: 9, fontFamily: T.fontMono, letterSpacing: "0.1em",
              padding: "1px 6px", borderRadius: 3,
            }}>
              {user?.plan?.toUpperCase()}
            </span>
          </div>
        </div>
        <Btn variant="muted" small onClick={logout}>⎋ Sign Out</Btn>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────
// PAGE: LANDING (Login / Signup)
// This is what unauthenticated users see. Split-screen design:
// left = brand/value prop, right = auth form.
// ─────────────────────────────────────────────────────────────
function LandingPage() {
  const { login, signup, authLoading, authError, setAuthError } = useAuth();
  const [mode, setMode] = useState("login");         // "login" | "signup"
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");

  const handleSubmit = () => {
    setAuthError("");
    if (mode === "login") login(email, password);
    else signup(email, password, name);
  };

  const inputStyle = {
    width: "100%", background: T.bg2,
    border: `1px solid ${T.bg4}`,
    color: T.text0, borderRadius: T.radius,
    padding: "11px 14px", fontSize: 13,
    fontFamily: T.fontMono, outline: "none",
    transition: "border-color 0.15s",
  };

  return (
    <div style={{
      minHeight: "100vh", background: T.bg1,
      display: "flex",
    }}>
      {/* Left panel — brand */}
      <div style={{
        flex: 1, background: T.bg0,
        borderRight: `1px solid ${T.bg4}`,
        display: "flex", flexDirection: "column",
        justifyContent: "center", padding: "60px 56px",
        position: "relative", overflow: "hidden",
      }}>
        {/* Grid background decoration */}
        <div style={{
          position: "absolute", inset: 0,
          backgroundImage: `linear-gradient(${T.bg4}25 1px, transparent 1px), linear-gradient(90deg, ${T.bg4}25 1px, transparent 1px)`,
          backgroundSize: "40px 40px",
          opacity: 0.4,
        }} />

        <div style={{ position: "relative" }}>
          <div style={{
            fontSize: 11, fontFamily: T.fontMono, letterSpacing: "0.15em",
            color: T.green500, marginBottom: 16,
          }}>
            ◈ SPORTS BETTING EDGE ENGINE
          </div>
          <h1 style={{
            fontSize: 42, fontWeight: 900, lineHeight: 1.1,
            fontFamily: T.fontDisplay, color: T.text0, marginBottom: 20,
          }}>
            Due for a<br />
            <span style={{ color: T.green500, textShadow: `0 0 30px ${T.green500}50` }}>Win.</span>
          </h1>
          <p style={{
            color: T.text1, fontSize: 15, lineHeight: 1.7,
            maxWidth: 360, marginBottom: 36, fontFamily: T.fontMono,
          }}>
            We compare FanDuel's lines against the consensus of every major sportsbook — and show you only the bets where the math is on your side.
          </p>

          {/* Feature list */}
          {[
            ["◈", "Positive EV filtering across NFL, NBA, MLB, NHL & EPL"],
            ["◉", "Kelly Criterion bet sizing to protect your bankroll"],
            ["◎", "Multi-book consensus devigging removes house edge bias"],
            ["◐", "Real-time odds via The Odds API"],
          ].map(([icon, text]) => (
            <div key={text} style={{
              display: "flex", gap: 12, marginBottom: 14,
              alignItems: "flex-start",
            }}>
              <span style={{ color: T.green500, fontSize: 14, marginTop: 1 }}>{icon}</span>
              <span style={{ color: T.text1, fontSize: 13, fontFamily: T.fontMono, lineHeight: 1.5 }}>{text}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Right panel — auth form */}
      <div style={{
        width: 420, display: "flex", flexDirection: "column",
        justifyContent: "center", padding: "60px 48px",
      }}>
        <div style={{ marginBottom: 32 }}>
          <h2 style={{
            fontSize: 22, fontWeight: 900, fontFamily: T.fontMono,
            color: T.text0, letterSpacing: "0.08em", marginBottom: 6,
          }}>
            {mode === "login" ? "SIGN IN" : "CREATE ACCOUNT"}
          </h2>
          <div style={{ color: T.text2, fontSize: 12, fontFamily: T.fontMono }}>
            {mode === "login" ? "Enter your credentials to access your picks." : "Join free. No credit card required."}
          </div>
        </div>

        {/* Mode toggle */}
        <div style={{
          display: "flex", background: T.bg2,
          borderRadius: T.radius, padding: 3, marginBottom: 28,
          border: `1px solid ${T.bg4}`,
        }}>
          {["login", "signup"].map(m => (
            <button key={m} onClick={() => { setMode(m); setAuthError(""); }} style={{
              flex: 1, padding: "7px 0",
              background: mode === m ? T.green500 : "transparent",
              color: mode === m ? "#000" : T.text2,
              border: "none", borderRadius: 4, cursor: "pointer",
              fontFamily: T.fontMono, fontSize: 11,
              fontWeight: 700, letterSpacing: "0.1em",
              transition: "all 0.2s",
            }}>
              {m === "login" ? "SIGN IN" : "SIGN UP"}
            </button>
          ))}
        </div>

        {/* Fields */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14, marginBottom: 20 }}>
          {mode === "signup" && (
            <div>
              <StatLabel>NAME</StatLabel>
              <input style={inputStyle} placeholder="Your name" value={name} onChange={e => setName(e.target.value)} />
            </div>
          )}
          <div>
            <StatLabel>EMAIL</StatLabel>
            <input style={inputStyle} type="email" placeholder="you@example.com" value={email} onChange={e => setEmail(e.target.value)} />
          </div>
          <div>
            <StatLabel>PASSWORD</StatLabel>
            <input style={inputStyle} type="password" placeholder="••••••••" value={password} onChange={e => setPassword(e.target.value)}
              onKeyDown={e => e.key === "Enter" && handleSubmit()} />
          </div>
        </div>

        {authError && (
          <div style={{
            background: `${T.red}15`, border: `1px solid ${T.red}40`,
            color: T.red, borderRadius: T.radius,
            padding: "10px 14px", fontSize: 12, fontFamily: T.fontMono,
            marginBottom: 16,
          }}>
            ⚠ {authError}
          </div>
        )}

        <Btn onClick={handleSubmit} disabled={authLoading}>
          {authLoading ? "⟳ LOADING..." : mode === "login" ? "SIGN IN →" : "CREATE ACCOUNT →"}
        </Btn>

        <div style={{
          marginTop: 28, padding: "14px", background: T.bg2,
          borderRadius: T.radius, border: `1px solid ${T.bg4}`,
          fontSize: 11, color: T.text2, fontFamily: T.fontMono, lineHeight: 1.6,
        }}>
          <span style={{ color: T.green500 }}>Demo:</span> any email + any password (4+ chars) to sign in.
        </div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────
// PAGE: DASHBOARD — The main picks feed
// ─────────────────────────────────────────────────────────────

/** Single expandable pick card */
function PickCard({ pick, rank }) {
  const [expanded, setExpanded] = useState(false);
  const american = decToAmerican(pick.fanduelDec);
  const fairAmerican = decToAmerican(pick.fairOdds);
  const c = evColor(pick.evPerDollar);
  const isBest = rank === 1;

  return (
    <div
      onClick={() => setExpanded(e => !e)}
      style={{
        background: isBest ? T.bg3 : T.bg2,
        border: `1px solid ${isBest ? T.green500 + "30" : T.bg4}`,
        borderLeft: `3px solid ${c}`,
        borderRadius: T.radiusLg,
        padding: "16px 20px",
        cursor: "pointer",
        marginBottom: 8,
        position: "relative",
        transition: "background 0.15s",
        animation: `fadeIn 0.3s ease ${rank * 0.04}s both`,
        boxShadow: isBest ? `0 0 24px ${T.green500}08` : "none",
      }}
    >
      {/* Top pick badge */}
      {isBest && (
        <div style={{
          position: "absolute", top: -11, right: 14,
          background: T.green500, color: "#000",
          fontSize: 9, fontWeight: 900, letterSpacing: "0.12em",
          padding: "3px 9px", borderRadius: 3,
          fontFamily: T.fontMono,
        }}>
          ★ BEST PICK TODAY
        </div>
      )}

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 12 }}>
        {/* Left: game info */}
        <div style={{ flex: 1, minWidth: 180 }}>
          <div style={{ display: "flex", gap: 6, marginBottom: 8, flexWrap: "wrap" }}>
            <SportBadge sport={pick.sport} />
            <MarketBadge market={pick.market} />
          </div>
          <div style={{ color: T.text0, fontSize: 16, fontWeight: 700, fontFamily: T.fontMono, marginBottom: 3 }}>
            {pick.selection}
          </div>
          <div style={{ color: T.text2, fontSize: 12, fontFamily: T.fontMono }}>
            {pick.game} · {pick.startET}
          </div>
        </div>

        {/* Right: key numbers */}
        <div style={{ display: "flex", gap: 24, alignItems: "center", flexWrap: "wrap" }}>
          <div style={{ textAlign: "right" }}>
            <StatLabel>FANDUEL</StatLabel>
            <div style={{ color: T.text0, fontSize: 22, fontWeight: 900, fontFamily: T.fontMono }}>
              {american}
            </div>
          </div>
          <div style={{ textAlign: "right" }}>
            <StatLabel>FAIR VALUE</StatLabel>
            <div style={{ color: T.green400, fontSize: 16, fontFamily: T.fontMono }}>
              {fairAmerican}
            </div>
          </div>
          <div>
            <StatLabel>EDGE</StatLabel>
            <EVBar ev={pick.evPerDollar} />
          </div>
        </div>
      </div>

      {/* Expanded detail row */}
      {expanded && (
        <div style={{
          marginTop: 16, paddingTop: 16,
          borderTop: `1px solid ${T.bg4}`,
          display: "grid",
          gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))",
          gap: 14,
          animation: "fadeIn 0.2s ease",
        }}>
          <div>
            <StatLabel>WIN PROBABILITY</StatLabel>
            <div style={{ color: T.text0, fontSize: 20, fontWeight: 900, fontFamily: T.fontMono }}>{pick.winProb}%</div>
          </div>
          <div>
            <StatLabel>KELLY STAKE SIZE</StatLabel>
            <KellyDots kelly={pick.kelly} />
          </div>
          <div>
            <StatLabel>FD DECIMAL ODDS</StatLabel>
            <div style={{ color: T.green400, fontFamily: T.fontMono, fontSize: 14 }}>{pick.fanduelDec}</div>
          </div>
          <div>
            <StatLabel>CONSENSUS PROB</StatLabel>
            <div style={{ color: T.green400, fontFamily: T.fontMono, fontSize: 14 }}>{(pick.consensusP * 100).toFixed(1)}%</div>
          </div>
          <div style={{ gridColumn: "1 / -1" }}>
            <StatLabel>BOOKS USED FOR CONSENSUS</StatLabel>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 4 }}>
              {pick.booksUsed.map(b => (
                <span key={b} style={{
                  background: T.bg1, border: `1px solid ${T.bg4}`,
                  color: T.text1, borderRadius: 4, padding: "2px 8px",
                  fontSize: 11, fontFamily: T.fontMono,
                }}>{b}</span>
              ))}
            </div>
          </div>
        </div>
      )}

      <div style={{ color: T.text3, fontSize: 10, fontFamily: T.fontMono, textAlign: "right", marginTop: 8 }}>
        {expanded ? "▲ collapse" : "▼ details"}
      </div>
    </div>
  );
}

function DashboardPage() {
  const [sportFilter, setSportFilter] = useState("all");
  const [marketFilter, setMarketFilter] = useState("all");
  const [minEV, setMinEV] = useState(0.01);
  const [sortBy, setSortBy] = useState("ev");
  const [fetching, setFetching] = useState(false);
  const [lastFetch, setLastFetch] = useState("Demo Mode");
  const { user } = useAuth();

  // Filter + sort picks
  const visible = MOCK_PICKS
    .filter(p => sportFilter === "all" || p.sport === sportFilter)
    .filter(p => marketFilter === "all" || p.market === marketFilter)
    .filter(p => p.evPerDollar >= minEV)
    .sort((a, b) => {
      if (sortBy === "ev")      return b.evPerDollar - a.evPerDollar;
      if (sortBy === "kelly")   return b.kelly - a.kelly;
      if (sortBy === "winprob") return b.winProb - a.winProb;
      return 0;
    });

  const positivePicks = MOCK_PICKS.filter(p => p.evPerDollar > 0);
  const avgEV = positivePicks.reduce((s, p) => s + p.evPerDollar, 0) / (positivePicks.length || 1);
  const best = MOCK_PICKS.reduce((a, b) => a.evPerDollar > b.evPerDollar ? a : b, MOCK_PICKS[0]);

  // In production: call GET /api/picks with Authorization header
  const handleFetch = async () => {
    if (!user?.apiKey && user?.plan !== "pro") {
      alert("Add your API key in Settings to fetch live odds.");
      return;
    }
    setFetching(true);
    await new Promise(r => setTimeout(r, 1600));
    setLastFetch(new Date().toLocaleTimeString());
    setFetching(false);
  };

  return (
    <div style={{ flex: 1, overflow: "auto", display: "flex", flexDirection: "column" }}>
      {/* Header bar */}
      <div style={{
        padding: "20px 28px",
        borderBottom: `1px solid ${T.bg4}`,
        background: T.bg0,
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12, marginBottom: 20 }}>
          <div>
            <h2 style={{ color: T.text0, fontFamily: T.fontMono, fontSize: 16, fontWeight: 900, letterSpacing: "0.1em", marginBottom: 3 }}>
              ◈ PICKS FEED
            </h2>
            <div style={{ color: T.text2, fontSize: 11, fontFamily: T.fontMono }}>
              {lastFetch === "Demo Mode" ? "SHOWING MOCK DATA" : `LAST FETCH: ${lastFetch}`} · TARGET BOOK: FANDUEL
            </div>
          </div>
          <Btn onClick={handleFetch} disabled={fetching}>
            {fetching ? "⟳ FETCHING ODDS..." : "⟳ REFRESH ODDS"}
          </Btn>
        </div>

        {/* Stat strip */}
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          {[
            { label: "+EV PICKS",   value: positivePicks.length,              accent: T.green500 },
            { label: "AVG EDGE",    value: `+${(avgEV*100).toFixed(1)}%`,     accent: T.yellow },
            { label: "BEST EDGE",   value: `+${(best.evPerDollar*100).toFixed(1)}%`, accent: T.purple },
            { label: "SPORTS",      value: [...new Set(MOCK_PICKS.map(p=>p.sport))].map(s=>SPORTS[s]?.icon||"?").join(" "), accent: T.blue },
          ].map(({ label, value, accent }) => (
            <div key={label} style={{
              background: T.bg2, border: `1px solid ${T.bg4}`,
              borderTop: `2px solid ${accent}`,
              borderRadius: T.radius, padding: "12px 18px", flex: 1, minWidth: 100,
            }}>
              <StatLabel>{label}</StatLabel>
              <div style={{ color: T.text0, fontSize: 22, fontWeight: 900, fontFamily: T.fontMono }}>{value}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Filters */}
      <div style={{
        padding: "10px 28px", borderBottom: `1px solid ${T.bg4}`,
        display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center",
        background: T.bg1,
      }}>
        <span style={{ color: T.text2, fontSize: 10, fontFamily: T.fontMono, marginRight: 2 }}>SPORT:</span>
        <Chip label="ALL" active={sportFilter==="all"} onClick={()=>setSportFilter("all")} />
        {Object.entries(SPORTS).map(([key, s]) => (
          <Chip key={key} label={`${s.icon} ${s.label}`} active={sportFilter===key} onClick={()=>setSportFilter(key)} color={s.color} />
        ))}

        <div style={{ width: 1, height: 18, background: T.bg4, margin: "0 6px" }} />

        <span style={{ color: T.text2, fontSize: 10, fontFamily: T.fontMono, marginRight: 2 }}>MARKET:</span>
        {[["all","ALL"],["h2h","ML"],["spreads","SPR"],["totals","TOT"]].map(([v,l]) => (
          <Chip key={v} label={l} active={marketFilter===v} onClick={()=>setMarketFilter(v)} color={T.purple} />
        ))}

        <div style={{ width: 1, height: 18, background: T.bg4, margin: "0 6px" }} />

        <span style={{ color: T.text2, fontSize: 10, fontFamily: T.fontMono, marginRight: 2 }}>SORT:</span>
        {[["ev","EV ↓"],["kelly","KELLY ↓"],["winprob","WIN% ↓"]].map(([v,l]) => (
          <Chip key={v} label={l} active={sortBy===v} onClick={()=>setSortBy(v)} color={T.yellow} />
        ))}

        <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ color: T.text2, fontSize: 10, fontFamily: T.fontMono }}>MIN EV:</span>
          <input type="range" min="0" max="0.05" step="0.005" value={minEV}
            onChange={e => setMinEV(parseFloat(e.target.value))}
            style={{ width: 80, accentColor: T.green500 }} />
          <span style={{ color: T.green500, fontSize: 12, fontFamily: T.fontMono, minWidth: 34 }}>
            {(minEV*100).toFixed(1)}%
          </span>
        </div>
      </div>

      {/* Picks list */}
      <div style={{ padding: "20px 28px", flex: 1 }}>
        {visible.length === 0 ? (
          <div style={{ textAlign: "center", padding: "60px 20px", color: T.text3 }}>
            <div style={{ fontSize: 36, marginBottom: 10 }}>◎</div>
            <div style={{ fontFamily: T.fontMono, fontSize: 13, letterSpacing: "0.1em" }}>NO PICKS MATCH YOUR FILTERS</div>
            <div style={{ fontSize: 11, marginTop: 6 }}>Lower the min EV slider or widen your sport/market filters</div>
          </div>
        ) : (
          <>
            <div style={{ color: T.text2, fontSize: 10, fontFamily: T.fontMono, marginBottom: 12, letterSpacing: "0.08em" }}>
              {visible.length} PICKS · CLICK ANY ROW TO EXPAND DETAILS
            </div>
            {visible.map((pick, i) => <PickCard key={pick.id} pick={pick} rank={i + 1} />)}
          </>
        )}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────
// PAGE: ABOUT — How the engine works
// ─────────────────────────────────────────────────────────────
function AboutPage() {
  const sections = [
    {
      icon: "◈",
      title: "What is Due For A Win?",
      body: `Due For A Win is a +EV (positive expected value) sports betting tool that scans odds across every major US sportsbook and surfaces bets where FanDuel is offering you more than your true probability of winning warrants. When the expected return per dollar bet is positive, the math works in your favor over the long run.`,
    },
    {
      icon: "◉",
      title: "How consensus devigging works",
      body: `Every sportsbook bakes a "vig" (house margin) into their odds. We remove it using proportional devigging — converting decimal odds to implied probabilities, then normalizing them to sum to 1.0. We do this across every book except FanDuel, average the results to get a consensus "true probability," then compare it to what FanDuel is actually paying out.`,
    },
    {
      icon: "◎",
      title: "Expected Value (EV)",
      body: `EV per $1 = P(win) × (decimal_odds − 1) − P(lose)\n\nIf this number is positive, you're getting paid more than your true odds on average. A +5% EV means that for every $100 wagered on these picks over time, you'd expect to profit $5. EV betting is a long-run strategy — variance is real, but the edge compounds.`,
    },
    {
      icon: "◐",
      title: "Kelly Criterion bet sizing",
      body: `Kelly Fraction = (P × b − (1−P)) / b,  where b = decimal_odds − 1\n\nKelly tells you what fraction of your bankroll to bet to maximize long-run growth. We show fractional Kelly (the dots indicator) — typically you'd bet 25–50% of the full Kelly to reduce variance while keeping the edge.`,
    },
    {
      icon: "◈",
      title: "Data source",
      body: `Live odds are pulled from The Odds API (the-odds-api.com), which aggregates lines from 40+ bookmakers in real-time. You need your own API key (free tier: 500 requests/month, paid tiers available). The engine fetches moneyline, spread, and totals markets for NFL, NBA, MLB, NHL, and EPL.`,
    },
    {
      icon: "◉",
      title: "Coming soon: Player Props & Advanced Stats",
      body: `The next major feature will layer in player-level analysis — pulling advanced stats (NBA: true shooting %, assist %, usage rate; MLB: xBA, barrel rate, K%; NFL: DVOA, air yards; NHL: Corsi, xG; Soccer: xA, progressive passes) and running the same EV engine on player prop markets. This gives a massive edge since player props are typically less sharp than game markets.`,
    },
  ];

  return (
    <div style={{ flex: 1, overflow: "auto", padding: "32px 28px" }}>
      <div style={{ maxWidth: 720 }}>
        <div style={{ marginBottom: 36 }}>
          <div style={{ color: T.green500, fontFamily: T.fontMono, fontSize: 11, letterSpacing: "0.12em", marginBottom: 10 }}>
            ◎ HOW IT WORKS
          </div>
          <h1 style={{ color: T.text0, fontFamily: T.fontDisplay, fontSize: 32, fontWeight: 900, marginBottom: 12 }}>
            The Math Behind the Edge
          </h1>
          <p style={{ color: T.text1, fontFamily: T.fontMono, fontSize: 13, lineHeight: 1.8 }}>
            This tool doesn't predict winners. It finds bets where the price is wrong — where the market is giving you better odds than your true probability warrants. That's the edge.
          </p>
        </div>

        {sections.map((s, i) => (
          <div key={i} style={{
            background: T.bg2, border: `1px solid ${T.bg4}`,
            borderLeft: `3px solid ${T.green500}`,
            borderRadius: T.radiusLg, padding: "22px 24px", marginBottom: 14,
            animation: `fadeIn 0.3s ease ${i * 0.07}s both`,
          }}>
            <div style={{ display: "flex", gap: 12, marginBottom: 10, alignItems: "center" }}>
              <span style={{ color: T.green500, fontSize: 16 }}>{s.icon}</span>
              <h3 style={{ color: T.text0, fontFamily: T.fontMono, fontSize: 14, fontWeight: 900, letterSpacing: "0.06em" }}>
                {s.title}
              </h3>
            </div>
            <p style={{
              color: T.text1, fontFamily: T.fontMono, fontSize: 12,
              lineHeight: 1.9, whiteSpace: "pre-line",
            }}>
              {s.body}
            </p>
          </div>
        ))}

        {/* Disclaimer */}
        <div style={{
          background: `${T.yellow}10`, border: `1px solid ${T.yellow}30`,
          borderRadius: T.radius, padding: "16px 20px", marginTop: 8,
        }}>
          <div style={{ color: T.yellow, fontSize: 11, fontFamily: T.fontMono, letterSpacing: "0.08em", marginBottom: 6 }}>
            ⚠ DISCLAIMER
          </div>
          <p style={{ color: T.text1, fontSize: 12, fontFamily: T.fontMono, lineHeight: 1.7 }}>
            This tool is for informational and educational purposes. Sports betting involves real financial risk. Past EV doesn't guarantee future results. Never bet more than you can afford to lose. Know your local regulations.
          </p>
        </div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────
// PAGE: ANALYTICS — Personal ROI tracker
// Shows the user's bet history, running P&L, win rate stats.
// In production: data comes from GET /api/user/bets (your DB).
// ─────────────────────────────────────────────────────────────
function AnalyticsPage() {
  const { user } = useAuth();
  const history = MOCK_HISTORY;
  const cumPnL = cumulativePnL(history);
  const wins = history.filter(h => h.result === "win").length;
  const totalStaked = history.reduce((s, h) => s + h.stake, 0);
  const totalPnL = history.reduce((s, h) => s + h.pnl, 0);
  const roi = totalStaked > 0 ? (totalPnL / totalStaked) * 100 : 0;

  // Mini sparkline via SVG
  const chartH = 80, chartW = 400;
  const min = Math.min(...cumPnL, 0);
  const max = Math.max(...cumPnL, 1);
  const pts = cumPnL.map((v, i) => {
    const x = (i / (cumPnL.length - 1)) * chartW;
    const y = chartH - ((v - min) / (max - min)) * chartH;
    return `${x},${y}`;
  }).join(" ");

  return (
    <div style={{ flex: 1, overflow: "auto", padding: "32px 28px" }}>
      <div style={{ marginBottom: 28 }}>
        <div style={{ color: T.green500, fontFamily: T.fontMono, fontSize: 11, letterSpacing: "0.12em", marginBottom: 8 }}>◉ MY ANALYTICS</div>
        <h2 style={{ color: T.text0, fontFamily: T.fontMono, fontSize: 18, fontWeight: 900, letterSpacing: "0.08em" }}>
          {user?.name}'s Bet Tracker
        </h2>
        <p style={{ color: T.text2, fontSize: 12, fontFamily: T.fontMono, marginTop: 4 }}>
          Demo data — wire to your real bet log when backend is connected
        </p>
      </div>

      {/* Stat strip */}
      <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 24 }}>
        {[
          { label: "TOTAL BETS",   value: history.length,           accent: T.green500 },
          { label: "WIN RATE",     value: `${((wins/history.length)*100).toFixed(0)}%`, accent: T.yellow },
          { label: "TOTAL P&L",    value: `$${totalPnL.toFixed(2)}`, accent: totalPnL >= 0 ? T.green500 : T.red },
          { label: "ROI",          value: `${roi.toFixed(1)}%`,      accent: roi >= 0 ? T.green500 : T.red },
          { label: "TOTAL STAKED", value: `$${totalStaked}`,         accent: T.blue },
        ].map(({ label, value, accent }) => (
          <div key={label} style={{
            background: T.bg2, border: `1px solid ${T.bg4}`,
            borderTop: `2px solid ${accent}`,
            borderRadius: T.radius, padding: "12px 18px", flex: 1, minWidth: 100,
          }}>
            <StatLabel>{label}</StatLabel>
            <div style={{ color: T.text0, fontSize: 20, fontWeight: 900, fontFamily: T.fontMono }}>{value}</div>
          </div>
        ))}
      </div>

      {/* P&L Sparkline */}
      <div style={{
        background: T.bg2, border: `1px solid ${T.bg4}`,
        borderRadius: T.radiusLg, padding: "20px 24px", marginBottom: 24,
      }}>
        <StatLabel>CUMULATIVE P&L</StatLabel>
        <svg viewBox={`0 0 ${chartW} ${chartH}`} style={{ width: "100%", height: 80, display: "block", marginTop: 12 }}>
          <polyline
            points={pts}
            fill="none"
            stroke={T.green500}
            strokeWidth="2"
            strokeLinejoin="round"
          />
          {/* Fill below line */}
          <polyline
            points={`0,${chartH} ${pts} ${chartW},${chartH}`}
            fill={`${T.green500}15`}
            stroke="none"
          />
          {/* Zero line */}
          <line
            x1="0" y1={chartH - ((0 - min) / (max - min)) * chartH}
            x2={chartW} y2={chartH - ((0 - min) / (max - min)) * chartH}
            stroke={T.bg4} strokeWidth="1" strokeDasharray="4,4"
          />
        </svg>
      </div>

      {/* Bet history table */}
      <div style={{
        background: T.bg2, border: `1px solid ${T.bg4}`,
        borderRadius: T.radiusLg, overflow: "hidden",
      }}>
        <div style={{
          padding: "14px 20px", borderBottom: `1px solid ${T.bg4}`,
          display: "flex", justifyContent: "space-between", alignItems: "center",
        }}>
          <StatLabel>BET HISTORY</StatLabel>
          <Btn variant="ghost" small>+ LOG BET</Btn>
        </div>
        <div style={{ overflow: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr style={{ borderBottom: `1px solid ${T.bg4}` }}>
                {["DATE","GAME","SELECTION","ODDS","STAKE","RESULT","P&L"].map(h => (
                  <th key={h} style={{
                    padding: "10px 14px", textAlign: "left",
                    color: T.text2, fontSize: 10, fontFamily: T.fontMono,
                    letterSpacing: "0.08em", fontWeight: 700,
                  }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {history.map((bet, i) => (
                <tr key={i} style={{
                  borderBottom: `1px solid ${T.bg4}`,
                  background: i % 2 === 0 ? "transparent" : T.bg0 + "40",
                }}>
                  <td style={{ padding: "11px 14px", color: T.text2, fontSize: 12, fontFamily: T.fontMono }}>{bet.date}</td>
                  <td style={{ padding: "11px 14px", color: T.text1, fontSize: 12, fontFamily: T.fontMono }}>{bet.game}</td>
                  <td style={{ padding: "11px 14px", color: T.text0, fontSize: 12, fontFamily: T.fontMono, fontWeight: 700 }}>{bet.selection}</td>
                  <td style={{ padding: "11px 14px", color: T.blue, fontSize: 12, fontFamily: T.fontMono }}>{bet.odds}</td>
                  <td style={{ padding: "11px 14px", color: T.text1, fontSize: 12, fontFamily: T.fontMono }}>${bet.stake}</td>
                  <td style={{ padding: "11px 14px" }}>
                    <span style={{
                      background: bet.result === "win" ? `${T.green500}20` : `${T.red}20`,
                      border: `1px solid ${bet.result === "win" ? T.green500 + "50" : T.red + "50"}`,
                      color: bet.result === "win" ? T.green500 : T.red,
                      borderRadius: 4, padding: "2px 8px",
                      fontSize: 10, fontFamily: T.fontMono, letterSpacing: "0.08em",
                    }}>
                      {bet.result.toUpperCase()}
                    </span>
                  </td>
                  <td style={{
                    padding: "11px 14px",
                    color: bet.pnl >= 0 ? T.green500 : T.red,
                    fontSize: 13, fontFamily: T.fontMono, fontWeight: 700,
                  }}>
                    {bet.pnl >= 0 ? "+" : ""}${bet.pnl.toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────
// PAGE: SETTINGS — API key, sport toggles, account
// ─────────────────────────────────────────────────────────────
function SettingsPage() {
  const { user, updateUser, logout } = useAuth();
  const [apiKey, setApiKey] = useState(user?.apiKey || "");
  const [saved, setSaved] = useState(false);
  const [enabledSports, setEnabledSports] = useState(Object.keys(SPORTS));
  const [targetBook, setTargetBook] = useState("fanduel");
  const [minEV, setMinEV] = useState(0.02);
  const [regions, setRegions] = useState("us");

  const handleSave = () => {
    updateUser({ apiKey });
    setSaved(true);
    setTimeout(() => setSaved(false), 2200);
  };

  const toggleSport = (s) => {
    setEnabledSports(prev =>
      prev.includes(s) ? prev.filter(x => x !== s) : [...prev, s]
    );
  };

  const inputStyle = {
    width: "100%", background: T.bg2,
    border: `1px solid ${T.bg4}`,
    color: T.text0, borderRadius: T.radius,
    padding: "10px 14px", fontSize: 13,
    fontFamily: T.fontMono, outline: "none",
  };

  return (
    <div style={{ flex: 1, overflow: "auto", padding: "32px 28px" }}>
      <div style={{ maxWidth: 580 }}>
        <div style={{ color: T.green500, fontFamily: T.fontMono, fontSize: 11, letterSpacing: "0.12em", marginBottom: 8 }}>◐ SETTINGS</div>
        <h2 style={{ color: T.text0, fontFamily: T.fontMono, fontSize: 18, fontWeight: 900, letterSpacing: "0.08em", marginBottom: 28 }}>
          Configuration
        </h2>

        {/* Account card */}
        <div style={{ background: T.bg2, border: `1px solid ${T.bg4}`, borderRadius: T.radiusLg, padding: "20px 24px", marginBottom: 16 }}>
          <div style={{ color: T.text1, fontSize: 12, fontFamily: T.fontMono, letterSpacing: "0.1em", marginBottom: 14, fontWeight: 700 }}>
            ACCOUNT
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 16 }}>
            {[
              ["NAME", user?.name], ["EMAIL", user?.email],
              ["PLAN", user?.plan?.toUpperCase()], ["MEMBER SINCE", user?.joinedAt],
            ].map(([l, v]) => (
              <div key={l}>
                <StatLabel>{l}</StatLabel>
                <div style={{ color: T.text0, fontSize: 13, fontFamily: T.fontMono }}>{v}</div>
              </div>
            ))}
          </div>
          {user?.plan === "free" && (
            <div style={{
              background: `${T.yellow}10`, border: `1px solid ${T.yellow}30`,
              borderRadius: T.radius, padding: "10px 14px",
            }}>
              <span style={{ color: T.yellow, fontSize: 11, fontFamily: T.fontMono }}>
                ★ Upgrade to Pro for unlimited sports, faster refresh, and saved picks history.
              </span>
            </div>
          )}
        </div>

        {/* API key */}
        <div style={{ background: T.bg2, border: `1px solid ${T.bg4}`, borderRadius: T.radiusLg, padding: "20px 24px", marginBottom: 16 }}>
          <div style={{ color: T.text1, fontSize: 12, fontFamily: T.fontMono, letterSpacing: "0.1em", marginBottom: 14, fontWeight: 700 }}>
            THE-ODDS-API KEY
          </div>
          <StatLabel>API KEY (stored in-memory, not persisted)</StatLabel>
          <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
            <input type="password" style={{ ...inputStyle, flex: 1 }}
              placeholder="Paste your API key here..."
              value={apiKey} onChange={e => setApiKey(e.target.value)} />
            <Btn onClick={handleSave}>{saved ? "✓ SAVED" : "SAVE"}</Btn>
          </div>
          <div style={{ color: T.text2, fontSize: 11, fontFamily: T.fontMono, marginTop: 8 }}>
            Get a free key at the-odds-api.com · Free tier: 500 req/month
          </div>
        </div>

        {/* Engine config */}
        <div style={{ background: T.bg2, border: `1px solid ${T.bg4}`, borderRadius: T.radiusLg, padding: "20px 24px", marginBottom: 16 }}>
          <div style={{ color: T.text1, fontSize: 12, fontFamily: T.fontMono, letterSpacing: "0.1em", marginBottom: 16, fontWeight: 700 }}>
            ENGINE CONFIG
          </div>

          <div style={{ marginBottom: 16 }}>
            <StatLabel>TARGET SPORTSBOOK</StatLabel>
            <select value={targetBook} onChange={e => setTargetBook(e.target.value)} style={{ ...inputStyle, marginTop: 4 }}>
              <option value="fanduel">FanDuel</option>
              <option value="draftkings">DraftKings</option>
              <option value="betmgm">BetMGM</option>
              <option value="caesars">Caesars</option>
            </select>
          </div>

          <div style={{ marginBottom: 16 }}>
            <StatLabel>CONSENSUS REGIONS</StatLabel>
            <select value={regions} onChange={e => setRegions(e.target.value)} style={{ ...inputStyle, marginTop: 4 }}>
              <option value="us">US Only</option>
              <option value="us,uk">US + UK</option>
              <option value="us,uk,eu,au">US + UK + EU + AU (most books)</option>
            </select>
          </div>

          <div>
            <StatLabel>MINIMUM EV THRESHOLD: {(minEV*100).toFixed(1)}%</StatLabel>
            <input type="range" min="0" max="0.08" step="0.005" value={minEV}
              onChange={e => setMinEV(parseFloat(e.target.value))}
              style={{ width: "100%", accentColor: T.green500, marginTop: 8 }} />
            <div style={{ display: "flex", justifyContent: "space-between", color: T.text2, fontSize: 10, fontFamily: T.fontMono, marginTop: 4 }}>
              <span>0% (all picks)</span><span>8% (only gems)</span>
            </div>
          </div>
        </div>

        {/* Sport toggles */}
        <div style={{ background: T.bg2, border: `1px solid ${T.bg4}`, borderRadius: T.radiusLg, padding: "20px 24px", marginBottom: 16 }}>
          <div style={{ color: T.text1, fontSize: 12, fontFamily: T.fontMono, letterSpacing: "0.1em", marginBottom: 14, fontWeight: 700 }}>
            ENABLED SPORTS
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {Object.entries(SPORTS).map(([key, s]) => {
              const on = enabledSports.includes(key);
              return (
                <button key={key} onClick={() => toggleSport(key)} style={{
                  display: "flex", alignItems: "center", gap: 6,
                  background: on ? `${s.color}20` : T.bg1,
                  border: `1px solid ${on ? s.color + "50" : T.bg4}`,
                  color: on ? s.color : T.text2,
                  borderRadius: T.radius, padding: "8px 14px",
                  cursor: "pointer", fontFamily: T.fontMono, fontSize: 12,
                  transition: "all 0.15s",
                }}>
                  {s.icon} {s.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Danger zone */}
        <div style={{ background: T.bg2, border: `1px solid ${T.red}25`, borderRadius: T.radiusLg, padding: "20px 24px" }}>
          <div style={{ color: T.red, fontSize: 12, fontFamily: T.fontMono, letterSpacing: "0.1em", marginBottom: 14, fontWeight: 700 }}>
            DANGER ZONE
          </div>
          <Btn variant="danger" onClick={logout}>⎋ SIGN OUT</Btn>
        </div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────
// ROOT APP — wires together auth, routing, layout
// ─────────────────────────────────────────────────────────────
function AppShell() {
  const { user, logout } = useAuth();
  const [page, setPage] = useState("dashboard");

  // Route to the correct page component
  const PageComponent = {
    dashboard: DashboardPage,
    about:     AboutPage,
    analytics: AnalyticsPage,
    settings:  SettingsPage,
  }[page] || DashboardPage;

  return (
    <div style={{ display: "flex", height: "100vh", flexDirection: "column", background: T.bg1 }}>
      <Ticker picks={MOCK_PICKS} />
      <div style={{ display: "flex", flex: 1, overflow: "hidden" }}>
        <Sidebar page={page} setPage={setPage} user={user} logout={logout} />
        <PageComponent />
      </div>
    </div>
  );
}

export default function Root() {
  return (
    <AuthProvider>
      <style>{`
        @keyframes ticker  { from { transform: translateX(0); } to { transform: translateX(-50%); } }
        @keyframes fadeIn  { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes pulse   { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: ${T.bg1}; }
        ::-webkit-scrollbar { width: 5px; height: 5px; }
        ::-webkit-scrollbar-track { background: ${T.bg0}; }
        ::-webkit-scrollbar-thumb { background: ${T.bg4}; border-radius: 3px; }
        input, select, button { font-family: inherit; }
        select option { background: ${T.bg2}; color: ${T.text0}; }
      `}</style>
      <AuthGate />
    </AuthProvider>
  );
}

/** Shows LandingPage if logged out, AppShell if logged in */
function AuthGate() {
  const { user } = useAuth();
  return user ? <AppShell /> : <LandingPage />;
}
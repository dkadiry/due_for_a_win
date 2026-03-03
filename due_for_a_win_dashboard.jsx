import { useState, useEffect, useCallback } from "react";

// ─── Mock Data (replace with real API responses) ────────────────────────────
const MOCK_PICKS = [
  { sport: "americanfootball_nfl", game: "Chiefs@Bills", startET: "2025-03-09 20:15", market: "h2h", selection: "Kansas City Chiefs", consensusP: 0.5621, winProb: 56.2, fairOdds: 1.779, fanduelDec: 1.92, evPerDollar: 0.0812, kelly: 0.0542, booksUsed: "betmgm, draftkings, pinnacle, pointsbet" },
  { sport: "americanfootball_nfl", game: "Chiefs@Bills", startET: "2025-03-09 20:15", market: "spreads", selection: "Chiefs -3.5", consensusP: 0.5190, winProb: 51.9, fairOdds: 1.927, fanduelDec: 2.05, evPerDollar: 0.0621, kelly: 0.0403, booksUsed: "betmgm, draftkings, pinnacle" },
  { sport: "baseball_mlb", game: "Yankees@RedSox", startET: "2025-03-10 13:05", market: "h2h", selection: "New York Yankees", consensusP: 0.5340, winProb: 53.4, fairOdds: 1.873, fanduelDec: 1.98, evPerDollar: 0.0533, kelly: 0.0352, booksUsed: "betmgm, caesars, draftkings" },
  { sport: "soccer_epl", game: "Arsenal@Man City", startET: "2025-03-11 10:00", market: "h2h", selection: "Arsenal", consensusP: 0.4120, winProb: 41.2, fairOdds: 2.427, fanduelDec: 2.70, evPerDollar: 0.0466, kelly: 0.0286, booksUsed: "bet365, betmgm, pinnacle, unibet" },
  { sport: "baseball_mlb", game: "Dodgers@Padres", startET: "2025-03-10 21:40", market: "totals", selection: "Over 8.5", consensusP: 0.5280, winProb: 52.8, fairOdds: 1.894, fanduelDec: 1.95, evPerDollar: 0.0282, kelly: 0.0181, booksUsed: "betmgm, draftkings" },
  { sport: "soccer_epl", game: "Chelsea@Liverpool", startET: "2025-03-12 15:30", market: "h2h", selection: "Draw", consensusP: 0.2760, winProb: 27.6, fairOdds: 3.623, fanduelDec: 3.90, evPerDollar: 0.0248, kelly: 0.0120, booksUsed: "bet365, unibet, pinnacle" },
  { sport: "americanfootball_nfl", game: "Ravens@Bengals", startET: "2025-03-09 13:00", market: "spreads", selection: "Ravens -1.5", consensusP: 0.5110, winProb: 51.1, fairOdds: 1.957, fanduelDec: 2.01, evPerDollar: 0.0186, kelly: 0.0118, booksUsed: "betmgm, caesars, pinnacle" },
  { sport: "baseball_mlb", game: "Braves@Phillies", startET: "2025-03-11 18:45", market: "h2h", selection: "Atlanta Braves", consensusP: 0.4890, winProb: 48.9, fairOdds: 2.045, fanduelDec: 2.10, evPerDollar: 0.0155, kelly: 0.0095, booksUsed: "betmgm, draftkings" },
];

const SPORT_META = {
  americanfootball_nfl: { label: "NFL", icon: "🏈", color: "#e85d27" },
  baseball_mlb: { label: "MLB", icon: "⚾", color: "#1e6cc8" },
  soccer_epl: { label: "EPL", icon: "⚽", color: "#2db56c" },
  basketball_nba: { label: "NBA", icon: "🏀", color: "#f5a623" },
  icehockey_nhl: { label: "NHL", icon: "🏒", color: "#7b61ff" },
};

const MARKET_LABELS = { h2h: "Moneyline", spreads: "Spread", totals: "Total" };

function decToAmerican(dec) {
  if (dec >= 2.0) return `+${Math.round((dec - 1) * 100)}`;
  return `${Math.round(-100 / (dec - 1))}`;
}

// ─── Components ─────────────────────────────────────────────────────────────

function Ticker({ picks }) {
  const pos = picks.filter(p => p.evPerDollar > 0);
  const items = pos.map(p => `${p.game} | ${p.selection} | EV: +${(p.evPerDollar * 100).toFixed(1)}%`).join("   •   ");
  return (
    <div style={{
      background: "#0a0f0a",
      borderBottom: "1px solid #1a2e1a",
      overflow: "hidden",
      height: 28,
      display: "flex",
      alignItems: "center",
    }}>
      <div style={{
        color: "#2db56c",
        fontSize: 11,
        fontFamily: "'Courier New', monospace",
        letterSpacing: "0.05em",
        whiteSpace: "nowrap",
        animation: "ticker 40s linear infinite",
        paddingLeft: "100%",
      }}>
        {items}
      </div>
    </div>
  );
}

function EVBar({ ev }) {
  const pct = Math.min(Math.max(ev * 100, 0), 25);
  const color = ev >= 0.06 ? "#2db56c" : ev >= 0.03 ? "#f5c842" : "#e85d27";
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{ width: 64, height: 6, background: "#1a2e1a", borderRadius: 3, overflow: "hidden" }}>
        <div style={{ width: `${(pct / 25) * 100}%`, height: "100%", background: color, borderRadius: 3, transition: "width 0.6s ease" }} />
      </div>
      <span style={{ color, fontFamily: "'Courier New', monospace", fontSize: 13, fontWeight: 700 }}>
        {ev > 0 ? "+" : ""}{(ev * 100).toFixed(1)}%
      </span>
    </div>
  );
}

function KellyDots({ kelly }) {
  const pct = Math.min(kelly * 100, 10);
  const full = Math.floor(pct / 2);
  return (
    <div style={{ display: "flex", gap: 3, alignItems: "center" }}>
      {[...Array(5)].map((_, i) => (
        <div key={i} style={{
          width: 8, height: 8, borderRadius: "50%",
          background: i < full ? "#2db56c" : "#1a2e1a",
          border: `1px solid ${i < full ? "#2db56c" : "#243024"}`,
        }} />
      ))}
      <span style={{ color: "#5a7a5a", fontSize: 11, fontFamily: "'Courier New', monospace", marginLeft: 4 }}>
        {(kelly * 100).toFixed(1)}%
      </span>
    </div>
  );
}

function SportBadge({ sportKey }) {
  const meta = SPORT_META[sportKey] || { label: sportKey, icon: "🎯", color: "#888" };
  return (
    <span style={{
      display: "inline-flex", alignItems: "center", gap: 4,
      background: `${meta.color}18`, border: `1px solid ${meta.color}40`,
      color: meta.color, borderRadius: 4, padding: "2px 7px",
      fontSize: 11, fontWeight: 700, letterSpacing: "0.06em",
      fontFamily: "'Courier New', monospace",
    }}>
      {meta.icon} {meta.label}
    </span>
  );
}

function MarketBadge({ market }) {
  const colors = { h2h: "#7b61ff", spreads: "#1e6cc8", totals: "#f5a623" };
  const c = colors[market] || "#888";
  return (
    <span style={{
      display: "inline-block", background: `${c}18`, border: `1px solid ${c}40`,
      color: c, borderRadius: 4, padding: "2px 7px",
      fontSize: 11, letterSpacing: "0.05em", fontFamily: "'Courier New', monospace",
    }}>
      {MARKET_LABELS[market] || market}
    </span>
  );
}

function PickCard({ pick, rank }) {
  const [expanded, setExpanded] = useState(false);
  const americanOdds = decToAmerican(pick.fanduelDec);
  const fairAmerican = decToAmerican(pick.fairOdds);
  const evColor = pick.evPerDollar >= 0.05 ? "#2db56c" : pick.evPerDollar >= 0.02 ? "#f5c842" : "#e85d27";
  const isBest = rank === 1;

  return (
    <div
      onClick={() => setExpanded(!expanded)}
      style={{
        background: isBest ? "linear-gradient(135deg, #0e1e0e 0%, #112211 100%)" : "#0c150c",
        border: `1px solid ${isBest ? "#2db56c40" : "#1a2e1a"}`,
        borderLeft: `3px solid ${evColor}`,
        borderRadius: 8,
        padding: "16px 20px",
        cursor: "pointer",
        transition: "all 0.2s ease",
        marginBottom: 8,
        position: "relative",
        boxShadow: isBest ? "0 0 20px #2db56c08" : "none",
      }}
      onMouseEnter={e => e.currentTarget.style.background = isBest ? "linear-gradient(135deg, #0f210f 0%, #132413 100%)" : "#0e190e"}
      onMouseLeave={e => e.currentTarget.style.background = isBest ? "linear-gradient(135deg, #0e1e0e 0%, #112211 100%)" : "#0c150c"}
    >
      {isBest && (
        <div style={{
          position: "absolute", top: -10, right: 16,
          background: "#2db56c", color: "#000",
          fontSize: 9, fontWeight: 900, letterSpacing: "0.1em",
          padding: "3px 8px", borderRadius: 3,
          fontFamily: "'Courier New', monospace",
        }}>
          ★ TOP PICK
        </div>
      )}

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 8 }}>
        <div style={{ flex: 1, minWidth: 200 }}>
          <div style={{ display: "flex", gap: 6, marginBottom: 8, flexWrap: "wrap" }}>
            <SportBadge sportKey={pick.sport} />
            <MarketBadge market={pick.market} />
          </div>
          <div style={{ color: "#e8f5e8", fontSize: 16, fontWeight: 700, marginBottom: 2, fontFamily: "'Courier New', monospace" }}>
            {pick.selection}
          </div>
          <div style={{ color: "#4a7a4a", fontSize: 12, fontFamily: "'Courier New', monospace" }}>
            {pick.game} · {pick.startET}
          </div>
        </div>

        <div style={{ display: "flex", gap: 24, alignItems: "center", flexWrap: "wrap" }}>
          <div style={{ textAlign: "center" }}>
            <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginBottom: 4, fontFamily: "'Courier New', monospace" }}>FANDUEL</div>
            <div style={{ color: "#e8f5e8", fontSize: 20, fontWeight: 900, fontFamily: "'Courier New', monospace" }}>
              {americanOdds}
            </div>
          </div>
          <div style={{ textAlign: "center" }}>
            <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginBottom: 4, fontFamily: "'Courier New', monospace" }}>FAIR VALUE</div>
            <div style={{ color: "#6aa86a", fontSize: 16, fontFamily: "'Courier New', monospace" }}>
              {fairAmerican}
            </div>
          </div>
          <div>
            <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginBottom: 4, fontFamily: "'Courier New', monospace" }}>EDGE</div>
            <EVBar ev={pick.evPerDollar} />
          </div>
        </div>
      </div>

      {expanded && (
        <div style={{
          marginTop: 16, paddingTop: 16,
          borderTop: "1px solid #1a2e1a",
          display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))",
          gap: 12,
        }}>
          <div>
            <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginBottom: 4, fontFamily: "'Courier New', monospace" }}>WIN PROBABILITY</div>
            <div style={{ color: "#e8f5e8", fontSize: 18, fontWeight: 700, fontFamily: "'Courier New', monospace" }}>{pick.winProb}%</div>
          </div>
          <div>
            <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginBottom: 4, fontFamily: "'Courier New', monospace" }}>KELLY STAKE</div>
            <KellyDots kelly={pick.kelly} />
          </div>
          <div>
            <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginBottom: 4, fontFamily: "'Courier New', monospace" }}>FD DECIMAL</div>
            <div style={{ color: "#6aa86a", fontFamily: "'Courier New', monospace", fontSize: 14 }}>{pick.fanduelDec}</div>
          </div>
          <div>
            <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginBottom: 4, fontFamily: "'Courier New', monospace" }}>CONSENSUS P</div>
            <div style={{ color: "#6aa86a", fontFamily: "'Courier New', monospace", fontSize: 14 }}>{pick.consensusP}</div>
          </div>
          <div style={{ gridColumn: "1 / -1" }}>
            <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginBottom: 4, fontFamily: "'Courier New', monospace" }}>BOOKS USED FOR CONSENSUS</div>
            <div style={{ color: "#6aa86a", fontFamily: "'Courier New', monospace", fontSize: 12, lineHeight: 1.6 }}>{pick.booksUsed}</div>
          </div>
        </div>
      )}

      <div style={{ marginTop: 10, color: "#2a4a2a", fontSize: 10, fontFamily: "'Courier New', monospace", textAlign: "right" }}>
        {expanded ? "▲ collapse" : "▼ expand"}
      </div>
    </div>
  );
}

function StatCard({ label, value, sub, accent }) {
  return (
    <div style={{
      background: "#0c150c",
      border: `1px solid ${accent}30`,
      borderTop: `2px solid ${accent}`,
      borderRadius: 8, padding: "16px 20px",
      minWidth: 120, flex: 1,
    }}>
      <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.1em", fontFamily: "'Courier New', monospace", marginBottom: 8 }}>{label}</div>
      <div style={{ color: "#e8f5e8", fontSize: 26, fontWeight: 900, fontFamily: "'Courier New', monospace" }}>{value}</div>
      {sub && <div style={{ color: "#4a7a4a", fontSize: 11, fontFamily: "'Courier New', monospace", marginTop: 4 }}>{sub}</div>}
    </div>
  );
}

function FilterChip({ label, active, onClick, color }) {
  return (
    <button onClick={onClick} style={{
      background: active ? `${color}22` : "transparent",
      border: `1px solid ${active ? color : "#2a3a2a"}`,
      color: active ? color : "#4a7a4a",
      borderRadius: 4, padding: "5px 12px",
      fontSize: 12, cursor: "pointer",
      fontFamily: "'Courier New', monospace",
      letterSpacing: "0.05em",
      transition: "all 0.15s",
    }}>
      {label}
    </button>
  );
}

// ─── Main App ────────────────────────────────────────────────────────────────
export default function App() {
  const [picks, setPicks] = useState(MOCK_PICKS);
  const [loading, setLoading] = useState(false);
  const [lastFetch, setLastFetch] = useState(null);
  const [sportFilter, setSportFilter] = useState("all");
  const [marketFilter, setMarketFilter] = useState("all");
  const [minEV, setMinEV] = useState(0.01);
  const [sortBy, setSortBy] = useState("ev");
  const [apiKey, setApiKey] = useState("");
  const [showConfig, setShowConfig] = useState(false);
  const [targetBook] = useState("fanduel");

  const filteredPicks = picks
    .filter(p => sportFilter === "all" || p.sport === sportFilter)
    .filter(p => marketFilter === "all" || p.market === marketFilter)
    .filter(p => p.evPerDollar >= minEV)
    .sort((a, b) => {
      if (sortBy === "ev") return b.evPerDollar - a.evPerDollar;
      if (sortBy === "kelly") return b.kelly - a.kelly;
      if (sortBy === "winprob") return b.winProb - a.winProb;
      return 0;
    });

  const positivePicks = picks.filter(p => p.evPerDollar > 0);
  const avgEV = positivePicks.length ? positivePicks.reduce((s, p) => s + p.evPerDollar, 0) / positivePicks.length : 0;
  const bestPick = picks.sort((a, b) => b.evPerDollar - a.evPerDollar)[0];

  const sports = [...new Set(picks.map(p => p.sport))];

  const fetchLive = useCallback(async () => {
    if (!apiKey) { setShowConfig(true); return; }
    setLoading(true);
    // In real usage: call your Python backend or the-odds-api.com directly
    // This simulates a fetch delay
    await new Promise(r => setTimeout(r, 1800));
    setLastFetch(new Date().toLocaleTimeString());
    setLoading(false);
  }, [apiKey]);

  return (
    <div style={{
      background: "#060d06",
      minHeight: "100vh",
      color: "#e8f5e8",
      fontFamily: "'Courier New', monospace",
    }}>
      <style>{`
        @keyframes ticker {
          0% { transform: translateX(0); }
          100% { transform: translateX(-50%); }
        }
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.4; }
        }
        @keyframes fadeIn {
          from { opacity: 0; transform: translateY(8px); }
          to { opacity: 1; transform: translateY(0); }
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: #060d06; }
        ::-webkit-scrollbar-thumb { background: #1a2e1a; border-radius: 3px; }
        input[type=range] { accent-color: #2db56c; }
        select { background: #0c150c !important; }
      `}</style>

      {/* Ticker */}
      <Ticker picks={picks} />

      {/* Header */}
      <div style={{
        padding: "20px 32px 0",
        borderBottom: "1px solid #1a2e1a",
        background: "linear-gradient(180deg, #0a140a 0%, #060d06 100%)",
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20, flexWrap: "wrap", gap: 12 }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <div style={{
                width: 10, height: 10, borderRadius: "50%",
                background: "#2db56c",
                boxShadow: "0 0 8px #2db56c",
                animation: "pulse 2s infinite",
              }} />
              <h1 style={{
                fontSize: 22, fontWeight: 900,
                letterSpacing: "0.15em", color: "#e8f5e8",
              }}>
                DUE_FOR_A_WIN
              </h1>
              <span style={{
                background: "#2db56c18", border: "1px solid #2db56c40",
                color: "#2db56c", fontSize: 10, padding: "2px 6px", borderRadius: 3,
                letterSpacing: "0.1em",
              }}>v2.0</span>
            </div>
            <div style={{ color: "#4a7a4a", fontSize: 11, marginTop: 4, letterSpacing: "0.05em" }}>
              +EV CONSENSUS ENGINE · FANDUEL TARGET · {lastFetch ? `LAST FETCH: ${lastFetch}` : "DEMO MODE"}
            </div>
          </div>

          <div style={{ display: "flex", gap: 8 }}>
            <button
              onClick={() => setShowConfig(!showConfig)}
              style={{
                background: "#0c150c", border: "1px solid #2a3a2a",
                color: "#6aa86a", borderRadius: 4, padding: "8px 16px",
                cursor: "pointer", fontSize: 12, letterSpacing: "0.05em",
              }}
            >
              ⚙ CONFIG
            </button>
            <button
              onClick={fetchLive}
              disabled={loading}
              style={{
                background: loading ? "#0e1e0e" : "#2db56c",
                border: "none", color: loading ? "#4a7a4a" : "#000",
                borderRadius: 4, padding: "8px 20px",
                cursor: loading ? "not-allowed" : "pointer",
                fontSize: 12, fontWeight: 700, letterSpacing: "0.08em",
                transition: "all 0.2s",
              }}
            >
              {loading ? "⟳ FETCHING..." : "⟳ FETCH ODDS"}
            </button>
          </div>
        </div>

        {/* Config Panel */}
        {showConfig && (
          <div style={{
            background: "#0a140a", border: "1px solid #1a2e1a",
            borderRadius: 8, padding: 20, marginBottom: 20,
            animation: "fadeIn 0.2s ease",
          }}>
            <div style={{ color: "#6aa86a", fontSize: 12, letterSpacing: "0.1em", marginBottom: 12 }}>CONFIGURATION</div>
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
              <div style={{ flex: 1, minWidth: 240 }}>
                <label style={{ color: "#4a7a4a", fontSize: 10, display: "block", marginBottom: 4 }}>THE-ODDS-API KEY</label>
                <input
                  type="password"
                  value={apiKey}
                  onChange={e => setApiKey(e.target.value)}
                  placeholder="Enter your API key..."
                  style={{
                    width: "100%", background: "#0c150c", border: "1px solid #2a3a2a",
                    color: "#e8f5e8", borderRadius: 4, padding: "8px 12px",
                    fontSize: 12, outline: "none",
                  }}
                />
              </div>
              <div>
                <label style={{ color: "#4a7a4a", fontSize: 10, display: "block", marginBottom: 4 }}>TARGET BOOK</label>
                <div style={{ color: "#2db56c", fontSize: 14, fontWeight: 700, padding: "8px 0" }}>FanDuel</div>
              </div>
              <div>
                <label style={{ color: "#4a7a4a", fontSize: 10, display: "block", marginBottom: 4 }}>MIN EV THRESHOLD</label>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <input type="range" min="0" max="0.05" step="0.005" value={minEV}
                    onChange={e => setMinEV(parseFloat(e.target.value))}
                    style={{ width: 100 }}
                  />
                  <span style={{ color: "#2db56c", fontSize: 13 }}>{(minEV * 100).toFixed(1)}%</span>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Stat Cards */}
        <div style={{ display: "flex", gap: 12, paddingBottom: 20, flexWrap: "wrap" }}>
          <StatCard label="POSITIVE EV PICKS" value={positivePicks.length} sub="vs FanDuel" accent="#2db56c" />
          <StatCard label="AVG EDGE" value={`+${(avgEV * 100).toFixed(1)}%`} sub="across all picks" accent="#f5c842" />
          <StatCard label="BEST EDGE" value={bestPick ? `+${(bestPick.evPerDollar * 100).toFixed(1)}%` : "—"} sub={bestPick?.selection?.slice(0, 18)} accent="#7b61ff" />
          <StatCard label="SPORTS SCANNED" value={sports.length} sub={sports.map(s => SPORT_META[s]?.icon || "?").join(" ")} accent="#1e6cc8" />
        </div>
      </div>

      {/* Filters */}
      <div style={{
        padding: "12px 32px",
        borderBottom: "1px solid #1a2e1a",
        display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center",
      }}>
        <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginRight: 4 }}>SPORT:</div>
        <FilterChip label="ALL" active={sportFilter === "all"} onClick={() => setSportFilter("all")} color="#2db56c" />
        {sports.map(s => {
          const meta = SPORT_META[s] || { label: s, color: "#888" };
          return <FilterChip key={s} label={meta.label} active={sportFilter === s} onClick={() => setSportFilter(s)} color={meta.color} />;
        })}

        <div style={{ width: 1, height: 20, background: "#1a2e1a", margin: "0 8px" }} />

        <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginRight: 4 }}>MARKET:</div>
        {["all", "h2h", "spreads", "totals"].map(m => (
          <FilterChip key={m} label={m === "all" ? "ALL" : MARKET_LABELS[m]} active={marketFilter === m} onClick={() => setMarketFilter(m)} color="#7b61ff" />
        ))}

        <div style={{ width: 1, height: 20, background: "#1a2e1a", margin: "0 8px" }} />

        <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.08em", marginRight: 4 }}>SORT:</div>
        {[["ev", "EDGE ↓"], ["kelly", "KELLY ↓"], ["winprob", "WIN% ↓"]].map(([v, l]) => (
          <FilterChip key={v} label={l} active={sortBy === v} onClick={() => setSortBy(v)} color="#f5c842" />
        ))}

        <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ color: "#4a7a4a", fontSize: 10 }}>MIN EV:</span>
          <input type="range" min="0" max="0.05" step="0.005" value={minEV}
            onChange={e => setMinEV(parseFloat(e.target.value))}
            style={{ width: 80 }}
          />
          <span style={{ color: "#2db56c", fontSize: 12, minWidth: 32 }}>{(minEV * 100).toFixed(1)}%</span>
        </div>
      </div>

      {/* Picks List */}
      <div style={{ padding: "20px 32px", maxWidth: 1100, margin: "0 auto" }}>
        {filteredPicks.length === 0 ? (
          <div style={{
            textAlign: "center", padding: "60px 20px",
            color: "#2a4a2a",
          }}>
            <div style={{ fontSize: 40, marginBottom: 12 }}>📊</div>
            <div style={{ fontSize: 14, letterSpacing: "0.1em" }}>NO PICKS MATCH YOUR FILTERS</div>
            <div style={{ fontSize: 11, marginTop: 6 }}>Try lowering the min EV threshold or widening sport/market filters</div>
          </div>
        ) : (
          <>
            <div style={{ color: "#4a7a4a", fontSize: 10, letterSpacing: "0.1em", marginBottom: 12 }}>
              SHOWING {filteredPicks.length} PICKS · CLICK TO EXPAND
            </div>
            {filteredPicks.map((pick, i) => (
              <div key={`${pick.game}-${pick.selection}`} style={{ animation: `fadeIn 0.3s ease ${i * 0.04}s both` }}>
                <PickCard pick={pick} rank={i + 1} />
              </div>
            ))}
          </>
        )}
      </div>

      {/* Footer */}
      <div style={{
        padding: "16px 32px",
        borderTop: "1px solid #1a2e1a",
        color: "#2a4a2a", fontSize: 10, letterSpacing: "0.06em",
        display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8,
      }}>
        <span>DUE_FOR_A_WIN · ODDS SOURCED FROM THE-ODDS-API.COM</span>
        <span>CONSENSUS DEVIG · PROPORTIONAL METHOD · KELLY CRITERION SIZING</span>
      </div>
    </div>
  );
}

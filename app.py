import os
import re
import time
import uuid
import difflib
import requests
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm, poisson
from collections import defaultdict
from datetime import datetime, timedelta, timezone

try:
    import nfl_data_py as nfl
    NFL_DATA_AVAILABLE = True
except ImportError:
    NFL_DATA_AVAILABLE = False

# --- PAGE CONFIG ---
st.set_page_config(page_title="NFL +EV Prop Scanner, PrizePicks & CLV", layout="wide")
st.title("🏈 NFL +EV Prop Scanner, PrizePicks & CLV Tracker")

LOG_FILE = "nfl_ev_log.csv"
ODDS_API_BASE = "https://" + "api" + ".the-odds-api.com"
LEAGUE_AVG_TEAM_TOTAL = 22.5
MAX_PROP_LEAD_HOURS = 48
PRIZEPICKS_BREAKEVEN = 0.5434  # -119 implied probability
CACHE_TTL_SECONDS = 900        # 15-minute scan cache to prevent duplicate credit burn

TEAM_NAME_TO_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS"
}

MARKET_TO_STAT = {
    "player_pass_yds": ("passing_yards", "QB", "normal"),
    "player_rush_yds": ("rushing_yards", "RB", "normal"),
    "player_reception_yds": ("receiving_yards", "WR", "normal"),
    "player_receptions": ("receptions", "WR", "normal"),
    "player_pass_tds": ("passing_tds", "QB", "poisson"),
    "player_reception_tds": ("receiving_tds", "WR", "poisson"),
}

MARKET_LABELS = {
    "player_pass_yds": "Pass Yds",
    "player_rush_yds": "Rush Yds",
    "player_reception_yds": "Rec Yds",
    "player_receptions": "Receptions",
    "player_pass_tds": "Pass TDs",
    "player_reception_tds": "Rec TDs",
}

# --- 0. SECRETS & API KEY LOADER ---

def load_api_key_from_secrets() -> str:
    candidate_keys = ["ODDS_API_KEY", "odds_api_key", "API_KEY", "api_key", "THE_ODDS_API_KEY"]
    try:
        for k in candidate_keys:
            if k in st.secrets and str(st.secrets[k]).strip():
                return str(st.secrets[k]).strip()
        if len(st.secrets) == 1:
            only_val = list(st.secrets.values())[0]
            if isinstance(only_val, str) and only_val.strip():
                return only_val.strip()
    except Exception:
        pass

    for k in candidate_keys:
        env_val = os.environ.get(k, "").strip()
        if env_val:
            return env_val
    return ""

# --- 1. NAME NORMALIZATION & ODDS UTILITIES ---

def normalize_player_name(name: str) -> str:
    if not name:
        return ""
    cleaned = name.lower().replace(".", "").replace("'", "").replace("-", " ")
    cleaned = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", cleaned)
    return " ".join(cleaned.split())

def match_player_profile(raw_name: str, player_profiles: dict, norm_index: dict) -> dict | None:
    if raw_name in player_profiles:
        return player_profiles[raw_name]

    norm_target = normalize_player_name(raw_name)
    if norm_target in norm_index:
        return player_profiles[norm_index[norm_target]]

    close = difflib.get_close_matches(norm_target, list(norm_index.keys()), n=1, cutoff=0.86)
    if close:
        return player_profiles[norm_index[close[0]]]

    return None

def american_to_implied(odds: int) -> float:
    return abs(odds) / (abs(odds) + 100) if odds < 0 else 100 / (odds + 100)

def american_to_decimal(odds: int) -> float:
    return 1 + (100 / abs(odds)) if odds < 0 else 1 + (odds / 100)

def decimal_to_american(dec: float) -> int:
    if dec >= 2.0:
        return int(round((dec - 1) * 100))
    return int(round(-100 / (dec - 1)))

def power_devig(over_odds: int, under_odds: int) -> tuple[float, float]:
    p_over = american_to_implied(over_odds)
    p_under = american_to_implied(under_odds)

    if p_over + p_under <= 1.0:
        total = p_over + p_under
        return p_over / total, p_under / total

    low, high = 0.0, 10.0
    for _ in range(60):
        mid = (low + high) / 2
        if (p_over ** mid) + (p_under ** mid) > 1.0:
            low = mid
        else:
            high = mid

    k = (low + high) / 2
    return p_over ** k, p_under ** k

def estimate_kalshi_fee_pct(implied_prob: float) -> float:
    p = max(0.01, min(0.99, implied_prob))
    fee_dollars = 0.07 * p * (1.0 - p)
    return round(fee_dollars * 100, 2)

# --- 2. NFL_DATA_PY BASELINES, USAGE FLOORS & SIMILAR DEFENSE HIT RATES ---

@st.cache_data(ttl=3600, show_spinner=False)
def load_nfl_analytics_data(season: int) -> tuple[dict, dict, dict, pd.DataFrame, pd.DataFrame]:
    if not NFL_DATA_AVAILABLE:
        return {}, {}, {}, pd.DataFrame(), pd.DataFrame()

    active_season = season
    try:
        df = nfl.import_weekly_data([active_season])
    except Exception:
        active_season = season - 1
        try:
            df = nfl.import_weekly_data([active_season])
        except Exception:
            return {}, {}, {}, pd.DataFrame(), pd.DataFrame()

    df = df[df["season_type"] == "REG"].copy()
    if df.empty:
        return {}, {}, {}, pd.DataFrame(), pd.DataFrame()

    stat_cols = [
        "passing_yards", "passing_tds",
        "rushing_yards", "receiving_yards",
        "receptions", "receiving_tds"
    ]

    def_multipliers = defaultdict(lambda: defaultdict(dict))
    for pos in ["QB", "RB", "WR", "TE"]:
        pos_df = df[df["position"] == pos]
        if pos_df.empty:
            continue
        for col in stat_cols:
            if col not in pos_df.columns:
                continue
            league_avg = pos_df[col].mean()
            if pd.isna(league_avg) or league_avg <= 0:
                continue
            opp_avgs = pos_df.groupby("opponent_team")[col].mean()
            for opp_team, val in opp_avgs.items():
                raw_mult = val / league_avg
                def_multipliers[pos][col][opp_team] = 0.5 + 0.5 * raw_mult

    player_profiles = {}
    norm_index = {}
    df = df.sort_values(["player_display_name", "week"])

    for player_name, p_df in df.groupby("player_display_name"):
        active_df = p_df[
            (p_df.get("attempts", 0) > 0)
            | (p_df.get("carries", 0) > 0)
            | (p_df.get("targets", 0) > 0)
        ]
        if len(active_df) < 2:
            continue

        pos = active_df["position"].iloc[-1]
        latest_team = active_df["recent_team"].iloc[-1] if "recent_team" in active_df.columns else ""
        n = len(active_df)

        weights = np.array([0.88 ** (n - 1 - i) for i in range(n)])
        weights /= weights.sum()

        recent_df = active_df.tail(4)
        avg_attempts = float(recent_df["attempts"].fillna(0).mean()) if "attempts" in recent_df.columns else 0.0
        avg_carries = float(recent_df["carries"].fillna(0).mean()) if "carries" in recent_df.columns else 0.0
        avg_targets = float(recent_df["targets"].fillna(0).mean()) if "targets" in recent_df.columns else 0.0

        game_logs = []
        for _, g_row in active_df.iterrows():
            entry = {"opp": g_row.get("opponent_team", "")}
            for col in stat_cols:
                if col in active_df.columns and not pd.isna(g_row[col]):
                    entry[col] = float(g_row[col])
            game_logs.append(entry)

        stats_summary = {
            "position": pos,
            "team": latest_team,
            "games": n,
            "recent_attempts": round(avg_attempts, 1),
            "recent_carries": round(avg_carries, 1),
            "recent_targets": round(avg_targets, 1),
            "game_logs": game_logs,
        }

        for col in stat_cols:
            if col not in active_df.columns:
                continue
            vals = active_df[col].fillna(0).values
            w_mean = float(np.sum(weights * vals))
            w_var = float(np.sum(weights * ((vals - w_mean) ** 2)))
            w_std = max(np.sqrt(w_var), w_mean * 0.25, 0.35 if "tds" in col else 2.5)
            stats_summary[col] = (w_mean, w_std)

        player_profiles[player_name] = stats_summary
        norm_key = normalize_player_name(player_name)
        if norm_key:
            norm_index[norm_key] = player_name

    team_col = "recent_team" if "recent_team" in df.columns else "team"
    off_team_week = df.groupby([team_col, "week"])[["passing_yards", "rushing_yards"]].sum().reset_index()
    off_summary = off_team_week.groupby(team_col)[["passing_yards", "rushing_yards"]].mean().rename(
        columns={"passing_yards": "Off_Pass_YPG", "rushing_yards": "Off_Rush_YPG"}
    )

    def_team_week = df.groupby(["opponent_team", "week"])[["passing_yards", "rushing_yards"]].sum().reset_index()
    def_summary = def_team_week.groupby("opponent_team")[["passing_yards", "rushing_yards"]].mean().rename(
        columns={"passing_yards": "Def_Pass_YPG_Allowed", "rushing_yards": "Def_Rush_YPG_Allowed"}
    )

    team_eff = off_summary.join(def_summary, how="outer").round(1).reset_index()
    team_eff.rename(columns={team_eff.columns[0]: "Team"}, inplace=True)

    try:
        inj_df = nfl.import_injuries([active_season])
        if not inj_df.empty and "week" in inj_df.columns:
            latest_week = inj_df["week"].max()
            inj_df = inj_df[inj_df["week"] == latest_week].copy()
    except Exception:
        inj_df = pd.DataFrame()

    return player_profiles, norm_index, dict(def_multipliers), team_eff, inj_df

def passes_usage_floor(profile: dict | None, market_key: str, strict_floors: bool) -> tuple[bool, str]:
    if not strict_floors or not profile:
        return True, ""

    attempts = profile.get("recent_attempts", 0.0)
    carries = profile.get("recent_carries", 0.0)
    targets = profile.get("recent_targets", 0.0)

    if market_key in ("player_pass_yds", "player_pass_tds"):
        if attempts < 25.0:
            return False, f"Low pass volume ({attempts} att/g < 25)"
    elif market_key == "player_rush_yds":
        if carries < 10.0:
            return False, f"Low rush volume ({carries} car/g < 10)"
    elif market_key in ("player_reception_yds", "player_receptions", "player_reception_tds"):
        if targets < 4.0:
            return False, f"Low target volume ({targets} tgt/g < 4)"

    return True, ""

def get_def_tier_label(def_mult: float) -> str:
    if def_mult >= 1.05:
        return "Soft Def"
    if def_mult <= 0.95:
        return "Tough Def"
    return "Avg Def"

def get_similar_def_hit_rate(
    profile: dict | None,
    market_key: str,
    line_point: float,
    side: str,
    opp_abbr: str,
    def_multipliers: dict
) -> str:
    if not profile or market_key not in MARKET_TO_STAT or not opp_abbr:
        return "N/A"
    stat_col, default_pos, _ = MARKET_TO_STAT[market_key]
    pos = profile.get("position", default_pos)
    game_logs = profile.get("game_logs", [])
    if not game_logs:
        return "N/A"
    pos_mults = def_multipliers.get(pos, {}).get(stat_col, {})
    target_tier = get_def_tier_label(pos_mults.get(opp_abbr, 1.0))
    hits, total = 0, 0
    for g in game_logs:
        g_val = g.get(stat_col)
        if g_val is None:
            continue
        if get_def_tier_label(pos_mults.get(g.get("opp", ""), 1.0)) == target_tier:
            total += 1
            if (side == "Over" and g_val > line_point) or (side == "Under" and g_val < line_point):
                hits += 1
    if total == 0:
        return f"0/0 ({target_tier})"
    pct = int(round((hits / total) * 100))
    return f"{hits}/{total} ({pct}%) vs {target_tier}"

def resolve_teams(profile: dict | None, home_abbr: str, away_abbr: str) -> tuple[str, str]:
    if not profile:
        return "", ""
    p_team = profile.get("team", "")
    if p_team == home_abbr:
        return home_abbr, away_abbr
    if p_team == away_abbr:
        return away_abbr, home_abbr
    return p_team, ""

def compute_script_multiplier(
    market_key: str,
    team_implied_total: float | None,
    team_spread: float | None,
    use_script_scaling: bool = True
) -> float:
    if not use_script_scaling or team_implied_total is None:
        return 1.0

    ratio = team_implied_total / LEAGUE_AVG_TEAM_TOTAL
    total_mult = 1.0 + 0.35 * (ratio - 1.0)
    total_mult = max(0.88, min(1.14, total_mult))

    if market_key == "player_rush_yds" and team_spread is not None:
        spread_nudge = max(-0.06, min(0.06, -team_spread * 0.005))
        return round(total_mult + spread_nudge, 4)

    return round(total_mult, 4)

def get_model_probability(
    profile: dict | None,
    market_key: str,
    line_point: float,
    side: str,
    opp_abbr: str,
    def_multipliers: dict,
    script_mult: float = 1.0
) -> tuple[float | None, float | None, float]:
    if not profile or market_key not in MARKET_TO_STAT:
        return None, None, 1.0

    stat_col, default_pos, dist_type = MARKET_TO_STAT[market_key]
    if stat_col not in profile:
        return None, None, 1.0

    pos = profile.get("position", default_pos)
    base_mean, base_std = profile[stat_col]

    if market_key == "player_pass_yds" and base_mean < 120:
        return None, None, 1.0
    if market_key == "player_pass_tds" and base_mean < 0.65:
        return None, None, 1.0
    if market_key in ("player_rush_yds", "player_reception_yds") and base_mean < 18:
        return None, None, 1.0
    if market_key == "player_receptions" and base_mean < 1.8:
        return None, None, 1.0
    if market_key == "player_reception_tds" and base_mean < 0.15:
        return None, None, 1.0

    def_mult = def_multipliers.get(pos, {}).get(stat_col, {}).get(opp_abbr, 1.0)
    combined_mult = def_mult * script_mult
    adj_mean = max(0.01, base_mean * combined_mult)

    if dist_type == "poisson":
        k_threshold = int(np.floor(line_point))
        prob_over = float(poisson.sf(k_threshold, mu=adj_mean))
        proj_display = round(adj_mean, 2)
    else:
        adj_std = base_std * np.sqrt(combined_mult)
        prob_over = float(1.0 - norm.cdf(line_point, loc=adj_mean, scale=adj_std))
        proj_display = round(adj_mean, 1)

    prob_over = max(0.02, min(0.98, prob_over))
    prob = prob_over if side == "Over" else (1.0 - prob_over)
    return prob, proj_display, round(combined_mult, 3)

# --- 3. BLENDED +EV & KELLY EVALUATOR ---

def compute_blended_probability(
    model_prob: float | None = None,
    sharp_side_odds: int | None = None,
    sharp_opp_odds: int | None = None,
    model_weight: float = 0.60,
    require_pinnacle: bool = True,
    divergence_threshold: float = 0.10
) -> dict | None:
    sharp_prob = None
    if sharp_side_odds is not None and sharp_opp_odds is not None:
        sharp_prob, _ = power_devig(sharp_side_odds, sharp_opp_odds)

    if require_pinnacle and sharp_prob is None:
        return None

    if model_prob is not None and sharp_prob is not None:
        w = max(0.0, min(1.0, model_weight))
        true_prob = (w * model_prob) + ((1.0 - w) * sharp_prob)
        source = f"Blended ({int(w*100)}/{int((1-w)*100)})"
    elif model_prob is not None:
        true_prob = model_prob
        source = "Model Only"
    elif sharp_prob is not None:
        true_prob = sharp_prob
        source = "Sharp Devig"
    else:
        return None

    divergence_alert = ""
    if model_prob is not None and sharp_prob is not None:
        diff = abs(model_prob - sharp_prob)
        if diff >= divergence_threshold:
            divergence_alert = f"⚠️ {round(diff*100, 1)}% gap"

    return {
        "true_prob_raw": true_prob,
        "true_prob": round(true_prob * 100, 2),
        "sharp_prob": round(sharp_prob * 100, 2) if sharp_prob else None,
        "model_prob": round(model_prob * 100, 2) if model_prob else None,
        "source": source,
        "alert": divergence_alert
    }

def evaluate_sportsbook_bet(
    prob_info: dict,
    target_odds: int,
    bankroll: float,
    book_key: str = "",
    kelly_fraction: float = 0.25,
    max_edge_cap: float = 0.15,
    min_ev_pct: float = 0.02
) -> dict | None:
    true_prob = prob_info["true_prob_raw"]
    target_implied = american_to_implied(target_odds)
    dec_odds = american_to_decimal(target_odds)
    b = dec_odds - 1

    prob_edge = true_prob - target_implied
    raw_ev_pct = (true_prob * b) - (1 - true_prob)

    fee_pct = estimate_kalshi_fee_pct(target_implied) if book_key == "kalshi" else 0.0
    net_ev_pct = raw_ev_pct - (fee_pct / 100.0)

    if net_ev_pct < min_ev_pct:
        return None

    is_outlier = net_ev_pct > max_edge_cap
    alert_text = prob_info["alert"]
    if is_outlier:
        alert_text = f"⚠️ Outlier ({round(net_ev_pct*100, 1)}%) — Check Injury/Line"

    capped_prob = min(true_prob, target_implied + max_edge_cap)
    full_kelly = ((capped_prob * b) - (1 - capped_prob)) / b
    stake = bankroll * max(0.0, full_kelly) * kelly_fraction

    return {
        "source": prob_info["source"],
        "alert": alert_text,
        "is_outlier": is_outlier,
        "true_prob": prob_info["true_prob"],
        "sharp_prob": prob_info["sharp_prob"],
        "model_prob": prob_info["model_prob"],
        "book_implied": round(target_implied * 100, 2),
        "edge_pct": round(prob_edge * 100, 2),
        "ev_pct": round(net_ev_pct * 100, 2),
        "stake": round(stake, 2)
    }

# --- 4. CREDIT-OPTIMIZED ODDS API HELPERS ---

def fetch_upcoming_events_free(api_key: str, hours_ahead: int) -> tuple[list[dict], str]:
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc + timedelta(hours=hours_ahead)
    time_from = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    time_to = cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    resp = requests.get(
        f"{ODDS_API_BASE}/v4/sports/americanfootball_nfl/events",
        params={"apiKey": api_key, "commenceTimeFrom": time_from, "commenceTimeTo": time_to},
        timeout=15
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Odds API returned status {resp.status_code}: {resp.text[:200]}")

    credits = resp.headers.get("x-requests-remaining", "N/A")
    return resp.json(), str(credits)

def fetch_game_lines(api_key: str, time_from: str, time_to: str, event_ids_filter: set[str] | None = None) -> tuple[dict, str]:
    params = {
        "apiKey": api_key,
        "regions": "us,eu",
        "markets": "spreads,totals",
        "oddsFormat": "american",
        "commenceTimeFrom": time_from,
        "commenceTimeTo": time_to
    }
    if event_ids_filter:
        params["eventIds"] = ",".join(event_ids_filter)

    resp = requests.get(
        f"{ODDS_API_BASE}/v4/sports/americanfootball_nfl/odds",
        params=params,
        timeout=15
    )
    credits = resp.headers.get("x-requests-remaining", "N/A")
    if resp.status_code != 200:
        return {}, str(credits)

    game_lines = {}
    for ev in resp.json():
        ev_id = ev["id"]
        home_team = ev["home_team"]
        away_team = ev["away_team"]
        books = ev.get("bookmakers", [])
        if not books:
            continue

        chosen_book = next((b for b in books if b["key"] == "pinnacle"), books[0])
        total_pt, home_spread, away_spread = None, None, None

        for m in chosen_book.get("markets", []):
            if m["key"] == "totals":
                over_out = next((o for o in m.get("outcomes", []) if o.get("name") == "Over"), None)
                if over_out and over_out.get("point") is not None:
                    total_pt = float(over_out["point"])
            elif m["key"] == "spreads":
                for o in m.get("outcomes", []):
                    if o.get("name") == home_team and o.get("point") is not None:
                        home_spread = float(o["point"])
                    elif o.get("name") == away_team and o.get("point") is not None:
                        away_spread = float(o["point"])

        home_imp, away_imp = None, None
        if total_pt is not None and home_spread is not None:
            home_imp = round((total_pt / 2.0) - (home_spread / 2.0), 1)
            away_imp = round((total_pt / 2.0) + (home_spread / 2.0), 1)

        game_lines[ev_id] = {
            "total": total_pt,
            "home_spread": home_spread,
            "away_spread": away_spread,
            "home_implied": home_imp,
            "away_implied": away_imp
        }

    return game_lines, str(credits)

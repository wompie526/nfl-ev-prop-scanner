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
    """Approximates Kalshi taker fee impact as a percentage of contract payout."""
    p = max(0.01, min(0.99, implied_prob))
    fee_dollars = 0.07 * p * (1.0 - p)
    return round(fee_dollars * 100, 2)

# --- 2. NFL_DATA_PY BASELINES, USAGE FLOORS & MATCHUP ENGINE ---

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

        # Recency-weighted stats (heavier weight on recent 3-4 games)
        weights = np.array([0.88 ** (n - 1 - i) for i in range(n)])
        weights /= weights.sum()

        # Recent 4-game opportunity metrics for backup usage floor checks
        recent_df = active_df.tail(4)
        avg_attempts = float(recent_df["attempts"].fillna(0).mean()) if "attempts" in recent_df.columns else 0.0
        avg_carries = float(recent_df["carries"].fillna(0).mean()) if "carries" in recent_df.columns else 0.0
        avg_targets = float(recent_df["targets"].fillna(0).mean()) if "targets" in recent_df.columns else 0.0

        stats_summary = {
            "position": pos,
            "team": latest_team,
            "games": n,
            "recent_attempts": round(avg_attempts, 1),
            "recent_carries": round(avg_carries, 1),
            "recent_targets": round(avg_targets, 1),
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
    """Filters out low-volume backups that skew statistical projection models."""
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

    # Deduct approximate Kalshi exchange fee if evaluating a Kalshi contract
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

def scan_nfl_props(
    api_key: str,
    bankroll: float,
    hours_ahead: int,
    model_weight: float,
    markets: list[str],
    allowed_books: list[str],
    require_pinnacle: bool,
    use_script_scaling: bool,
    strict_usage_floors: bool,
    min_pp_prob: float,
    max_edge_cap: float,
    min_ev_pct: float,
    divergence_threshold: float,
    player_profiles: dict,
    norm_index: dict,
    def_multipliers: dict,
    selected_event_ids: list[str] | None = None
) -> tuple[list[dict], list[dict], list[dict], str, int, int]:
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc + timedelta(hours=hours_ahead)
    prop_cutoff_utc = now_utc + timedelta(hours=MAX_PROP_LEAD_HOURS)
    time_from = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    time_to = cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    events, credits_left = fetch_upcoming_events_free(api_key, hours_ahead)
    if selected_event_ids:
        events = [e for e in events if e["id"] in selected_event_ids]

    event_id_set = {e["id"] for e in events} if events else None

    if use_script_scaling and events:
        game_lines_map, credits_left = fetch_game_lines(api_key, time_from, time_to, event_id_set)
    else:
        game_lines_map = {}

    opportunities = []
    prizepicks_pool = []
    slate_games = []
    skipped_far_games = 0
    filtered_backups_count = 0
    markets_str = ",".join(markets)
    regions_param = "us,eu,us_ex" if "kalshi" in allowed_books else "us,eu"

    for event in events:
        event_id = event["id"]
        home_team = event["home_team"]
        away_team = event["away_team"]
        home_abbr = TEAM_NAME_TO_ABBR.get(home_team, "")
        away_abbr = TEAM_NAME_TO_ABBR.get(away_team, "")
        matchup = f"{away_team} @ {home_team}"
        commence_time = event.get("commence_time", "")
        gl = game_lines_map.get(event_id, {})

        slate_games.append({
            "event_id": event_id,
            "matchup": matchup,
            "home_team": home_team,
            "away_team": away_team,
            "home_abbr": home_abbr,
            "away_abbr": away_abbr,
            "total": gl.get("total"),
            "home_spread": gl.get("home_spread"),
            "away_spread": gl.get("away_spread"),
            "home_implied": gl.get("home_implied"),
            "away_implied": gl.get("away_implied"),
            "commence_time": commence_time
        })

        if commence_time:
            try:
                kickoff_dt = datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
                if kickoff_dt > prop_cutoff_utc:
                    skipped_far_games += 1
                    continue
            except Exception:
                pass

        try:
            if int(credits_left) <= 10:
                break
        except Exception:
            pass

        odds_resp = requests.get(
            f"{ODDS_API_BASE}/v4/sports/americanfootball_nfl/events/{event_id}/odds",
            params={
                "apiKey": api_key,
                "regions": regions_param,
                "markets": markets_str,
                "oddsFormat": "american"
            },
            timeout=15
        )
        if odds_resp.status_code != 200:
            continue

        credits_left = odds_resp.headers.get("x-requests-remaining", credits_left)
        data = odds_resp.json()
        grouped = defaultdict(lambda: defaultdict(dict))

        for book in data.get("bookmakers", []):
            book_key = book["key"]
            for market in book.get("markets", []):
                m_key = market["key"]
                for outcome in market.get("outcomes", []):
                    player = outcome.get("description")
                    side = outcome.get("name")
                    point = outcome.get("point")
                    price = outcome.get("price")
                    if player and side and point is not None:
                        grouped[(m_key, player, point)][book_key][side] = price

        for (m_key, player, point), books in grouped.items():
            sharp_prices = books.get("pinnacle", {})
            profile = match_player_profile(player, player_profiles, norm_index)

            # Enforce starter usage floor (snaps/targets/carries/attempts)
            passed_usage, _ = passes_usage_floor(profile, m_key, strict_usage_floors)
            if not passed_usage:
                filtered_backups_count += 1
                continue

            team_abbr, opp_abbr = resolve_teams(profile, home_abbr, away_abbr)

            team_imp, team_spr = None, None
            if team_abbr == home_abbr:
                team_imp, team_spr = gl.get("home_implied"), gl.get("home_spread")
            elif team_abbr == away_abbr:
                team_imp, team_spr = gl.get("away_implied"), gl.get("away_spread")

            script_mult = compute_script_multiplier(m_key, team_imp, team_spr, use_script_scaling)

            for side in ("Over", "Under"):
                opp_side = "Under" if side == "Over" else "Over"

                model_prob, proj_mean, total_mult = get_model_probability(
                    profile, m_key, point, side, opp_abbr, def_multipliers, script_mult
                )

                prob_info = compute_blended_probability(
                    model_prob=model_prob,
                    sharp_side_odds=sharp_prices.get(side),
                    sharp_opp_odds=sharp_prices.get(opp_side),
                    model_weight=model_weight,
                    require_pinnacle=require_pinnacle,
                    divergence_threshold=divergence_threshold
                )

                if not prob_info:
                    continue

                pp_edge_pct = round((prob_info["true_prob_raw"] - PRIZEPICKS_BREAKEVEN) * 100, 2)
                is_pp_outlier = pp_edge_pct > (max_edge_cap * 100)
                if prob_info["true_prob_raw"] >= min_pp_prob:
                    prizepicks_pool.append({
                        "event_id": event_id,
                        "player": player,
                        "pick": f"{side} {point}",
                        "market": MARKET_LABELS.get(m_key, m_key),
                        "true_prob": prob_info["true_prob"],
                        "pp_edge_pct": pp_edge_pct,
                        "proj_mean": proj_mean,
                        "matchup": matchup,
                        "team": team_abbr if team_abbr else "N/A",
                        "vs_def": opp_abbr if opp_abbr else "N/A",
                        "source": prob_info["source"],
                        "is_outlier": is_pp_outlier,
                        "alert": "⚠️ Outlier — Check Injury/Line" if is_pp_outlier else prob_info["alert"]
                    })

                best_book, best_price = None, -99999
                for b_key, sides in books.items():
                    if b_key == "pinnacle" or b_key not in allowed_books or side not in sides:
                        continue
                    if sides[side] > best_price:
                        best_price = sides[side]
                        best_book = b_key

                if not best_book:
                    continue

                res = evaluate_sportsbook_bet(
                    prob_info=prob_info,
                    target_odds=best_price,
                    bankroll=bankroll,
                    book_key=best_book,
                    max_edge_cap=max_edge_cap,
                    min_ev_pct=min_ev_pct
                )

                if res:
                    opportunities.append({
                        "event_id": event_id,
                        "commence_time": commence_time,
                        "matchup": matchup,
                        "player": player,
                        "team": team_abbr if team_abbr else "N/A",
                        "vs_def": opp_abbr if opp_abbr else "N/A",
                        "team_implied": team_imp,
                        "adj_mult": total_mult,
                        "market": m_key,
                        "market_label": MARKET_LABELS.get(m_key, m_key),
                        "side": side,
                        "point": point,
                        "pick": f"{side} {point}",
                        "proj_mean": proj_mean,
                        "best_book": best_book,
                        "odds": best_price,
                        **res
                    })

    opportunities = sorted(opportunities, key=lambda x: x["ev_pct"], reverse=True)
    prizepicks_pool = sorted(prizepicks_pool, key=lambda x: x["true_prob"], reverse=True)
    return opportunities, prizepicks_pool, slate_games, str(credits_left), skipped_far_games, filtered_backups_count

# --- 5. CSV LOGGING & CLV HELPERS ---

LOG_COLUMNS = [
    "bet_id", "logged_at_utc", "event_id", "commence_time", "matchup",
    "player", "market", "side", "point", "book", "bet_odds",
    "open_sharp_prob", "true_prob", "ev_pct", "stake",
    "close_pin_side", "close_pin_opp", "close_sharp_prob", "clv_pct",
    "result", "net_profit"
]

def load_or_init_log() -> pd.DataFrame:
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)
        for col in LOG_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df
    return pd.DataFrame(columns=LOG_COLUMNS)

def log_play_to_csv(play: dict, custom_stake: float | None = None):
    df = load_or_init_log()
    stake_val = custom_stake if custom_stake is not None else play["stake"]
    row = {
        "bet_id": str(uuid.uuid4())[:8],
        "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "event_id": play["event_id"],
        "commence_time": play["commence_time"],
        "matchup": play["matchup"],
        "player": play["player"],
        "market": play["market"],
        "side": play["side"],
        "point": play["point"],
        "book": play["best_book"],
        "bet_odds": play["odds"],
        "open_sharp_prob": play["sharp_prob"],
        "true_prob": play["true_prob"],
        "ev_pct": play["ev_pct"],
        "stake": stake_val,
        "close_pin_side": "",
        "close_pin_opp": "",
        "close_sharp_prob": "",
        "clv_pct": "",
        "result": "PENDING",
        "net_profit": 0.0
    }
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(LOG_FILE, index=False)

def update_closing_lines(api_key: str) -> int:
    if not os.path.exists(LOG_FILE):
        return 0
    df = load_or_init_log()
    pending = df[df["close_sharp_prob"].isna() | (df["close_sharp_prob"] == "")]
    if pending.empty:
        return 0

    updated_count = 0
    for event_id, group in pending.groupby("event_id"):
        markets = ",".join(group["market"].unique())
        resp = requests.get(
            f"{ODDS_API_BASE}/v4/sports/americanfootball_nfl/events/{event_id}/odds",
            params={"apiKey": api_key, "regions": "eu", "markets": markets, "oddsFormat": "american"},
            timeout=15
        )
        if resp.status_code != 200:
            continue
        data = resp.json()
        pin_book = next((b for b in data.get("bookmakers", []) if b["key"] == "pinnacle"), None)
        if not pin_book:
            continue

        lookup = {}
        for m in pin_book.get("markets", []):
            for o in m.get("outcomes", []):
                lookup[(m["key"], o.get("description"), o.get("point"), o.get("name"))] = o.get("price")

        for idx, row in group.iterrows():
            side = row["side"]
            opp = "Under" if side == "Over" else "Over"
            s_price = lookup.get((row["market"], row["player"], row["point"], side))
            o_price = lookup.get((row["market"], row["player"], row["point"], opp))
            if s_price is not None and o_price is not None:
                close_prob, _ = power_devig(int(s_price), int(o_price))
                close_prob_pct = round(close_prob * 100, 2)
                bet_implied_pct = round(american_to_implied(int(row["bet_odds"])) * 100, 2)
                df.at[idx, "close_pin_side"] = int(s_price)
                df.at[idx, "close_pin_opp"] = int(o_price)
                df.at[idx, "close_sharp_prob"] = close_prob_pct
                df.at[idx, "clv_pct"] = round(close_prob_pct - bet_implied_pct, 2)
                updated_count += 1

    df.to_csv(LOG_FILE, index=False)
    return updated_count

def recalculate_profits(df: pd.DataFrame) -> pd.DataFrame:
    for idx, row in df.iterrows():
        res = str(row.get("result", "PENDING")).strip().upper()
        stake = float(row.get("stake", 0.0))
        odds = int(row.get("bet_odds", -110))
        dec = american_to_decimal(odds)
        if res == "W":
            df.at[idx, "net_profit"] = round(stake * (dec - 1.0), 2)
        elif res == "L":
            df.at[idx, "net_profit"] = round(-stake, 2)
        else:
            df.at[idx, "net_profit"] = 0.0
    return df

def build_diversified_5pick_slip(prizepicks_pool: list[dict], max_legs: int = 5) -> list[dict]:
    """Enforces One Player, One Game diversification and excludes outlier traps."""
    slip = []
    used_players = set()
    used_games = set()

    for leg in prizepicks_pool:
        if leg.get("is_outlier"):
            continue
        p_name = leg["player"]
        g_id = leg.get("event_id", leg["matchup"])
        if p_name in used_players or g_id in used_games:
            continue
        slip.append(leg)
        used_players.add(p_name)
        used_games.add(g_id)
        if len(slip) >= max_legs:
            break

    return slip

# --- 6. SIDEBAR CONTROLS ---

default_key = load_api_key_from_secrets()

with st.sidebar:
    st.header("⚙️ Scanner & Bankroll Settings")
    api_key = st.text_input(
        "The Odds API Key",
        value=default_key,
        type="password",
        help="Auto-loaded from Streamlit Secrets if configured."
    )

    bankroll = st.number_input("Total Bankroll ($)", min_value=5.0, value=10.0, step=5.0)
    heat_check = st.toggle("🔥 Post-Win Heat Check ($5 Unit)", value=False, help="Switches default slip stake from $2.00 to $5.00 after a win.")
    unit_stake = 5.0 if heat_check else 2.0
    st.caption(f"Active Sunday Slip Unit: **${unit_stake:.2f}**")

    st.divider()
    st.subheader("🛡️ Edge & Usage Guardrails")
    strict_usage_floors = st.checkbox(
        "Enable Strict Starter Usage Floors",
        value=True,
        help="Filters out backups (<25 pass att, <10 carries, or <4 targets/game)."
    )
    min_pp_prob_pct = st.slider("PrizePicks Min True Prob (%)", 54.5, 60.0, 55.5, 0.5)
    min_ev_pct_input = st.slider("Kalshi / Book Min Net +EV (%)", 1.0, 10.0, 4.0, 0.5)
    max_edge_cap_pct = st.slider("Outlier Sanity Cap (%)", 10.0, 25.0, 15.0, 1.0)
    model_weight = st.slider("Model vs. Pinnacle Weight", 0.0, 1.0, 0.60, 0.05)

    st.divider()
    st.subheader("📡 Markets & Books")
    selected_markets = st.multiselect(
        "Prop Markets",
        options=list(MARKET_LABELS.keys()),
        default=["player_pass_yds", "player_rush_yds", "player_reception_yds", "player_receptions"],
        format_func=lambda x: MARKET_LABELS[x]
    )
    selected_books = st.multiselect(
        "Target Platforms",
        options=["kalshi", "draftkings", "fanduel", "betmgm", "caesars", "hardrockbet", "espnbet", "fanatics"],
        default=["kalshi", "draftkings", "fanduel"]
    )
    hours_ahead = st.slider("Slate Window (Hours Ahead)", 12, 168, 72, 12)
    use_script_scaling = st.checkbox("Use Vegas Game-Script Scaling", value=True)
    require_pinnacle = st.checkbox("Require Pinnacle Sharp Line", value=True)

# --- 7. LOAD NFL ANALYTICS & GAME PICKER ---

current_year = datetime.now().year
player_profiles, norm_index, def_multipliers, team_eff, inj_df = load_nfl_analytics_data(current_year)

if "slate_events" not in st.session_state:
    st.session_state["slate_events"] = []
if "scan_cache" not in st.session_state:
    st.session_state["scan_cache"] = {}

col_top1, col_top2 = st.columns([1, 2])
with col_top1:
    if st.button("📋 1. Load Upcoming Games (0 Credits)", use_container_width=True):
        if not api_key:
            st.error("Please enter your Odds API key in the sidebar.")
        else:
            try:
                evs, creds = fetch_upcoming_events_free(api_key, hours_ahead)
                st.session_state["slate_events"] = evs
                st.success(f"Loaded {len(evs)} games (Credits remaining: {creds})")
            except Exception as e:
                st.error(f"Error loading games: {e}")

selected_event_ids = []
with col_top2:
    if st.session_state["slate_events"]:
        event_options = {
            f"{e['away_team']} @ {e['home_team']} ({e.get('commence_time', '')[:16]} UTC)": e["id"]
            for e in st.session_state["slate_events"]
        }
        chosen_labels = st.multiselect(
            "Filter Specific Games (leave empty to scan all games within 48h)",
            options=list(event_options.keys())
        )
        selected_event_ids = [event_options[lbl] for lbl in chosen_labels]

# Pre-scan credit cost estimator
num_games_to_scan = len(selected_event_ids) if selected_event_ids else len(st.session_state["slate_events"])
est_credits = (1 if use_script_scaling else 0) + (num_games_to_scan * len(selected_markets))
if num_games_to_scan > 0:
    st.caption(f"💳 Estimated API cost for this scan: **~{est_credits} credits** (48-hour prop cutoff & 15-min cache active).")

# --- 60-SECOND PRE-BET SUNDAY CHECKLIST ---
with st.expander("⏱️ 60-Second Pre-Bet Sunday Checklist (Run Before Locking Any Slip)", expanded=False):
    st.markdown(
        """
        1. **Confirm Official Inactives (10s):** Verify player & key teammates/defenders are active on the 90-min pregame report (8:30 AM / 11:30 AM / 3:50 PM PT).
        2. **Verify Sharp Line Direction (15s):** Confirm Pinnacle is priced at **-125 or shorter** toward your side (or higher than your Kalshi contract price).
        3. **Check Wind & Weather (10s):** For outdoor games, verify wind is **< 15 mph** and no heavy rain/snow before taking passing or receiving Overs.
        4. **Audit Slip Exposure (15s):** Follow **One Player, One Slip**—never put the same player across multiple Sunday tickets.
        5. **Confirm Stake & Slip Type (10s):** Lock in **5-Pick Flex** (54.3% break-even) at **${:.2f}** unit size.
        """.format(unit_stake)
    )

# --- RUN PROP SCAN ---
if st.button("🚀 2. Run +EV Prop Scan", type="primary", use_container_width=True):
    if not api_key:
        st.error("Missing API Key. Add `ODDS_API_KEY` to Streamlit Secrets or paste it in the sidebar.")
    elif not selected_markets:
        st.warning("Select at least one prop market in the sidebar.")
    else:
        cache_key = (
            tuple(sorted(selected_event_ids)),
            tuple(sorted(selected_markets)),
            tuple(sorted(selected_books)),
            hours_ahead,
            use_script_scaling,
            strict_usage_floors,
            model_weight,
            min_pp_prob_pct,
            min_ev_pct_input
        )
        now_ts = time.time()
        cached_entry = st.session_state["scan_cache"].get(cache_key)

        if cached_entry and (now_ts - cached_entry["ts"] < CACHE_TTL_SECONDS):
            st.info("⚡ Loaded results from 15-minute scan cache (0 API credits spent).")
            st.session_state["last_scan"] = cached_entry["data"]
        else:
            with st.spinner("Scanning sharp Pinnacle lines, Kalshi contracts, and NFL usage profiles..."):
                try:
                    opps, pp_pool, s_games, creds, skipped_far, filtered_backups = scan_nfl_props(
                        api_key=api_key,
                        bankroll=bankroll,
                        hours_ahead=hours_ahead,
                        model_weight=model_weight,
                        markets=selected_markets,
                        allowed_books=selected_books,
                        require_pinnacle=require_pinnacle,
                        use_script_scaling=use_script_scaling,
                        strict_usage_floors=strict_usage_floors,
                        min_pp_prob=min_pp_prob_pct / 100.0,
                        max_edge_cap=max_edge_cap_pct / 100.0,
                        min_ev_pct=min_ev_pct_input / 100.0,
                        divergence_threshold=0.10,
                        player_profiles=player_profiles,
                        norm_index=norm_index,
                        def_multipliers=def_multipliers,
                        selected_event_ids=selected_event_ids or None
                    )
                    scan_result = {
                        "opps": opps,
                        "pp_pool": pp_pool,
                        "slate_games": s_games,
                        "credits": creds,
                        "skipped_far": skipped_far,
                        "filtered_backups": filtered_backups
                    }
                    st.session_state["scan_cache"][cache_key] = {"ts": now_ts, "data": scan_result}
                    st.session_state["last_scan"] = scan_result
                except Exception as e:
                    st.error(f"Scan failed: {e}")

# --- 8. DISPLAY TABS ---
scan_data = st.session_state.get("last_scan")

if scan_data:
    opps = scan_data["opps"]
    pp_pool = scan_data["pp_pool"]
    credits_rem = scan_data["credits"]
    filtered_backups = scan_data["filtered_backups"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kalshi / Book +EV Plays", len(opps))
    m2.metric("PrizePicks Qualifiers", len(pp_pool))
    m3.metric("Low-Volume Traps Filtered", filtered_backups)
    m4.metric("API Credits Left", credits_rem)

tab_pp, tab_kalshi, tab_matchup, tab_clv = st.tabs([
    "🎯 PrizePicks 5-Pick Flex Builder",
    "📈 Kalshi & Sportsbook +EV",
    "🏟️ Matchups & Injuries",
    "📒 CLV & Profit Tracker"
])

# --- TAB 1: PRIZEPICKS 5-PICK FLEX BUILDER ---
with tab_pp:
    st.subheader(f"PrizePicks 5-Pick Flex Slip (${unit_stake:.2f} Unit | 54.3% Break-Even)")
    if not scan_data or not scan_data["pp_pool"]:
        st.info("Run a prop scan to populate PrizePicks 5-Pick Flex qualifiers.")
    else:
        pp_pool = scan_data["pp_pool"]
        auto_slip = build_diversified_5pick_slip(pp_pool, max_legs=5)

        if auto_slip:
            st.markdown("#### Auto-Built Diversified 5-Pick Flex (One Player, One Game Rule)")
            slip_df = pd.DataFrame(auto_slip)[[
                "player", "pick", "market", "true_prob", "pp_edge_pct", "proj_mean", "matchup", "alert"
            ]]
            st.dataframe(slip_df, use_container_width=True, hide_index=True)

            if len(auto_slip) < 5:
                st.warning(f"Only {len(auto_slip)} distinct games met your {min_pp_prob_pct}% threshold. Expand your game filter or wait for afternoon lines.")
            else:
                avg_prob = np.mean([x["true_prob"] for x in auto_slip])
                st.success(f"5-Leg Slip Ready | Avg Leg True Prob: **{avg_prob:.1f}%** | Entry: **${unit_stake:.2f}** (10x Sweep = **${unit_stake*10:.2f}**)")
        else:
            st.warning("No non-outlier legs cleared your PrizePicks probability threshold.")

        st.markdown("#### All Qualifying PrizePicks Legs")
        full_pp_df = pd.DataFrame(pp_pool)[[
            "player", "pick", "market", "true_prob", "pp_edge_pct", "proj_mean", "matchup", "source", "alert"
        ]]
        st.dataframe(full_pp_df, use_container_width=True, hide_index=True)

# --- TAB 2: KALSHI & SPORTSBOOK +EV ---
with tab_kalshi:
    st.subheader("Kalshi Contracts & Best Sportsbook +EV Edges")
    if not scan_data or not scan_data["opps"]:
        st.info("Run a prop scan to view Kalshi single-contract plays and sportsbook +EV edges.")
    else:
        opps = scan_data["opps"]
        kalshi_plays = [o for o in opps if o["best_book"] == "kalshi" and not o.get("is_outlier")]

        if kalshi_plays:
            top_k = kalshi_plays[0]
            st.success(
                f"💎 **Kalshi Top Single-Contract Conviction Play:** **{top_k['player']} {top_k['pick']}** "
                f"({top_k['market_label']}) — True Prob: **{top_k['true_prob']}%** vs. Kalshi Implied: **{top_k['book_implied']}%** "
                f"| Net +EV (After Fees): **+{top_k['ev_pct']}%** | Suggested Standalone Stake: **$1.00–$2.00**"
            )

        opps_df = pd.DataFrame(opps)[[
            "player", "pick", "market_label", "best_book", "odds", "true_prob",
            "book_implied", "ev_pct", "proj_mean", "matchup", "alert"
        ]]
        st.dataframe(opps_df, use_container_width=True, hide_index=True)

        st.markdown("#### Log a Play to CLV Tracker")
        play_labels = [
            f"{i+1}. {o['player']} {o['pick']} ({o['best_book']} @ {o['odds']}) | +{o['ev_pct']}% EV"
            for i, o in enumerate(opps)
        ]
        chosen_idx = st.selectbox("Select Play to Log", range(len(play_labels)), format_func=lambda i: play_labels[i])
        if st.button("💾 Log Selected Play to CSV"):
            log_play_to_csv(opps[chosen_idx], custom_stake=unit_stake)
            st.success(f"Logged {opps[chosen_idx]['player']} {opps[chosen_idx]['pick']} at ${unit_stake:.2f} stake!")

# --- TAB 3: MATCHUPS & INJURIES ---
with tab_matchup:
    st.subheader("Vegas Game Scripts, Team Efficiency & Injury Report")
    if scan_data and scan_data["slate_games"]:
        st.markdown("#### Slate Totals & Implied Team Points")
        st.dataframe(pd.DataFrame(scan_data["slate_games"]), use_container_width=True, hide_index=True)

    if not team_eff.empty:
        st.markdown("#### Team Passing & Rushing Yards Per Game")
        st.dataframe(team_eff, use_container_width=True, hide_index=True)

    if not inj_df.empty:
        st.markdown("#### Latest NFL Injury Report")
        cols_to_show = [c for c in ["team", "full_name", "position", "report_status", "practice_status"] if c in inj_df.columns]
        st.dataframe(inj_df[cols_to_show], use_container_width=True, hide_index=True)

# --- TAB 4: CLV & PROFIT TRACKER ---
with tab_clv:
    st.subheader("Closing Line Value (CLV) & Bankroll Performance")
    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        if st.button("🔄 Fetch Pinnacle Closing Lines", use_container_width=True):
            if not api_key:
                st.error("API key required to fetch closing lines.")
            else:
                updated = update_closing_lines(api_key)
                st.success(f"Updated closing lines for {updated} logged bets.")

    log_df = load_or_init_log()
    if log_df.empty:
        st.info("No bets logged yet. Log plays from the Kalshi & Sportsbook +EV tab to track CLV.")
    else:
        edited_df = st.data_editor(
            log_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "result": st.column_config.SelectboxColumn("Result", options=["PENDING", "W", "L", "PUSH"])
            }
        )
        if st.button("💾 Save Grades & Recalculate Profit"):
            final_df = recalculate_profits(edited_df)
            final_df.to_csv(LOG_FILE, index=False)
            st.success("Saved graded results and recalculated net profit!")
            st.rerun()

            final_df = recalculate_profits(edited_df)
            final_df.to_csv(LOG_FILE, index=False)
            st.success("Saved grades and updated net profit!")
            log_df = final_df

        graded = log_df[log_df["result"].isin(["W", "L", "PUSH"])]
        clv_valid = pd.to_numeric(log_df["clv_pct"], errors="coerce").dropna()

        k1, k2, k3 = st.columns(3)
        k1.metric("Total Logged Bets", len(log_df))
        k2.metric("Average CLV (%)", f"{clv_valid.mean():.2f}%" if not clv_valid.empty else "N/A")
        k3.metric("Net Profit ($)", f"${pd.to_numeric(graded['net_profit'], errors='coerce').sum():.2f}")

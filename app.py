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

# --- 2. NFL_DATA_PY BASELINES, TEAM MATCHING & MATCHUP ENGINE ---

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
        weights = np.array([0.94 ** (n - 1 - i) for i in range(n)])
        weights /= weights.sum()

        stats_summary = {"position": pos, "team": latest_team, "games": n}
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
    kelly_fraction: float = 0.25,
    max_edge_cap: float = 0.15,
    min_ev_pct: float = 0.02
) -> dict | None:
    true_prob = prob_info["true_prob_raw"]
    target_implied = american_to_implied(target_odds)
    dec_odds = american_to_decimal(target_odds)
    b = dec_odds - 1

    prob_edge = true_prob - target_implied
    ev_pct = (true_prob * b) - (1 - true_prob)

    if ev_pct < min_ev_pct:
        return None

    capped_prob = min(true_prob, target_implied + max_edge_cap)
    full_kelly = ((capped_prob * b) - (1 - capped_prob)) / b
    stake = bankroll * max(0.0, full_kelly) * kelly_fraction

    return {
        "source": prob_info["source"],
        "alert": prob_info["alert"],
        "true_prob": prob_info["true_prob"],
        "sharp_prob": prob_info["sharp_prob"],
        "model_prob": prob_info["model_prob"],
        "book_implied": round(target_implied * 100, 2),
        "edge_pct": round(prob_edge * 100, 2),
        "ev_pct": round(ev_pct * 100, 2),
        "stake": round(stake, 2)
    }

# --- 4. CREDIT-OPTIMIZED ODDS API HELPERS ---

def fetch_upcoming_events_free(api_key: str, hours_ahead: int) -> tuple[list[dict], str]:
    """Uses the FREE /events endpoint (0 API credits) to list upcoming NFL games."""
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
    max_edge_cap: float,
    min_ev_pct: float,
    divergence_threshold: float,
    player_profiles: dict,
    norm_index: dict,
    def_multipliers: dict,
    selected_event_ids: list[str] | None = None
) -> tuple[list[dict], list[dict], list[dict], str, int]:
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc + timedelta(hours=hours_ahead)
    prop_cutoff_utc = now_utc + timedelta(hours=MAX_PROP_LEAD_HOURS)
    time_from = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    time_to = cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Free /events call
    events, credits_left = fetch_upcoming_events_free(api_key, hours_ahead)
    if selected_event_ids:
        events = [e for e in events if e["id"] in selected_event_ids]

    event_id_set = {e["id"] for e in events} if events else None

    # 2. Fetch spreads & totals (only if script scaling is enabled)
    if use_script_scaling and events:
        game_lines_map, credits_left = fetch_game_lines(api_key, time_from, time_to, event_id_set)
    else:
        game_lines_map = {}

    opportunities = []
    prizepicks_pool = []
    slate_games = []
    skipped_far_games = 0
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
                if pp_edge_pct >= 0.5:
                    prizepicks_pool.append({
                        "player": player,
                        "pick": f"{side} {point}",
                        "market": m_key,
                        "true_prob": prob_info["true_prob"],
                        "pp_edge_pct": pp_edge_pct,
                        "proj_mean": proj_mean,
                        "matchup": matchup,
                        "team": team_abbr if team_abbr else "N/A",
                        "vs_def": opp_abbr if opp_abbr else "N/A",
                        "source": prob_info["source"],
                        "alert": prob_info["alert"]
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
    return opportunities, prizepicks_pool, slate_games, str(credits_left), skipped_far_games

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

def log_play_to_csv(play: dict):
    df = load_or_init_log()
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
        "stake": play["stake"],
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

# --- 6. SIDEBAR CONTROLS ---

secret_key = load_api_key_from_secrets()

with st.sidebar:
    st.header("⚙️ Scanner Configuration")
    if secret_key:
        st.success("🔑 API Key loaded from Streamlit Secrets")
        override_key = st.text_input("Override API Key (optional)", type="password")
        api_key = override_key.strip() if override_key.strip() else secret_key
    else:
        st.warning("No secret key found. Add ODDS_API_KEY in Streamlit Secrets or paste below:")
        api_key = st.text_input("The Odds API Key", type="password").strip()

    nfl_season = st.number_input("NFL Season Year", min_value=2020, max_value=2030, value=2026)
    hours_ahead = st.slider(
        "Scan Window (Hours Ahead)",
        min_value=2,
        max_value=168,
        value=24,
        help="Credit-saver: Props are only queried for games kicking off within 48 hours."
    )

    st.subheader("Model & Sharp Blending")
    require_pinnacle = st.checkbox("Require Pinnacle Sharp Line", value=True)
    use_script_scaling = st.checkbox("Scale by Vegas Implied Team Totals", value=True, help="Uses 1 extra credit per scan to fetch spreads & totals.")
    model_weight = st.slider("Model Weight (%)", min_value=0, max_value=100, value=60) / 100.0
    divergence_thresh = st.slider("Divergence Alert Threshold (%)", min_value=5, max_value=25, value=10) / 100.0

    st.subheader("Bankroll & Guardrails")
    bankroll = st.number_input("Bankroll ($)", min_value=10.0, value=1000.0, step=50.0)
    min_ev = st.slider("Minimum EV (%)", min_value=0.5, max_value=15.0, value=2.0, step=0.5) / 100.0
    max_edge = st.slider("Max Edge Cap (%)", min_value=5.0, max_value=30.0, value=15.0, step=1.0) / 100.0

    # Default to the 4 highest-liquidity yardage/reception markets (8 credits/game instead of 12)
    selected_markets = st.multiselect(
        "Player Prop Markets (2 credits each)",
        options=list(MARKET_TO_STAT.keys()),
        default=["player_pass_yds", "player_rush_yds", "player_reception_yds", "player_receptions"]
    )
    allowed_books = st.multiselect(
        "Target Sportsbooks & Exchanges",
        options=["draftkings", "fanduel", "betmgm", "caesars", "betrivers", "espnbet", "fanatics", "kalshi"],
        default=["draftkings", "fanduel", "betmgm", "caesars", "espnbet"]
    )

profiles, norm_index, def_mults, team_eff_df, injuries_df = load_nfl_analytics_data(int(nfl_season))

# --- 7. MAIN TABS ---

tab_scanner, tab_prizepicks, tab_matchups, tab_parlay, tab_clv = st.tabs([
    "🔍 +EV Prop Scanner",
    "🎯 PrizePicks (-119)",
    "🏟️ Matchups & Injuries",
    "🎟️ $5 Parlay Builder",
    "📈 CLV Tracker"
])

if "scan_results" not in st.session_state:
    st.session_state["scan_results"] = []
if "prizepicks_pool" not in st.session_state:
    st.session_state["prizepicks_pool"] = []
if "slate_games" not in st.session_state:
    st.session_state["slate_games"] = []
if "available_events" not in st.session_state:
    st.session_state["available_events"] = []
if "credits_left" not in st.session_state:
    st.session_state["credits_left"] = "N/A"
if "last_scan_ts" not in st.session_state:
    st.session_state["last_scan_ts"] = 0.0
if "last_scan_sig" not in st.session_state:
    st.session_state["last_scan_sig"] = ""

with tab_scanner:
    # Step A: Free Game Picker (0 API Credits)
    g_col1, g_col2 = st.columns([1.4, 2.6])
    with g_col1:
        if st.button("🔄 Load Games (0 Credits)", use_container_width=True):
            if not api_key:
                st.error("No API key found.")
            else:
                try:
                    ev_list, cred = fetch_upcoming_events_free(api_key, hours_ahead)
                    st.session_state["available_events"] = ev_list
                    st.session_state["credits_left"] = cred
                except Exception as e:
                    st.error(f"Error loading events: {e}")

    with g_col2:
        ev_options = st.session_state["available_events"]
        if ev_options:
            ev_map = {e["id"]: f"{e['away_team']} @ {e['home_team']}" for e in ev_options}
            picked_ids = st.multiselect(
                "Pick specific game(s) to scan (leave empty to scan all in window):",
                options=list(ev_map.keys()),
                format_func=lambda eid: ev_map[eid]
            )
        else:
            picked_ids = []
            st.caption("Tip: Tap **Load Games (0 Credits)** to pick a single game on busy Sundays.")

    # Calculate exact estimated credit cost before scanning
    num_regions = 3 if "kalshi" in allowed_books else 2
    num_games_est = len(picked_ids) if picked_ids else max(1, len(ev_options))
    script_cost = 1 if use_script_scaling else 0
    est_credits = (len(selected_markets) * num_regions * num_games_est) + script_cost

    c_scan, c_force, c_info = st.columns([1.4, 1.1, 2.5])
    with c_scan:
        run_scan = st.button("🚀 Scan Live NFL Slate", type="primary", use_container_width=True)
    with c_force:
        force_refresh = st.checkbox("Bypass 15m Cache", value=False)
    with c_info:
        st.caption(f"Credits Left: **{st.session_state['credits_left']}** | Est. Cost: **~{est_credits} credits**")

    if run_scan:
        if not api_key:
            st.error("No API key found. Open Manage app -> Settings -> Secrets and add ODDS_API_KEY = \"your_key\".")
        elif not selected_markets:
            st.warning("Select at least one Player Prop Market in the sidebar.")
        else:
            scan_sig = f"{hours_ahead}|{model_weight}|{sorted(selected_markets)}|{sorted(allowed_books)}|{require_pinnacle}|{use_script_scaling}|{min_ev}|{max_edge}|{sorted(picked_ids)}"
            cache_age = time.time() - st.session_state["last_scan_ts"]

            if not force_refresh and scan_sig == st.session_state["last_scan_sig"] and cache_age < CACHE_TTL_SECONDS:
                mins_ago = int(cache_age // 60)
                st.info(f"⚡ Loaded cached results from {mins_ago}m ago (**0 credits used**). Check **Bypass 15m Cache** to force a fresh pull.")
            else:
                with st.spinner("Scanning live odds & computing matchup projections..."):
                    try:
                        plays, pp_pool, games, credits, skipped = scan_nfl_props(
                            api_key=api_key,
                            bankroll=bankroll,
                            hours_ahead=hours_ahead,
                            model_weight=model_weight,
                            markets=selected_markets,
                            allowed_books=allowed_books,
                            require_pinnacle=require_pinnacle,
                            use_script_scaling=use_script_scaling,
                            max_edge_cap=max_edge,
                            min_ev_pct=min_ev,
                            divergence_threshold=divergence_thresh,
                            player_profiles=profiles,
                            norm_index=norm_index,
                            def_multipliers=def_mults,
                            selected_event_ids=picked_ids if picked_ids else None
                        )
                        st.session_state["scan_results"] = plays
                        st.session_state["prizepicks_pool"] = pp_pool
                        st.session_state["slate_games"] = games
                        st.session_state["credits_left"] = credits
                        st.session_state["last_scan_ts"] = time.time()
                        st.session_state["last_scan_sig"] = scan_sig
                        if not plays:
                            skip_note = f" (skipped {skipped} game(s) >48h away to save credits)" if skipped else ""
                            st.warning(f"Connected! Scanned {len(games)} game(s){skip_note}, but 0 sportsbook props met your current filters right now.")
                    except Exception as e:
                        st.error(f"API Error: {e}")

    plays = st.session_state["scan_results"]
    if plays:
        df_plays = pd.DataFrame(plays)
        display_cols = [
            "player", "pick", "best_book", "odds", "ev_pct", "stake",
            "true_prob", "proj_mean", "market", "matchup", "team", "vs_def",
            "team_implied", "adj_mult", "model_prob", "sharp_prob", "alert"
        ]
        st.dataframe(df_plays[display_cols], use_container_width=True, hide_index=True)

        st.subheader("💾 Log a Bet to CSV")
        play_labels = [f"{i}: {p['player']} {p['pick']} ({p['best_book']} {p['odds']}) | EV: +{p['ev_pct']}%" for i, p in enumerate(plays)]
        selected_idx = st.selectbox("Select play to log:", range(len(play_labels)), format_func=lambda i: play_labels[i])
        if st.button("Log Selected Play"):
            log_play_to_csv(plays[selected_idx])
            st.success(f"Logged {plays[selected_idx]['player']} {plays[selected_idx]['pick']} to {LOG_FILE}!")
    else:
        st.info("Click **Scan Live NFL Slate** to fetch +EV player props.")

with tab_prizepicks:
    st.subheader("🎯 PrizePicks (-119 Implied) +EV Slip Builder")
    st.write("In a PrizePicks **5-Pick or 6-Pick Flex**, every leg is priced at an implied **-119 (`54.34%` break-even)**. Match the exact line number in your PrizePicks app before locking in.")

    pp_pool = st.session_state["prizepicks_pool"]
    if not pp_pool:
        st.info("Run a scan in the **+EV Prop Scanner** tab first—any prop with a True Hit Probability ≥ 54.8% will appear here automatically (uses 0 extra API credits).")
    else:
        df_pp = pd.DataFrame(pp_pool)
        pp_cols = ["player", "pick", "true_prob", "pp_edge_pct", "proj_mean", "market", "matchup", "source", "alert"]
        st.dataframe(df_pp[pp_cols], use_container_width=True, hide_index=True)

        st.markdown("### Build a $5 PrizePicks Entry")
        pp_labels = [f"{p['player']} {p['pick']} ({p['market']}) — True: {p['true_prob']}% (+{p['pp_edge_pct']}% vs -119)" for p in pp_pool]
        pp_chosen = st.multiselect(
            "Select 2 to 6 legs (must include at least 2 different teams):",
            options=range(len(pp_labels)),
            format_func=lambda i: pp_labels[i]
        )

        if 2 <= len(pp_chosen) <= 6:
            legs = [pp_pool[i] for i in pp_chosen]
            n_legs = len(legs)
            p_hit = 1.0
            for l in legs:
                p_hit *= (l["true_prob"] / 100.0)

            power_mults = {2: 3.0, 3: 5.0, 4: 10.0, 5: 20.0, 6: 37.5}
            mult = power_mults[n_legs]
            power_ev_pct = ((p_hit * mult) - 1.0) * 100
            entry_fee = 5.00

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Entry Size", f"{n_legs}-Pick Power")
            c2.metric("Sweep Probability", f"{p_hit*100:.2f}%")
            c3.metric("Power Play EV%", f"{power_ev_pct:+.2f}%")
            c4.metric("$5 Payout", f"${entry_fee * mult:.2f}")

with tab_matchups:
    st.subheader("🏟️ Offense vs. Defense, Vegas Implied Totals & Injuries")

    if st.session_state["slate_games"]:
        st.markdown("### Live Slate Spreads & Implied Team Totals")
        slate_df = pd.DataFrame(st.session_state["slate_games"])[
            ["matchup", "total", "away_spread", "away_implied", "home_spread", "home_implied"]
        ]
        st.dataframe(slate_df, use_container_width=True, hide_index=True)

    all_abbrs = sorted(list(TEAM_NAME_TO_ABBR.values()))
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        away_sel = st.selectbox("Away Team", all_abbrs, index=all_abbrs.index("NE") if "NE" in all_abbrs else 0)
    with m_col2:
        home_sel = st.selectbox("Home Team", all_abbrs, index=all_abbrs.index("KC") if "KC" in all_abbrs else 1)

    if not team_eff_df.empty:
        st.markdown("### 1. Team Offense vs. Defense Efficiency (Yards Per Game)")
        sub_eff = team_eff_df[team_eff_df["Team"].isin([away_sel, home_sel])]
        st.dataframe(sub_eff, use_container_width=True, hide_index=True)

    st.markdown("### 2. Positional Defense Vulnerability Multipliers (>1.00 = Soft Defense)")
    mult_rows = []
    for offense_team, defense_team in [(away_sel, home_sel), (home_sel, away_sel)]:
        for pos, stat_col in [
            ("QB", "passing_yards"), ("QB", "passing_tds"),
            ("RB", "rushing_yards"),
            ("WR", "receiving_yards"), ("WR", "receiving_tds"),
            ("TE", "receiving_yards"), ("TE", "receiving_tds")
        ]:
            m_val = def_mults.get(pos, {}).get(stat_col, {}).get(defense_team, 1.0)
            mult_rows.append({
                "Offense": offense_team,
                "Position": pos,
                "Stat": stat_col,
                "Opposing_Defense": defense_team,
                "Matchup_Multiplier": round(m_val, 3),
                "Edge_Rating": "🟢 Favorable" if m_val >= 1.04 else ("🔴 Tough" if m_val <= 0.96 else "⚪ Neutral")
            })
    st.dataframe(pd.DataFrame(mult_rows), use_container_width=True, hide_index=True)

    st.markdown("### 3. Latest Injury Report & Statuses")
    if not injuries_df.empty and "team" in injuries_df.columns:
        game_inj = injuries_df[injuries_df["team"].isin([away_sel, home_sel])].copy()
        keep_cols = [c for c in ["team", "full_name", "position", "report_primary_injury", "report_status", "practice_status"] if c in game_inj.columns]
        if not game_inj.empty and keep_cols:
            st.dataframe(game_inj[keep_cols], use_container_width=True, hide_index=True)
        else:
            st.info("No reported injuries listed for these two teams in the latest weekly feed.")
    else:
        st.info("Injury feed unavailable for the selected season year.")

with tab_parlay:
    st.subheader("🎟️ $5 +EV Sportsbook Parlay Builder")
    st.write("Combine 2 to 6 uncorrelated +EV legs (ideally from different games) using a **$5 flat stake cap**.")
    if not plays:
        st.info("Run a scan in the **+EV Prop Scanner** tab first to populate eligible legs.")
    else:
        parlay_options = [f"{p['player']} {p['pick']} @ {p['odds']} ({p['best_book']}) [True: {p['true_prob']}%]" for p in plays]
        chosen_indices = st.multiselect(
            "Select Parlay Legs:",
            options=range(len(parlay_options)),
            format_func=lambda i: parlay_options[i]
        )

        if len(chosen_indices) >= 2:
            selected_legs = [plays[i] for i in chosen_indices]
            matchups = [leg["matchup"] for leg in selected_legs]
            if len(matchups) != len(set(matchups)):
                st.warning("⚠️ Same-Game Correlation Warning: Two or more legs are from the same game, which alters true joint probability.")

            combined_true_prob = 1.0
            combined_dec_odds = 1.0
            for leg in selected_legs:
                combined_true_prob *= (leg["true_prob"] / 100.0)
                combined_dec_odds *= american_to_decimal(leg["odds"])

            parlay_american = decimal_to_american(combined_dec_odds)
            parlay_ev_pct = ((combined_true_prob * (combined_dec_odds - 1)) - (1 - combined_true_prob)) * 100
            parlay_stake = 5.00
            potential_payout = round(parlay_stake * combined_dec_odds, 2)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Combined Odds", f"{parlay_american:+d}")
            c2.metric("True Hit Prob", f"{combined_true_prob*100:.2f}%")
            c3.metric("Parlay EV%", f"{parlay_ev_pct:+.2f}%")
            c4.metric("$5 Ticket Payout", f"${potential_payout:.2f}")

with tab_clv:
    st.subheader("📈 Closing Line Value (CLV) Tracker & Performance Summary")

    if os.path.exists(LOG_FILE):
        log_df = load_or_init_log()

        total_bets = len(log_df)
        clv_series = pd.to_numeric(log_df["clv_pct"], errors="coerce").dropna()
        avg_clv = f"{clv_series.mean():+.2f}%" if not clv_series.empty else "N/A"
        beat_close_rate = f"{(clv_series > 0).mean() * 100:.1f}%" if not clv_series.empty else "N/A"

        graded = log_df[log_df["result"].astype(str).str.upper().isin(["W", "L"])]
        win_rate = f"{(graded['result'].astype(str).str.upper() == 'W').mean() * 100:.1f}%" if not graded.empty else "N/A"
        net_profit = pd.to_numeric(log_df["net_profit"], errors="coerce").fillna(0.0).sum()

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Bets", total_bets)
        k2.metric("Average CLV%", avg_clv)
        k3.metric("Beat Closing Line", beat_close_rate)
        k4.metric("Graded Win Rate", win_rate)
        k5.metric("Net Profit", f"${net_profit:+.2f}")

        b_col1, b_col2, b_col3 = st.columns([1.5, 1.5, 2])
        with b_col1:
            if st.button("🔄 Snapshot Pinnacle Closing Lines"):
                if not api_key:
                    st.error("No API key configured.")
                else:
                    count = update_closing_lines(api_key)
                    st.success(f"Updated closing lines for {count} bet(s).")
                    st.rerun()
        with b_col2:
            csv_bytes = log_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download nfl_ev_log.csv",
                data=csv_bytes,
                file_name="nfl_ev_log.csv",
                mime="text/csv"
            )

        st.caption("Edit the **result** column (`W`, `L`, `P`, or `PENDING`) directly below and click **Save Graded Results** to update profit.")
        edited_df = st.data_editor(
            log_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "result": st.column_config.SelectboxColumn(
                    "Result",
                    options=["PENDING", "W", "L", "P"],
                    required=True
                )
            }
        )
        if st.button("💾 Save Graded Results"):
            updated_df = recalculate_profits(edited_df)
            updated_df.to_csv(LOG_FILE, index=False)
            st.success("Saved graded results and recalculated net profit!")
            st.rerun()
    else:
        st.info("No bets logged yet. Use the **+EV Prop Scanner** tab to save bets to `nfl_ev_log.csv`.")

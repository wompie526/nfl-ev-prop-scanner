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
st.set_page_config(page_title="NFL Kalshi, PrizePicks & Underdog Scanner", layout="wide")
st.title("🏈 NFL High-Probability Scanner: Kalshi • PrizePicks • Underdog")

LOG_FILE = "nfl_ev_log.csv"
ODDS_API_BASE = "https://" + "api" + ".the-odds-api.com"
OPEN_METEO_URL = "/".join(["https:/", ".".join(["api", "open-meteo", "com"]), "v1", "forecast"])
LEAGUE_AVG_TEAM_TOTAL = 22.5
MAX_PROP_LEAD_HOURS = 48
PRIZEPICKS_BREAKEVEN = 0.5434  # -119 implied probability (5-Pick Flex)
UNDERDOG_BREAKEVEN = 0.5495    # -122 implied probability (5-Pick Insured)
CACHE_TTL_SECONDS = 900        # 15-minute scan cache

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

NFL_STADIUMS = {
    "ARI": (33.5276, -112.2626, True),  "ATL": (33.7554, -84.4006, True),
    "BAL": (39.2780, -76.6227, False),  "BUF": (42.7738, -78.7870, False),
    "CAR": (35.2258, -80.8528, False),  "CHI": (41.8623, -87.6167, False),
    "CIN": (39.0955, -84.5161, False),  "CLE": (41.5061, -81.6995, False),
    "DAL": (32.7473, -97.0945, True),   "DEN": (39.7439, -105.0201, False),
    "DET": (42.3400, -83.0456, True),   "GB":  (44.5013, -88.0622, False),
    "HOU": (29.6847, -95.4107, True),   "IND": (39.7601, -86.1639, True),
    "JAX": (30.3240, -81.6373, False),  "KC":  (39.0489, -94.4839, False),
    "LV":  (36.0909, -115.1833, True),  "LAC": (33.9535, -118.3392, True),
    "LA":  (33.9535, -118.3392, True),  "MIA": (25.9580, -80.2389, False),
    "MIN": (44.9736, -93.2575, True),   "NE":  (42.0909, -71.2643, False),
    "NO":  (29.9511, -90.0812, True),   "NYG": (40.8128, -74.0742, False),
    "NYJ": (40.8128, -74.0742, False),  "PHI": (39.9008, -75.1675, False),
    "PIT": (40.4468, -80.0158, False),  "SF":  (37.4033, -121.9694, False),
    "SEA": (47.5952, -122.3316, False), "TB":  (27.9759, -82.5033, False),
    "TEN": (36.1665, -86.7713, False),  "WAS": (38.9076, -76.8645, False),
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

# --- 0. MULTI-KEY SECRETS LOADER & AUTOMATIC FAILOVER POOL ---

def load_api_keys_from_secrets() -> list[str]:
    """Loads up to 3+ Odds API keys from Streamlit secrets or environment variables."""
    keys = []
    candidate_names = [
        "ODDS_API_KEY", "ODDS_API_KEY_1", "ODDS_API_KEY_2", "ODDS_API_KEY_3",
        "odds_api_key", "odds_api_key_1", "odds_api_key_2", "odds_api_key_3",
        "API_KEY", "API_KEY_1", "API_KEY_2", "API_KEY_3", "THE_ODDS_API_KEY"
    ]
    try:
        for k in candidate_names:
            if k in st.secrets:
                val = str(st.secrets[k]).strip()
                if val and val not in keys:
                    keys.append(val)
        for k, v in st.secrets.items():
            if isinstance(v, str) and v.strip() and v.strip() not in keys and "key" in k.lower():
                keys.append(v.strip())
    except Exception:
        pass

    for k in candidate_names:
        env_val = os.environ.get(k, "").strip()
        if env_val and env_val not in keys:
            keys.append(env_val)
    return keys

def parse_api_keys(raw_input: str) -> list[str]:
    """Parses comma/newline separated keys or falls back to Streamlit secrets."""
    parsed = [k.strip() for k in re.split(r"[,\n;]+", raw_input or "") if k.strip()]
    return parsed if parsed else load_api_keys_from_secrets()

class OddsApiKeyPool:
    """Rotates automatically across multiple API keys when one runs out of credits."""
    def __init__(self, keys: list[str], min_reserve: int = 2):
        self.keys = [k for k in keys if k]
        self.min_reserve = min_reserve
        self.idx = 0
        self.credits_map: dict[int, str] = {}

    def has_keys(self) -> bool:
        return len(self.keys) > 0

    def get(self, url: str, params: dict, timeout: int = 15) -> requests.Response | None:
        if not self.keys:
            return None
        last_resp = None
        while self.idx < len(self.keys):
            cur_key = self.keys[self.idx]
            req_params = {**params, "apiKey": cur_key}
            resp = requests.get(url, params=req_params, timeout=timeout)
            last_resp = resp
            rem_header = resp.headers.get("x-requests-remaining")
            if rem_header is not None:
                self.credits_map[self.idx] = str(rem_header)

            # Check if quota exhausted or unauthorized -> switch to next key
            if resp.status_code in (401, 402, 429) or "OUT_OF_USAGE_CREDITS" in resp.text:
                self.credits_map[self.idx] = "0"
                self.idx += 1
                continue

            if resp.status_code == 200:
                try:
                    if rem_header is not None and int(rem_header) <= self.min_reserve and (self.idx + 1) < len(self.keys):
                        self.idx += 1
                except Exception:
                    pass
                return resp

            return resp
        return last_resp

    def status_summary(self) -> str:
        if not self.keys:
            return "No Keys"
        active_num = min(self.idx + 1, len(self.keys))
        rem = self.credits_map.get(min(self.idx, len(self.keys) - 1), "N/A")
        return f"Key #{active_num}/{len(self.keys)} ({rem} left)"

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

# --- 1B. LIVE FREE STADIUM WEATHER & WIND FORECAST (OPEN-METEO) ---

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_stadium_weather(home_abbr: str, kickoff_iso: str) -> dict:
    info = NFL_STADIUMS.get(home_abbr)
    if not info:
        return {"summary": "N/A", "wind_mph": 0.0, "temp_f": None, "precip": 0.0, "is_dome": False}

    lat, lon, is_dome = info
    if is_dome:
        return {"summary": "🏟️ Dome", "wind_mph": 0.0, "temp_f": 70.0, "precip": 0.0, "is_dome": True}

    try:
        resp = requests.get(
            OPEN_METEO_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,wind_speed_10m,precipitation_probability",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "timezone": "UTC",
                "forecast_days": 7,
            },
            timeout=8,
        )
        if resp.status_code != 200:
            return {"summary": "Outdoor (N/A)", "wind_mph": 0.0, "temp_f": None, "precip": 0.0, "is_dome": False}

        hourly = resp.json().get("hourly", {})
        times = hourly.get("time", [])
        temps = hourly.get("temperature_2m", [])
        winds = hourly.get("wind_speed_10m", [])
        precips = hourly.get("precipitation_probability", [])
        if not times:
            return {"summary": "Outdoor (N/A)", "wind_mph": 0.0, "temp_f": None, "precip": 0.0, "is_dome": False}

        target_prefix = kickoff_iso[:13] if kickoff_iso else ""
        idx = next((i for i, t in enumerate(times) if t.startswith(target_prefix)), 0)
        w_mph = round(float(winds[idx]), 1) if idx < len(winds) else 0.0
        t_f = round(float(temps[idx])) if idx < len(temps) else None
        p_prob = int(precips[idx]) if idx < len(precips) and precips[idx] is not None else 0

        icon = "🌬️" if w_mph >= 15.0 else ("🌧️" if p_prob >= 50 else "☀️")
        summary = f"{icon} {t_f}°F | {w_mph} mph wind | {p_prob}% precip"
        return {"summary": summary, "wind_mph": w_mph, "temp_f": t_f, "precip": p_prob, "is_dome": False}
    except Exception:
        return {"summary": "Outdoor (N/A)", "wind_mph": 0.0, "temp_f": None, "precip": 0.0, "is_dome": False}

# --- 2. NFL_DATA_PY BASELINES, L10 LINE HIT, FUNNEL TAGS & CHARTS ---

@st.cache_data(ttl=3600, show_spinner=False)
def load_nfl_analytics_data(season: int) -> tuple[dict, dict, dict, dict, pd.DataFrame, pd.DataFrame]:
    if not NFL_DATA_AVAILABLE:
        return {}, {}, {}, {}, pd.DataFrame(), pd.DataFrame()

    active_season = season
    try:
        df = nfl.import_weekly_data([active_season])
    except Exception:
        active_season = season - 1
        try:
            df = nfl.import_weekly_data([active_season])
        except Exception:
            return {}, {}, {}, {}, pd.DataFrame(), pd.DataFrame()

    df = df[df["season_type"] == "REG"].copy()
    if df.empty:
        return {}, {}, {}, {}, pd.DataFrame(), pd.DataFrame()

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
            stats_summary[f"{col}_last10"] = [float(x) for x in vals[-10:]]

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

    funnel_tags = {}
    if not def_summary.empty:
        lg_pass_allowed = def_summary["Def_Pass_YPG_Allowed"].mean()
        lg_rush_allowed = def_summary["Def_Rush_YPG_Allowed"].mean()
        for tm, row in def_summary.iterrows():
            p_diff = row["Def_Pass_YPG_Allowed"] - lg_pass_allowed
            r_diff = row["Def_Rush_YPG_Allowed"] - lg_rush_allowed
            if r_diff <= -12.0 and p_diff >= 10.0:
                funnel_tags[tm] = "🎯 Pass-Funnel Def"
            elif p_diff <= -15.0 and r_diff >= 10.0:
                funnel_tags[tm] = "🏃 Run-Funnel Def"
            else:
                funnel_tags[tm] = "Balanced Def"

    team_eff = off_summary.join(def_summary, how="outer").round(1).reset_index()
    team_eff.rename(columns={team_eff.columns[0]: "Team"}, inplace=True)
    team_eff["Def_Style"] = team_eff["Team"].map(lambda x: funnel_tags.get(x, "Balanced Def"))

    try:
        inj_df = nfl.import_injuries([active_season])
        if not inj_df.empty and "week" in inj_df.columns:
            latest_week = inj_df["week"].max()
            inj_df = inj_df[inj_df["week"] == latest_week].copy()
    except Exception:
        inj_df = pd.DataFrame()

    return player_profiles, norm_index, dict(def_multipliers), funnel_tags, team_eff, inj_df

def get_nfl_last10_chart_and_hit(profile: dict | None, market_key: str, line_point: float, side: str) -> tuple[list[float], str]:
    if not profile or market_key not in MARKET_TO_STAT:
        return [], "N/A"
    stat_col, _, _ = MARKET_TO_STAT[market_key]
    bars = profile.get(f"{stat_col}_last10", [])
    if not bars:
        return [], "N/A"
    hits = sum(1 for v in bars if (side == "Over" and v > line_point) or (side == "Under" and v < line_point))
    total = len(bars)
    pct = int(round((hits / total) * 100))
    return bars, f"{hits}/{total} ({pct}%)"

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
    wind_mph: float = 0.0,
    use_script_scaling: bool = True
) -> tuple[float, str]:
    if not use_script_scaling:
        return 1.0, ""

    mult = 1.0
    if team_implied_total is not None:
        ratio = team_implied_total / LEAGUE_AVG_TEAM_TOTAL
        mult = max(0.88, min(1.14, 1.0 + 0.35 * (ratio - 1.0)))

    if market_key == "player_rush_yds" and team_spread is not None:
        spread_nudge = max(-0.06, min(0.06, -team_spread * 0.005))
        mult += spread_nudge

    weather_note = ""
    if wind_mph >= 15.0:
        if market_key in ("player_pass_yds", "player_reception_yds", "player_pass_tds"):
            mult *= 0.94
            weather_note = f"⚠️ High Wind ({wind_mph} mph)"
        elif market_key == "player_rush_yds":
            mult *= 1.04
            weather_note = f"🌬️ Wind Boost ({wind_mph} mph)"

    return round(mult, 4), weather_note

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

# --- 3. TRUE HIT PROBABILITY, CONFIDENCE BADGE & KELLY EVALUATOR ---

def compute_blended_probability(
    model_prob: float | None = None,
    sharp_side_odds: int | None = None,
    sharp_opp_odds: int | None = None,
    model_weight: float = 0.40,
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
    min_ev_pct: float = 0.01,
    min_true_prob: float = 0.555
) -> dict | None:
    true_prob = prob_info["true_prob_raw"]
    if true_prob < min_true_prob:
        return None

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

def get_confidence_badge(
    true_prob: float,
    sim_def_hit: str,
    alert: str,
    is_outlier: bool
) -> str:
    if is_outlier or "⚠️" in alert:
        return "⚠️ Low"

    hit_pct = None
    m = re.search(r"\((\d+)%\)", sim_def_hit)
    if m and not sim_def_hit.startswith("0/0"):
        hit_pct = int(m.group(1))

    if hit_pct is not None and hit_pct < 40:
        return "⚠️ Low"

    if true_prob >= 58.0 and (hit_pct is None or hit_pct >= 50):
        return "🔥 High"
    return "✅ Medium"

# --- 4. CREDIT-OPTIMIZED ODDS API HELPERS (WITH KEY ROTATION) ---

def fetch_upcoming_events_free(pool: OddsApiKeyPool, hours_ahead: int) -> tuple[list[dict], str]:
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc + timedelta(hours=hours_ahead)
    time_from = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    time_to = cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    events_url = "/".join([ODDS_API_BASE, "v4", "sports", "americanfootball_nfl", "events"])

    resp = pool.get(
        events_url,
        params={"commenceTimeFrom": time_from, "commenceTimeTo": time_to},
        timeout=15
    )
    if resp is None or resp.status_code != 200:
        code = resp.status_code if resp else "N/A"
        txt = resp.text[:200] if resp else "No API keys configured"
        raise RuntimeError(f"Odds API returned status {code}: {txt}")

    return resp.json(), pool.status_summary()

def fetch_game_lines(pool: OddsApiKeyPool, time_from: str, time_to: str, event_ids_filter: set[str] | None = None) -> tuple[dict, str]:
    params = {
        "regions": "us,eu",
        "markets": "spreads,totals",
        "oddsFormat": "american",
        "commenceTimeFrom": time_from,
        "commenceTimeTo": time_to
    }
    if event_ids_filter:
        params["eventIds"] = ",".join(event_ids_filter)

    odds_url = "/".join([ODDS_API_BASE, "v4", "sports", "americanfootball_nfl", "odds"])
    resp = pool.get(odds_url, params=params, timeout=15)
    if resp is None or resp.status_code != 200:
        return {}, pool.status_summary()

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

    return game_lines, pool.status_summary()
def run_prop_scanner(
    key_pool: OddsApiKeyPool,
    bankroll: float,
    hours_ahead: int,
    model_weight: float,
    markets: list[str],
    allowed_books: list[str],
    require_pinnacle: bool,
    use_script_scaling: bool,
    strict_usage_floors: bool,
    min_true_prob: float,
    max_edge_cap: float,
    min_ev_pct: float,
    divergence_threshold: float,
    player_profiles: dict,
    norm_index: dict,
    def_multipliers: dict,
    funnel_tags: dict,
    selected_event_ids: list[str] | None = None
) -> tuple[list[dict], list[dict], list[dict], list[dict], str, int, int]:
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc + timedelta(hours=hours_ahead)
    prop_cutoff_utc = now_utc + timedelta(hours=MAX_PROP_LEAD_HOURS)
    time_from = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    time_to = cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    events, _ = fetch_upcoming_events_free(key_pool, hours_ahead)
    if selected_event_ids:
        events = [e for e in events if e["id"] in selected_event_ids]

    event_id_set = {e["id"] for e in events} if events else None
    game_lines_map, _ = (
        fetch_game_lines(key_pool, time_from, time_to, event_id_set)
        if (use_script_scaling and events)
        else ({}, "")
    )

    kalshi_opps, prizepicks_pool, underdog_pool, slate_games = [], [], [], []
    skipped_far, filtered_backups = 0, 0
    markets_str = ",".join(markets)
    regions_param = "us,eu,us_ex" if "kalshi" in allowed_books else "us,eu"

    for ev in events:
        ev_id = ev["id"]
        h_team, a_team = ev["home_team"], ev["away_team"]
        h_abbr = TEAM_NAME_TO_ABBR.get(h_team, "")
        a_abbr = TEAM_NAME_TO_ABBR.get(a_team, "")
        matchup = f"{a_team} @ {h_team}"
        kickoff = ev.get("commence_time", "")
        gl = game_lines_map.get(ev_id, {})

        wx = fetch_stadium_weather(h_abbr, kickoff)
        wind_mph = wx.get("wind_mph", 0.0)

        slate_games.append({
            "event_id": ev_id, "matchup": matchup,
            "weather": wx.get("summary", "N/A"),
            "home_def_style": funnel_tags.get(h_abbr, "Balanced Def"),
            "away_def_style": funnel_tags.get(a_abbr, "Balanced Def"),
            "total": gl.get("total"), "home_spread": gl.get("home_spread"),
            "home_implied": gl.get("home_implied"), "away_implied": gl.get("away_implied"),
            "commence_time": kickoff
        })

        if kickoff:
            try:
                if datetime.fromisoformat(kickoff.replace("Z", "+00:00")) > prop_cutoff_utc:
                    skipped_far += 1
                    continue
            except Exception:
                pass

        ev_odds_url = "/".join([ODDS_API_BASE, "v4", "sports", "americanfootball_nfl", "events", ev_id, "odds"])
        resp = key_pool.get(
            ev_odds_url,
            params={"regions": regions_param, "markets": markets_str, "oddsFormat": "american"},
            timeout=15
        )
        if resp is None or resp.status_code != 200:
            continue

        grouped = defaultdict(lambda: defaultdict(dict))
        for bk in resp.json().get("bookmakers", []):
            b_key = bk["key"]
            for mkt in bk.get("markets", []):
                mk = mkt["key"]
                for out in mkt.get("outcomes", []):
                    pl, sd, pt, pr = out.get("description"), out.get("name"), out.get("point"), out.get("price")
                    if pl and sd and pt is not None:
                        grouped[(mk, pl, pt)][b_key][sd] = pr

        for (mk, pl, pt), books in grouped.items():
            sharp_px = books.get("pinnacle", {})
            prof = match_player_profile(pl, player_profiles, norm_index)
            ok_usage, _ = passes_usage_floor(prof, mk, strict_usage_floors)
            if not ok_usage:
                filtered_backups += 1
                continue

            t_abbr, o_abbr = resolve_teams(prof, h_abbr, a_abbr)
            t_imp = gl.get("home_implied") if t_abbr == h_abbr else (gl.get("away_implied") if t_abbr == a_abbr else None)
            t_spr = gl.get("home_spread") if t_abbr == h_abbr else (gl.get("away_spread") if t_abbr == a_abbr else None)
            s_mult, wx_note = compute_script_multiplier(mk, t_imp, t_spr, wind_mph, use_script_scaling)
            opp_funnel = funnel_tags.get(o_abbr, "")
            funnel_note = opp_funnel if opp_funnel in ("🎯 Pass-Funnel Def", "🏃 Run-Funnel Def") else ""

            for sd in ("Over", "Under"):
                opp_sd = "Under" if sd == "Over" else "Over"
                m_prob, proj_val, tot_mult = get_model_probability(prof, mk, pt, sd, o_abbr, def_multipliers, s_mult)
                sim_hit = get_similar_def_hit_rate(prof, mk, pt, sd, o_abbr, def_multipliers)
                last10_bars, l10_line_hit = get_nfl_last10_chart_and_hit(prof, mk, pt, sd)

                p_info = compute_blended_probability(
                    model_prob=m_prob, sharp_side_odds=sharp_px.get(sd), sharp_opp_odds=sharp_px.get(opp_sd),
                    model_weight=model_weight, require_pinnacle=require_pinnacle, divergence_threshold=divergence_threshold
                )
                if not p_info:
                    continue

                active_wx_note = wx_note if (sd == "Over" or "Boost" not in wx_note) else ""
                if sd == "Under" and "High Wind" in active_wx_note:
                    active_wx_note = f"🌬️ Wind Helps Under ({wind_mph} mph)"

                combined_notes = " | ".join(filter(None, [p_info["alert"], active_wx_note, funnel_note]))

                # 1ST PRIORITY: KALSHI (and backup sportsbooks)
                best_bk, best_pr = None, -99999
                if "kalshi" in allowed_books and "kalshi" in books and sd in books["kalshi"]:
                    best_bk, best_pr = "kalshi", books["kalshi"][sd]
                else:
                    for bk_k, sds in books.items():
                        if bk_k not in ("pinnacle", "kalshi") and bk_k in allowed_books and sd in sds and sds[sd] > best_pr:
                            best_pr, best_bk = sds[sd], bk_k

                if best_bk:
                    ev_res = evaluate_sportsbook_bet(p_info, best_pr, bankroll, best_bk, 0.25, max_edge_cap, min_ev_pct, min_true_prob)
                    if ev_res:
                        bk_notes = " | ".join(filter(None, [ev_res["alert"], active_wx_note, funnel_note]))
                        bk_conf = get_confidence_badge(ev_res["true_prob"], sim_hit, bk_notes, ev_res["is_outlier"])
                        kalshi_opps.append({
                            "event_id": ev_id, "commence_time": kickoff, "matchup": matchup,
                            "player": pl, "team": t_abbr or "N/A", "vs_def": o_abbr or "N/A",
                            "market": mk, "market_label": MARKET_LABELS.get(mk, mk),
                            "side": sd, "point": pt, "pick": f"{sd} {pt}", "confidence": bk_conf,
                            "proj_mean": proj_val, "l10_hit": l10_line_hit, "last_10": last10_bars,
                            "sim_def_hit": sim_hit, "weather": wx.get("summary", "N/A"),
                            "best_book": best_bk, "odds": best_pr, **ev_res, "alert": bk_notes
                        })

                # 2ND PRIORITY: PRIZEPICKS (54.34% break-even)
                pp_edge = round((p_info["true_prob_raw"] - PRIZEPICKS_BREAKEVEN) * 100, 2)
                is_pp_out = pp_edge > (max_edge_cap * 100)
                pp_alert = "⚠️ Outlier — Check Injury/Line" if is_pp_out else combined_notes
                if p_info["true_prob_raw"] >= min_true_prob and pp_edge > 0:
                    pp_conf = get_confidence_badge(p_info["true_prob"], sim_hit, pp_alert, is_pp_out)
                    prizepicks_pool.append({
                        "event_id": ev_id, "player": pl, "pick": f"{sd} {pt}", "confidence": pp_conf,
                        "market": MARKET_LABELS.get(mk, mk), "true_prob": p_info["true_prob"],
                        "pp_edge_pct": pp_edge, "proj_mean": proj_val, "l10_hit": l10_line_hit,
                        "last_10": last10_bars, "sim_def_hit": sim_hit, "weather": wx.get("summary", "N/A"),
                        "matchup": matchup, "source": p_info["source"],
                        "is_outlier": is_pp_out, "alert": pp_alert
                    })

                # 3RD PRIORITY: UNDERDOG PICK'EM (54.95% break-even)
                ud_edge = round((p_info["true_prob_raw"] - UNDERDOG_BREAKEVEN) * 100, 2)
                is_ud_out = ud_edge > (max_edge_cap * 100)
                ud_alert = "⚠️ Outlier — Check Injury/Line" if is_ud_out else combined_notes
                if p_info["true_prob_raw"] >= max(min_true_prob, UNDERDOG_BREAKEVEN) and ud_edge > 0:
                    ud_conf = get_confidence_badge(p_info["true_prob"], sim_hit, ud_alert, is_ud_out)
                    underdog_pool.append({
                        "event_id": ev_id, "player": pl, "pick": f"{sd} {pt}", "confidence": ud_conf,
                        "market": MARKET_LABELS.get(mk, mk), "true_prob": p_info["true_prob"],
                        "ud_edge_pct": ud_edge, "proj_mean": proj_val, "l10_hit": l10_line_hit,
                        "last_10": last10_bars, "sim_def_hit": sim_hit, "weather": wx.get("summary", "N/A"),
                        "matchup": matchup, "source": p_info["source"],
                        "is_outlier": is_ud_out, "alert": ud_alert
                    })

    conf_rank = {"🔥 High": 0, "✅ Medium": 1, "⚠️ Low": 2}
    kalshi_opps.sort(key=lambda x: (0 if x["best_book"] == "kalshi" else 1, conf_rank.get(x["confidence"], 1), -x["true_prob"], -x["ev_pct"]))
    prizepicks_pool.sort(key=lambda x: (conf_rank.get(x["confidence"], 1), -x["true_prob"]))
    underdog_pool.sort(key=lambda x: (conf_rank.get(x["confidence"], 1), -x["true_prob"]))
    return kalshi_opps, prizepicks_pool, underdog_pool, slate_games, key_pool.status_summary(), skipped_far, filtered_backups

# --- 5. CSV LOGGING & CLV HELPERS ---

LOG_COLS = [
    "bet_id", "logged_at_utc", "event_id", "commence_time", "matchup",
    "player", "market", "side", "point", "book", "bet_odds",
    "open_sharp_prob", "true_prob", "ev_pct", "stake",
    "close_pin_side", "close_pin_opp", "close_sharp_prob", "clv_pct",
    "result", "net_profit"
]

def load_or_init_log() -> pd.DataFrame:
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)
        for c in LOG_COLS:
            if c not in df.columns:
                df[c] = ""
        return df
    return pd.DataFrame(columns=LOG_COLS)

def log_play_to_csv(play: dict, custom_stake: float | None = None):
    df = load_or_init_log()
    row = {
        "bet_id": str(uuid.uuid4())[:8],
        "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "event_id": play["event_id"], "commence_time": play["commence_time"],
        "matchup": play["matchup"], "player": play["player"], "market": play["market"],
        "side": play["side"], "point": play["point"], "book": play["best_book"],
        "bet_odds": play["odds"], "open_sharp_prob": play["sharp_prob"],
        "true_prob": play["true_prob"], "ev_pct": play["ev_pct"],
        "stake": custom_stake if custom_stake is not None else play["stake"],
        "close_pin_side": "", "close_pin_opp": "", "close_sharp_prob": "",
        "clv_pct": "", "result": "PENDING", "net_profit": 0.0
    }
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(LOG_FILE, index=False)

def update_closing_lines(key_pool: OddsApiKeyPool) -> int:
    if not os.path.exists(LOG_FILE):
        return 0
    df = load_or_init_log()
    pending = df[df["close_sharp_prob"].isna() | (df["close_sharp_prob"] == "")]
    if pending.empty:
        return 0
    updated = 0
    for ev_id, grp in pending.groupby("event_id"):
        mkts = ",".join(grp["market"].unique())
        close_url = "/".join([ODDS_API_BASE, "v4", "sports", "americanfootball_nfl", "events", ev_id, "odds"])
        r = key_pool.get(
            close_url,
            params={"regions": "eu", "markets": mkts, "oddsFormat": "american"},
            timeout=15
        )
        if r is None or r.status_code != 200:
            continue
        pin = next((b for b in r.json().get("bookmakers", []) if b["key"] == "pinnacle"), None)
        if not pin:
            continue
        lkp = {(m["key"], o.get("description"), o.get("point"), o.get("name")): o.get("price")
               for m in pin.get("markets", []) for o in m.get("outcomes", [])}
        for idx, row in grp.iterrows():
            sd = row["side"]
            opp = "Under" if sd == "Over" else "Over"
            sp, op = lkp.get((row["market"], row["player"], row["point"], sd)), lkp.get((row["market"], row["player"], row["point"], opp))
            if sp is not None and op is not None:
                c_prob, _ = power_devig(int(sp), int(op))
                c_pct = round(c_prob * 100, 2)
                b_imp = round(american_to_implied(int(row["bet_odds"])) * 100, 2)
                df.at[idx, "close_pin_side"], df.at[idx, "close_pin_opp"] = int(sp), int(op)
                df.at[idx, "close_sharp_prob"], df.at[idx, "clv_pct"] = c_pct, round(c_pct - b_imp, 2)
                updated += 1
    df.to_csv(LOG_FILE, index=False)
    return updated

def recalculate_profits(df: pd.DataFrame) -> pd.DataFrame:
    for idx, row in df.iterrows():
        res = str(row.get("result", "PENDING")).strip().upper()
        stk = float(row.get("stake", 0.0))
        dec = american_to_decimal(int(row.get("bet_odds", -110)))
        df.at[idx, "net_profit"] = round(stk * (dec - 1.0), 2) if res == "W" else (round(-stk, 2) if res == "L" else 0.0)
    return df

def build_diversified_5pick_slip(pool: list[dict], max_legs: int = 5) -> list[dict]:
    slip, used_p, used_g = [], set(), set()
    for leg in pool:
        if leg.get("is_outlier") or leg.get("confidence") == "⚠️ Low":
            continue
        p, g = leg["player"], leg.get("event_id", leg["matchup"])
        if p not in used_p and g not in used_g:
            slip.append(leg)
            used_p.add(p)
            used_g.add(g)
            if len(slip) >= max_legs:
                break
    return slip

def render_mobile_top_cards(plays: list[dict], mode: str = "book", max_cards: int = 3):
    clean = [p for p in plays if not p.get("is_outlier") and p.get("confidence") != "⚠️ Low"][:max_cards]
    if not clean:
        clean = plays[:max_cards]
    if not clean:
        return
    st.markdown("#### 📱 Top Mobile Quick-Cards")
    cols = st.columns(len(clean))
    for col, item in zip(cols, clean):
        with col:
            with st.container(border=True):
                mkt_lbl = item.get("market_label") or item.get("market", "")
                st.markdown(f"**{item['confidence']} • {item['player']}**")
                st.markdown(f"### {item['pick']} {mkt_lbl}")
                if mode == "book":
                    st.caption(f"🎯 **{item['true_prob']}% Win** | **{item['best_book'].upper()} ({item['odds']})** | +{item['ev_pct']}% EV")
                elif mode == "pp":
                    st.caption(f"🎯 **{item['true_prob']}% Win** | **+{item['pp_edge_pct']}% vs 54.3%**")
                else:
                    st.caption(f"🎯 **{item['true_prob']}% Win** | **+{item['ud_edge_pct']}% vs 55.0%**")
                st.caption(f"📊 L10 Line: **{item.get('l10_hit', 'N/A')}** | Proj: **{item.get('proj_mean', 'N/A')}**")
                st.caption(f"🛡️ {item.get('sim_def_hit', 'N/A')} | {item.get('weather', '')}")
                if item.get("alert"):
                    st.caption(f"📝 {item['alert']}")

# --- 6. VISUAL COLUMN CONFIG & SIDEBAR UI ---

BOOK_VISUAL_CONFIG = {
    "true_prob": st.column_config.ProgressColumn("True Win %", format="%.1f%%", min_value=50.0, max_value=70.0),
    "ev_pct": st.column_config.ProgressColumn("Net +EV %", format="+%.2f%%", min_value=0.0, max_value=15.0),
    "last_10": st.column_config.BarChartColumn("Last 10 Games", y_min=0),
}

PP_VISUAL_CONFIG = {
    "true_prob": st.column_config.ProgressColumn("True Win %", format="%.1f%%", min_value=50.0, max_value=70.0),
    "pp_edge_pct": st.column_config.ProgressColumn("Edge vs 54.3%", format="+%.2f%%", min_value=0.0, max_value=15.0),
    "last_10": st.column_config.BarChartColumn("Last 10 Games", y_min=0),
}

UD_VISUAL_CONFIG = {
    "true_prob": st.column_config.ProgressColumn("True Win %", format="%.1f%%", min_value=50.0, max_value=70.0),
    "ud_edge_pct": st.column_config.ProgressColumn("Edge vs 55.0%", format="+%.2f%%", min_value=0.0, max_value=15.0),
    "last_10": st.column_config.BarChartColumn("Last 10 Games", y_min=0),
}

with st.sidebar:
    st.header("⚙️ Kalshi • PrizePicks • Underdog")
    secret_keys = load_api_keys_from_secrets()
    raw_keys_input = st.text_input(
        "Odds API Keys (comma-separated or in Secrets)",
        value=",".join(secret_keys),
        type="password",
        help="Add ODDS_API_KEY_1, ODDS_API_KEY_2, ODDS_API_KEY_3 in Streamlit Secrets for auto-failover."
    )
    active_keys = parse_api_keys(raw_keys_input)
    st.caption(f"🔑 **{len(active_keys)} API key(s)** loaded in auto-failover pool.")

    bankroll = st.number_input("Bankroll ($)", min_value=5.0, value=10.0, step=5.0)
    heat_check = st.toggle("🔥 Post-Win Heat Check ($5 Unit)", value=False)
    unit_stake = 5.0 if heat_check else 2.0
    st.caption(f"Active Sunday Slip Unit: **${unit_stake:.2f}**")

    st.divider()
    strict_usage_floors = st.checkbox("Enable Strict Starter Usage Floors", value=True)
    min_true_prob_pct = st.slider("Min True Hit Probability (%)", 52.0, 62.0, 55.5, 0.5)
    min_ev_pct_input = st.slider("1st Priority Kalshi Min Net +EV (%)", 0.0, 10.0, 1.0, 0.5)
    max_edge_cap_pct = st.slider("Outlier Sanity Cap (%)", 10.0, 25.0, 15.0, 1.0)
    model_weight = st.slider("Model vs. Pinnacle Weight (Sharp-First = 0.40)", 0.0, 1.0, 0.40, 0.05)

    st.divider()
    selected_markets = st.multiselect(
        "Prop Markets", list(MARKET_LABELS.keys()),
        default=["player_pass_yds", "player_rush_yds", "player_reception_yds", "player_receptions"],
        format_func=lambda x: MARKET_LABELS[x]
    )
    selected_books = st.multiselect(
        "Target Platforms (Kalshi = 1st Priority)",
        ["kalshi", "draftkings", "fanduel", "betmgm", "caesars", "hardrockbet", "espnbet", "fanatics"],
        default=["kalshi", "draftkings", "fanduel"]
    )
    hours_ahead = st.slider("Slate Window (Hours)", 12, 168, 72, 12)
    use_script_scaling = st.checkbox("Use Vegas Script & Wind Scaling", value=True)
    require_pinnacle = st.checkbox("Require Pinnacle Sharp Line", value=True)

player_profiles, norm_index, def_multipliers, funnel_tags, team_eff, inj_df = load_nfl_analytics_data(datetime.now().year)
st.session_state.setdefault("slate_events", [])
st.session_state.setdefault("scan_cache", {})

c1, c2 = st.columns([1, 2])
with c1:
    if st.button("📋 1. Load Upcoming Games (0 Credits)", use_container_width=True):
        if not active_keys:
            st.error("Enter at least one Odds API key in the sidebar or Secrets.")
        else:
            try:
                evs, key_stat = fetch_upcoming_events_free(OddsApiKeyPool(active_keys), hours_ahead)
                st.session_state["slate_events"] = evs
                st.success(f"Loaded {len(evs)} games ({key_stat})")
            except Exception as e:
                st.error(f"Error: {e}")

selected_event_ids = []
with c2:
    if st.session_state["slate_events"]:
        ev_map = {f"{e['away_team']} @ {e['home_team']} ({e.get('commence_time', '')[:16]} UTC)": e["id"]
                  for e in st.session_state["slate_events"]}
        picked = st.multiselect("Filter Games (empty = all games within 48h)", list(ev_map.keys()))
        selected_event_ids = [ev_map[lbl] for lbl in picked]

n_games = len(selected_event_ids) if selected_event_ids else len(st.session_state["slate_events"])
if n_games > 0:
    est = (1 if use_script_scaling else 0) + (n_games * len(selected_markets))
    st.caption(f"💳 Estimated scan cost: **~{est} credits** (Auto-rotates across {len(active_keys)} key(s) if credits run out).")

with st.expander("⏱️ 60-Second Pre-Bet Sunday Checklist", expanded=False):
    st.markdown(f"""
    1. **Official Inactives (10s):** Confirm player & key teammates/defenders on the 90-min pregame report (8:30 / 11:30 / 3:50 PT).
    2. **Platform Priority Check (15s):** Check **1st Kalshi** single contracts first -> then **2nd PrizePicks (54.3%)** -> then **3rd Underdog (55.0%)**.
    3. **Wind & Weather (10s):** Outdoor games under **15 mph wind** before betting passing/receiving Overs (auto-flagged `🌬️` / `⚠️ High Wind`).
    4. **One Player, One Slip (15s):** Never duplicate a player across multiple Sunday tickets.
    5. **Stake Verified (10s):** Lock in slips at **${unit_stake:.2f}**.
    """)

if st.button("🚀 2. Run Kalshi -> PrizePicks -> Underdog Scan", type="primary", use_container_width=True):
    if not active_keys or not selected_markets:
        st.error("Ensure at least one API key is set and at least one market is selected.")
    else:
        c_key = (tuple(sorted(selected_event_ids)), tuple(sorted(selected_markets)), tuple(sorted(selected_books)),
                 hours_ahead, use_script_scaling, strict_usage_floors, model_weight, min_true_prob_pct, min_ev_pct_input)
        hit = st.session_state["scan_cache"].get(c_key)
        if hit and (time.time() - hit["ts"] < CACHE_TTL_SECONDS):
            st.info("⚡ Loaded from 15-minute cache (0 API credits used).")
            st.session_state["last_scan"] = hit["data"]
        else:
            with st.spinner("Scanning Kalshi (1st), PrizePicks (2nd) & Underdog (3rd) with auto-key failover..."):
                try:
                    k_opps, pp_p, ud_p, s_g, key_stat, skip_f, filt_b = run_prop_scanner(
                        OddsApiKeyPool(active_keys), bankroll, hours_ahead, model_weight, selected_markets, selected_books,
                        require_pinnacle, use_script_scaling, strict_usage_floors, min_true_prob_pct / 100.0,
                        max_edge_cap_pct / 100.0, min_ev_pct_input / 100.0, 0.10,
                        player_profiles, norm_index, def_multipliers, funnel_tags, selected_event_ids or None
                    )
                    res_pkg = {"opps": k_opps, "pp_pool": pp_p, "ud_pool": ud_p, "slate_games": s_g, "credits": key_stat, "filtered_backups": filt_b}
                    st.session_state["scan_cache"][c_key] = {"ts": time.time(), "data": res_pkg}
                    st.session_state["last_scan"] = res_pkg
                except Exception as e:
                    st.error(f"Scan failed: {e}")

scan_data = st.session_state.get("last_scan")
if scan_data:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🥇 1st: Kalshi / Books", len(scan_data["opps"]))
    m2.metric("🥈 2nd: PrizePicks", len(scan_data["pp_pool"]))
    m3.metric("🥉 3rd: Underdog", len(scan_data["ud_pool"]))
    m4.metric("Active Key Status", scan_data["credits"])

st.caption("**Confidence Legend (Probability-First):** 🔥 **High** (58.0%+ True Win %, 50%+ Sim Def Hit, No Wind/Sharp Alerts) | ✅ **Medium** (55.5%+ True Win %) | ⚠️ **Low** (Outlier, High Wind Over, Sharp Gap, or <40% Sim Def Hit)")

tab_kalshi, tab_pp, tab_ud, tab_matchup, tab_clv = st.tabs([
    "🥇 1st: Kalshi (Priority)", "🥈 2nd: PrizePicks Flex", "🥉 3rd: Underdog Pick'em", "🏟️ Weather & Funnels", "📒 CLV & Profit"
])

with tab_kalshi:
    st.subheader("🥇 1st Priority: Kalshi Contracts & Backup Sportsbooks")
    if not scan_data:
        st.info("Run a scan to view Kalshi high-probability plays.")
    elif not scan_data["opps"]:
        st.warning(f"0 Kalshi or sportsbook lines cleared {min_true_prob_pct}% Win % and +{min_ev_pct_input}% Net EV. Try lowering Min True Hit Probability (%).")
    else:
        opps = scan_data["opps"]
        render_mobile_top_cards(opps, mode="book", max_cards=3)
        st.markdown("#### Full Kalshi & Sportsbook Table")
        st.dataframe(
            pd.DataFrame(opps)[["confidence", "best_book", "player", "pick", "market_label", "odds", "true_prob", "book_implied", "ev_pct", "l10_hit", "proj_mean", "last_10", "sim_def_hit", "weather", "matchup", "alert"]],
            column_config=BOOK_VISUAL_CONFIG, use_container_width=True, hide_index=True
        )
        labels = [f"{i+1}. [{o['confidence']}] {o['best_book'].upper()}: {o['player']} {o['pick']} (@ {o['odds']}) | {o['true_prob']}% Win" for i, o in enumerate(opps)]
        idx = st.selectbox("Log Play to CLV Tracker", range(len(labels)), format_func=lambda i: labels[i])
        if st.button("💾 Log Selected Play"):
            log_play_to_csv(opps[idx], custom_stake=unit_stake)
            st.success(f"Logged {opps[idx]['player']} {opps[idx]['pick']} (${unit_stake:.2f})!")

with tab_pp:
    st.subheader(f"🥈 2nd Priority: PrizePicks 5-Pick Flex (${unit_stake:.2f} Unit | 54.3% Break-Even)")
    if not scan_data:
        st.info("Run a scan to view PrizePicks qualifiers.")
    elif not scan_data["pp_pool"]:
        st.warning(f"0 legs cleared your {min_true_prob_pct}% True Hit Probability threshold for PrizePicks.")
    else:
        render_mobile_top_cards(scan_data["pp_pool"], mode="pp", max_cards=3)
        slip = build_diversified_5pick_slip(scan_data["pp_pool"], 5)
        if slip:
            st.markdown("#### Auto-Built PrizePicks 5-Pick Slip (One Player, One Game)")
            st.dataframe(
                pd.DataFrame(slip)[["confidence", "player", "pick", "market", "true_prob", "pp_edge_pct", "l10_hit", "proj_mean", "last_10", "sim_def_hit", "weather", "matchup", "alert"]],
                column_config=PP_VISUAL_CONFIG, use_container_width=True, hide_index=True
            )
        st.markdown("#### All Qualifying PrizePicks Legs")
        st.dataframe(
            pd.DataFrame(scan_data["pp_pool"])[["confidence", "player", "pick", "market", "true_prob", "pp_edge_pct", "l10_hit", "proj_mean", "last_10", "sim_def_hit", "weather", "matchup", "source", "alert"]],
            column_config=PP_VISUAL_CONFIG, use_container_width=True, hide_index=True
        )

with tab_ud:
    st.subheader(f"🥉 3rd Priority: Underdog Pick'em (${unit_stake:.2f} Unit | 55.0% Break-Even)")
    if not scan_data:
        st.info("Run a scan to view Underdog qualifiers.")
    elif not scan_data["ud_pool"]:
        st.warning("0 legs cleared Underdog's 55.0% break-even threshold on the active games.")
    else:
        render_mobile_top_cards(scan_data["ud_pool"], mode="ud", max_cards=3)
        ud_slip = build_diversified_5pick_slip(scan_data["ud_pool"], 5)
        if ud_slip:
            st.markdown("#### Auto-Built Underdog 5-Pick Slip (One Player, One Game)")
            st.dataframe(
                pd.DataFrame(ud_slip)[["confidence", "player", "pick", "market", "true_prob", "ud_edge_pct", "l10_hit", "proj_mean", "last_10", "sim_def_hit", "weather", "matchup", "alert"]],
                column_config=UD_VISUAL_CONFIG, use_container_width=True, hide_index=True
            )
        st.markdown("#### All Qualifying Underdog Legs")
        st.dataframe(
            pd.DataFrame(scan_data["ud_pool"])[["confidence", "player", "pick", "market", "true_prob", "ud_edge_pct", "l10_hit", "proj_mean", "last_10", "sim_def_hit", "weather", "matchup", "source", "alert"]],
            column_config=UD_VISUAL_CONFIG, use_container_width=True, hide_index=True
        )

with tab_matchup:
    if scan_data and scan_data["slate_games"]:
        st.markdown("#### Upcoming Slate Weather, Wind Speeds & Funnel Defenses")
        st.dataframe(pd.DataFrame(scan_data["slate_games"]), use_container_width=True, hide_index=True)
    if not team_eff.empty:
        st.markdown("#### Team Offensive & Defensive Funnel Profiles")
        st.dataframe(team_eff, use_container_width=True, hide_index=True)
    if not inj_df.empty:
        st.markdown("#### Official Weekly Injury Report")
        cols = [c for c in ["team", "full_name", "position", "report_status", "practice_status"] if c in inj_df.columns]
        st.dataframe(inj_df[cols], use_container_width=True, hide_index=True)

with tab_clv:
    if st.button("🔄 Fetch Pinnacle Closing Lines"):
        if active_keys:
            st.success(f"Updated {update_closing_lines(OddsApiKeyPool(active_keys))} closing lines.")
    log_df = load_or_init_log()
    if log_df.empty:
        st.info("No bets logged yet.")
    else:
        edited = st.data_editor(log_df, use_container_width=True, hide_index=True, column_config={"result": st.column_config.SelectboxColumn("Result", options=["PENDING", "W", "L", "PUSH"])})
        if st.button("💾 Save Grades & Recalculate Profit"):
            recalculate_profits(edited).to_csv(LOG_FILE, index=False)
            st.success("Saved graded results and recalculated net profit!")
            st.rerun()
        graded = log_df[log_df["result"].isin(["W", "L", "PUSH"])]
        clv_v = pd.to_numeric(log_df["clv_pct"], errors="coerce").dropna()
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Logged", len(log_df))
        k2.metric("Avg CLV (%)", f"{clv_v.mean():.2f}%" if not clv_v.empty else "N/A")
        k3.metric("Net Profit ($)", f"${pd.to_numeric(graded['net_profit'], errors='coerce').sum():.2f}")

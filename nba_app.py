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

# --- PAGE CONFIG ---
st.set_page_config(page_title="NBA +EV Prop Scanner, PrizePicks & CLV", layout="wide")
st.title("🏀 NBA +EV Prop Scanner, PrizePicks & CLV Tracker")

LOG_FILE = "nba_ev_log.csv"
ODDS_API_BASE = "https://" + "api" + ".the-odds-api.com"
ESPN_NBA_BASE = "/".join(["https:/", ".".join(["site", "api", "espn", "com"]), "apis", "site", "v2", "sports", "basketball", "nba"])
ESPN_COMMON_NBA = "/".join(["https:/", ".".join(["site", "web", "api", "espn", "com"]), "apis", "common", "v3", "sports", "basketball", "nba"])


MAX_PROP_LEAD_HOURS = 24       # NBA lines open daily; 24h cutoff prevents wasted credits
PRIZEPICKS_BREAKEVEN = 0.5434  # -119 implied probability
CACHE_TTL_SECONDS = 900        # 15-minute scan cache

NBA_TEAM_TO_ABBR = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP", "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS"
}

ESPN_ABBR_FIX = {
    "GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"
}

MARKET_TO_STAT = {
    "player_points": ("PTS", "normal"),
    "player_rebounds": ("REB", "normal"),
    "player_assists": ("AST", "normal"),
    "player_points_rebounds_assists": ("PRA", "normal"),
    "player_threes": ("FG3M", "poisson"),
}

MARKET_LABELS = {
    "player_points": "Points",
    "player_rebounds": "Rebounds",
    "player_assists": "Assists",
    "player_points_rebounds_assists": "PRA",
    "player_threes": "3-Pointers",
}

def _norm_espn_abbr(abbr: str) -> str:
    up = (abbr or "").upper()
    return ESPN_ABBR_FIX.get(up, up)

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
    return round(0.07 * p * (1.0 - p) * 100, 2)

# --- 2. CLOUD-FRIENDLY ESPN NBA ANALYTICS (MPG, USG%, TS%, PACE & SIMILAR DEF) ---

@st.cache_data(ttl=3600, show_spinner=False)
def load_nba_analytics_data() -> tuple[dict, dict, dict, pd.DataFrame]:
    """Fetches NBA team pace/defense and player game logs via cloud-friendly ESPN endpoints."""
    headers = {"User-Agent": "Mozilla/5.0"}
    team_env = {}
    team_rows = []
    team_ids = []

    try:
        t_resp = requests.get(f"{ESPN_NBA_BASE}/teams", params={"limit": 40}, headers=headers, timeout=15)
        if t_resp.status_code == 200:
            sports = t_resp.json().get("sports", [])
            leagues = sports[0].get("leagues", []) if sports else []
            teams_raw = leagues[0].get("teams", []) if leagues else []
            for item in teams_raw:
                t = item.get("team", {})
                tid = t.get("id")
                abbr = _norm_espn_abbr(t.get("abbreviation", ""))
                if tid and abbr:
                    team_ids.append((tid, abbr))

        s_resp = requests.get("https://espn.com", headers=headers, timeout=15)
        ppg_map, oppg_map = {}, {}
        if s_resp.status_code == 200:
            for child in s_resp.json().get("children", []):
                for entry in child.get("standings", {}).get("entries", []):
                    abbr = _norm_espn_abbr(entry.get("team", {}).get("abbreviation", ""))
                    stats_dict = {s.get("name"): s.get("value") for s in entry.get("stats", [])}
                    if "avgPointsFor" in stats_dict and "avgPointsAgainst" in stats_dict:
                        ppg_map[abbr] = float(stats_dict["avgPointsFor"])
                        oppg_map[abbr] = float(stats_dict["avgPointsAgainst"])

        league_ppg = float(np.mean(list(ppg_map.values()))) if ppg_map else 114.0
        league_oppg = float(np.mean(list(oppg_map.values()))) if oppg_map else 114.0

        for _, abbr in team_ids:
            pf = ppg_map.get(abbr, league_ppg)
            pa = oppg_map.get(abbr, league_oppg)
            pace_proxy = round(99.5 * ((pf + pa) / (league_ppg + league_oppg)), 1)
            team_env[abbr] = {
                "pace": pace_proxy,
                "drtg": round(pa, 1),
                "pace_mult": pace_proxy / 99.5,
                "drtg_mult": 0.5 + 0.5 * (pa / league_oppg),
            }
            team_rows.append({
                "Team": abbr,
                "Pace_Est": pace_proxy,
                "Off_PPG": round(pf, 1),
                "Def_PPG_Allowed": round(pa, 1),
            })

        team_df = pd.DataFrame(team_rows).sort_values("Pace_Est", ascending=False) if team_rows else pd.DataFrame()

        player_profiles = {}
        norm_index = {}

        for tid, team_abbr in team_ids:
            r_resp = requests.get(f"{ESPN_NBA_BASE}/teams/{tid}/roster", headers=headers, timeout=12)
            if r_resp.status_code != 200:
                continue
            athletes = r_resp.json().get("athletes", [])
            for ath in athletes:
                aid = ath.get("id")
                full_name = ath.get("fullName", "")
                if not aid or not full_name:
                    continue

                g_resp = requests.get(f"{ESPN_COMMON_NBA}/athletes/{aid}/gamelog", headers=headers, timeout=10)
                if g_resp.status_code != 200:
                    continue
                g_data = g_resp.json()
                labels = g_data.get("names", [])
                season_types = g_data.get("seasonTypes", [])
                if not labels or not season_types:
                    continue

                events_meta = g_data.get("events", {})
                game_logs = []
                fga_list, fta_list, pts_list = [], [], []

                for st_block in season_types:
                    for cat in st_block.get("categories", []):
                        for ev_item in cat.get("events", []):
                            ev_id = str(ev_item.get("eventId", ""))
                            vals = ev_item.get("stats", [])
                            if len(vals) != len(labels):
                                continue
                            row_map = dict(zip(labels, vals))
                            try:
                                mins = float(str(row_map.get("MIN", "0")).split(":")[0])
                            except Exception:
                                mins = 0.0
                            if mins < 8.0:
                                continue

                            def _parse_made(s):
                                try:
                                    return float(str(s).split("-")[0])
                                except Exception:
                                    return 0.0

                            def _parse_att(s):
                                try:
                                    parts = str(s).split("-")
                                    return float(parts[1]) if len(parts) > 1 else 0.0
                                except Exception:
                                    return 0.0

                            pts = float(row_map.get("PTS", 0) or 0)
                            reb = float(row_map.get("REB", 0) or 0)
                            ast = float(row_map.get("AST", 0) or 0)
                            fg3m = _parse_made(row_map.get("3PT", "0-0"))
                            fga = _parse_att(row_map.get("FG", "0-0"))
                            fta = _parse_att(row_map.get("FT", "0-0"))

                            opp_raw = events_meta.get(ev_id, {}).get("opponent", {}).get("abbreviation", "")
                            opp_abbr = _norm_espn_abbr(opp_raw)

                            game_logs.append({
                                "opp": opp_abbr,
                                "PTS": pts,
                                "REB": reb,
                                "AST": ast,
                                "PRA": pts + reb + ast,
                                "FG3M": fg3m,
                                "MIN": mins,
                            })
                            fga_list.append(fga)
                            fta_list.append(fta)
                            pts_list.append(pts)

                if len(game_logs) < 3:
                    continue

                game_logs.reverse()
                n = len(game_logs)
                weights = np.array([0.85 ** (n - 1 - i) for i in range(n)])
                weights /= weights.sum()

                recent_5 = game_logs[-5:]
                recent_mpg = float(np.mean([g["MIN"] for g in recent_5]))

                tot_fga = sum(fga_list)
                tot_fta = sum(fta_list)
                tot_pts = sum(pts_list)
                ts_denom = 2.0 * (tot_fga + 0.44 * tot_fta)
                ts_pct = round((tot_pts / ts_denom) * 100, 1) if ts_denom > 0 else 0.0

                avg_min_all = float(np.mean([g["MIN"] for g in game_logs]))
                poss_used_pg = (tot_fga + 0.44 * tot_fta) / n
                usg_proxy = round((poss_used_pg / max(avg_min_all, 1.0)) * 36.0 * 1.15, 1)

                logs_df = pd.DataFrame(game_logs)
                summary = {
                    "team": team_abbr,
                    "games": n,
                    "recent_mpg": round(recent_mpg, 1),
                    "usg_pct": usg_proxy,
                    "ts_pct": ts_pct,
                    "ftr_pct": round((tot_fta / tot_fga) * 100, 1) if tot_fga > 0 else 0.0,
                    "game_logs": game_logs,
                }

                for stat_col in ["PTS", "REB", "AST", "PRA", "FG3M"]:
                    vals = logs_df[stat_col].values
                    w_mean = float(np.sum(weights * vals))
                    w_var = float(np.sum(weights * ((vals - w_mean) ** 2)))
                    w_std = max(np.sqrt(w_var), w_mean * 0.22, 0.65 if stat_col == "FG3M" else 1.8)
                    summary[stat_col] = (w_mean, w_std)

                player_profiles[full_name] = summary
                nk = normalize_player_name(full_name)
                if nk:
                    norm_index[nk] = full_name

        return player_profiles, norm_index, team_env, team_df

    except Exception:
        return {}, {}, {}, pd.DataFrame()

def passes_nba_minutes_floor(profile: dict | None, min_mpg: float, strict_floor: bool) -> bool:
    if not strict_floor or not profile:
        return True
    return profile.get("recent_mpg", 0.0) >= min_mpg

def get_drtg_tier_label(drtg_mult: float) -> str:
    if drtg_mult >= 1.015:
        return "Soft Def"
    if drtg_mult <= 0.985:
        return "Tough Def"
    return "Avg Def"

def get_similar_def_hit_rate(
    profile: dict | None,
    market_key: str,
    line_point: float,
    side: str,
    opp_abbr: str,
    team_env: dict
) -> str:
    if not profile or market_key not in MARKET_TO_STAT or not opp_abbr:
        return "N/A"
    stat_col, _ = MARKET_TO_STAT[market_key]
    game_logs = profile.get("game_logs", [])
    if not game_logs:
        return "N/A"

    target_tier = get_drtg_tier_label(team_env.get(opp_abbr, {}).get("drtg_mult", 1.0))
    hits, total = 0, 0
    for g in game_logs:
        g_val = g.get(stat_col)
        if g_val is None:
            continue
        g_tier = get_drtg_tier_label(team_env.get(g.get("opp", ""), {}).get("drtg_mult", 1.0))
        if g_tier == target_tier:
            total += 1
            if (side == "Over" and g_val > line_point) or (side == "Under" and g_val < line_point):
                hits += 1

    if total == 0:
        return f"0/0 ({target_tier})"
    pct = int(round((hits / total) * 100))
    return f"{hits}/{total} ({pct}%) vs {target_tier}"

def resolve_nba_teams(profile: dict | None, home_abbr: str, away_abbr: str) -> tuple[str, str]:
    if not profile:
        return "", ""
    t = profile.get("team", "")
    if t == home_abbr:
        return home_abbr, away_abbr
    if t == away_abbr:
        return away_abbr, home_abbr
    return t, ""

def compute_nba_environment_multiplier(
    team_abbr: str,
    opp_abbr: str,
    team_spread: float | None,
    team_env: dict,
    use_env_scaling: bool = True
) -> tuple[float, str]:
    if not use_env_scaling:
        return 1.0, ""

    t_info = team_env.get(team_abbr, {})
    o_info = team_env.get(opp_abbr, {})

    pace_t = t_info.get("pace_mult", 1.0)
    pace_o = o_info.get("pace_mult", 1.0)
    combined_pace_mult = (pace_t + pace_o) / 2.0
    drtg_mult = o_info.get("drtg_mult", 1.0)

    mult = combined_pace_mult * drtg_mult
    note = ""

    if team_spread is not None and abs(team_spread) >= 11.5:
        mult *= 0.94
        note = "⚠️ Blowout Risk"

    mult = max(0.86, min(1.15, mult))
    return round(mult, 4), note

def get_nba_model_probability(
    profile: dict | None,
    market_key: str,
    line_point: float,
    side: str,
    env_mult: float
) -> tuple[float | None, float | None]:
    if not profile or market_key not in MARKET_TO_STAT:
        return None, None
    stat_col, dist_type = MARKET_TO_STAT[market_key]
    if stat_col not in profile:
        return None, None

    base_mean, base_std = profile[stat_col]
    if stat_col == "PTS" and base_mean < 6.0:
        return None, None
    if stat_col in ("REB", "AST") and base_mean < 2.0:
        return None, None
    if stat_col == "FG3M" and base_mean < 0.6:
        return None, None

    adj_mean = max(0.05, base_mean * env_mult)
    if dist_type == "poisson":
        prob_over = float(poisson.sf(int(np.floor(line_point)), mu=adj_mean))
        proj_disp = round(adj_mean, 2)
    else:
        adj_std = base_std * np.sqrt(env_mult)
        prob_over = float(1.0 - norm.cdf(line_point, loc=adj_mean, scale=adj_std))
        proj_disp = round(adj_mean, 1)

    prob_over = max(0.02, min(0.98, prob_over))
    return (prob_over if side == "Over" else (1.0 - prob_over)), proj_disp

# --- 3. BLENDED +EV, CONFIDENCE BADGE & KELLY EVALUATOR ---

def compute_blended_probability(
    model_prob: float | None,
    sharp_side_odds: int | None,
    sharp_opp_odds: int | None,
    model_weight: float = 0.50,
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

    alert = ""
    if model_prob is not None and sharp_prob is not None:
        diff = abs(model_prob - sharp_prob)
        if diff >= divergence_threshold:
            alert = f"⚠️ {round(diff*100, 1)}% gap"

    return {
        "true_prob_raw": true_prob,
        "true_prob": round(true_prob * 100, 2),
        "sharp_prob": round(sharp_prob * 100, 2) if sharp_prob else None,
        "model_prob": round(model_prob * 100, 2) if model_prob else None,
        "source": source,
        "alert": alert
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
    b = american_to_decimal(target_odds) - 1

    raw_ev = (true_prob * b) - (1 - true_prob)
    fee_pct = estimate_kalshi_fee_pct(target_implied) if book_key == "kalshi" else 0.0
    net_ev = raw_ev - (fee_pct / 100.0)

    if net_ev < min_ev_pct:
        return None

    is_outlier = net_ev > max_edge_cap
    alert_text = f"⚠️ Outlier ({round(net_ev*100, 1)}%) — Check Injury" if is_outlier else prob_info["alert"]
    capped_prob = min(true_prob, target_implied + max_edge_cap)
    stake = bankroll * max(0.0, ((capped_prob * b) - (1 - capped_prob)) / b) * kelly_fraction

    return {
        "source": prob_info["source"],
        "alert": alert_text,
        "is_outlier": is_outlier,
        "true_prob": prob_info["true_prob"],
        "book_implied": round(target_implied * 100, 2),
        "ev_pct": round(net_ev * 100, 2),
        "stake": round(stake, 2)
    }

def get_confidence_badge(
    true_prob: float,
    ev_or_pp_edge: float,
    sim_def_hit: str,
    alert: str,
    is_outlier: bool,
    is_prizepicks: bool = False
) -> str:
    if is_outlier or "⚠️" in alert:
        return "⚠️ Low"
    hit_pct = None
    m = re.search(r"\((\d+)%\)", sim_def_hit)
    if m and not sim_def_hit.startswith("0/0"):
        hit_pct = int(m.group(1))
    if hit_pct is not None and hit_pct < 40:
        return "⚠️ Low"
    strong_edge = (true_prob >= 56.5 and ev_or_pp_edge >= 2.0) if is_prizepicks else (ev_or_pp_edge >= 4.0)
    if strong_edge and (hit_pct is None or hit_pct >= 50):
        return "🔥 High"
    return "✅ Medium"

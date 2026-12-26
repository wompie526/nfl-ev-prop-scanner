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
st.set_page_config(page_title="NBA Kalshi, PrizePicks & Underdog Scanner", layout="wide")
st.title("🏀 NBA High-Probability Scanner: Kalshi • PrizePicks • Underdog")

LOG_FILE = "nba_ev_log.csv"
ODDS_API_BASE = "https://" + "api" + ".the-odds-api.com"
ESPN_NBA_BASE = "/".join(["https:/", ".".join(["site", "api", "espn", "com"]), "apis", "site", "v2", "sports", "basketball", "nba"])
ESPN_COMMON_NBA = "/".join(["https:/", ".".join(["site", "web", "api", "espn", "com"]), "apis", "common", "v3", "sports", "basketball", "nba"])
ESPN_STANDINGS_URL = "/".join(["https:/", ".".join(["site", "api", "espn", "com"]), "apis", "v2", "sports", "basketball", "nba", "standings"])

MAX_PROP_LEAD_HOURS = 24
PRIZEPICKS_BREAKEVEN = 0.5434  # -119 implied probability (5-Pick Flex)
UNDERDOG_BREAKEVEN = 0.5495    # -122 implied probability (5-Pick Insured)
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

def match_roster_entry(raw_name: str, roster_lookup: dict, norm_index: dict) -> dict | None:
    if raw_name in roster_lookup:
        return roster_lookup[raw_name]
    norm_target = normalize_player_name(raw_name)
    if norm_target in norm_index:
        return roster_lookup[norm_index[norm_target]]
    close = difflib.get_close_matches(norm_target, list(norm_index.keys()), n=1, cutoff=0.86)
    if close:
        return roster_lookup[norm_index[close[0]]]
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

# --- 2. ESPN NBA ANALYTICS: B2B FATIGUE, TEAM INJURIES, L10 HIT & CHARTS ---

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_nba_b2b_teams(target_utc_iso: str) -> set[str]:
    b2b_teams = set()
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        dt = datetime.fromisoformat(target_utc_iso.replace("Z", "+00:00")) if target_utc_iso else datetime.now(timezone.utc)
        game_day = (dt - timedelta(hours=7)).date()
        prev_day_str = (game_day - timedelta(days=1)).strftime("%Y%m%d")
        resp = requests.get(
            f"{ESPN_NBA_BASE}/scoreboard",
            params={"dates": prev_day_str, "limit": 20},
            headers=headers,
            timeout=10,
        )
        if resp.status_code == 200:
            for ev in resp.json().get("events", []):
                for comp in ev.get("competitions", []):
                    for c in comp.get("competitors", []):
                        abbr = _norm_espn_abbr(c.get("team", {}).get("abbreviation", ""))
                        if abbr:
                            b2b_teams.add(abbr)
    except Exception:
        pass
    return b2b_teams

@st.cache_data(ttl=3600, show_spinner=False)
def load_nba_team_and_rosters() -> tuple[dict, dict, dict, dict, pd.DataFrame]:
    headers = {"User-Agent": "Mozilla/5.0"}
    team_env, team_rows, team_ids = {}, [], []
    roster_lookup, norm_index = {}, {}
    team_out_players = defaultdict(list)

    try:
        t_resp = requests.get(f"{ESPN_NBA_BASE}/teams", params={"limit": 40}, headers=headers, timeout=15)
        if t_resp.status_code == 200:
            for item in t_resp.json().get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", []):
                t = item.get("team", {})
                tid, abbr = t.get("id"), _norm_espn_abbr(t.get("abbreviation", ""))
                if tid and abbr:
                    team_ids.append((tid, abbr))

        s_resp = requests.get(ESPN_STANDINGS_URL, headers=headers, timeout=15)
        ppg_map, oppg_map = {}, {}
        if s_resp.status_code == 200:
            for child in s_resp.json().get("children", []):
                for entry in child.get("standings", {}).get("entries", []):
                    abbr = _norm_espn_abbr(entry.get("team", {}).get("abbreviation", ""))
                    st_d = {s.get("name"): s.get("value") for s in entry.get("stats", [])}
                    if "avgPointsFor" in st_d and "avgPointsAgainst" in st_d:
                        ppg_map[abbr], oppg_map[abbr] = float(st_d["avgPointsFor"]), float(st_d["avgPointsAgainst"])

        lg_pf = float(np.mean(list(ppg_map.values()))) if ppg_map else 114.0
        lg_pa = float(np.mean(list(oppg_map.values()))) if oppg_map else 114.0

        for tid, abbr in team_ids:
            pf, pa = ppg_map.get(abbr, lg_pf), oppg_map.get(abbr, lg_pa)
            pace_est = round(99.5 * ((pf + pa) / (lg_pf + lg_pa)), 1)
            drtg_mult = 0.5 + 0.5 * (pa / lg_pa)

            if pace_est >= 101.2 and pa >= lg_pa + 1.5:
                def_style = "🎯 Fast/Soft Def"
            elif pa <= lg_pa - 2.5:
                def_style = "🛡️ Tough Half-Court D"
            else:
                def_style = "Balanced Def"

            team_env[abbr] = {
                "pace": pace_est, "drtg": round(pa, 1),
                "pace_mult": pace_est / 99.5, "drtg_mult": drtg_mult,
                "def_style": def_style,
            }
            team_rows.append({
                "Team": abbr, "Pace_Est": pace_est, "Off_PPG": round(pf, 1),
                "Def_PPG_Allowed": round(pa, 1), "Def_Style": def_style
            })

            r_resp = requests.get(f"{ESPN_NBA_BASE}/teams/{tid}/roster", headers=headers, timeout=10)
            if r_resp.status_code == 200:
                athletes = r_resp.json().get("athletes", [])
                flat_athletes = []
                for entry in athletes:
                    if "items" in entry:
                        flat_athletes.extend(entry["items"])
                    else:
                        flat_athletes.append(entry)
                for ath in flat_athletes:
                    aid = ath.get("id")
                    fname = ath.get("fullName") or ath.get("displayName") or ""
                    inj_list = ath.get("injuries", [])
                    is_out = any(str(inj.get("status", "")).lower() == "out" for inj in inj_list)
                    if fname and is_out:
                        team_out_players[abbr].append(fname)
                    if aid and fname:
                        roster_lookup[fname] = {"id": str(aid), "team": abbr, "is_out": is_out}
                        nk = normalize_player_name(fname)
                        if nk:
                            norm_index[nk] = fname

        team_df = pd.DataFrame(team_rows).sort_values("Pace_Est", ascending=False) if team_rows else pd.DataFrame()
        return roster_lookup, norm_index, team_env, dict(team_out_players), team_df
    except Exception:
        return {}, {}, {}, {}, pd.DataFrame()

def _extract_espn_events_recursive(obj, labels_list: list[str], names_list: list[str], out_rows: list):
    if isinstance(obj, dict):
        cur_lbls = [str(x).upper() for x in obj["labels"]] if isinstance(obj.get("labels"), list) and obj["labels"] else labels_list
        cur_names = [str(x).lower() for x in obj["names"]] if isinstance(obj.get("names"), list) and obj["names"] else names_list
        if isinstance(obj.get("events"), list):
            for ev in obj["events"]:
                if isinstance(ev, dict) and "stats" in ev:
                    out_rows.append((ev, cur_lbls, cur_names))
        for k, v in obj.items():
            if k != "events" or not isinstance(v, list):
                _extract_espn_events_recursive(v, cur_lbls, cur_names, out_rows)
    elif isinstance(obj, list):
        for item in obj:
            _extract_espn_events_recursive(item, labels_list, names_list, out_rows)

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_single_nba_player_profile(athlete_id: str, team_abbr: str) -> dict | None:
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        g_resp = requests.get(f"{ESPN_COMMON_NBA}/athletes/{athlete_id}/gamelog", headers=headers, timeout=10)
        if g_resp.status_code != 200:
            return None
        g_data = g_resp.json()

        event_rows = []
        _extract_espn_events_recursive(g_data, [], [], event_rows)

        ev_meta = g_data.get("events", {}) if isinstance(g_data.get("events"), dict) else {}
        game_logs, fga_l, fta_l, pts_l = [], [], [], []

        for ev_item, row_labels, row_names in event_rows:
            vals = ev_item.get("stats", [])
            if not vals:
                continue

            rm = {}
            if len(row_labels) == len(vals):
                rm.update(dict(zip(row_labels, vals)))
            if len(row_names) == len(vals):
                rm.update(dict(zip(row_names, vals)))
            if not rm:
                hdr = row_labels if row_labels else row_names
                rm = dict(zip(hdr, vals))

            raw_min = str(rm.get("MIN") or rm.get("minutes") or "0")
            try:
                mins = float(raw_min.split(":")[0])
            except Exception:
                mins = 0.0
            if mins < 8.0:
                continue

            pts = float(rm.get("PTS") or rm.get("points") or 0)
            reb = float(rm.get("REB") or rm.get("rebounds") or 0)
            ast = float(rm.get("AST") or rm.get("assists") or 0)
            fg3_str = str(rm.get("3PT") or rm.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted") or "0-0")
            fg_str = str(rm.get("FG") or rm.get("fieldGoalsMade-fieldGoalsAttempted") or "0-0")
            ft_str = str(rm.get("FT") or rm.get("freeThrowsMade-freeThrowsAttempted") or "0-0")

            fg3m = float(fg3_str.split("-")[0] or 0)
            fg_parts = fg_str.split("-")
            ft_parts = ft_str.split("-")
            fga = float(fg_parts[1]) if len(fg_parts) > 1 else 0.0
            fta = float(ft_parts[1]) if len(ft_parts) > 1 else 0.0

            ev_id_str = str(ev_item.get("eventId", ""))
            opp_abbr = _norm_espn_abbr(ev_meta.get(ev_id_str, {}).get("opponent", {}).get("abbreviation", ""))
            game_logs.append({"opp": opp_abbr, "PTS": pts, "REB": reb, "AST": ast, "PRA": pts + reb + ast, "FG3M": fg3m, "MIN": mins})
            fga_l.append(fga); fta_l.append(fta); pts_l.append(pts)

        if len(game_logs) < 2:
            return None

        game_logs.reverse()
        n = len(game_logs)
        w = np.array([0.85 ** (n - 1 - i) for i in range(n)]); w /= w.sum()
        recent_mpg = float(np.mean([g["MIN"] for g in game_logs[-5:]]))
        tot_fga, tot_fta, tot_pts = sum(fga_l), sum(fta_l), sum(pts_l)
        ts_denom = 2.0 * (tot_fga + 0.44 * tot_fta)
        ts_pct = round((tot_pts / ts_denom) * 100, 1) if ts_denom > 0 else 0.0
        avg_min = float(np.mean([g["MIN"] for g in game_logs]))
        usg_proxy = round((((tot_fga + 0.44 * tot_fta) / n) / max(avg_min, 1.0)) * 36.0 * 1.15, 1)

        logs_df = pd.DataFrame(game_logs)
        summary = {"team": team_abbr, "games": n, "recent_mpg": round(recent_mpg, 1), "usg_pct": usg_proxy, "ts_pct": ts_pct, "game_logs": game_logs}
        for col in ["PTS", "REB", "AST", "PRA", "FG3M"]:
            vals = logs_df[col].values
            wm = float(np.sum(w * vals))
            ws = max(np.sqrt(float(np.sum(w * ((vals - wm) ** 2)))), wm * 0.22, 0.65 if col == "FG3M" else 1.8)
            summary[col] = (wm, ws)
            summary[f"{col}_last10"] = [float(x) for x in vals[-10:]]
        return summary
    except Exception:
        return None

def get_nba_last10_chart_and_hit(profile: dict | None, market_key: str, line_point: float, side: str) -> tuple[list[float], str]:
    if not profile or market_key not in MARKET_TO_STAT:
        return [], "N/A"
    stat_col, _ = MARKET_TO_STAT[market_key]
    bars = profile.get(f"{stat_col}_last10", [])
    if not bars:
        return [], "N/A"
    hits = sum(1 for v in bars if (side == "Over" and v > line_point) or (side == "Under" and v < line_point))
    total = len(bars)
    pct = int(round((hits / total) * 100))
    return bars, f"{hits}/{total} ({pct}%)"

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
    is_b2b: bool,
    team_env: dict,
    use_env_scaling: bool = True
) -> tuple[float, list[str]]:
    if not use_env_scaling:
        return 1.0, []

    t_info = team_env.get(team_abbr, {})
    o_info = team_env.get(opp_abbr, {})

    pace_t = t_info.get("pace_mult", 1.0)
    pace_o = o_info.get("pace_mult", 1.0)
    combined_pace_mult = (pace_t + pace_o) / 2.0
    drtg_mult = o_info.get("drtg_mult", 1.0)

    mult = combined_pace_mult * drtg_mult
    notes = []

    if is_b2b:
        mult *= 0.96
        notes.append("B2B_FATIGUE")

    if team_spread is not None and abs(team_spread) >= 11.5:
        mult *= 0.94
        notes.append("⚠️ Blowout Risk")

    mult = max(0.84, min(1.15, mult))
    return round(mult, 4), notes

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

# --- 3. TRUE HIT PROBABILITY, CONFIDENCE BADGE & KELLY EVALUATOR ---

def compute_blended_probability(
    model_prob: float | None,
    sharp_side_odds: int | None,
    sharp_opp_odds: int | None,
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
    min_ev_pct: float = 0.01,
    min_true_prob: float = 0.555
) -> dict | None:
    true_prob = prob_info["true_prob_raw"]
    if true_prob < min_true_prob:
        return None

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
# --- 4. CREDIT-OPTIMIZED NBA ODDS API SCANNER (WITH KEY ROTATION) ---

def fetch_nba_events_free(pool: OddsApiKeyPool, hours_ahead: int) -> tuple[list[dict], str]:
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc + timedelta(hours=hours_ahead)
    events_url = "/".join([ODDS_API_BASE, "v4", "sports", "basketball_nba", "events"])
    resp = pool.get(
        events_url,
        params={
            "commenceTimeFrom": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "commenceTimeTo": cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        timeout=15
    )
    if resp is None or resp.status_code != 200:
        code = resp.status_code if resp else "N/A"
        txt = resp.text[:200] if resp else "No API keys configured"
        raise RuntimeError(f"Odds API returned status {code}: {txt}")
    return resp.json(), pool.status_summary()

def fetch_nba_game_spreads(pool: OddsApiKeyPool, time_from: str, time_to: str, event_ids_filter: set[str] | None = None) -> tuple[dict, str]:
    params = {
        "regions": "us,eu",
        "markets": "spreads,totals",
        "oddsFormat": "american",
        "commenceTimeFrom": time_from,
        "commenceTimeTo": time_to,
    }
    if event_ids_filter:
        params["eventIds"] = ",".join(event_ids_filter)

    odds_url = "/".join([ODDS_API_BASE, "v4", "sports", "basketball_nba", "odds"])
    resp = pool.get(odds_url, params=params, timeout=15)
    if resp is None or resp.status_code != 200:
        return {}, pool.status_summary()

    lines_map = {}
    for ev in resp.json():
        ev_id = ev["id"]
        h_team, a_team = ev["home_team"], ev["away_team"]
        books = ev.get("bookmakers", [])
        if not books:
            continue
        chosen = next((b for b in books if b["key"] == "pinnacle"), books[0])
        tot_pt, h_spr, a_spr = None, None, None
        for m in chosen.get("markets", []):
            if m["key"] == "totals":
                ov = next((o for o in m.get("outcomes", []) if o.get("name") == "Over"), None)
                if ov and ov.get("point") is not None:
                    tot_pt = float(ov["point"])
            elif m["key"] == "spreads":
                for o in m.get("outcomes", []):
                    if o.get("name") == h_team and o.get("point") is not None:
                        h_spr = float(o["point"])
                    elif o.get("name") == a_team and o.get("point") is not None:
                        a_spr = float(o["point"])
        lines_map[ev_id] = {"total": tot_pt, "home_spread": h_spr, "away_spread": a_spr}
    return lines_map, pool.status_summary()

def run_nba_prop_scanner(
    key_pool: OddsApiKeyPool,
    bankroll: float,
    hours_ahead: int,
    model_weight: float,
    markets: list[str],
    allowed_books: list[str],
    require_pinnacle: bool,
    use_env_scaling: bool,
    strict_mpg_floor: bool,
    min_mpg_val: float,
    min_true_prob: float,
    max_edge_cap: float,
    min_ev_pct: float,
    roster_lookup: dict,
    norm_index: dict,
    team_env: dict,
    team_out_players: dict,
    selected_event_ids: list[str] | None = None
) -> tuple[list[dict], list[dict], list[dict], list[dict], str, int, int]:
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc + timedelta(hours=hours_ahead)
    prop_cutoff_utc = now_utc + timedelta(hours=MAX_PROP_LEAD_HOURS)
    t_from = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    t_to = cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    events, _ = fetch_nba_events_free(key_pool, hours_ahead)
    if selected_event_ids:
        events = [e for e in events if e["id"] in selected_event_ids]

    ev_set = {e["id"] for e in events} if events else None
    lines_map, _ = (
        fetch_nba_game_spreads(key_pool, t_from, t_to, ev_set)
        if (use_env_scaling and events)
        else ({}, "")
    )

    kalshi_opps, prizepicks_pool, underdog_pool, slate_games = [], [], [], []
    skipped_far, filtered_bench = 0, 0
    markets_str = ",".join(markets)
    regions_param = "us,eu,us_ex" if "kalshi" in allowed_books else "us,eu"
    local_prof_cache = {}
    b2b_cache = {}

    for ev in events:
        ev_id = ev["id"]
        h_team, a_team = ev["home_team"], ev["away_team"]
        h_abbr = NBA_TEAM_TO_ABBR.get(h_team, "")
        a_abbr = NBA_TEAM_TO_ABBR.get(a_team, "")
        matchup = f"{a_team} @ {h_team}"
        kickoff = ev.get("commence_time", "")
        gl = lines_map.get(ev_id, {})

        day_key = kickoff[:10] if kickoff else "today"
        if day_key not in b2b_cache:
            b2b_cache[day_key] = fetch_nba_b2b_teams(kickoff)
        b2b_set = b2b_cache[day_key]

        h_rest = "⚠️ B2B" if h_abbr in b2b_set else "Rested"
        a_rest = "⚠️ B2B" if a_abbr in b2b_set else "Rested"

        slate_games.append({
            "event_id": ev_id,
            "matchup": matchup,
            "rest_status": f"{a_abbr}: {a_rest} | {h_abbr}: {h_rest}",
            "home_def_style": team_env.get(h_abbr, {}).get("def_style", "Balanced Def"),
            "away_def_style": team_env.get(a_abbr, {}).get("def_style", "Balanced Def"),
            "vegas_total": gl.get("total"),
            "home_spread": gl.get("home_spread"),
            "home_pace": round(team_env.get(h_abbr, {}).get("pace", 0), 1),
            "away_pace": round(team_env.get(a_abbr, {}).get("pace", 0), 1),
            "commence_time": kickoff,
        })

        if kickoff:
            try:
                if datetime.fromisoformat(kickoff.replace("Z", "+00:00")) > prop_cutoff_utc:
                    skipped_far += 1
                    continue
            except Exception:
                pass

        ev_odds_url = "/".join([ODDS_API_BASE, "v4", "sports", "basketball_nba", "events", ev_id, "odds"])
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

            if pl not in local_prof_cache:
                r_entry = match_roster_entry(pl, roster_lookup, norm_index)
                if r_entry:
                    local_prof_cache[pl] = fetch_single_nba_player_profile(r_entry["id"], r_entry["team"])
                else:
                    local_prof_cache[pl] = None
            prof = local_prof_cache[pl]

            if not passes_nba_minutes_floor(prof, min_mpg_val, strict_mpg_floor):
                filtered_bench += 1
                continue

            t_abbr, o_abbr = resolve_nba_teams(prof, h_abbr, a_abbr)
            t_spr = gl.get("home_spread") if t_abbr == h_abbr else (gl.get("away_spread") if t_abbr == a_abbr else None)
            is_b2b = bool(t_abbr and t_abbr in b2b_set)
            env_mult, env_notes = compute_nba_environment_multiplier(t_abbr, o_abbr, t_spr, is_b2b, team_env, use_env_scaling)

            mpg_disp = prof.get("recent_mpg", "N/A") if prof else "N/A"
            usg_disp = f"{prof.get('usg_pct', 0)}%" if prof else "N/A"
            ts_disp = f"{prof.get('ts_pct', 0)}%" if prof else "N/A"

            opp_style = team_env.get(o_abbr, {}).get("def_style", "")
            style_note = opp_style if opp_style in ("🎯 Fast/Soft Def", "🛡️ Tough Half-Court D") else ""
            out_mates = [m for m in team_out_players.get(t_abbr, []) if normalize_player_name(m) != normalize_player_name(pl)]
            out_note = f"🔥 Out: {', '.join(out_mates[:2])}" if out_mates else ""

            for sd in ("Over", "Under"):
                opp_sd = "Under" if sd == "Over" else "Over"
                m_prob, proj_val = get_nba_model_probability(prof, mk, pt, sd, env_mult)
                sim_hit = get_similar_def_hit_rate(prof, mk, pt, sd, o_abbr, team_env)
                last10_bars, l10_line_hit = get_nba_last10_chart_and_hit(prof, mk, pt, sd)

                p_info = compute_blended_probability(
                    model_prob=m_prob,
                    sharp_side_odds=sharp_px.get(sd),
                    sharp_opp_odds=sharp_px.get(opp_sd),
                    model_weight=model_weight,
                    require_pinnacle=require_pinnacle,
                    divergence_threshold=0.10,
                )
                if not p_info:
                    continue

                side_notes = []
                if p_info["alert"]:
                    side_notes.append(p_info["alert"])
                if "B2B_FATIGUE" in env_notes:
                    side_notes.append("⚠️ B2B Fatigue" if sd == "Over" else "🔋 B2B Helps Under")
                if "⚠️ Blowout Risk" in env_notes:
                    side_notes.append("⚠️ Blowout Risk")
                if style_note:
                    side_notes.append(style_note)
                if out_note:
                    side_notes.append(out_note)

                base_alert = " | ".join(side_notes)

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
                        bk_notes = [ev_res["alert"]] if ev_res["alert"] else []
                        for n_item in side_notes:
                            if n_item not in bk_notes:
                                bk_notes.append(n_item)
                        merged_alert = " | ".join(bk_notes)
                        bk_conf = get_confidence_badge(ev_res["true_prob"], sim_hit, merged_alert, ev_res["is_outlier"])
                        kalshi_opps.append({
                            "event_id": ev_id, "commence_time": kickoff, "matchup": matchup,
                            "player": pl, "market": mk, "market_label": MARKET_LABELS.get(mk, mk),
                            "side": sd, "point": pt, "pick": f"{sd} {pt}", "confidence": bk_conf,
                            "proj_mean": proj_val, "l10_hit": l10_line_hit, "last_10": last10_bars,
                            "mpg": mpg_disp, "usg": usg_disp, "ts": ts_disp,
                            "sim_def_hit": sim_hit, "best_book": best_bk, "odds": best_pr,
                            **ev_res, "alert": merged_alert
                        })

                # 2ND PRIORITY: PRIZEPICKS (54.34% break-even)
                pp_edge = round((p_info["true_prob_raw"] - PRIZEPICKS_BREAKEVEN) * 100, 2)
                is_pp_out = pp_edge > (max_edge_cap * 100)
                pp_alert = "⚠️ Outlier — Check Injury/Line" if is_pp_out else base_alert
                if p_info["true_prob_raw"] >= min_true_prob and pp_edge > 0:
                    pp_conf = get_confidence_badge(p_info["true_prob"], sim_hit, pp_alert, is_pp_out)
                    prizepicks_pool.append({
                        "event_id": ev_id, "player": pl, "pick": f"{sd} {pt}", "confidence": pp_conf,
                        "market": MARKET_LABELS.get(mk, mk), "true_prob": p_info["true_prob"],
                        "pp_edge_pct": pp_edge, "proj_mean": proj_val, "l10_hit": l10_line_hit,
                        "last_10": last10_bars, "mpg": mpg_disp, "usg": usg_disp, "ts": ts_disp,
                        "sim_def_hit": sim_hit, "matchup": matchup, "is_outlier": is_pp_out, "alert": pp_alert
                    })

                # 3RD PRIORITY: UNDERDOG PICK'EM (54.95% break-even)
                ud_edge = round((p_info["true_prob_raw"] - UNDERDOG_BREAKEVEN) * 100, 2)
                is_ud_out = ud_edge > (max_edge_cap * 100)
                ud_alert = "⚠️ Outlier — Check Injury/Line" if is_ud_out else base_alert
                if p_info["true_prob_raw"] >= max(min_true_prob, UNDERDOG_BREAKEVEN) and ud_edge > 0:
                    ud_conf = get_confidence_badge(p_info["true_prob"], sim_hit, ud_alert, is_ud_out)
                    underdog_pool.append({
                        "event_id": ev_id, "player": pl, "pick": f"{sd} {pt}", "confidence": ud_conf,
                        "market": MARKET_LABELS.get(mk, mk), "true_prob": p_info["true_prob"],
                        "ud_edge_pct": ud_edge, "proj_mean": proj_val, "l10_hit": l10_line_hit,
                        "last_10": last10_bars, "mpg": mpg_disp, "usg": usg_disp, "ts": ts_disp,
                        "sim_def_hit": sim_hit, "matchup": matchup, "is_outlier": is_ud_out, "alert": ud_alert
                    })

    conf_rank = {"🔥 High": 0, "✅ Medium": 1, "⚠️ Low": 2}
    kalshi_opps.sort(key=lambda x: (0 if x["best_book"] == "kalshi" else 1, conf_rank.get(x["confidence"], 1), -x["true_prob"], -x["ev_pct"]))
    prizepicks_pool.sort(key=lambda x: (conf_rank.get(x["confidence"], 1), -x["true_prob"]))
    underdog_pool.sort(key=lambda x: (conf_rank.get(x["confidence"], 1), -x["true_prob"]))
    return kalshi_opps, prizepicks_pool, underdog_pool, slate_games, key_pool.status_summary(), skipped_far, filtered_bench

# --- 5. CSV LOGGING & CLV HELPERS ---

LOG_COLS = [
    "bet_id", "logged_at_utc", "event_id", "commence_time", "matchup",
    "player", "market", "side", "point", "book", "bet_odds",
    "true_prob", "ev_pct", "stake", "close_sharp_prob", "clv_pct",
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

def log_play_to_csv(play: dict, custom_stake: float):
    df = load_or_init_log()
    row = {
        "bet_id": str(uuid.uuid4())[:8],
        "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "event_id": play["event_id"], "commence_time": play["commence_time"],
        "matchup": play["matchup"], "player": play["player"], "market": play["market"],
        "side": play["side"], "point": play["point"], "book": play["best_book"],
        "bet_odds": play["odds"], "true_prob": play["true_prob"], "ev_pct": play["ev_pct"],
        "stake": custom_stake, "close_sharp_prob": "", "clv_pct": "",
        "result": "PENDING", "net_profit": 0.0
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
        close_url = "/".join([ODDS_API_BASE, "v4", "sports", "basketball_nba", "events", ev_id, "odds"])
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
                st.caption(f"📊 L10 Line: **{item.get('l10_hit', 'N/A')}** | Proj: **{item.get('proj_mean', 'N/A')}** | MPG: **{item.get('mpg', 'N/A')}**")
                st.caption(f"🛡️ {item.get('sim_def_hit', 'N/A')}")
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
    st.caption(f"Active Slip Unit: **${unit_stake:.2f}**")

    st.divider()
    strict_mpg_floor = st.checkbox("Enable Minutes Floor (Filter Bench)", value=True)
    min_mpg_val = st.slider("Min Recent MPG (Last 5 Games)", 18.0, 32.0, 24.0, 1.0)
    min_true_prob_pct = st.slider("Min True Hit Probability (%)", 52.0, 62.0, 55.5, 0.5)
    min_ev_pct_input = st.slider("1st Priority Kalshi Min Net +EV (%)", 0.0, 10.0, 1.0, 0.5)
    max_edge_cap_pct = st.slider("Outlier Sanity Cap (%)", 10.0, 25.0, 15.0, 1.0)
    model_weight = st.slider("Model vs. Pinnacle Weight (Sharp-First = 0.40)", 0.0, 1.0, 0.40, 0.05)

    st.divider()
    selected_markets = st.multiselect(
        "NBA Prop Markets", list(MARKET_LABELS.keys()),
        default=["player_points", "player_rebounds", "player_assists", "player_points_rebounds_assists"],
        format_func=lambda x: MARKET_LABELS[x]
    )
    selected_books = st.multiselect(
        "Target Platforms (Kalshi = 1st Priority)",
        ["kalshi", "draftkings", "fanduel", "betmgm", "caesars", "hardrockbet", "espnbet", "fanatics"],
        default=["kalshi", "draftkings", "fanduel"]
    )
    hours_ahead = st.slider("Slate Window (Hours)", 6, 48, 24, 6)
    use_env_scaling = st.checkbox("Use Pace, DRtg, B2B & Blowout Scaling", value=True)
    require_pinnacle = st.checkbox("Require Pinnacle Sharp Line", value=True)

roster_lookup, norm_index, team_env, team_out_players, team_df = load_nba_team_and_rosters()
sample_status = ""
if roster_lookup:
    test_name = "Trae Young" if "Trae Young" in roster_lookup else next(iter(roster_lookup.keys()))
    test_entry = roster_lookup[test_name]
    ty_prof = fetch_single_nba_player_profile(test_entry["id"], test_entry["team"])
    if ty_prof:
        sample_status = f" | Live Check ({test_name}): **{ty_prof['recent_mpg']} MPG, {ty_prof['usg_pct']}% USG**"
st.caption(f"📊 ESPN NBA Database: **{len(team_env)} teams** & **{len(roster_lookup)} active players** loaded (0 API credits){sample_status}.")

st.session_state.setdefault("nba_events", [])
st.session_state.setdefault("nba_cache", {})

c1, c2 = st.columns([1, 2])
with c1:
    if st.button("📋 1. Load NBA Slate (0 Credits)", use_container_width=True):
        if not active_keys:
            st.error("Enter at least one Odds API key in the sidebar or Secrets.")
        else:
            try:
                evs, key_stat = fetch_nba_events_free(OddsApiKeyPool(active_keys), hours_ahead)
                st.session_state["nba_events"] = evs
                st.success(f"Loaded {len(evs)} NBA games ({key_stat})")
            except Exception as e:
                st.error(f"Error: {e}")

selected_event_ids = []
with c2:
    if st.session_state["nba_events"]:
        ev_map = {f"{e['away_team']} @ {e['home_team']} ({e.get('commence_time', '')[:16]} UTC)": e["id"]
                  for e in st.session_state["nba_events"]}
        picked = st.multiselect("Select Specific NBA Games (recommended to save credits)", list(ev_map.keys()))
        selected_event_ids = [ev_map[lbl] for lbl in picked]

n_games = len(selected_event_ids) if selected_event_ids else len(st.session_state["nba_events"])
if n_games > 0:
    est = (1 if use_env_scaling else 0) + (n_games * len(selected_markets))
    st.caption(f"💳 Estimated scan cost: **~{est} credits** (Auto-rotates across {len(active_keys)} key(s) if credits run out).")

with st.expander("⏱️ 60-Second Pre-Bet NBA Checklist", expanded=False):
    st.markdown(f"""
    1. **30-Min Starting Lineups (15s):** Check `🔥 Out:` usage boost tags—never bet Unders on remaining starters when a 25%+ USG star sits.
    2. **Platform Priority Check (15s):** Check **1st Kalshi** single contracts first -> then **2nd PrizePicks (54.3%)** -> then **3rd Underdog (55.0%)**.
    3. **Back-to-Back & Blowout Check (10s):** Avoid star Overs on `⚠️ B2B Fatigue` (0 days rest) or **`11.5+` point** blowout spreads.
    4. **One Player, One Slip (10s):** Never repeat the same player across multiple **${unit_stake:.2f}** slips.
    5. **Sharp Line Direction (10s):** Confirm Pinnacle is **-130 or shorter** toward our pick (high probability).
    """)

if st.button("🚀 2. Run Kalshi -> PrizePicks -> Underdog NBA Scan", type="primary", use_container_width=True):
    if not active_keys or not selected_markets:
        st.error("Ensure at least one API key is set and at least one market is selected.")
    else:
        c_key = (tuple(sorted(selected_event_ids)), tuple(sorted(selected_markets)), tuple(sorted(selected_books)),
                 hours_ahead, use_env_scaling, strict_mpg_floor, min_mpg_val, model_weight, min_true_prob_pct, min_ev_pct_input)
        hit = st.session_state["nba_cache"].get(c_key)
        if hit and (time.time() - hit["ts"] < CACHE_TTL_SECONDS):
            st.info("⚡ Loaded from 15-minute cache (0 API credits used).")
            st.session_state["last_nba_scan"] = hit["data"]
        else:
            with st.spinner("Scanning Kalshi (1st), PrizePicks (2nd) & Underdog (3rd) with auto-key failover..."):
                try:
                    k_opps, pp_p, ud_p, s_g, key_stat, skip_f, filt_b = run_nba_prop_scanner(
                        OddsApiKeyPool(active_keys), bankroll, hours_ahead, model_weight, selected_markets, selected_books,
                        require_pinnacle, use_env_scaling, strict_mpg_floor, min_mpg_val,
                        min_true_prob_pct / 100.0, max_edge_cap_pct / 100.0, min_ev_pct_input / 100.0,
                        roster_lookup, norm_index, team_env, team_out_players, selected_event_ids or None
                    )
                    res_pkg = {"opps": k_opps, "pp_pool": pp_p, "ud_pool": ud_p, "slate_games": s_g, "credits": key_stat, "filtered_bench": filt_b}
                    st.session_state["nba_cache"][c_key] = {"ts": time.time(), "data": res_pkg}
                    st.session_state["last_nba_scan"] = res_pkg
                except Exception as e:
                    st.error(f"Scan failed: {e}")

scan_data = st.session_state.get("last_nba_scan")
if scan_data:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🥇 1st: Kalshi / Books", len(scan_data["opps"]))
    m2.metric("🥈 2nd: PrizePicks", len(scan_data["pp_pool"]))
    m3.metric("🥉 3rd: Underdog", len(scan_data["ud_pool"]))
    m4.metric("Active Key Status", scan_data["credits"])

st.caption("**Confidence Legend (Probability-First):** 🔥 **High** (58.0%+ True Win %, 50%+ Sim Def Hit, No B2B/Blowout/Sharp Alerts) | ✅ **Medium** (55.5%+ True Win %) | ⚠️ **Low** (Outlier, B2B Over, Blowout Risk, Sharp Gap, or <40% Sim Def Hit)")

tab_kalshi, tab_pp, tab_ud, tab_env, tab_clv = st.tabs([
    "🥇 1st: Kalshi (Priority)", "🥈 2nd: PrizePicks Flex", "🥉 3rd: Underdog Pick'em", "⚡ Pace & B2B Rest", "📒 NBA CLV & Profit"
])

with tab_kalshi:
    st.subheader("🥇 1st Priority: Kalshi NBA Contracts & Backup Sportsbooks")
    if not scan_data:
        st.info("Run an NBA scan to view Kalshi high-probability plays.")
    elif not scan_data["opps"]:
        st.warning(f"0 Kalshi or sportsbook lines cleared {min_true_prob_pct}% Win % and +{min_ev_pct_input}% Net EV. Try lowering Min True Hit Probability (%).")
    else:
        opps = scan_data["opps"]
        render_mobile_top_cards(opps, mode="book", max_cards=3)
        st.markdown("#### Full Kalshi & Sportsbook Table")
        st.dataframe(
            pd.DataFrame(opps)[["confidence", "best_book", "player", "pick", "market_label", "odds", "true_prob", "book_implied", "ev_pct", "l10_hit", "proj_mean", "last_10", "mpg", "usg", "ts", "sim_def_hit", "matchup", "alert"]],
            column_config=BOOK_VISUAL_CONFIG, use_container_width=True, hide_index=True
        )
        labels = [f"{i+1}. [{o['confidence']}] {o['best_book'].upper()}: {o['player']} {o['pick']} (@ {o['odds']}) | {o['true_prob']}% Win" for i, o in enumerate(opps)]
        idx = st.selectbox("Log NBA Play to CLV Tracker", range(len(labels)), format_func=lambda i: labels[i])
        if st.button("💾 Log Selected NBA Play"):
            log_play_to_csv(opps[idx], custom_stake=unit_stake)
            st.success(f"Logged {opps[idx]['player']} {opps[idx]['pick']} (${unit_stake:.2f})!")

with tab_pp:
    st.subheader(f"🥈 2nd Priority: NBA PrizePicks 5-Pick Flex (${unit_stake:.2f} Unit | 54.3% Break-Even)")
    if not scan_data:
        st.info("Run an NBA scan to populate PrizePicks qualifiers.")
    elif not scan_data["pp_pool"]:
        st.warning(f"0 legs cleared your {min_true_prob_pct}% True Hit Probability threshold for PrizePicks.")
    else:
        render_mobile_top_cards(scan_data["pp_pool"], mode="pp", max_cards=3)
        slip = build_diversified_5pick_slip(scan_data["pp_pool"], 5)
        if slip:
            st.markdown("#### Auto-Built PrizePicks 5-Pick Slip (One Player, One Game)")
            st.dataframe(
                pd.DataFrame(slip)[["confidence", "player", "pick", "market", "true_prob", "pp_edge_pct", "l10_hit", "proj_mean", "last_10", "mpg", "usg", "ts", "sim_def_hit", "matchup", "alert"]],
                column_config=PP_VISUAL_CONFIG, use_container_width=True, hide_index=True
            )
        st.markdown("#### All Qualifying PrizePicks Legs")
        st.dataframe(
            pd.DataFrame(scan_data["pp_pool"])[["confidence", "player", "pick", "market", "true_prob", "pp_edge_pct", "l10_hit", "proj_mean", "last_10", "mpg", "usg", "ts", "sim_def_hit", "matchup", "alert"]],
            column_config=PP_VISUAL_CONFIG, use_container_width=True, hide_index=True
        )

with tab_ud:
    st.subheader(f"🥉 3rd Priority: NBA Underdog Pick'em (${unit_stake:.2f} Unit | 55.0% Break-Even)")
    if not scan_data:
        st.info("Run an NBA scan to populate Underdog qualifiers.")
    elif not scan_data["ud_pool"]:
        st.warning("0 legs cleared Underdog's 55.0% break-even threshold on the selected games.")
    else:
        render_mobile_top_cards(scan_data["ud_pool"], mode="ud", max_cards=3)
        ud_slip = build_diversified_5pick_slip(scan_data["ud_pool"], 5)
        if ud_slip:
            st.markdown("#### Auto-Built Underdog 5-Pick Slip (One Player, One Game)")
            st.dataframe(
                pd.DataFrame(ud_slip)[["confidence", "player", "pick", "market", "true_prob", "ud_edge_pct", "l10_hit", "proj_mean", "last_10", "mpg", "usg", "ts", "sim_def_hit", "matchup", "alert"]],
                column_config=UD_VISUAL_CONFIG, use_container_width=True, hide_index=True
            )
        st.markdown("#### All Qualifying Underdog Legs")
        st.dataframe(
            pd.DataFrame(scan_data["ud_pool"])[["confidence", "player", "pick", "market", "true_prob", "ud_edge_pct", "l10_hit", "proj_mean", "last_10", "mpg", "usg", "ts", "sim_def_hit", "matchup", "alert"]],
            column_config=UD_VISUAL_CONFIG, use_container_width=True, hide_index=True
        )

with tab_env:
    if scan_data and scan_data["slate_games"]:
        st.markdown("#### Tonight's NBA Slate Pace, B2B Rest & Funnel Styles")
        st.dataframe(pd.DataFrame(scan_data["slate_games"]), use_container_width=True, hide_index=True)
    if not team_df.empty:
        st.markdown("#### League Pace & Defensive Funnel Profiles")
        st.dataframe(team_df, use_container_width=True, hide_index=True)

with tab_clv:
    if st.button("🔄 Fetch Pinnacle NBA Closing Lines"):
        if active_keys:
            st.success(f"Updated {update_closing_lines(OddsApiKeyPool(active_keys))} closing lines.")
    log_df = load_or_init_log()
    if log_df.empty:
        st.info("No NBA bets logged yet.")
    else:
        edited = st.data_editor(log_df, use_container_width=True, hide_index=True, column_config={"result": st.column_config.SelectboxColumn("Result", options=["PENDING", "W", "L", "PUSH"])})
        if st.button("💾 Save NBA Grades & Recalculate Profit"):
            recalculate_profits(edited).to_csv(LOG_FILE, index=False)
            st.success("Saved graded NBA results and recalculated net profit!")
            st.rerun()
        graded = log_df[log_df["result"].isin(["W", "L", "PUSH"])]
        clv_v = pd.to_numeric(log_df["clv_pct"], errors="coerce").dropna()
        k1, k2, k3 = st.columns(3)
        k1.metric("Total NBA Bets", len(log_df))
        k2.metric("Avg NBA CLV (%)", f"{clv_v.mean():.2f}%" if not clv_v.empty else "N/A")
        k3.metric("NBA Net Profit ($)", f"${pd.to_numeric(graded['net_profit'], errors='coerce').sum():.2f}")

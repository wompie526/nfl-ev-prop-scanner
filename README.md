# 🏈 NFL +EV Player Prop Scanner, Matchups & CLV Tracker

An end-to-end Python and Streamlit web application (`app.py`) that combines historical NFL player stats (`nfl_data_py`) with live sharp market odds (The Odds API) to find +EV player props, analyze offense-vs-defense matchups and injuries, build $5 +EV parlays, and track Closing Line Value (`nfl_ev_log.csv`).

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Enter your **The Odds API** key in the sidebar and click **Scan Live NFL Slate**.

## Features Included
- **Automated `nfl_data_py` Projection Engine:** Uses a season-long baseline with light exponential recency weighting (`decay = 0.94`), dampened position-specific opponent defensive multipliers (`QB`, `RB`, `WR`, `TE`), and Vegas implied team total / spread game-script scaling.
- **Normal & Poisson Distributions:** Models passing, rushing, and receiving yards/receptions with a Normal CDF and discrete passing/receiving touchdowns with a Poisson survival function.
- **Fuzzy Player Name & Team Matching:** Automatically normalizes punctuation/suffixes (`Jr.`, `Sr.`, `III`) and matches sportsbook player names to their current NFL team and opposing defense.
- **Pinnacle Power-Devigging & Probability Blending:** Strips vig from Pinnacle (`regions="us,eu"`) using the Power method ($p_{\text{over}}^k + p_{\text{under}}^k = 1$), blends with your model probability (default 60/40), and flags large model-vs-market divergences.
- **$5 Parlay Builder:** Calculates combined odds, joint true probability, and expected value on a fixed $5 stake with same-game correlation warnings.
- **CLV Tracker & Bet Grader:** Logs bets to `nfl_ev_log.csv`, snapshots Pinnacle closing lines before kickoff, and calculates average CLV%, closing-line beat rate, and net profit.

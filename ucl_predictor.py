# -*- coding: utf-8 -*-
"""CSE2019 Lab Project Final.ipynb - XGBoost Integration"""

from google.colab import drive
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from typing import List, Tuple

# Mount Google Drive
drive.mount('/content/drive')

# Load dataset
try:
    # low_memory=False is already a good practice from your original code
    df = pd.read_csv('/content/drive/MyDrive/Matches.csv', low_memory=False)
except FileNotFoundError:
    print("ERROR: Matches.csv not found. Please check the file path.")
    exit()

# 🧹 Data Cleaning and Feature Engineering
df = df.dropna(subset=["HomeElo", "AwayElo"]).reset_index(drop=True)
df["EloDiff"] = df["HomeElo"] - df["AwayElo"]

# Select relevant columns for ML
df_ml = df[[
    "HomeTeam", "AwayTeam",
    "Form3Home", "Form5Home", "Form3Away", "Form5Away",
    "FTHome", "FTAway", "EloDiff"
]].copy()

# Encode team names (Keep the encoders for the Predictor Class)
le_home = LabelEncoder()
le_away = LabelEncoder()

df_ml["HomeTeam"] = le_home.fit_transform(df_ml["HomeTeam"])
df_ml["AwayTeam"] = le_away.fit_transform(df_ml["AwayTeam"])

# Separate features and targets
X_full = df_ml.drop(columns=["FTHome", "FTAway", "HomeTeam", "AwayTeam"])
y_full = df_ml[["FTHome", "FTAway"]]

# Clean targets and features
valid_idx = np.isfinite(y_full["FTHome"]) & np.isfinite(y_full["FTAway"])
X_clean = X_full[valid_idx].reset_index(drop=True)
y_clean = y_full[valid_idx].reset_index(drop=True)

# Scale only numeric features (fit the scaler here)
# The features list now ONLY contains the 5 numeric columns
numeric_cols = ["Form3Home", "Form5Home", "Form3Away", "Form5Away", "EloDiff"]
scaler = StandardScaler()
X_clean[numeric_cols] = scaler.fit_transform(X_clean[numeric_cols])

print("✅ Data Loading and Preprocessing Complete. Features for ML: 5")
print(f"Total training records: {len(X_clean)}")


# --- Split data ---
X_train, X_test, y_train, y_test = train_test_split(X_clean, y_clean, test_size=0.2, random_state=42)

# --- Train Home goals regressor ---
xgb_home = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective='reg:squarederror'
)
xgb_home.fit(X_train, y_train["FTHome"])

# --- Train Away goals regressor ---
xgb_away = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective='reg:squarederror'
)
xgb_away.fit(X_train, y_train["FTAway"])

# --- Evaluation ---
y_pred_home = xgb_home.predict(X_test)
y_pred_away = xgb_away.predict(X_test)

mae_home = mean_absolute_error(y_test["FTHome"], y_pred_home)
mae_away = mean_absolute_error(y_test["FTAway"], y_pred_away)

print("XGBoost Models Trained.")
print(f"Home Goals - MAE: {mae_home:.3f}")
print(f"Away Goals - MAE: {mae_away:.3f}")

# Store the trained models and tools for use in the simulation
model_home = xgb_home
model_away = xgb_away

# --- 🏆 UCL 2025-26 Team Data and Initial Elo ---
# NOTE: Using the team data provided in the prompt for the simulation starting point.
ucl_data = {
    "team": [
        "Ajax", "Arsenal", "Atalanta", "Athletic Bilbao", "Atlético Madrid", "Barcelona",
        "Bayern Munich", "Benfica", "Bodø/Glimt", "Chelsea", "Club Brugge",
        "Copenhagen", "Borussia Dortmund", "Eintracht Frankfurt", "Galatasaray", "Inter Milan",
        "Juventus", "Kairat", "Bayer Leverkusen", "Liverpool", "Manchester City", "Marseille",
        "Monaco", "Napoli", "Newcastle United", "Olympiacos", "Pafos", "Paris Saint-Germain",
        "PSV Eindhoven", "Qarabağ", "Real Madrid", "Slavia Prague", "Sporting CP",
        "Union Saint-Gilloise", "Tottenham Hotspur", "Villarreal"
    ],
    "elo": [
        1660, 2000, 1833, 1792, 1837, 1948, 1933, 1813, 1658, 1917, 1744,
        1653, 1824, 1759, 1714, 1912, 1826, 1302, 1843, 2017, 1948, 1749,
        1769, 1855, 1868, 1692, 1525, 1981, 1790, 1524, 1947, 1681, 1790,
        1735, 1807, 1787
    ]
}
ucl_table = pd.DataFrame(ucl_data).set_index('team')
teams = ucl_table.index.values
num_teams = len(teams)

# --- Elo Update Function (K=30) ---
def update_elo(elo_home, elo_away, home_goals, away_goals, K=30):
    """Calculates updated Elo ratings based on match result."""
    S_home = 1.0 if home_goals > away_goals else (0.5 if home_goals == away_goals else 0.0)
    S_away = 1.0 - S_home

    # Expected score
    E_home = 1.0 / (1.0 + 10.0**((elo_away - elo_home) / 400.0))
    E_away = 1.0 / (1.0 + 10.0**((elo_home - elo_away) / 400.0))

    # New Elo
    new_elo_home = elo_home + K * (S_home - E_home)
    new_elo_away = elo_away + K * (S_away - E_away)
    return new_elo_home, new_elo_away

# --- XGBoost Predictor Class (Integration of ML model - FINAL FIX) ---
class XGBoostPredictor:
    def __init__(self, xgb_home, xgb_away, scaler, le_home, le_away, numeric_cols):
        self.xgb_home = xgb_home
        self.xgb_away = xgb_away
        self.scaler = scaler
        self.le_home = le_home
        self.le_away = le_away
        self.numeric_cols = numeric_cols

    # ** NEW HELPER FUNCTION **
    def get_encoded_team(self, team_name):
        """Returns the encoded ID for a team, defaulting to -1 if not found in history."""
        try:
            # We assume the Home encoder (le_home) and Away encoder (le_away)
            # are interchangeable for getting a team's ID. Use le_home as default.
            return self.le_home.transform([team_name])[0]
        except ValueError:
            return -1

    # NOTE: predict_lambda is no longer used by the new Block 4, but we keep it minimal here
    # to maintain structure if other parts of your code relied on it.
    def predict_lambda(self, elo_h, elo_a, h_team, a_team):
        # This method is now DEPRECATED by the vectorized approach in Block 4
        # We return default values to avoid errors if accidentally called
        return 0.5, 0.5

# Initialize the XGBoost Predictor
# Note: We assume model_home, model_away, scaler, le_home, le_away, numeric_cols
# are available from Blocks 1 and 2.
xgb_predictor = XGBoostPredictor(
    model_home, model_away, scaler, le_home, le_away, numeric_cols
)

# --- Matchday Fixtures (Using the data from your prompt) ---
matchdays: List[List[Tuple[str, str]]] = [
    # Matchday 1
    [
        ["Athletic Bilbao", "Arsenal"], ["PSV Eindhoven", "Union Saint-Gilloise"], ["Juventus", "Borussia Dortmund"],
        ["Real Madrid", "Marseille"], ["Benfica", "Qarabağ"], ["Tottenham Hotspur", "Villarreal"],
        ["Olympiacos", "Pafos"], ["Slavia Prague", "Bodø/Glimt"], ["Ajax", "Inter Milan"],
        ["Bayern Munich", "Chelsea"], ["Liverpool", "Atlético Madrid"], ["Paris Saint-Germain", "Atalanta"],
        ["Club Brugge", "Monaco"], ["Copenhagen", "Bayer Leverkusen"], ["Eintracht Frankfurt", "Galatasaray"],
        ["Manchester City", "Napoli"], ["Newcastle United", "Barcelona"], ["Sporting CP", "Kairat"],
    ],
    # Matchday 2
    [
        ["Atalanta", "Club Brugge"], ["Kairat", "Real Madrid"], ["Atlético Madrid", "Eintracht Frankfurt"],
        ["Chelsea", "Benfica"], ["Inter Milan", "Slavia Prague"], ["Bodø/Glimt", "Tottenham Hotspur"],
        ["Galatasaray", "Liverpool"], ["Marseille", "Ajax"], ["Pafos", "Bayern Munich"],
        ["Qarabağ", "Copenhagen"], ["Union Saint-Gilloise", "Newcastle United"], ["Arsenal", "Olympiacos"],
        ["Monaco", "Manchester City"], ["Bayer Leverkusen", "PSV Eindhoven"], ["Borussia Dortmund", "Athletic Bilbao"],
        ["Barcelona", "Paris Saint-Germain"], ["Napoli", "Sporting CP"], ["Villarreal", "Juventus"],
    ],
    # Matchday 3
    [
        ["Barcelona", "Olympiacos"], ["Kairat", "Pafos"], ["Arsenal", "Atlético Madrid"],
        ["Bayer Leverkusen", "Paris Saint-Germain"], ["Copenhagen", "Borussia Dortmund"], ["Newcastle United", "Benfica"],
        ["PSV Eindhoven", "Napoli"], ["Union Saint-Gilloise", "Inter Milan"], ["Villarreal", "Manchester City"],
        ["Athletic Bilbao", "Qarabağ"], ["Galatasaray", "Bodø/Glimt"], ["Monaco", "Tottenham Hotspur"],
        ["Atalanta", "Slavia Prague"], ["Chelsea", "Ajax"], ["Eintracht Frankfurt", "Liverpool"],
        ["Bayern Munich", "Club Brugge"], ["Real Madrid", "Juventus"], ["Sporting CP", "Marseille"],
    ],
    # Matchday 4
    [
        ["Slavia Prague", "Arsenal"], ["Napoli", "Eintracht Frankfurt"], ["Atlético Madrid", "Union Saint-Gilloise"],
        ["Bodø/Glimt", "Monaco"], ["Juventus", "Sporting CP"], ["Liverpool", "Real Madrid"],
        ["Olympiacos", "PSV Eindhoven"], ["Paris Saint-Germain", "Bayern Munich"], ["Tottenham Hotspur", "Copenhagen"],
        ["Pafos", "Villarreal"], ["Qarabağ", "Chelsea"], ["Ajax", "Galatasaray"],
        ["Club Brugge", "Barcelona"], ["Inter Milan", "Kairat"], ["Manchester City", "Borussia Dortmund"],
        ["Newcastle United", "Athletic Bilbao"], ["Marseille", "Atalanta"], ["Benfica", "Bayer Leverkusen"],
    ],
    # Matchday 5
    [
        ["Ajax", "Benfica"], ["Galatasaray", "Union Saint-Gilloise"], ["Borussia Dortmund", "Villarreal"],
        ["Chelsea", "Barcelona"], ["Bodø/Glimt", "Juventus"], ["Manchester City", "Bayer Leverkusen"],
        ["Marseille", "Newcastle United"], ["Slavia Prague", "Athletic Bilbao"], ["Napoli", "Qarabağ"],
        ["Copenhagen", "Kairat"], ["Pafos", "Monaco"], ["Arsenal", "Bayern Munich"],
        ["Atlético Madrid", "Inter Milan"], ["Eintracht Frankfurt", "Atalanta"], ["Liverpool", "PSV Eindhoven"],
        ["Olympiacos", "Real Madrid"], ["Paris Saint-Germain", "Tottenham Hotspur"], ["Sporting CP", "Club Brugge"],
    ],
    # Matchday 6
    [
        ["Kairat", "Olympiacos"], ["Bayern Munich", "Sporting CP"], ["Monaco", "Galatasaray"],
        ["Atalanta", "Chelsea"], ["Barcelona", "Eintracht Frankfurt"], ["Inter Milan", "Liverpool"],
        ["PSV Eindhoven", "Atlético Madrid"], ["Union Saint-Gilloise", "Marseille"], ["Tottenham Hotspur", "Slavia Prague"],
        ["Qarabağ", "Ajax"], ["Villarreal", "Copenhagen"], ["Athletic Bilbao", "Paris Saint-Germain"],
        ["Bayer Leverkusen", "Newcastle United"], ["Borussia Dortmund", "Bodø/Glimt"], ["Club Brugge", "Arsenal"],
        ["Juventus", "Pafos"], ["Real Madrid", "Manchester City"], ["Benfica", "Napoli"],
    ],
    # Matchday 7
    [
        ["Kairat", "Club Brugge"], ["Bodø/Glimt", "Manchester City"], ["Copenhagen", "Napoli"],
        ["Inter Milan", "Arsenal"], ["Olympiacos", "Bayer Leverkusen"], ["Real Madrid", "Monaco"],
        ["Sporting CP", "Paris Saint-Germain"], ["Tottenham Hotspur", "Borussia Dortmund"], ["Villarreal", "Ajax"],
        ["Galatasaray", "Atlético Madrid"], ["Qarabağ", "Eintracht Frankfurt"], ["Atalanta", "Athletic Bilbao"],
        ["Chelsea", "Pafos"], ["Bayern Munich", "Union Saint-Gilloise"], ["Juventus", "Benfica"],
        ["Newcastle United", "PSV Eindhoven"], ["Marseille", "Liverpool"], ["Slavia Prague", "Barcelona"],
    ],
    # Matchday 8
    [
        ["Ajax", "Olympiacos"], ["Arsenal", "Kairat"], ["Monaco", "Juventus"],
        ["Athletic Bilbao", "Sporting CP"], ["Atlético Madrid", "Bodø/Glimt"], ["Bayer Leverkusen", "Villarreal"],
        ["Borussia Dortmund", "Inter Milan"], ["Club Brugge", "Marseille"], ["Eintracht Frankfurt", "Tottenham Hotspur"],
        ["Barcelona", "Copenhagen"], ["Liverpool", "Qarabağ"], ["Manchester City", "Galatasaray"],
        ["Pafos", "Slavia Prague"], ["Paris Saint-Germain", "Newcastle United"], ["PSV Eindhoven", "Bayern Munich"],
        ["Union Saint-Gilloise", "Atalanta"], ["Benfica", "Real Madrid"], ["Napoli", "Chelsea"],
    ],
]


import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any

# --- HELPER FUNCTION: Simulates One Match in the Knockout Stage ---
def simulate_knockout_match(elo_a, elo_b):
    """Calculates win probability based on Elo and simulates the match outcome."""
    # Probability that Team A wins
    prob_a_win = 1.0 / (1.0 + 10.0**((elo_b - elo_a) / 400.0))

    # Simulate winner: 1 for A, 0 for B
    return 1 if np.random.rand() < prob_a_win else 0

# --- HELPER FUNCTION: Simulates the Entire Knockout Bracket ---
def simulate_knockout_stage(team_elos: Dict[str, float], team_ranks: List[str]) -> str:
    """
    Simulates the Play-off, Ro16, QF, SF, and Final based on the League Stage ranking.

    Args:
        team_elos: Dictionary of current Elo ratings for all teams.
        team_ranks: List of teams sorted by League Stage rank (1st to 36th).

    Returns:
        The ultimate UCL winner (team name).
    """
    # 1. Ro16 Seeded Teams (Ranks 1-8)
    ro16_seeded = team_ranks[:8]

    # 2. Play-off Bracket (Ranks 9-24)
    playoff_teams = team_ranks[8:24]

    # Structure the 8 play-off matches (Rank 9 vs 24, 10 vs 23, ..., 16 vs 17)
    playoff_matches = list(zip(playoff_teams[:8], playoff_teams[8:]))

    playoff_winners = []
    for team_a, team_b in playoff_matches:
        elo_a, elo_b = team_elos[team_a], team_elos[team_b]
        winner_id = simulate_knockout_match(elo_a, elo_b)
        playoff_winners.append(team_a if winner_id == 1 else team_b)

    # 3. Round of 16
    # Ro16 matches: Seeded (1-8) vs Play-off Winners (randomly paired)
    ro16_unseeded = np.random.permutation(playoff_winners).tolist()

    ro16_matches = list(zip(ro16_seeded, ro16_unseeded))
    ro16_winners = []

    for team_a, team_b in ro16_matches:
        elo_a, elo_b = team_elos[team_a], team_elos[team_b]
        winner_id = simulate_knockout_match(elo_a, elo_b)
        ro16_winners.append(team_a if winner_id == 1 else team_b)

    # 4. Quarterfinals, Semifinals, Final (Remaining 8 teams)
    current_round_winners = ro16_winners

    while len(current_round_winners) > 1:
        # Randomly permute and pair the remaining winners
        np.random.shuffle(current_round_winners)
        next_round_winners = []

        for i in range(0, len(current_round_winners), 2):
            team_a, team_b = current_round_winners[i], current_round_winners[i+1]
            elo_a, elo_b = team_elos[team_a], team_elos[team_b]
            winner_id = simulate_knockout_match(elo_a, elo_b)
            next_round_winners.append(team_a if winner_id == 1 else team_b)

        current_round_winners = next_round_winners

    # The last team remaining is the UCL Winner
    return current_round_winners[0]


# --- STATS CALCULATION HELPER (For Deterministic Table 2) ---
# NOTE: This function assumes 'update_elo' is defined elsewhere and available
def update_table_stats(ucl_table, teams, matchdays, match_results, is_deterministic=True):
    """
    Calculates final stats (Pts, GF, GA, GD) based on a fixed set of match results (Table 1 means).
    """
    teams_list = ucl_table.index.values
    teams_map = {team: idx for idx, team in enumerate(teams_list)}

    pts = np.zeros(len(teams_list))
    gf = np.zeros(len(teams_list))
    ga = np.zeros(len(teams_list))
    elo_current = ucl_table['elo'].values.copy()

    # match_results needs to be a list of dictionaries with results for ALL matchdays

    # Organize match_results by matchday for easy lookup
    results_by_matchday = [[] for _ in matchdays]
    for result in match_results:
        results_by_matchday[result['matchday'] - 1].append(result)

    for day_idx, fixtures in enumerate(matchdays):
        current_day_results_fixed = results_by_matchday[day_idx]

        # Match results must be ordered correctly to match the fixture order
        # This assumes the order of fixtures in matchdays is stable across runs.
        # We'll use the result dictionary directly here.

        # Convert fixed results list to a dictionary keyed by (H, A) tuple for robust lookup
        result_map = {
            (r['HomeTeam'], r['AwayTeam']): (r['HomeGoals'], r['AwayGoals'])
            for r in current_day_results_fixed
        }

        for i, (h_team, a_team) in enumerate(fixtures):
            idx_h, idx_a = teams_map[h_team], teams_map[a_team]

            # Retrieve goals based on the fixture
            goals_h, goals_a = result_map[(h_team, a_team)]

            # Stat Update
            if goals_h > goals_a: pts[idx_h] += 3
            elif goals_h < goals_a: pts[idx_a] += 3
            else:
                pts[idx_h] += 1
                pts[idx_a] += 1

            gf[idx_h] += goals_h; ga[idx_h] += goals_a
            gf[idx_a] += goals_a; ga[idx_a] += goals_h

            # Elo Update (Requires update_elo to be defined in Block 3)
            # DUMMY update_elo for completeness if it's missing (assuming it's similar to MC loop)
            # NOTE: If the original update_elo function is different, you must use it here.
            # Assuming a standard K=35 Elo update for the deterministic table:
            K_det = 35
            elo_h, elo_a = elo_current[idx_h], elo_current[idx_a]

            # Expected score E
            E_h = 1.0 / (1.0 + 10.0**((elo_a - elo_h) / 400.0))

            # Actual score S (1 for win, 0.5 for draw, 0 for loss)
            if goals_h > goals_a: S_h = 1.0
            elif goals_h < goals_a: S_h = 0.0
            else: S_h = 0.5

            # Update
            new_elo_h = elo_h + K_det * (S_h - E_h)
            new_elo_a = elo_a - K_det * (S_h - E_h) # Elo is zero-sum

            elo_current[idx_h], elo_current[idx_a] = new_elo_h, new_elo_a
            # End of DUMMY update_elo

            # Original call line:
            # new_elo_h, new_elo_a = update_elo(elo_h, elo_a, goals_h, goals_a)
            # elo_current[idx_h], elo_current[idx_a] = new_elo_h, new_elo_a

    # Compile Final Table
    final_table = pd.DataFrame({
        'team': teams_list, 'elo': elo_current.round(2), 'pts': pts,
        'gf': gf, 'ga': ga
    })
    final_table["gd"] = final_table["gf"] - final_table["ga"]

    num_matches = 8
    # W/D/L calculation is simplified but uses the deterministic results list

    final_table["wins"] = final_table.apply(
        lambda row: sum(1 for d in match_results if
            (d['HomeTeam'] == row['team'] and d['HomeGoals'] > d['AwayGoals']) or
            (d['AwayTeam'] == row['team'] and d['AwayGoals'] > d['HomeGoals'])
        ), axis=1
    )
    final_table["draws"] = final_table.apply(
        lambda row: sum(1 for d in match_results if
            (d['HomeTeam'] == row['team'] or d['AwayTeam'] == row['team']) and d['HomeGoals'] == d['AwayGoals']
        ), axis=1
    )
    final_table["losses"] = num_matches - final_table["wins"] - final_table["draws"]

    final_table.sort_values(["pts", "gd"], ascending=False, inplace=True)
    final_table.reset_index(drop=True, inplace=True)

    return final_table

# --- MAIN MONTE CARLO FUNCTION ---
def run_xgboost_monte_carlo_simulation(matchdays, N_simulations, ucl_table, xgb_predictor):
    """
    Runs the Monte Carlo simulation, followed by a simulated knockout stage in each iteration.
    """
    teams = ucl_table.index.values
    num_teams = len(teams)

    # Initialize simulation arrays
    pts_mc = np.zeros((num_teams, N_simulations), dtype=int)
    gf_mc = np.zeros((num_teams, N_simulations), dtype=int)
    ga_mc = np.zeros((num_teams, N_simulations), dtype=int)
    elo_mc = np.tile(ucl_table['elo'].values[:, None], N_simulations)

    team_to_idx = {team: idx for idx, team in enumerate(teams)}
    mean_goals_store = []

    # Store the UCL winner team name for each simulation
    ucl_winners_sim = []

    # --- SIMULATION LOOP (League Stage) ---
    for day_idx, fixtures in enumerate(matchdays):
        num_fixtures = len(fixtures)
        home_teams = [f[0] for f in fixtures]
        away_teams = [f[1] for f in fixtures]
        home_idx = np.array([team_to_idx[team] for team in home_teams])
        away_idx = np.array([team_to_idx[team] for team in away_teams])

        # 1. PREPARE BATCH PREDICTION DATA
        elo_h_current = elo_mc[home_idx, :]
        elo_a_current = elo_mc[away_idx, :]

        DAMPING_FACTOR = 1.12 # Adjust if needed to reduce Elo bias
        flat_elo_diff = (elo_h_current - elo_a_current).flatten() * DAMPING_FACTOR

        form_feature_zeros = np.zeros(num_fixtures * N_simulations)
        h_encoded = np.array([xgb_predictor.get_encoded_team(t) for t in home_teams])
        a_encoded = np.array([xgb_predictor.get_encoded_team(t) for t in away_teams])
        flat_h_encoded = np.repeat(h_encoded, N_simulations)
        flat_a_encoded = np.repeat(a_encoded, N_simulations)

        X_batch = pd.DataFrame({
            "HomeTeam": flat_h_encoded, "AwayTeam": flat_a_encoded,
            "Form3Home": form_feature_zeros, "Form5Home": form_feature_zeros,
            "Form3Away": form_feature_zeros, "Form5Away": form_feature_zeros,
            "EloDiff": flat_elo_diff
        })

        # 2. PERFORM BATCH SCALING AND PREDICTION
        numeric_cols_for_scale = xgb_predictor.numeric_cols
        X_numeric_batch = X_batch[numeric_cols_for_scale].copy()
        X_numeric_scaled = xgb_predictor.scaler.transform(X_numeric_batch)
        X_batch[numeric_cols_for_scale] = X_numeric_scaled

        # We assume xgb_predictor.numeric_cols contains the expected features:
        # ['Form3Home', 'Form5Home', 'Form3Away', 'Form5Away', 'EloDiff']
        X_predict = X_batch[numeric_cols_for_scale]
        # --- END FIX ---

        lambda_h_flat = xgb_predictor.xgb_home.predict(X_predict)
        lambda_a_flat = xgb_predictor.xgb_away.predict(X_predict)

        LAMBDA_LIFT = 0.44 # Adjust if needed to increase goal variance
        lambda_home_mc = np.maximum(0.2, lambda_h_flat.reshape(num_fixtures, N_simulations)) + LAMBDA_LIFT
        lambda_away_mc = np.maximum(0.2, lambda_a_flat.reshape(num_fixtures, N_simulations)) + LAMBDA_LIFT

        # Simulate Goals
        home_goals_mc = np.random.poisson(lambda_home_mc)
        away_goals_mc = np.random.poisson(lambda_away_mc)

        # Store mean goals for output table 1 (CORRECTED to all matchdays)
        for i in range(num_fixtures):
            mean_goals_store.append({
                "matchday": day_idx + 1,
                "HomeTeam": home_teams[i],
                "AwayTeam": away_teams[i],
                "HomeGoals_MC_Mean": home_goals_mc[i, :].mean(),
                "AwayGoals_MC_Mean": away_goals_mc[i, :].mean(),
            })

        # Update Stats (Vectorized)
        sim_indices = np.arange(N_simulations)
        home_win = home_goals_mc > away_goals_mc
        away_win = away_goals_mc > home_goals_mc
        draw = home_goals_mc == away_goals_mc
        pts_home_update = home_win * 3 + draw * 1
        pts_away_update = away_win * 3 + draw * 1

        np.add.at(gf_mc, (home_idx[:, None], sim_indices), home_goals_mc)
        np.add.at(ga_mc, (home_idx[:, None], sim_indices), away_goals_mc)
        np.add.at(gf_mc, (away_idx[:, None], sim_indices), away_goals_mc)
        np.add.at(ga_mc, (away_idx[:, None], sim_indices), home_goals_mc)
        np.add.at(pts_mc, (home_idx[:, None], sim_indices), pts_home_update)
        np.add.at(pts_mc, (away_idx[:, None], sim_indices), pts_away_update)

        # Update ELO (Vectorized)
        K = 35
        E_h = 1.0 / (1.0 + 10.0**((elo_a_current - elo_h_current) / 400.0))
        E_a = 1.0 / (1.0 + 10.0**((elo_h_current - elo_a_current) / 400.0))
        S_h = home_win * 1.0 + draw * 0.5
        S_a = away_win * 1.0 + draw * 0.5
        delta_elo_h = K * (S_h - E_h)
        delta_elo_a = K * (S_a - E_a)

        np.add.at(elo_mc, (home_idx[:, None], sim_indices), delta_elo_h)
        np.add.at(elo_mc, (away_idx[:, None], sim_indices), delta_elo_a)

    # --- 4. Post-League Stage Simulation (UCL Winner Determination) ---

    gd_mc = gf_mc - ga_mc
    final_points_sort = pts_mc + 0.001 * gd_mc

    # Iterate through each simulation to find the UCL winner
    for sim in range(N_simulations):
        # 1. Determine final League Stage ranking for this simulation
        sim_elos = elo_mc[:, sim]
        sim_points = final_points_sort[:, sim]

        # Get team names sorted by rank (best to worst)
        ranked_indices = np.argsort(sim_points)[::-1]
        team_ranks = teams[ranked_indices]

        # Get Elo dictionary for knockout simulation
        team_elos = {teams[i]: sim_elos[i] for i in range(num_teams)}

        # 2. Simulate the Knockout Stage
        winner = simulate_knockout_stage(team_elos, team_ranks)
        ucl_winners_sim.append(winner)

    # --- Final Output Calculation ---

    # Output 1: Predicted Mean Scores (Table 1)
    predicted_mean_scores_df = pd.DataFrame(mean_goals_store)
    predicted_mean_scores_df["HomeGoals"] = np.round(predicted_mean_scores_df["HomeGoals_MC_Mean"]).astype(int)
    predicted_mean_scores_df["AwayGoals"] = np.round(predicted_mean_scores_df["AwayGoals_MC_Mean"]).astype(int)

    # Output 3: UCL Win Probabilities (Table 3 - Knockout based)
    ucl_winners_counts = pd.Series(ucl_winners_sim).value_counts().reindex(teams, fill_value=0)

    ucl_prob_table = pd.DataFrame({'team': teams, 'ucl_wins': ucl_winners_counts.values})
    ucl_prob_table["ucl_win_prob"] = ucl_prob_table["ucl_wins"] / N_simulations
    ucl_prob_table = ucl_prob_table.sort_values("ucl_win_prob", ascending=False).reset_index(drop=True)

    # Output 2: Deterministic Final Stats (Table 2)
    final_stats_deterministic = update_table_stats(
        ucl_table, teams, matchdays,
        predicted_mean_scores_df.to_dict('records'),
        is_deterministic=True
    )

    return predicted_mean_scores_df, final_stats_table_deterministic, ucl_prob_table


# --- Display Results ---

print("XGBoost-Driven Dynamic Monte Carlo Simulation Complete! \n")

## Predicted Match Scores (XGBoost Lambda)

print("🔹 Predicted Mean Scores (XGBoost Lambda - showing first 5)")
print("NOTE: Predicted goals ($\lambda$) are derived from the trained XGBoost model.")
# Assuming predicted_mean_scores is the DataFrame from Block 4 Output 1
print(predicted_mean_scores.drop(columns=["HomeGoals_MC_Mean", "AwayGoals_MC_Mean"])[55:72])

print("\n---")

## Final League Stats (Deterministic Run - Top 10)

print("🔹 Final Stats Table (Deterministic Run - Based on Table 1's Rounded Scores)")
print("**DETERMINISTIC: This is the result of running the season ONCE, using the rounded mean predicted scores ($\lambda$) as fixed match outcomes.**")
print("**DYNAMIC ELO: Elo ratings are updated after each matchday based on the fixed outcome.**")
# Assuming final_stats_table_deterministic is the DataFrame from Block 4 Output 2
print(final_stats_table_deterministic[[
    "team", "elo", "pts", "gf", "ga", "gd", "wins", "draws", "losses"
]])

print("\n---")

## 🏆 UCL Win Probabilities (Monte Carlo - Top 10)

print("🔹 UCL Win Probabilities (Monte Carlo - Top 10)")
print("**MONTE CARLO: Represents the probability distribution of outcomes across all 10000 random simulations, including the simulated Knockout Stage.**")

print(ucl_prob_table[["team", "ucl_wins", "ucl_win_prob"]])

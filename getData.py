import json
import os
import requests
from dataclasses import dataclass
import sys

# Read the TBA auth key from the environment -- never hardcode it (keys get committed & leaked).
# Get a key at https://www.thebluealliance.com/account, then e.g.:  export TBA_AUTH_KEY=...
_tba_key = os.environ.get("TBA_AUTH_KEY")
if not _tba_key:
    sys.exit("Set the TBA_AUTH_KEY environment variable (get a key at thebluealliance.com/account).")
headers = {
    "X-TBA-Auth-Key": _tba_key
}

@dataclass
class Match:
    event_key: str
    match_key: str
    comp_level: str  # TBA: "qm" qual, or "ef"/"qf"/"sf"/"f" playoff
    competition_week: int
    match_number: int
    blue_t1: int
    blue_t2: int
    blue_t3: int
    red_t1: int
    red_t2: int
    red_t3: int
    red_auto_points: int
    blue_auto_points: int
    red_main_points: int
    blue_main_points: int
    red_endgame_points: int
    blue_endgame_points: int
    red_total_points: int
    blue_total_points: int
    red_won: bool
    match_year: int
    #0 for district quals, 1 for district playoffs, 2 for regional quals, 3 for for regional playoffs, 4 for worlds quals, 5 for world championchips
    match_rank: int
    # Points each alliance was gifted by the OTHER alliance's fouls (TBA score_breakdown.foulPoints).
    red_foul_points: int
    blue_foul_points: int
    # Teleop scoring split by activity difficulty (paper's schema). Populated ONLY for 2025 &
    # 2026; 0 for every other year. 2026's game has flat 1-pt scoring with no height tiers, so
    # trad_high is always 0 there and technical is just the (tiny) transition bucket.
    red_trad_low: int
    blue_trad_low: int
    red_trad_high: int
    blue_trad_high: int
    red_technical: int
    blue_technical: int
    def __init__(
        self,
        event_key: str,
        match_key: str,
        comp_level: str,
        competition_week: int,
        match_number: int,
        blue_t1: str,
        blue_t2: str,
        blue_t3: str,
        red_t1: str,
        red_t2: str,
        red_t3: str,
        red_auto_points: int,
        blue_auto_points: int,
        red_main_points: int,
        blue_main_points: int,
        red_endgame_points: int,
        blue_endgame_points: int,
        red_total_points: int,
        blue_total_points: int,
        red_won: bool,
        match_year: int,
        match_rank: int,
        red_foul_points: int,
        blue_foul_points: int,
        red_trad_low: int,
        blue_trad_low: int,
        red_trad_high: int,
        blue_trad_high: int,
        red_technical: int,
        blue_technical: int
    ):
        self.event_key = event_key
        self.match_key = match_key
        self.comp_level = comp_level
        self.competition_week = competition_week
        self.match_number = match_number
        self.blue_t1 = int(blue_t1.removeprefix("frc"))
        self.blue_t2 = int(blue_t2.removeprefix("frc"))
        self.blue_t3 = int(blue_t3.removeprefix("frc"))
        self.red_t1 = int(red_t1.removeprefix("frc"))
        self.red_t2 = int(red_t2.removeprefix("frc"))
        self.red_t3 = int(red_t3.removeprefix("frc"))
        self.red_auto_points = red_auto_points
        self.blue_auto_points = blue_auto_points
        self.red_main_points = red_main_points
        self.blue_main_points = blue_main_points
        self.red_endgame_points = red_endgame_points
        self.blue_endgame_points = blue_endgame_points
        self.red_total_points = red_total_points
        self.blue_total_points = blue_total_points
        self.red_won = red_won
        self.match_year = match_year
        self.match_rank = match_rank
        self.red_foul_points = red_foul_points
        self.blue_foul_points = blue_foul_points
        self.red_trad_low = red_trad_low
        self.blue_trad_low = blue_trad_low
        self.red_trad_high = red_trad_high
        self.blue_trad_high = blue_trad_high
        self.red_technical = red_technical
        self.blue_technical = blue_technical


# Teleop scoring split into the paper's difficulty buckets -- (traditional_low,
# traditional_high, technical) points for one alliance. Only defined for 2025 and 2026.
#   2025 REEFSCAPE: low = L1/L2 coral, high = L3/L4 coral, technical = algae (net + processor).
#   2026: the hub game scores a flat 1 pt/piece with NO height tiers, so there is no real
#         high bucket -- low = teleop hub cycling (minus the endgame hub points, which TBA
#         folds into teleopPoints), high = 0, technical = the small "transition" bucket.
def difficulty_split(sb_alliance: dict, year: int) -> tuple[int, int, int]:
    if year == 2025:
        tr = sb_alliance.get("teleopReef", {}) or {}
        low  = tr.get("trough", 0) * 2 + tr.get("tba_botRowCount", 0) * 3
        high = tr.get("tba_midRowCount", 0) * 4 + tr.get("tba_topRowCount", 0) * 5
        tech = sb_alliance.get("netAlgaeCount", 0) * 4 + sb_alliance.get("wallAlgaeCount", 0) * 6
        return low, high, tech
    if year == 2026:
        hub = sb_alliance.get("hubScore", {}) or {}
        low  = int(hub.get("teleopPoints", 0)) - int(hub.get("endgamePoints", 0))
        tech = int(hub.get("transitionPoints", 0))
        return max(low, 0), 0, tech
    return 0, 0, 0


# Map TBA event_type + comp_level -> the prestige tiers on Match.match_rank (qual/playoff):
#   0/1 district event | 2/3 district championship | 4/5 regional | 6/7 world championship
# TBA event_type ints: 0 Regional, 1 District, 2 District Champ, 3 Champ Division,
# 4 Champ Finals (Einstein), 5 District Champ Division. comp_level "qm" = qual, else playoff.
# NOTE: ranking district-champ below regional is a judgment call -- swap the 2/3 and 4/5
# blocks if you consider a regional less prestigious than a district championship.
def match_rank_for(event_type: int, comp_level: str) -> int:
    is_playoff = comp_level != "qm"
    if event_type == 1:              # district event
        return 1 if is_playoff else 0
    if event_type in (2, 5):         # district championship (+ its divisions)
        return 3 if is_playoff else 2
    if event_type == 0:              # regional
        return 5 if is_playoff else 4
    if event_type in (3, 4):         # world championship (divisions + Einstein)
        return 7 if is_playoff else 6
    return -1                        # offseason / preseason / unknown


def fetch_matches_for_year(year: int) -> list[Match]:
    # Pull every event of the season (districts, regionals, district champs, championship
    # divisions + Einstein) in one call, rather than only district events.
    response_events = requests.get(
        f"https://www.thebluealliance.com/api/v3/events/{year}", headers
    ).json()

    # (event_key, competition_week, event_type)
    events: list[tuple[str, int, int]] = []
    for event in response_events:
        event_type = event["event_type"]
        # Skip offseason (99), preseason (100), and Festival of Champions (6) -- not real play.
        if event_type not in (0, 1, 2, 3, 4, 5):
            continue
        # Championship-level events have week == None; slot them after the 0-5 regular weeks
        # (district champs at 7, worlds at 8) so temporal ordering / the train-test split hold.
        week = event["week"]
        if week is None:
            week = 7 if event_type in (2, 5) else 8
        events.append((event["key"], week, event_type))

    matches: list[Match] = []
    for event in events:
        code = event[0]
        response_matches = requests.get(
            f"https://www.thebluealliance.com/api/v3/event/{code}/matches", headers
        ).json()
        for match in response_matches:
            sb = match["score_breakdown"]
            if sb is None:
                continue
            if year == 2026:
                blue_auto_points    = int(sb["blue"]["autoTowerPoints"]) + int(sb["blue"]["hubScore"]["autoPoints"])
                red_auto_points     = int(sb["red"]["autoTowerPoints"])  + int(sb["red"]["hubScore"]["autoPoints"])
                blue_main_points    = int(sb["blue"]["hubScore"]["teleopPoints"])
                red_main_points     = int(sb["red"]["hubScore"]["teleopPoints"])
                blue_endgame_points = int(sb["blue"]["endGameTowerPoints"]) + int(sb["blue"]["hubScore"]["endgamePoints"])
                red_endgame_points  = int(sb["red"]["endGameTowerPoints"])  + int(sb["red"]["hubScore"]["endgamePoints"])
            elif year == 2025:  # 2025
                blue_auto_points    = int(sb["blue"]["autoPoints"])
                red_auto_points     = int(sb["red"]["autoPoints"])
                blue_main_points    = int(sb["blue"]["teleopPoints"])
                red_main_points     = int(sb["red"]["teleopPoints"])
                blue_endgame_points = int(sb["blue"]["endGameBargePoints"])
                red_endgame_points  = int(sb["red"]["endGameBargePoints"])
            elif year == 2024:
                blue_auto_points    = int(sb["blue"]["autoPoints"])
                red_auto_points     = int(sb["red"]["autoPoints"])
                blue_main_points    = int(sb["blue"]["teleopPoints"])
                red_main_points     = int(sb["red"]["teleopPoints"])
                blue_endgame_points = int(sb["blue"]["endGameTotalStagePoints"])
                red_endgame_points  = int(sb["red"]["endGameTotalStagePoints"])
            elif year == 2023:
                blue_auto_points    = int(sb["blue"]["autoPoints"])
                red_auto_points     = int(sb["red"]["autoPoints"])
                blue_main_points    = int(sb["blue"]["teleopPoints"])
                red_main_points     = int(sb["red"]["teleopPoints"])
                blue_endgame_points = int(sb["blue"]["endGameChargeStationPoints"]) + int(sb["blue"]["endGameParkPoints"])
                red_endgame_points  = int(sb["red"]["endGameChargeStationPoints"]) + int(sb["red"]["endGameParkPoints"])
            elif year == 2022:
                blue_auto_points    = int(sb["blue"]["autoPoints"])
                red_auto_points     = int(sb["red"]["autoPoints"])
                blue_main_points    = int(sb["blue"]["teleopPoints"])
                red_main_points     = int(sb["red"]["teleopPoints"])
                blue_endgame_points = int(sb["blue"]["endgamePoints"])
                red_endgame_points  = int(sb["red"]["endgamePoints"])                                
            else:
                print(f"Error: {year} is invalid")
                sys.exit(1)
            blue_total_points = int(sb["blue"]["totalPoints"])
            red_total_points  = int(sb["red"]["totalPoints"])

            red_foul_points  = int(sb["red"].get("foulPoints", 0))
            blue_foul_points = int(sb["blue"].get("foulPoints", 0))
            red_trad_low, red_trad_high, red_technical    = difficulty_split(sb["red"], year)
            blue_trad_low, blue_trad_high, blue_technical  = difficulty_split(sb["blue"], year)

            comp_level = match["comp_level"]
            match_rank = match_rank_for(event[2], comp_level)

            matches.append(Match(
                match["event_key"],
                match["key"],
                comp_level,
                event[1],
                match["match_number"],
                match["alliances"]["blue"]["team_keys"][0],
                match["alliances"]["blue"]["team_keys"][1],
                match["alliances"]["blue"]["team_keys"][2],
                match["alliances"]["red"]["team_keys"][0],
                match["alliances"]["red"]["team_keys"][1],
                match["alliances"]["red"]["team_keys"][2],
                red_auto_points,
                blue_auto_points,
                red_main_points,
                blue_main_points,
                red_endgame_points,
                blue_endgame_points,
                red_total_points,
                blue_total_points,
                match["winning_alliance"] == "red",
                year,
                match_rank,
                red_foul_points,
                blue_foul_points,
                red_trad_low,
                blue_trad_low,
                red_trad_high,
                blue_trad_high,
                red_technical,
                blue_technical
            ))

    print(f"{len(matches)} matches detected in {year}")
    return matches


all_matches: list[Match] = []
for year in [2022, 2023, 2024, 2025, 2026]:
    all_matches.extend(fetch_matches_for_year(year))

all_matches.sort(key=lambda m: (m.match_year, m.competition_week))
print(f"Total matches: {len(all_matches)}")
with open("matches.json", "w") as f:
    json.dump([m.__dict__ for m in all_matches], f)
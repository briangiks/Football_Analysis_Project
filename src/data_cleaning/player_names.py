"""
Resolve player identity across sources that don't share a common ID.

Unlike team names (a bounded ~50-club list we can hand-map), player names have
no such bound, so this uses a different strategy:

1. Build a canonical player master list from the ONE pair of sources that
   share a real ID space: Kaggle's "fpl" dataset and FPL-Elo-Insights's
   players.csv both use the official FPL API's numeric player_id (confirmed:
   686/686 overlap, exact). That gives an exact-match anchor with zero fuzzy
   risk for every current Premier League player.
2. Fuzzy-match everything else (FBref, Transfermarkt, the other Kaggle player
   file) against that anchor, using rapidfuzz, restricted to players at the
   SAME resolved team first (narrows the search space and avoids matching two
   different "J. Silva"s at different clubs), with a cross-team fallback pass
   for cases where a source's team snapshot is slightly out of sync (recent
   transfer, etc.) -- those fallback matches are flagged as lower-confidence
   for a human to spot-check, not silently trusted the same as a same-team hit.
"""

import html
import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz, process


def normalize_name(name: str) -> str:
    """Strip accents/punctuation, lowercase, collapse whitespace."""
    if not isinstance(name, str):
        return ""
    name = html.unescape(name)
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"[^a-zA-Z0-9 ]", " ", name)
    return re.sub(r"\s+", " ", name).strip().lower()


def build_master_list(kaggle_player_stats: pd.DataFrame, fpl_elo_players: pd.DataFrame,
                       kaggle_fpl: pd.DataFrame, resolve_team_fn) -> pd.DataFrame:
    """
    kaggle_player_stats: Kaggle's "...until35thGameDayOnSeason2025-26.csv" --
        the PRIMARY backbone. Checked directly against known current players:
        this is meaningfully more complete than the FPL-based pair below (it
        has Kyle Walker, Jarrod Bowen, Trippier, Soucek, even Salah -- all of
        whom are entirely ABSENT from fpl_elo/kaggle_fpl despite being real,
        current, correctly-attributed players there in FBref too). Don't
        assume the FPL pair is ground truth just because it has a clean ID
        join -- a complete-but-fuzzy source beats an exact-but-incomplete one
        as the backbone; use the exact join as enrichment on top instead.
    fpl_elo_players, kaggle_fpl: joined to each other on their shared
        player_id (confirmed 686/686 exact overlap), then fuzzy-matched
        against the kaggle_player_stats backbone to enrich matching rows with
        FPL id/points/ICT data where available -- not the other way around.
    resolve_team_fn: team_names.resolve_team.

    Returns one row per player (keyed by a new 0..n synthetic player_id) with
    every name variant we might need to match against, their canonical team,
    and (where matched) the FPL player_id for joining FPL-specific stats later.
    """
    master = kaggle_player_stats[["player_name", "team_name"]].drop_duplicates().reset_index(drop=True)
    master["player_id"] = master.index
    master["full_name"] = master["player_name"]
    master["team"] = master["team_name"].apply(lambda n: resolve_team_fn(n)[0])
    master["name_variants"] = master["full_name"].apply(lambda n: [normalize_name(n)])

    fpl_pair = fpl_elo_players.merge(
        kaggle_fpl[["player_id", "club_name"]].drop_duplicates("player_id"),
        on="player_id", how="left",
    )
    fpl_pair["full_name"] = (fpl_pair["first_name"].fillna("") + " " +
                              fpl_pair["second_name"].fillna("")).str.strip()
    fpl_pair["team"] = fpl_pair["club_name"].apply(lambda n: resolve_team_fn(n)[0])
    fpl_pair["name_variants"] = fpl_pair.apply(
        lambda r: list({normalize_name(r["full_name"]), normalize_name(r["web_name"]),
                        normalize_name(r["second_name"])}),
        axis=1,
    )

    # Fuzzy-match each backbone player against the FPL pair (same-team first)
    # to pick up an fpl_player_id where one genuinely exists, without making
    # the backbone's own identity depend on the FPL pair having a match.
    master["fpl_player_id"] = None
    for i, row in master.iterrows():
        # fpl_pair's own "player_id" column already IS the FPL id we want --
        # match_player returns whatever's in that column as its "player_id" key.
        hit = match_player(row["full_name"], row["team"], fpl_pair, resolve_team_fn)
        if hit["method"] != "unresolved":
            master.at[i, "fpl_player_id"] = hit["player_id"]
    return master


def match_player(raw_name: str, raw_team: str, master: pd.DataFrame,
                  resolve_team_fn, same_team_threshold: int = 82,
                  cross_team_threshold: int = 90) -> dict:
    """
    Returns a dict: {player_id, matched_name, team, score, method} where method
    is one of "same_team", "cross_team_fallback", or "unresolved". Cross-team
    matches use a stricter threshold since there's no team signal narrowing
    the search -- a coincidental near-match across 686 players is much more
    likely than across one team's ~25.
    """
    normalized = normalize_name(raw_name)
    canonical_team, _ = resolve_team_fn(raw_team) if raw_team else (None, "unresolved")

    def _best_match(candidates: pd.DataFrame) -> tuple:
        pool = [(pid, variant) for pid, variants in
                zip(candidates["player_id"], candidates["name_variants"])
                for variant in variants]
        if not pool:
            return None
        choices = [v for _, v in pool]
        # WRatio (not token_sort_ratio): real player names vary a lot in ways
        # token_sort_ratio penalizes too harshly to be usable -- nicknames
        # ("Ben" vs "Benjamin"), dropped middle names ("David Raya" vs "David
        # Raya Martin"), initials ("B Silva" vs "Bernardo Silva"). Tested
        # against real mismatches and genuinely-different players before
        # adopting this: legitimate matches scored 85-100, different players
        # sharing a token (e.g. "Harry Kane" vs "Harry Maguire") scored 54-70
        # -- a wide enough gap for an 82/90 threshold split to be safe.
        result = process.extractOne(normalized, choices, scorer=fuzz.WRatio)
        if result is None:
            return None
        _, score, idx = result
        return pool[idx][0], score

    if canonical_team:
        same_team = master[master["team"] == canonical_team]
        hit = _best_match(same_team)
        if hit and hit[1] >= same_team_threshold:
            pid, score = hit
            row = master[master["player_id"] == pid].iloc[0]
            return {"player_id": pid, "matched_name": row["full_name"],
                    "team": row["team"], "score": score, "method": "same_team"}

    # Fallback: search everyone, stricter threshold since team can't narrow it.
    hit = _best_match(master)
    if hit and hit[1] >= cross_team_threshold:
        pid, score = hit
        row = master[master["player_id"] == pid].iloc[0]
        return {"player_id": pid, "matched_name": row["full_name"],
                "team": row["team"], "score": score, "method": "cross_team_fallback"}

    return {"player_id": None, "matched_name": None, "team": canonical_team,
            "score": 0, "method": "unresolved"}

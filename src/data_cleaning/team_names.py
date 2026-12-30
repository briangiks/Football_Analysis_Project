"""
Resolve team names to one canonical identity across every data source.

The same club shows up as different strings in each source, e.g. Manchester
United is "Man United" (football-data.co.uk), "Man Utd" (Kaggle FPL),
"Manchester Utd" (FBref), "Manchester United" (Transfermarkt), and
"Manchester United FC" (openfootball) -- all in files we're actually using.

Strategy: a manual alias table handles the genuinely irregular cases (ones
normalization can't fix, like "Spurs" -> "Tottenham Hotspur", which share no
common substring) for every Premier League club seen across 1993/94-2026/27
in our sources, PLUS a normalize + fuzzy-match fallback for anything not in
the table (new teams, other leagues, future promotions/relegations we haven't
hardcoded). This keeps today's PL working exactly, without needing a manual
update every time a new club gets promoted.
"""

import html
import re
import unicodedata

from rapidfuzz import fuzz, process

# Canonical name -> every alias we've actually seen in our sources (keys are
# lowercased on lookup, so case doesn't matter). Extend this as we add more
# leagues/sources and hit cases the fuzzy fallback can't resolve on its own.
CANONICAL_ALIASES: dict[str, list[str]] = {
    # --- Currently/recently in the Premier League ---
    "Arsenal": ["Arsenal", "Arsenal FC"],
    "Aston Villa": ["Aston Villa", "Aston Villa FC"],
    "Bournemouth": ["Bournemouth", "AFC Bournemouth"],
    "Brentford": ["Brentford", "Brentford FC"],
    "Brighton": ["Brighton", "Brighton & Hove Albion", "Brighton and Hove Albion",
                 "Brighton Hove Albion", "Brighton & Hove Albion FC"],
    "Burnley": ["Burnley", "Burnley FC"],
    "Chelsea": ["Chelsea", "Chelsea FC"],
    "Coventry City": ["Coventry", "Coventry City", "Coventry City FC"],
    "Crystal Palace": ["Crystal Palace", "Crystal Palace FC"],
    "Everton": ["Everton", "Everton FC"],
    "Fulham": ["Fulham", "Fulham FC"],
    "Hull City": ["Hull", "Hull City", "Hull City AFC"],
    "Ipswich Town": ["Ipswich", "Ipswich Town", "Ipswich Town FC"],
    "Leeds United": ["Leeds", "Leeds United", "Leeds United FC"],
    "Leicester City": ["Leicester", "Leicester City", "Leicester City FC"],
    "Liverpool": ["Liverpool", "Liverpool FC"],
    "Manchester City": ["Man City", "Manchester City", "Manchester City FC"],
    "Manchester United": ["Man United", "Man Utd", "Manchester Utd",
                           "Manchester United", "Manchester United FC"],
    "Newcastle United": ["Newcastle", "Newcastle United", "Newcastle United FC"],
    "Nottingham Forest": ["Nott'm Forest", "Nottingham", "Nottingham Forest",
                           "Nottingham Forest FC"],
    "Southampton": ["Southampton", "Southampton FC"],
    "Sunderland": ["Sunderland", "Sunderland AFC"],
    "Tottenham Hotspur": ["Spurs", "Tottenham", "Tottenham Hotspur",
                           "Tottenham Hotspur FC"],
    "West Ham United": ["West Ham", "West Ham United", "West Ham United FC"],
    "Wolverhampton Wanderers": ["Wolves", "Wolverhampton", "Wolverhampton Wanderers",
                                 "Wolverhampton Wanderers FC"],

    # --- Historical Premier League clubs (relegated/promoted at various points,
    # 1993/94-present) -- needed for kaggle_match_data's full 2000-2025 span and
    # football-data.co.uk's 1993-present range. Add more here if a future season
    # brings up a club not yet listed; the fuzzy fallback will likely still catch
    # close variants even before you do. ---
    "Barnsley": ["Barnsley", "Barnsley FC"],
    "Birmingham City": ["Birmingham", "Birmingham City"],
    "Blackburn Rovers": ["Blackburn", "Blackburn Rovers"],
    "Blackpool": ["Blackpool"],
    "Bolton Wanderers": ["Bolton", "Bolton Wanderers"],
    "Bradford City": ["Bradford", "Bradford City"],
    "Cardiff City": ["Cardiff", "Cardiff City"],
    "Charlton Athletic": ["Charlton", "Charlton Athletic"],
    "Derby County": ["Derby", "Derby County"],
    "Huddersfield Town": ["Huddersfield", "Huddersfield Town"],
    "Luton Town": ["Luton", "Luton Town"],
    "Middlesbrough": ["Middlesbrough", "Middlesboro"],
    "Norwich City": ["Norwich", "Norwich City"],
    "Oldham Athletic": ["Oldham", "Oldham Athletic"],
    "Portsmouth": ["Portsmouth"],
    "Queens Park Rangers": ["QPR", "Queens Park Rangers"],
    "Reading": ["Reading"],
    "Sheffield United": ["Sheffield United"],
    "Sheffield Wednesday": ["Sheffield Weds", "Sheffield Wednesday"],
    "Stoke City": ["Stoke", "Stoke City"],
    "Swansea City": ["Swansea", "Swansea City"],
    "Swindon Town": ["Swindon", "Swindon Town"],
    "Watford": ["Watford"],
    "West Bromwich Albion": ["West Brom", "West Bromwich Albion"],
    "Wigan Athletic": ["Wigan", "Wigan Athletic"],
    "Wimbledon": ["Wimbledon"],
}

# Flat lookup: lowercased alias -> canonical name, built once at import time.
_ALIAS_LOOKUP: dict[str, str] = {
    alias.lower(): canonical
    for canonical, aliases in CANONICAL_ALIASES.items()
    for alias in aliases
}
_CANONICAL_NAMES = list(CANONICAL_ALIASES.keys())


def _normalize(name: str) -> str:
    """Strip HTML entities/accents/punctuation/FC-AFC suffixes, lowercase, collapse whitespace."""
    name = html.unescape(name)  # e.g. "Brighton &amp; Hove Albion" -> "Brighton & Hove Albion"
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"\b(FC|AFC|CF)\b", "", name, flags=re.IGNORECASE)
    name = re.sub(r"[^a-zA-Z0-9 ]", " ", name)
    return re.sub(r"\s+", " ", name).strip().lower()


def resolve_team(raw_name: str, fuzzy_threshold: int = 85) -> tuple[str | None, str]:
    """
    Returns (canonical_name_or_None, match_method) where match_method is one of
    "exact_alias", "fuzzy", or "unresolved" -- so callers can see which names
    needed the fuzzy fallback (worth a spot-check) vs which had no match at all
    (needs a human to add a new alias or a new canonical team).
    """
    if raw_name is None or (isinstance(raw_name, float)):
        return None, "unresolved"
    raw = html.unescape(str(raw_name).strip())
    if not raw:
        return None, "unresolved"

    direct = _ALIAS_LOOKUP.get(raw.lower())
    if direct:
        return direct, "exact_alias"

    # Fuzzy fallback against every known alias (not just canonical names) --
    # catches close variants like "Nottm Forest" (no apostrophe) we haven't
    # explicitly listed, without needing every possible punctuation variant
    # hardcoded above.
    all_aliases = list(_ALIAS_LOOKUP.keys())
    match = process.extractOne(_normalize(raw), [_normalize(a) for a in all_aliases],
                                scorer=fuzz.token_sort_ratio, score_cutoff=fuzzy_threshold)
    if match:
        matched_normalized, score, idx = match
        return _ALIAS_LOOKUP[all_aliases[idx]], "fuzzy"

    return None, "unresolved"


if __name__ == "__main__":
    # Quick self-test against every variant actually observed in the uploaded
    # data (see the conversation this was built from) -- run this file directly
    # to sanity-check the table after editing it.
    test_cases = [
        "Arsenal", "Man City", "Man United", "Man Utd", "Manchester Utd",
        "Spurs", "Tottenham", "Nott'm Forest", "Nottingham", "Leeds",
        "Wolves", "AFC Bournemouth", "Brighton & Hove Albion",
        "Crystal Palace FC", "Hull City AFC", "Ipswich Town FC",
        "Manchester United FC", "Coventry City FC",
    ]
    unresolved = []
    for name in test_cases:
        canonical, method = resolve_team(name)
        flag = "" if canonical else "  <-- UNRESOLVED"
        print(f"{name!r:30} -> {canonical!r:28} ({method}){flag}")
        if not canonical:
            unresolved.append(name)
    if unresolved:
        print(f"\n{len(unresolved)} unresolved: {unresolved}")
    else:
        print("\nAll test cases resolved.")

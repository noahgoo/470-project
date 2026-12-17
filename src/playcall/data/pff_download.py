"""Download PFF play-by-play for every game with a P4 team, 2022-2026.

    uv run python -m playcall.data.pff_download --limit 20   # a test batch
    uv run python -m playcall.data.pff_download              # everything left

Saves one file per game: data/raw/pff/<season>/<game_id>.json.gz (gitignored).
Games already saved are skipped, so it's safe to stop and rerun at any time.

Being gentle with the API. PFF's limit is 100 reads and 20 exports per minute,
per account, shared by every key and browser session on that account
(https://developer.pff.com/guide/troubleshooting/). So:
- One request at a time, with PAUSE_SECONDS between requests (30 a minute,
  about 30% of the shared budget).
- If a response says few reads are left this minute (x-ratelimit-remaining),
  wait for the window to reset.
- On 429 (too many requests) or 403 (forbidden): wait as long as PFF says
  (Retry-After, capped), retry at most MAX_RETRIES times, then stop the run.
- On a server error (5xx): back off and retry at most MAX_RETRIES times, then stop.
- Tokens last 60 minutes; it logs in again before they expire.

The API key comes from the PFF_API_KEY environment variable if it's set, and
otherwise from Secret Manager at run time. It's kept in memory only: never
printed, logged or written to disk.

    uv run python -m playcall.data.pff_download --seasons 2022 2023   # other seasons
"""

import argparse
import gzip
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from playcall.data.hub import PROJECT_ROOT

API = "https://api.profootballfocus.com"
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "pff"
SEASONS = (2022, 2023, 2024, 2025, 2026)  # 2022-2023: Part 2 training only (Part 1 trains on 2024)

PAUSE_SECONDS = 2.0
LOW_REMAINING = 40  # out of 100 reads a minute; below this, wait for the reset
MAX_RETRIES = 2
MAX_WAIT_SECONDS = 300
TOKEN_LIFETIME_SECONDS = 50 * 60  # tokens last 60 min; renew early
USER_AGENT = "playcall-downloader/0.1"

# PFF team codes for the 68 P4 programs (ACC, Big Ten, Big 12, SEC + Notre Dame), as of 2024.
# For 2022-2023 this is the same set of programs, not those years' conferences.
# Checked against each team's PFF schedule. Note SMU is TXMU in PFF; the
# BigQuery fbs_teams table's TXSO is a different (non-P4) school.
P4_TEAMS = frozenset(
    """
    CAST CAUN FLMI FLST GATC KYLO MABC NCDU NCST NCUN NCWF NYSY PAPT SCCL TXMU VAPI VAUN
    CALA CASC IAUN ILNW ILUN INPU INUN MDUN MIST MIUN MNUN NEUN NJRU OHST ORUN PAST WAUN WIUN
    AZST AZUN COUN FLCE IAST KSST KSUN OHCI OKST TXBA TXCU TXHO TXTC UTBY UTUN WVUN
    ALAU ALUN ARUN FLUN GAUN KYUN LAST MOUN MSST MSUN OKUN SCUN TNUN TNVA TXAM TXUN
    INND
    """.split()
)


class StopDownload(Exception):
    """The API pushed back; stop the whole run instead of retrying harder."""


def _api_key() -> str:
    if os.environ.get("PFF_API_KEY"):
        return os.environ["PFF_API_KEY"].strip()
    return subprocess.run(
        ["gcloud", "secrets", "versions", "access", "latest", "--secret=PFF_API_KEY", "--project=delivernil"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class Client:
    def __init__(self):
        self._key = _api_key()
        self._token = None
        self._token_time = 0.0
        self._last_request = 0.0
        self.requests = 0
        self.budget_seen = False  # whether PFF sent x-ratelimit-* headers

    def _send(self, method: str, path: str, headers: dict) -> bytes:
        wait = PAUSE_SECONDS - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        request = urllib.request.Request(
            API + path, method=method, headers={"User-Agent": USER_AGENT, **headers}
        )
        self._last_request = time.monotonic()
        self.requests += 1
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read()
            self._respect_budget(response.headers)
            return body

    def _respect_budget(self, headers) -> None:
        """If the shared per-minute budget is running low, wait for it to reset."""
        remaining, reset = headers.get("x-ratelimit-remaining"), headers.get("x-ratelimit-reset")
        if remaining is None or not remaining.isdigit():
            return
        self.budget_seen = True
        if int(remaining) < LOW_REMAINING:
            pause = min(int(reset) if reset and reset.isdigit() and int(reset) <= 60 else 60, MAX_WAIT_SECONDS)
            print(f"\n  Only {remaining} reads left this minute on the shared account; waiting {pause}s")
            time.sleep(pause)

    def _login(self) -> None:
        body = self._send("POST", "/auth/login", {"x-api-key": self._key})
        self._token = json.loads(body)["jwt"]
        self._token_time = time.monotonic()

    def get(self, path: str) -> bytes:
        relogged = False
        for attempt in range(MAX_RETRIES + 1):
            if self._token is None or time.monotonic() - self._token_time > TOKEN_LIFETIME_SECONDS:
                self._login()
            try:
                return self._send("GET", path, {"Authorization": f"Bearer {self._token}"})
            except urllib.error.HTTPError as err:
                if err.code == 401 and not relogged:
                    self._token, relogged = None, True
                    continue
                if err.code in (403, 429) or err.code >= 500:
                    if attempt == MAX_RETRIES:
                        raise StopDownload(f"HTTP {err.code} on {path} after {MAX_RETRIES} retries") from None
                    retry_after = err.headers.get("Retry-After")
                    pause = min(int(retry_after) if retry_after and retry_after.isdigit() else 60 * (attempt + 1),
                                MAX_WAIT_SECONDS)
                    print(f"\n  HTTP {err.code} on {path}; waiting {pause}s before retry {attempt + 1}/{MAX_RETRIES}")
                    time.sleep(pause)
                    continue
                raise StopDownload(f"HTTP {err.code} on {path}") from None
        raise StopDownload(f"Gave up on {path}")


def _save(path: Path, body: bytes) -> None:
    """Write atomically, so a stopped run never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wb") as f:
        f.write(body)
    tmp.rename(path)


def game_list(client: Client, season: int) -> list[dict]:
    path = OUT_DIR / f"games_{season}.json.gz"
    if not path.exists():
        _save(path, client.get(f"/v1/video/ncaa/games?season={season}"))
    with gzip.open(path) as f:
        return json.load(f)["games"]


def p4_games(games: list[dict]) -> list[dict]:
    """Played, non-all-star games with at least one P4 team, in date order."""
    keep = [
        g for g in games
        if g["game_type"] != "ALL_STAR"
        and g.get("home_team_score") is not None
        and (g["home_team"] in P4_TEAMS or g["away_team"] in P4_TEAMS)
    ]
    return sorted(keep, key=lambda g: (g["start"], g["id"]))


def game_path(season: int, game_id: int) -> Path:
    return OUT_DIR / str(season) / f"{game_id}.json.gz"


def _progress(done: int, total: int, plays: int, start: float, last: str) -> None:
    """One self-updating line: bar, count, percent, elapsed, time left, last game."""
    width = 30
    filled = round(width * done / total)
    elapsed = time.monotonic() - start
    left = elapsed / done * (total - done)
    line = (
        f"\r[{'#' * filled}{'.' * (width - filled)}] {done}/{total} games {done / total:4.0%}"
        f" | {plays:,} plays | {elapsed / 60:4.1f} min elapsed | ~{left / 60:4.1f} min left | {last:<24}"
    )
    print(line, end="", flush=True)


def main(limit: int | None, seasons=SEASONS) -> None:
    client = Client()
    todo = []
    for season in seasons:
        games = p4_games(game_list(client, season))
        missing = [g for g in games if not game_path(season, g["id"]).exists()]
        print(f"{season}: {len(games)} P4 games, {len(games) - len(missing)} already saved, {len(missing)} to go")
        todo += missing
    if limit is not None:
        todo = todo[:limit]

    print(f"\nDownloading {len(todo)} games, one every {PAUSE_SECONDS:.0f}s or more.\n")
    start = time.monotonic()
    done = plays = 0
    try:
        for g in todo:
            body = client.get(f"/v1/video/ncaa/games/{g['id']}/plays")
            plays += len(json.loads(body)["plays"])
            _save(game_path(g["season"], g["id"]), body)
            done += 1
            _progress(done, len(todo), plays, start, f"{g['season']} wk {g['week']} {g['away_team']} @ {g['home_team']}")
    except StopDownload as err:
        print(f"\n\nStopped: {err}. Rerun later; saved games are kept.")
    except KeyboardInterrupt:
        print("\n\nStopped by you. Rerun later; saved games are kept.")
    print()
    minutes = (time.monotonic() - start) / 60
    print(f"\nSaved {done} games in {minutes:.1f} min using {client.requests} requests.")
    print(f"PFF rate-limit headers seen: {'yes' if client.budget_seen else 'no'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="download at most this many games")
    parser.add_argument("--seasons", type=int, nargs="+", default=list(SEASONS), help="seasons to download")
    args = parser.parse_args()
    main(args.limit, tuple(args.seasons))

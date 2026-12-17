"""The Part 1 data sets for experiments on P4 data.

- train: every P4 offense's 2024 plays (PFF-rule labels).
- season: every 2025 play by a P4 offense or a BYU opponent, indexed by
  play_id. Pass this to predict_proba: the offense node and the game-so-far
  inputs count each offense's earlier plays in it.
- pick: the P4 offenses' plays in `season`, BYU's games left out (PFF-rule
  labels). Model choices are made here.
- val: BYU's 2025 games with the staff's labels, indexed by play_id. Reported,
  but too small (898 plays) to choose between close models.

Part 2 (defensive calls):
- part2_train: plays with a charted call from PART2_SEASONS (2022-2024), every
  game with a P4 team. Three seasons of call effects carry over to 2025 better
  than one (experiments/part2_seasons.py).
- part2_check: 2025 plays with a call, BYU's games left out, for grading
  recommendations with independently fit outcome models.

2026 is the test season and isn't loaded here.
"""

from dataclasses import dataclass

import pandas as pd

from playcall.data.clean import LABEL, load_plays
from playcall.data.pff import load_pff_plays, with_staff_labels
from playcall.data.pff_download import P4_TEAMS
from playcall.evaluate import compare, score

PART2_SEASONS = (2022, 2023, 2024)
PICK_NAME = "P4 2025, BYU games left out (PFF-rule labels)"
VAL_NAME = "BYU 2025 (staff labels)"


@dataclass(frozen=True)
class Splits:
    pff: pd.DataFrame  # every PFF play, every offense, 2022-2026
    byu: pd.DataFrame  # BYU's games: PFF API inputs, staff labels
    train: pd.DataFrame
    season: pd.DataFrame
    pick: pd.DataFrame
    val: pd.DataFrame

    @property
    def part2_train(self) -> pd.DataFrame:
        return self.pff[self.pff["season"].isin(PART2_SEASONS) & self.pff["call"].notna()]

    @property
    def part2_check(self) -> pd.DataFrame:
        pff = self.pff
        return pff[(pff["season"] == 2025) & pff["call"].notna() & ~pff["game_id"].isin(self.byu["game_id"])]

    def pick_loss(self, probs: pd.DataFrame) -> float:
        """7-type log loss on the pick set. `probs` covers `season` (or at least `pick`)."""
        return score(self.pick[LABEL], probs.loc[self.pick.index])["log_loss"]

    def report(self, models: dict[str, pd.DataFrame]) -> None:
        """Print the comparison table on the pick set and on BYU 2025."""
        for name, plays in [(PICK_NAME, self.pick), (VAL_NAME, self.val)]:
            print(f"Scored on {name}:")
            print(compare({m: score(plays[LABEL], p.loc[plays.index]) for m, p in models.items()}).to_string(), "\n")


def load_splits() -> Splits:
    pff = load_pff_plays(offenses=None)
    byu = with_staff_labels(pff, load_plays())
    train = pff[pff["offense"].isin(P4_TEAMS) & (pff["season"] == 2024)]
    opponents = set(byu.loc[byu["season"] == 2025, "offense"])
    season = pff[(pff["season"] == 2025) & pff["offense"].isin(P4_TEAMS | opponents)].set_index("play_id", drop=False)
    pick = season[season["offense"].isin(P4_TEAMS) & ~season["game_id"].isin(byu["game_id"])]
    val = byu[byu["season"] == 2025].set_index("play_id", drop=False)
    return Splits(pff=pff, byu=byu, train=train, season=season, pick=pick, val=val)

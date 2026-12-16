"""Loading and cleaning plays.

- hub.py: read the raw Hub Pro CSV exports (BYU games).
- clean.py: one row per real scrimmage play with clean column names; the
  7-type play label (LABEL, PLAY_TYPES); success rate.
- pff_download.py: fetch PFF API play-by-play for every P4 game.
- pff.py: the same clean table from the PFF API, for every offense.
- splits.py: the train / season / pick / val sets most experiments use.
"""

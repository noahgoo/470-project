<img src="assets/icon.svg" width="64" height="64" alt="">

# 470-project

Predict an opponent's play type before the snap, then suggest a defensive call. Built on BYU defense play-by-play data from Hub Pro.

See [docs/project-guide.md](docs/project-guide.md) for the plan.

## Setup

```sh
uv sync
```

Put the Hub Pro CSV exports in `data/raw/`. They're gitignored and never committed.

```sh
uv run python -c "from playcall.data.hub import load_raw; print(load_raw().shape)"
```

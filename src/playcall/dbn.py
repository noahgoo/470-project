"""Part 1: Dynamic Bayes net (DBN) over the plays of a game.

Each play is one time slice. Every slice is the Bayes net from bayes_net.py,
plus a hidden MODE node for the offense's current play-calling tendency
(e.g. run-heavy vs. pass-heavy) that carries over from play to play:

    Mode(t-1) ─────────► Mode(t) ─────────► Mode(t+1)       hidden
        │                   │                   │
        ▼                   ▼                   ▼
    Type(t-1)            Type(t)            Type(t+1)        observed after each snap
     ▲   │                ▲   │              ▲   │
 down,dist children   down,dist children  down,dist children

Tables:
- start[m]        P(Mode at a game's first play = m)
- trans[m, m']    P(Mode(t) = m' | Mode(t-1) = m)
- trans_game[m, m'] (carry_over=True only) P(Mode at the first play of a game = m'
                  | Mode at the last play of the offense's previous game = m)
- type[m, c, t]   P(Type = t | Mode = m, play type's parents = c), where c is
                  one combination of the child net's play-type parents (down,
                  distance bucket, and any others it has)
- children: P(backset | type), etc. Same as the Bayes net. They don't depend
  on Mode, so they're learned by counting, exactly as before.

Learning (EM, a.k.a. Baum-Welch), since Mode is never observed:
- E step: forward-backward over each 2024 game gives, for every play, the
  probability of each mode (and of each mode pair for consecutive plays).
- M step: re-count start, trans and type using those probabilities as
  fractional counts, plus add-1 smoothing.
- Repeat until the training likelihood stops improving. EM can get stuck, so
  it runs from several random starts and keeps the best.

Prediction (filtering) for each 2025 game, play by play:
1. belief[m] = P(Mode now | the play types already seen this game).
2. P(type | everything) ∝ (sum over m of belief[m] * type[m, d, k, type]) * children.
3. After the snap the real play type is known: update the belief with Bayes'
   rule, then push it through trans for the next play.
Only plays already run in that game are used, so nothing leaks.

Starting belief (carry_over=True): each offense's season is one long sequence,
its games in date order. Between games the mode moves through trans_game
instead of trans, so a game's starting belief is the belief at the end of the
offense's previous game, pushed through trans_game. EM learns trans_game just
like trans, so the data decide how much carries over. The first game of a
season starts from `start`. Only earlier games feed the belief, so nothing leaks.

With 1 mode the DBN is exactly the Bayes net (checked in __main__).

Run `uv run python -m playcall.dbn` to compare on 2025.
"""

import numpy as np
import pandas as pd

from playcall.bayes_net import STRUCTURES, BayesNet, normalize_log
from playcall.clean import LABEL, PLAY_TYPES, load_plays, split
from playcall.evaluate import compare, score

N_TYPES = len(PLAY_TYPES)

# The Bayes net that supplies the children (formation, backset, clock).
CHILD_NET = STRUCTURES["+ formation, edge backset -> formation"]


def _sequences(plays: pd.DataFrame, carry_over: bool = False) -> tuple[list[np.ndarray], np.ndarray]:
    """Row positions of each sequence's plays, in the order they were run.

    carry_over=False: one sequence per (game, offense). In PFF API data both
    teams' offenses share a game_id.
    carry_over=True: one sequence per (season, offense), its games in date order.

    Also returns new_game[row]: True on the first play of a game that isn't the
    first game of its sequence (where trans_game is used instead of trans).
    """
    df = plays.reset_index(drop=True)
    if carry_over:
        order = df.sort_values(["season", "offense", "game_date", "game_id", "sort_order"])
        groups = order.groupby(["season", "offense"], sort=False)
    else:
        order = df.sort_values(["game_id", "offense", "sort_order"])
        groups = order.groupby(["game_id", "offense"], sort=False)
    seqs = [g.index.to_numpy() for _, g in groups]
    new_game = np.zeros(len(df), dtype=bool)
    if carry_over:
        game = df["game_id"].to_numpy()
        for seq in seqs:
            new_game[seq[1:]] = game[seq[1:]] != game[seq[:-1]]
    return seqs, new_game


def _pad(games: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack the games into one (games x longest game) grid of row positions, so
    EM can step through every game at once. Returns the grid (-1 = padding) and a mask."""
    idx = np.full((len(games), max(len(g) for g in games)), -1)
    for i, g in enumerate(games):
        idx[i, : len(g)] = g
    return idx, idx >= 0


class DBN:
    def __init__(
        self,
        n_modes: int = 2,
        alpha: float = 1.0,
        n_restarts: int = 10,
        max_iter: int = 200,
        tol: float = 1e-4,
        seed: int = 0,
        child_net: dict | None = None,
        carry_over: bool = False,
    ):
        self.n_modes = n_modes
        # Smoothing for the start, trans and type tables. Heavier smoothing
        # (e.g. the child net's 3) washes the modes out into one.
        self.alpha = alpha
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.child_net = child_net or CHILD_NET
        # Carry the belief from an offense's earlier games into its next game.
        self.carry_over = carry_over

    # ---- inputs ---------------------------------------------------------

    def _combos(self, rows: pd.DataFrame) -> np.ndarray:
        """Each play's combination of play-type parent values, as one number."""
        code = np.zeros(len(rows), dtype=int)
        for parent in self.net.type_parents:
            values = self.net._values(parent)
            code = code * len(values) + rows[parent].map(values.index).to_numpy()
        return code

    def _n_combos(self) -> int:
        return int(np.prod([len(self.net._values(p)) for p in self.net.type_parents]))

    def _type_given_mode(self, combo: np.ndarray) -> np.ndarray:
        """P(type | mode, parents) for each play: shape (plays, modes, types)."""
        return self.type_table[:, combo, :].transpose(1, 0, 2)

    # ---- learning (EM) --------------------------------------------------

    def _step_trans(self, new_game: np.ndarray) -> np.ndarray:
        """The transition matrix into each step: trans_game at a new game, else trans."""
        return np.where(new_game[..., None, None], self.trans_game, self.trans)

    def _forward_backward(self, emit: np.ndarray, mask: np.ndarray, new_game: np.ndarray):
        """Forward-backward over every sequence at once.

        emit[g, t, m] = P(observed type of sequence g's play t | mode m); mask marks
        real plays (sequences are padded to the same length); new_game marks
        steps that start a new game. Returns gamma[g, t, m] = P(mode m at play t
        | the whole sequence), the expected mode-to-mode transition counts within
        games and between games, and the total log-likelihood.
        """
        step_trans = self._step_trans(new_game)  # (sequences, steps, k, k)
        n_games, n_steps, k = emit.shape
        fwd = np.empty((n_games, n_steps, k))
        scale = np.ones((n_games, n_steps))  # padding keeps scale 1, adding 0 to the log-likelihood
        f = self.start * emit[:, 0]
        scale[:, 0] = f.sum(axis=1)
        fwd[:, 0] = f / scale[:, 0, None]
        for t in range(1, n_steps):
            on = mask[:, t]
            f = np.einsum("gi,gij->gj", fwd[:, t - 1], step_trans[:, t]) * emit[:, t]
            scale[on, t] = f[on].sum(axis=1)
            fwd[:, t] = np.where(on[:, None], f / scale[:, t, None], fwd[:, t - 1])

        bwd = np.ones((n_games, n_steps, k))
        for t in range(n_steps - 2, -1, -1):
            b = np.einsum("gij,gj->gi", step_trans[:, t + 1], emit[:, t + 1] * bwd[:, t + 1]) / scale[:, t + 1, None]
            bwd[:, t] = np.where(mask[:, t + 1, None], b, 1.0)

        gamma = fwd * bwd
        gamma /= gamma.sum(axis=-1, keepdims=True)
        pair = (
            fwd[:, :-1, :, None] * step_trans[:, 1:]
            * (emit[:, 1:] * bwd[:, 1:])[:, :, None, :] / scale[:, 1:, None, None]
        )
        pair /= pair.sum(axis=(2, 3), keepdims=True)
        within = (mask[:, 1:] & ~new_game[:, 1:])[..., None, None]
        between = (mask[:, 1:] & new_game[:, 1:])[..., None, None]
        xi = (pair * within).sum(axis=(0, 1))
        xi_game = (pair * between).sum(axis=(0, 1))
        return gamma, xi, xi_game, np.log(scale).sum()

    def _em(self, seqs, new_game_rows, combo, types, rng) -> float:
        k, a, n_combos = self.n_modes, self.alpha, self._n_combos()
        # Start each mode as the plain P(type | parents) table, randomly tilted so the modes differ.
        base = np.full((n_combos, N_TYPES), a)
        np.add.at(base, (combo, types), 1)
        base /= base.sum(axis=-1, keepdims=True)
        tilt = rng.dirichlet(np.ones(N_TYPES), size=k)[:, None, :]
        self.type_table = base[None] * tilt
        self.type_table /= self.type_table.sum(axis=-1, keepdims=True)
        self.start = np.full(k, 1 / k)
        self.trans = np.full((k, k), 0.1 / max(k - 1, 1)) + np.eye(k) * (0.9 - 0.1 / max(k - 1, 1))
        self.trans /= self.trans.sum(axis=1, keepdims=True)
        self.trans_game = np.full((k, k), 0.5 / max(k - 1, 1)) + np.eye(k) * (0.5 - 0.5 / max(k - 1, 1))
        self.trans_game /= self.trans_game.sum(axis=1, keepdims=True)

        idx, mask = _pad(seqs)
        new_game = new_game_rows[idx] & mask
        plays = idx[mask]  # row positions, in the same order as gamma[mask]
        prev = -np.inf
        for _ in range(self.max_iter):
            emit_all = self._type_given_mode(combo)[np.arange(len(types)), :, types]
            emit = np.where(mask[..., None], emit_all[idx], 1.0)
            gamma, xi, xi_game, total = self._forward_backward(emit, mask, new_game)
            start_counts = a + gamma[:, 0].sum(axis=0)
            trans_counts = a + xi
            type_counts = np.full((k, n_combos, N_TYPES), a)
            weights = gamma[mask]
            for m in range(k):
                np.add.at(type_counts[m], (combo[plays], types[plays]), weights[:, m])
            self.start = start_counts / start_counts.sum()
            self.trans = trans_counts / trans_counts.sum(axis=1, keepdims=True)
            if self.carry_over:
                self.trans_game = (a + xi_game) / (a + xi_game).sum(axis=1, keepdims=True)
            self.type_table = type_counts / type_counts.sum(axis=-1, keepdims=True)
            if total - prev < self.tol:
                break
            prev = total
        return total

    def fit(self, train: pd.DataFrame) -> "DBN":
        self.net = BayesNet(**self.child_net).fit(train)
        rows = self.net.rows(train).reset_index(drop=True)
        combo = self._combos(rows)
        types = train[LABEL].map(PLAY_TYPES.index).to_numpy()
        seqs, new_game = _sequences(train, self.carry_over)

        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_restarts if self.n_modes > 1 else 1):
            ll = self._em(seqs, new_game, combo, types, rng)
            if best is None or ll > best[0]:
                best = (ll, self.start.copy(), self.trans.copy(), self.trans_game.copy(), self.type_table.copy())
        self.train_log_likelihood, self.start, self.trans, self.trans_game, self.type_table = best

        # Name modes by how often they pass: mode 0 = most run-heavy.
        pass_cols = [PLAY_TYPES.index(t) for t in ("dropback", "play_action", "screen")]
        pass_share = self.type_table[..., pass_cols].sum(axis=-1).mean(axis=1)
        order = np.argsort(pass_share)
        self.start, self.trans = self.start[order], self.trans[np.ix_(order, order)]
        self.trans_game = self.trans_game[np.ix_(order, order)]
        self.type_table = self.type_table[order]
        self.mode_pass_share = pass_share[order]
        return self

    # ---- prediction (filtering) -----------------------------------------

    def predict_proba(self, plays: pd.DataFrame) -> pd.DataFrame:
        """Filter forward through each sequence. With carry_over, pass every play
        of the offense's season so far (not just the games being scored): the
        earlier games build the starting belief."""
        rows = self.net.rows(plays).reset_index(drop=True)
        child = self.net.child_log_likelihood(rows)
        type_given_mode = self._type_given_mode(self._combos(rows))
        actual = plays[LABEL].map(PLAY_TYPES.index).to_numpy()

        log_score = np.zeros((len(rows), N_TYPES))
        seqs, new_game = _sequences(plays, self.carry_over)
        for seq in seqs:
            belief = self.start
            for j, i in enumerate(seq):
                if j > 0:  # step forward in time: to the next play, or into the next game
                    belief = post @ (self.trans_game if new_game[i] else self.trans)
                prior = belief @ type_given_mode[i]           # P(type | plays so far, parents)
                log_score[i] = np.log(prior) + child[i]
                # After the snap: Bayes' rule on the real play type.
                post = belief * type_given_mode[i][:, actual[i]]
                post = post / post.sum()
        return pd.DataFrame(normalize_log(log_score), index=plays.index, columns=PLAY_TYPES)


if __name__ == "__main__":
    parts = split(load_plays())
    train, val = parts["train"], parts["val"]

    SEEDS = range(5)  # EM depends on its random start, so DBN scores are averaged over 5 seeds.

    net = BayesNet(**CHILD_NET).fit(train)
    check = DBN(n_modes=1, alpha=CHILD_NET.get("alpha", 1.0)).fit(train)
    same = np.allclose(check.predict_proba(val).to_numpy(), net.predict_proba(val).to_numpy())
    print(f"Check: a 1-mode DBN with the same smoothing matches the Bayes net exactly: {same}\n")

    results = {"Bayes net (formation edge)": score(val[LABEL], net.predict_proba(val))}
    one = DBN(n_modes=1).fit(train)
    results["DBN, 1 mode (= Bayes net, smoothing 1)"] = score(val[LABEL], one.predict_proba(val))
    dbns = {}
    for k in (2, 3):
        dbns[k] = [DBN(n_modes=k, seed=s).fit(train) for s in SEEDS]
        runs = [score(val[LABEL], m.predict_proba(val)) for m in dbns[k]]
        results[f"DBN, {k} modes (avg of {len(runs)} seeds)"] = {key: np.mean([r[key] for r in runs]) for key in runs[0]}

    print(f"Trained on {len(train)} plays (2024), scored on {len(val)} plays (2025).\n")
    print(compare(results).to_string())

    for k, models in dbns.items():
        m = models[0]
        print(f"\n{k} modes (seed 0): share of passes in each mode {np.round(m.mode_pass_share, 2).tolist()}")
        print(f"  P(stay in the same mode next play) {np.round(np.diag(m.trans), 2).tolist()}")

    # Does tracking the game help more once the belief has had time to settle?
    order = val.sort_values(["game_id", "sort_order"])
    nth = order.groupby("game_id").cumcount().reindex(val.index)
    when = pd.cut(nth, [-1, 9, 24, 44, 999], labels=["plays 1-10", "11-25", "26-45", "46+"])
    actual = val[LABEL].map(PLAY_TYPES.index).to_numpy()

    def penalty(probs: pd.DataFrame) -> np.ndarray:
        return -np.log(np.clip(probs.to_numpy()[np.arange(len(actual)), actual], 1e-15, 1))

    by_time = pd.DataFrame(
        {
            "plays": 1,
            "1 mode": penalty(one.predict_proba(val)),
            "2 modes": np.mean([penalty(m.predict_proba(val)) for m in dbns[2]], axis=0),
        },
        index=val.index,
    ).groupby(when, observed=True).agg({"plays": "sum", "1 mode": "mean", "2 modes": "mean"})
    print("\nLog loss by how far into the game (7 types, lower is better):")
    print(by_time.round(3).to_string())

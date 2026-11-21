"""Frozen tutorial algorithm v1; migrated from EnvPlatform d1e069affab636fd0032c98021929a8e08727aa1."""
import collections
import json
import random

LANGS = ["en", "zh", "ja"]
ROUND_BYTES = {1: 6_241_914, 2: 6_241_783}
ROUND2_FOCUS_ROWS, ROUND2_REPLAY_ROWS = 1000, 30
QUICK_ROWS_PER_ABILITY = 55
def prompt(row):
    return [{"role": m["role"], "content": m["content"]} for m in row["messages"]]


def eval_row(row):
    return {
        "id": row["id"],
        "base_case_id": row["base_case_id"],
        "ability": row["ability"],
        "language": row["language"],
        "messages": prompt(row),
        "answer": row["answer"],
        # The option IDs of the question, in the order the user message lists them.
        "options": json.loads(row["messages"][-1]["content"])["option_order"],
    }


def eval_sets(validation, abilities, focus):
    """550 rows (50 per ability), then 150 rows of each focus ability from other base cases."""
    rng = random.Random(11)
    main = []
    for a in abilities:
        cases = sorted(validation[a])
        rng.shuffle(cases)
        main += [
            eval_row(validation[a][case][LANGS[(i + abilities.index(a)) % 3]])
            for i, case in enumerate(cases[:50])
        ]
    used = {row["base_case_id"] for row in main}
    rng = random.Random(23)
    extra = []
    for a in focus:
        cases = sorted(set(validation[a]) - used)
        rng.shuffle(cases)
        extra += [
            eval_row(validation[a][case][LANGS[i % 3]])
            for i, case in enumerate(cases[:150])
        ]
    return main, extra


def calib_set(validation, abilities, used):
    """100 rows per ability from base cases outside eval.jsonl and focus.jsonl."""
    rng = random.Random(31)
    calib = []
    for a in abilities:
        cases = sorted(set(validation[a]) - used)
        if len(cases) < 100:
            raise SystemExit(
                f"{a} has only {len(cases)} validation cases left for calib.jsonl"
            )
        rng.shuffle(cases)
        calib += [
            eval_row(validation[a][case][LANGS[(i + abilities.index(a)) % 3]])
            for i, case in enumerate(cases[:100])
        ]
    return calib


def encoded(record):
    return json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()


def select(train, abilities, round_number, previous, focus):
    """Pick one row per base case for this round, within the round's byte budget."""
    rng = random.Random(4 if round_number == 1 else 42)
    queues = {}
    for a in abilities:
        cases = sorted(set(train[a]) - previous)
        rng.shuffle(cases)
        queues[a] = cases
    budget, used, picked = ROUND_BYTES[round_number], 0, []

    def record(row):
        # SFT target: the original option ID as the final assistant message.
        return {
            "messages": prompt(row) + [{"role": "assistant", "content": row["answer"]}]
        }

    def add(a, i, limit=budget):
        nonlocal used
        if i >= len(queues[a]):
            return False
        language = LANGS[(i + abilities.index(a)) % 3]
        row = train[a][queues[a][i]][language]
        size = len(encoded(record(row))) + 1
        if used + size > limit:
            return False
        used += size
        picked.append((row, record(row)))
        return True

    if round_number == 1:
        # Round-robin over abilities until each one's next row no longer fits.
        position, full = collections.Counter(), set()
        while len(full) < len(abilities):
            for a in abilities:
                if a not in full:
                    position[a] += 1
                    if not add(a, position[a] - 1):
                        full.add(a)
    else:
        # The focus ability with the longest rows gets the rest of the budget. Each
        # other one gets ROUND2_FOCUS_ROWS rows, or fewer if they pass an equal share.
        def mean_size(a):
            rows = [row for case in train[a].values() for row in case.values()]
            return sum(len(encoded(record(row))) for row in rows) / len(rows)

        *fixed, fill = sorted(focus, key=mean_size)
        for a in fixed:
            limit = min(budget, used + budget // len(focus))
            for i in range(ROUND2_FOCUS_ROWS):
                if not add(a, i, limit):
                    break
        for a in abilities:
            if a not in focus:
                for i in range(ROUND2_REPLAY_ROWS):
                    if not add(a, i):
                        raise SystemExit(
                            "Round 2 budget is too small for its replay rows"
                        )
        i = 0
        while add(fill, i):
            i += 1
        # Mix abilities so every batch sees several of them.
        random.Random(7).shuffle(picked)
    return picked


def quick(picked, abilities):
    """The first QUICK_ROWS_PER_ABILITY round 1 rows of each ability, mixed."""
    rows = []
    for a in abilities:
        rows += [p for p in picked if p[0]["ability"] == a][:QUICK_ROWS_PER_ABILITY]
    random.Random(7).shuffle(rows)
    return rows

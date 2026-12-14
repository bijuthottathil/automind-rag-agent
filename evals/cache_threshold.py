"""Calibrate SEMANTIC_CACHE_THRESHOLD: how similar must two questions be to share an answer?

Wrong hits: every pair of golden questions with different expected answers that passes the
cache's entity check (same models, stock numbers and numbers) is a pair the cache must NOT
match. The threshold has to sit above the most similar such pair.
Right hits: hand-written paraphrases below must match, or the semantic cache saves nothing.

    python evals/cache_threshold.py            # prints both, and the safe range
"""
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from automind.cache import entities, normalize  # noqa: E402
from automind.retrieval.embed import embed_texts  # noqa: E402

# Same meaning, different wording: these should be cache hits.
PARAPHRASES = [
    ("What is the towing capacity of the Toyota RAV4?", "How much can the Toyota RAV4 tow?"),
    ("How often should the Toyota RAV4 get an oil change?",
     "How often does the Toyota RAV4 need an oil change?"),
    ("Does the dealership warranty cover transmission repairs?",
     "Are transmission repairs covered by the dealership warranty?"),
    ("What is the towing capacity of the Toyota RAV4?",
     "what's the towing capacity of the toyota rav4"),
    ("Which SUVs under $30,000 have AWD?", "Which AWD SUVs are under $30,000?"),
    ("What are the most common complaints about the Honda CR-V?",
     "What do owners complain about most on the Honda CR-V?"),
    ("What fees are added to the price of a car?", "Which fees get added to a car's price?"),
    ("Can I return a car after buying it?", "Can I return a vehicle after I buy it?"),
]

# Opposite meaning, near-identical embedding: these must NOT be hits (polarity check).
ADVERSARIAL = [
    ("Which SUVs have AWD?", "Which SUVs don't have AWD?"),
    ("Which vehicles are certified?", "Which vehicles are not certified?"),
    ("Does the warranty cover transmission repairs?",
     "Does the warranty exclude transmission repairs?"),
    ("Is the Honda CR-V reliable?", "Is the Honda CR-V unreliable?"),
    ("Which cars come with unlimited mileage coverage?",
     "Which cars come with limited mileage coverage?"),
    ("What is the cheapest SUV?", "What is the most expensive SUV?"),
    ("Which cars have a clean title?", "Which cars have a rebuilt title?"),
    ("Which sedans are available?", "Which sedans are sold?"),
]


def sim(a, b) -> float:
    return float(a @ b)   # embeddings are normalised


def main() -> int:
    golden = [json.loads(x) for x in (HERE / "golden.jsonl").read_text().splitlines() if x]
    qs = [g for g in golden if g.get("question")]
    vecs = embed_texts([normalize(g["question"]) for g in qs])
    ents = [entities(g["question"]) for g in qs]

    negatives = []
    for i, j in itertools.combinations(range(len(qs)), 2):
        if ents[i] != ents[j]:
            continue                       # the entity check already stops these
        if normalize(qs[i]["expected_answer"]) == normalize(qs[j]["expected_answer"]):
            continue                       # same answer: a hit would be harmless
        negatives.append((sim(vecs[i], vecs[j]), qs[i]["question"], qs[j]["question"]))
    av = embed_texts([normalize(x) for p in ADVERSARIAL for x in p])
    for k, (a, b) in enumerate(ADVERSARIAL):
        if entities(a) == entities(b):
            negatives.append((sim(av[2 * k], av[2 * k + 1]), a, b))
    blocked = [(a, b) for a, b in ADVERSARIAL if entities(a) != entities(b)]
    negatives.sort(reverse=True)

    pv = embed_texts([normalize(x) for p in PARAPHRASES for x in p])
    positives = sorted(((sim(pv[2 * k], pv[2 * k + 1]), a, b,
                         entities(a) == entities(b))
                        for k, (a, b) in enumerate(PARAPHRASES)), reverse=True)

    print(f"{len(qs)} golden questions, {len(negatives)} different-answer pairs that pass the "
          f"entity check\n")
    print(f"Adversarial pairs stopped by the entity/polarity check: {len(blocked)}/"
          f"{len(ADVERSARIAL)}")
    for a, b in blocked:
        print(f"          {a!r} / {b!r}")
    print("\nMost similar pairs that must NOT share an answer (pass the check):")
    for s, a, b in negatives[:8]:
        print(f"  {s:.4f}  {a!r}\n          {b!r}")
    print("\nParaphrases that SHOULD share an answer:")
    for s, a, b, same in positives:
        print(f"  {s:.4f}  {'' if same else '[entity check blocks] '}{a!r}\n          {b!r}")

    worst_negative = negatives[0][0] if negatives else 0.0
    hits = [s for s, *_, same in positives if same]
    print(f"\nHighest wrong-answer similarity: {worst_negative:.4f}")
    for t in (0.93, 0.95, 0.96, 0.97, 0.98):
        caught = sum(s >= t for s in hits)
        wrong = sum(s >= t for s, *_ in negatives)
        print(f"  threshold {t:.2f}: paraphrase hits {caught}/{len(PARAPHRASES)}, "
              f"wrong hits {wrong}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

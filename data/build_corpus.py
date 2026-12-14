"""Build ``corpus.txt`` from original sentence templates authored in this repo.

Run:  python data/build_corpus.py

The corpus is fully synthetic and original (no external text). Each paragraph
follows one of four hand-written story skeletons (village morning, garden,
journey, evening) in a fixed sentence order, with a small cast of characters /
places / objects chosen once per paragraph and reused consistently inside it.
That repetition is deliberate: it gives a tiny character-level model enough
repeated structure (the same words, spelling and sentence transitions seen
thousands of times) to produce visibly structured output after a few hundred
training steps, while the slot choices keep paragraphs varied.

Generation is deterministic (seed 42) and produces ~34 KB of text.
"""

from __future__ import annotations

import random
from pathlib import Path

SEED = 42
TARGET_CHARS = 34_000

NAMES = ["Mira", "Jonas", "Elena", "Tomas"]
PLACES = ["village", "garden", "river", "forest"]
OBJECTS = ["lantern", "notebook", "basket", "old key"]
ANIMALS = ["fox", "owl", "cat", "dog"]
PLANTS = ["roses", "beans", "herbs"]


def _pick(rng: random.Random, items: list[str], exclude: str | None = None) -> str:
    choices = [x for x in items if x != exclude]
    return rng.choice(choices)


def story_paragraph(rng: random.Random) -> str:
    name = rng.choice(NAMES)
    companion = _pick(rng, NAMES, exclude=name)
    place = rng.choice(PLACES)
    obj = rng.choice(OBJECTS)
    animal = rng.choice(ANIMALS)
    sentences = [
        f"One morning in the {place}, {name} opened the door of the small cottage.",
        f"The {place} was quiet, and the sun rose slowly over the hills.",
        f"{name} took the {obj} and walked toward the {place}.",
        f"{companion} was waiting by the gate with a basket of apples.",
        f"A small {animal} followed them along the path to the {place}.",
        f"{name} and {companion} sat by the water and shared warm bread.",
        f"That evening, {name} put the {obj} on the table and smiled.",
        f"And so the {place} was quiet again, and {name} slept well that night.",
    ]
    return " ".join(sentences)


def garden_paragraph(rng: random.Random) -> str:
    name = rng.choice(NAMES)
    plant = rng.choice(PLANTS)
    animal = rng.choice(ANIMALS)
    sentences = [
        f"In the garden behind the cottage, {name} planted {plant} in neat rows.",
        f"Every morning {name} watered the {plant} and pulled the weeds.",
        f"Bees moved slowly over the garden while {name} worked.",
        f"A small {animal} rested in the shade near the gate.",
        "By summer the garden was green and full of light.",
        f"{name} brought a basket of {plant} to the table that evening.",
        f"And the garden taught {name} to wait and to work with care.",
    ]
    return " ".join(sentences)


def journey_paragraph(rng: random.Random) -> str:
    name = rng.choice(NAMES)
    companion = _pick(rng, NAMES, exclude=name)
    place = rng.choice(PLACES)
    obj = rng.choice(OBJECTS)
    sentences = [
        f"After breakfast, {name} packed the {obj} and set out for the {place}.",
        f"The road to the {place} was long and quiet.",
        f"{companion} walked beside {name} all the way to the {place}.",
        f"At the {place}, they traded news for bread and kind words.",
        "The sun was low when they turned for home.",
        f"By evening, {name} was home, and the {obj} sat safe by the door.",
    ]
    return " ".join(sentences)


def evening_paragraph(rng: random.Random) -> str:
    name = rng.choice(NAMES)
    companion = _pick(rng, NAMES, exclude=name)
    sentences = [
        f"In the evening, {name} lit the lantern in the small kitchen.",
        f"{companion} came in with warm bread and sat by the fire.",
        "Outside, the village was quiet and the stars came out one by one.",
        f"{name} opened the notebook and wrote about the day.",
        "A soft rain tapped the roof, and the fire burned low.",
        f"Then {name} said good night, and the cottage slept under the stars.",
    ]
    return " ".join(sentences)


def build_corpus(target_chars: int = TARGET_CHARS, seed: int = SEED) -> str:
    rng = random.Random(seed)
    generators = [story_paragraph] * 4 + [garden_paragraph] * 2 + [journey_paragraph] * 2 + [evening_paragraph] * 2

    # A fixed, memorable opening so generated continuations have a clear anchor.
    opening = (
        "One morning in the village, Mira opened the door of the small cottage. "
        "The village was quiet, and the sun rose slowly over the hills. "
        "Mira took the lantern and walked toward the river. "
        "Jonas was waiting by the gate with a basket of apples."
    )
    text = opening + "\n\n"
    while len(text) < target_chars:
        text += rng.choice(generators)(rng) + "\n\n"
    # Trim at a paragraph boundary.
    text = text.rstrip()
    if "\n\n" in text:
        text = text[: text.rfind("\n\n") + 1]
    return text


def main() -> None:
    corpus = build_corpus()
    out = Path(__file__).with_name("corpus.txt")
    out.write_text(corpus, encoding="utf-8")
    print(f"wrote {out} ({len(corpus)} chars, {len(corpus.split())} words)")


if __name__ == "__main__":
    main()

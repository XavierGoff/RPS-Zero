"""Which people's clips to use: --persons and --prefix, for baseline_lopo.py and
train_final.py. Laptop only, standard library.

The clips are data/raw/<person>/<label>_<n>.npz: the bare-hand ones from people
p01-p05, the glove ones from g01, g02, ... The two kinds are never mixed unless
asked:
    --persons g01,g03   exactly these people (listing both kinds is asking)
    --prefix g          everyone whose ID starts with g
    neither             everyone, if they are all one kind; otherwise stop and ask
"""

import re
from collections import Counter
from pathlib import Path


def add_arguments(ap):
    """Add --persons and --prefix to an argparse parser."""
    ap.add_argument("--persons", metavar="IDS",
                    help="only these people's clips, a comma list, e.g. g01,g03")
    ap.add_argument("--prefix",
                    help="everyone whose ID starts with this: g (the glove clips) or p (bare hand)")


def kind(person):
    """What a person's ID starts with: g01 -> g."""
    return re.match(r"\D*", person).group()


def choose(raw, persons=None, prefix=None):
    """The people whose clips to load, sorted: persons (a comma list), everyone whose ID
    starts with prefix, or, given neither, everyone if they are all one kind. Raises
    ValueError, saying who there is, if no one fits or two kinds would be mixed."""
    there = sorted({path.parent.name for path in Path(raw).glob("*/*.npz")})
    listing = f"(there are: {', '.join(there) or 'nobody'})"
    raw = "/".join(Path(raw).parts[-2:])  # data/raw, for the messages
    if persons and prefix:
        raise ValueError("use --persons or --prefix, not both")
    if persons:
        wanted = sorted({p.strip() for p in persons.split(",") if p.strip()})
        missing = [p for p in wanted if p not in there]
        if missing:
            raise ValueError(f"no clips in {raw} for {', '.join(missing)} {listing}")
        return wanted
    if prefix:
        chosen = [p for p in there if p.startswith(prefix)]
        if not chosen:
            raise ValueError(f"no clips in {raw} from people starting with {prefix!r} {listing}")
        return chosen
    kinds = sorted({kind(p) for p in there})
    if len(kinds) > 1:
        raise ValueError(f"{raw} has clips of more than one kind of people {listing}, which are "
                         f"not mixed unless asked: choose with --prefix "
                         f"{' or --prefix '.join(kinds)}, or list them with --persons")
    if not there:
        raise ValueError(f"no clips in {raw}")
    return there


def table(clips, labels):
    """Lines: how many clips of each label each person has. clips: (person, label) pairs."""
    counts = Counter(clips)
    persons = sorted({person for person, _ in clips})
    w = max(len(label) for label in labels) + 2

    def row(name, numbers):
        return f"  {name:<7}" + "".join(f"{n:>{w}}" for n in numbers) + f"{sum(numbers):>{w}}"

    return ([f"  {'person':<7}" + "".join(f"{label:>{w}}" for label in labels) + f"{'all':>{w}}"]
            + [row(p, [counts[p, label] for label in labels]) for p in persons]
            + [row("all", [sum(counts[p, label] for p in persons) for label in labels])])

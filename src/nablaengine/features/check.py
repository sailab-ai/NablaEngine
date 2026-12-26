"""The features' declarations against the compatibility table (python -m nablaengine.compat --check-specs)."""
import itertools

ANCHOR_REASONS = ("text hooks do not find",)
EXCLUSIVE_BY_DEFINITION = {("activation", "bam")}


def axes():
    """The axis keys: engines, backends, interfaces (compat's, add-ons' interfaces included)."""
    from nablaengine import compat
    return compat.ENGINES + compat.BACKENDS + compat.INTERFACES


def _entry_for(entries, keys, extra_ok=None):
    extra_ok = axes() if extra_ok is None else extra_ok
    out = []
    for e in entries:
        if not e.refused:
            continue
        fs = set(e.features)
        if set(keys) <= fs and all(k in extra_ok for k in fs - set(keys)):
            out.append(e)
    return out


def check_specs():
    """{"requires": [...], "conflicts": [...], "keys": [...], "stale": [...], "ok": [...]} findings (strings)."""
    from nablaengine import compat, features
    entries = list(compat.ENTRIES)
    out = dict(requires=[], conflicts=[], keys=[], stale=[], ok=[])
    sp = features.specs()
    for s in sp:
        if s.key not in compat.FEATURES and not s.key.startswith("base."):
            out["keys"].append(f"{s.key}: not a compat key (compat.FEATURES) and not base.*")
        for r in s.requires:
            hit = _entry_for(entries, (s.key, "!" + r.dep))
            (out["ok"] if hit else out["requires"]).append(
                f"{s.key} requires {r.dep}: " + (f"entry {hit[0].id}" if hit else
                                                  f"no refused entry ({s.key!r}, '!{r.dep}')"))
        for c in s.conflicts:
            hit = _entry_for(entries, (s.key, c.other))
            (out["ok"] if hit else out["conflicts"]).append(
                f"{s.key} conflicts with {c.other} (declared): " + (f"entry {hit[0].id}" if hit else
                                                                     "no refused entry: specs conflict, table allows"))
    excl = {}
    for s in sp:
        for b in s.blocks:
            if b.exclusive:
                excl.setdefault(b.domain, set()).add(s.key)
    for d, keys in excl.items():
        for a, b in itertools.combinations(sorted(keys), 2):
            hit = _entry_for(entries, (a, b))
            if not hit and (a, b) in EXCLUSIVE_BY_DEFINITION:
                out["ok"].append(f"{a} + {b} (derived: exclusive blocks in {d}): exclusive by the keys' definitions")
                continue
            (out["ok"] if hit else out["conflicts"]).append(
                f"{a} + {b} (derived: exclusive blocks in {d}): " + (f"entry {hit[0].id}" if hit else
                                                                       "no refused entry: specs conflict, table allows"))
    for a, b in itertools.combinations(sp, 2):
        for ka, kb, slot, text in features.slot_conflicts([a, b]):
            pair = tuple(sorted((ka, kb)))
            hit = _entry_for(entries, pair)
            if not hit and pair in EXCLUSIVE_BY_DEFINITION:
                out["ok"].append(f"{pair[0]} + {pair[1]} (derived: {text}): exclusive by the keys' definitions")
                continue
            (out["ok"] if hit else out["conflicts"]).append(
                f"{pair[0]} + {pair[1]} (derived: {text}): " + (f"entry {hit[0].id}" if hit else
                                                                 "no refused entry: specs conflict, table allows"))
    for e in entries:
        if e.refused and (e.reason == getattr(compat, "_REFRESH", None) or any(x in e.reason for x in ANCHOR_REASONS)):
            out["stale"].append(f"{e.id} {e.features}: anchor-type refusal (lift candidate when the text sweep renders "
                                "the pair cleanly)")
    return out


def main(strict=False):
    r = check_specs()
    for k in ("keys", "requires", "conflicts"):
        for line in r[k]:
            print(f"{k}: {line}")
    for line in r["ok"]:
        print(f"ok: {line}")
    print(f"stale-refusal candidates (anchor-type reasons, checked against the text sweep): {len(r['stale'])}")
    for line in r["stale"]:
        print(f"  {line}")
    bad = sum(len(r[k]) for k in ("keys", "requires", "conflicts"))
    print(f"compat --check-specs: {bad} finding(s) ({'strict' if strict else 'report mode'})")
    return 1 if (strict and bad) else 0

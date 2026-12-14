# SPDX-License-Identifier: Apache-2.0
"""List the mandatory union for this change. Print only, no device execution."""

import argparse
from pathlib import Path

TABLE = Path(__file__).with_name("CAM_V2_REGRESSION.zh.md")


BASE = {"A01", "A02", "A03", "A04", "A05"}
NCASES = 26


def plan():
    cases = {}
    triggers = {}
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] == "case":
            _, tag, machine, name, fixture, verdict = cells
            if tag in cases or not (name and fixture and verdict):
                raise ValueError(line)
            cases[tag] = (machine, name)
        elif cells[0] == "scope":
            _, key, _, tags, _ = cells
            if key in triggers:
                raise ValueError(line)
            triggers[key] = set(tags.split())
    if (
        len(cases) != NCASES
        or not triggers
        or any(not BASE <= tags <= cases.keys() for tags in triggers.values())
    ):
        raise ValueError("Invalid case count, missing prerequisite or unknown case ID")
    if set.union(*triggers.values()) != cases.keys():
        raise ValueError("Some cases have no trigger")
    return cases, triggers


def main():
    cases, triggers = plan()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", nargs="+", choices=sorted(triggers))
    args = parser.parse_args()
    selected = set.union(*(triggers[key] for key in args.scope))
    for tag in sorted(selected):
        print(tag, *cases[tag])
    print(f"{len(selected)} required groups. Plan only. No acceptance inferred.")


if __name__ == "__main__":
    main()

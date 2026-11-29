"""Rule-based instruction parser: sentence -> ordered list of abstract goals.

The organizers' phrasings name parts by kind, size or position ("the smaller bolt", "the bolt nearer the
tray") and seats by kind ("the hole that matches its size", "its hex pocket", "the tray"). Hidden tasks
"phrase instructions the same way". Each abstract goal carries a part selector, resolved later against
the parts the robot actually sees (`resolve`).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .scene import GoalEst as Goal, PartEst as PartState, KIT, washer_bore

KIND_WORDS = {
    "bolt": "bolt", "bolts": "bolt", "screw": "bolt", "screws": "bolt", "cap screw": "bolt",
    "nut": "nut", "nuts": "nut", "hex nut": "nut",
    "washer": "washer", "washers": "washer", "spacer": "washer", "ring": "washer",
}
GENERIC = ("part", "piece", "fastener", "item", "object", "component", "hardware", "thing")
TRAY_RE = r"\b(tray|bin|box|container|basket|crate|tote|dish|trough)\b"
VERBS = ("put", "place", "insert", "seat", "drop", "move", "set", "slide", "stand", "push", "fit", "slot", "lay",
         "get", "carry", "thread", "cover", "pick", "bring", "transfer", "leave", "tidy", "store", "sit", "rest")
# a clause that tells the robot to keep a part where it is: no goal for that part (it may be a decoy)
NEG_RE = re.compile(r"^(?:and |but |then )?(?:do not|don't|dont|never|ignore|ignoring)\b|"
                    r"\b(?:alone|untouched|where it is|where they are|in place|on the table)\s*$")
# "leave/keep the X ..." keeps X out of the goals unless the clause names a seat ("leave the nut in the tray")
LEAVE_RE = re.compile(r"^(?:and |but |then )?(?:leave|leaving|keep|keeping)\b")
SEAT_WORDS_RE = re.compile(TRAY_RE + r"|\b(hole|bore|pocket|recess|socket|opening|slot)\b|\bon(to)? the (\w+ )?(bolt|screw)\b")
SMALL = ("smaller", "smallest", "shorter", "shortest", "thinner", "thinnest", "little", "small", "short")
LARGE = ("larger", "largest", "bigger", "biggest", "longer", "longest", "thicker", "thickest", "large", "big", "long")
SIZE_RE = re.compile(r"\bm(12|16|20|24|30|33|36)\b")
# part class -> its matching seat
MATCH_SEAT = {
    "bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30",
    "nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36",
    **{pid: washer_bore(pid) for pid, part in KIT.items() if part["kind"] == "washer"},
}


@dataclass
class Selector:
    kind: str = ""                 # bolt / nut / washer
    size: str = ""                 # "m16", ... when named
    extreme: str = ""              # "small" / "large" among parts of this kind
    near: str = ""                 # "tray" / "robot" / "fixture"
    far: str = ""
    every: bool = False            # "both bolts", "each nut", "all the washers"


@dataclass
class AbstractGoal:
    sel: Selector
    seat: str = ""                 # tray / match / bore_m16 ... ; "" when the goal is `on` a part
    seat_size: str = ""            # explicit seat size ("the largest hole", "the m24 hole")
    seat_kind: str = ""            # hole / pocket / tray
    on: Selector | None = None     # washer onto a bolt, or bolt through a washer
    pose: str = ""                 # "standing"


@dataclass
class ParsedInstruction:
    goals: list[AbstractGoal] = field(default_factory=list)
    ordered: bool = False
    text: str = ""


def _norm(text: str) -> str:
    t = text.lower().replace("-", " ").replace("’", "'")
    t = re.sub(r"[^a-z0-9 ,.;]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _selector(phrase: str) -> Selector:
    s = Selector()
    for w, k in sorted(KIND_WORDS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{w}\b", phrase):
            s.kind = k
            break
    m = SIZE_RE.search(phrase)
    if m:
        s.size = "m" + m.group(1)
    m = re.search(r"\b(12|16|20|24|30|33|36) ?(mm|millimetre|millimeter)s?\b", phrase)
    if m and not s.size:
        s.size = "m" + m.group(1)
    if not s.kind and any(re.search(rf"\b{w}s?\b", phrase) for w in GENERIC):
        s.kind = "any"
    words = phrase.split()
    if any(w in words for w in SMALL):
        s.extreme = "small"
    elif any(w in words for w in LARGE):
        s.extreme = "large"
    m = re.search(r"\b(nearer|nearest|closer|closest|next) (to )?the (tray|robot|fixture|base)\b", phrase)
    if m:
        s.near = "robot" if m.group(3) == "base" else m.group(3)
    m = re.search(r"\b(farther|farthest|further|furthest) (from|away from) the (tray|robot|fixture|base)\b", phrase)
    if m:
        s.far = "robot" if m.group(3) == "base" else m.group(3)
    if not (s.extreme or s.near or s.far or s.size or re.search(r"\b(of|from) the two\b", phrase)) and \
            re.search(r"\b(both|each|all|every)\b|\bthe two (bolts|screws|nuts|washers)\b", phrase):
        s.every = True
    return s


# "nearer the tray", "closest to the robot", "farthest from the fixture": cut out before splitting the clause
# at its first preposition ("to", "from" would otherwise end the part phrase)
_REL_RE = re.compile(r"\b((?:nearer|nearest|closer|closest|next) (?:to )?the (?:tray|robot|fixture|base)|"
                     r"(?:farther|farthest|further|furthest) (?:from|away from) the (?:tray|robot|fixture|base))\b")
# seat sizes in millimetres: hole bores and hex pocket widths (fixture_v3)
_MM_HOLE = {"20": "m16", "28": "m24", "35": "m30"}
_MM_HEX = {"41": "m24", "51": "m30", "60": "m36"}


def _clauses(text: str) -> tuple[list[str], bool]:
    from .lang_order import unfront_destination
    t = _norm(unfront_destination(text))
    ordered = bool(re.search(r"\b(then|first|after that|afterwards|next|finally|before|after)\b", t))
    t = re.sub(r"^first,? ", "", t)
    # "insert the smaller bolt, not the larger one, into ...": drop the negated aside
    t = re.sub(r",? (?:but )?not the (?:\w+ )?(?:one|bolt|nut|washer|screw)s?,?", "", t)
    # "after seating the nut in its pocket, insert the bolt ...": the after-part comes first
    t = re.sub(r"^after (\w+ing) ", lambda m: m.group(1)[:-3] + " ", t)
    verbs = "|".join(VERBS)
    parts = re.split(rf",? (?:and then|then|after that|afterwards|finally)\b,?|; |\. |, (?=(?:{verbs}|leaving)\b)", t)
    out: list[str] = []
    for p in parts:
        # "put the bolt in its hole and the nut in its pocket": split on " and " before a new part phrase
        sub = re.split(rf",? (?:and|but) (?=(?:then )?(?:(?:{verbs}) )?the |(?:do not|don't|leave|never)\b)", p)
        out.extend(x.strip(" ,.") for x in sub if x.strip(" ,."))
    return out, ordered


def _target(clause: str, goal: AbstractGoal) -> None:
    if re.search(TRAY_RE, clause):
        goal.seat, goal.seat_kind = "tray", "tray"
        if re.search(r"\b(stand|standing|upright|on its head|head down)\b", clause):
            goal.pose = "standing"
        return
    if re.search(r"\b(hex(agonal)? (pocket|recess|socket|slot|seat)|pocket|recess)\b", clause):
        goal.seat_kind = "pocket"
    elif re.search(r"\b(hole|bore|opening|socket)\b", clause):
        goal.seat_kind = "hole"
    m = re.search(r"\b(smallest|smaller|largest|larger|biggest|bigger|middle|medium|mid ?sized?|central|centre|center) "
                  r"(?:sized? )?(?:round |circular |vertical |hex |hexagonal |hex shaped |six sided )?"
                  r"(hole|bore|pocket|recess|socket|slot|opening)", clause)
    if m:
        word = m.group(1)
        goal.seat_size = "middle" if word.startswith(("medium", "mid", "central", "centre", "center")) else word
        if m.group(2) in ("pocket", "recess", "socket", "slot") and goal.seat_kind != "hole":
            goal.seat_kind = "pocket"
    m = re.search(r"\bm(16|24|30|36) (round |circular |hex(agonal)? )?(hole|bore|pocket|recess)", clause)
    if m:
        goal.seat_size = "m" + m.group(1)
    m = re.search(r"\b(\d\d) ?(mm|millimetre|millimeter)s? (wide |round |circular |hex(agonal)? )?(hole|bore|pocket|recess|socket)", clause)
    if m:
        table = _MM_HEX if goal.seat_kind == "pocket" else _MM_HOLE
        if m.group(1) in table:
            goal.seat_size = table[m.group(1)]
    if goal.seat_kind:
        goal.seat = "match"


def parse(text: str) -> ParsedInstruction:
    text = re.sub(r"\b(holes|bores|pockets|recesses|sockets|openings)\b", lambda m: "recess" if m[0] == "recesses" else m[0][:-1], text, flags=re.I)
    clauses, ordered = _clauses(text)
    out = ParsedInstruction(ordered=ordered, text=text)
    last_kind = ""
    for c in clauses:
        front = re.match(r"^((?:in|into|onto|over|inside) [^,]+),\s*(.+)$", c)
        if front:
            c = front[2] + " " + front[1]
        k = _selector(c).kind
        if NEG_RE.search(c) or (LEAVE_RE.search(c) and not SEAT_WORDS_RE.search(c)):
            last_kind = k or last_kind
            continue  # "leave the larger bolt on the table", "do not move the washer"
        # "<verb> the <part phrase> <prep> <target phrase>"
        rel = _REL_RE.search(c)
        rel_txt = rel.group(1) if rel else ""
        if rel:
            c = (c[:rel.start()] + c[rel.end():]).replace("  ", " ")
        m = re.search(r"\b(into|in|onto|on to|on|over|to|through|inside|around)\b", c)
        part_phrase = c[:m.start()] if m else c
        rest = c[m.start():] if m else ""
        sel = _selector(part_phrase + (" " + rel_txt if rel_txt else ""))
        if not sel.kind and re.search(r"\bones?\b", part_phrase) and last_kind:  # "the smaller one"
            sel.kind = last_kind
        if not sel.kind:  # e.g. "seat it in ..." refers to the previous part
            if out.goals:
                sel = out.goals[-1].sel
            else:
                continue
        last_kind = sel.kind
        goal = AbstractGoal(sel=sel)
        on_m = re.search(r"\b(onto|on to|on|around|over) the (standing )?(\w+ )?(bolt|screw)\b", rest)
        through = re.search(r"\bthrough (the|its) (\w+ )?(washer|spacer)\b|\bthrough it\b", c)
        if sel.kind == "washer" and on_m and not re.search(r"\b(hole|bore)\b", rest):
            goal.on = _selector(rest[on_m.start():])
            goal.seat = ""
        else:
            _target(rest or c, goal)
            if goal.seat == "tray" and sel.kind == "bolt" and re.search(r"^stand\b|\bupright\b", part_phrase):
                goal.pose = "standing"
            if through and sel.kind == "bolt":
                goal.on = Selector(kind="washer")
                if not goal.seat:  # "insert the bolt through it": into the hole under the washer
                    goal.seat, goal.seat_kind = "match", "hole"
        out.goals.append(goal)
    # "put the bolt and the nut in the tray": a part without a target shares the next (or last) target
    for i, g in enumerate(out.goals):
        if g.seat or g.on is not None:
            continue
        donor = next((h for h in out.goals[i + 1:] if h.seat), None) or next(
            (h for h in reversed(out.goals[:i]) if h.seat), None)
        if donor is not None:
            g.seat, g.seat_kind, g.seat_size, g.pose = donor.seat, donor.seat_kind, donor.seat_size, donor.pose
    return out


# ---- resolution against what the robot sees ---------------------------------------------------
def _size_of(p: PartState) -> float:
    if p.kind == "bolt":
        return KIT[p.part_id]["diameter"] * 1000 + KIT[p.part_id]["length"] * 100
    return KIT[p.part_id]["across_flats" if p.kind == "nut" else "outer_diameter"]


CLUTTER = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")


def select(sel: Selector, parts: list[PartState], seats: dict, used: set[str]) -> PartState | None:
    cands = [p for p in parts if p.name not in used and (sel.kind in ("", "any") or p.kind == sel.kind)]
    if sel.size:
        sized = [p for p in cands if f"_{sel.size}" in p.part_id]
        cands = sized
    else:  # small clutter is never what a phrasing means unless it names the size
        main = [p for p in cands if p.part_id not in CLUTTER]
        cands = main or cands
    if not cands:
        return None
    if sel.near or sel.far:
        ref = sel.near or sel.far
        if ref == "tray" and "tray" in seats:
            c = seats["tray"].xy
        elif ref == "fixture" and seats:
            xs = [s.xy for s in seats.values()]
            c = sum(xs) / len(xs)
        else:
            c = (0.0, 0.0)
        key = lambda p: math.hypot(p.pos[0] - c[0], p.pos[1] - c[1])  # noqa: E731
        return min(cands, key=key) if sel.near else max(cands, key=key)
    if sel.extreme == "small":
        return min(cands, key=_size_of)
    if sel.extreme == "large":
        return max(cands, key=_size_of)
    return cands[0]


def _seat_for(g: AbstractGoal, part: PartState, seats: dict) -> str:
    if g.seat == "tray":
        return "tray"
    if g.seat_size.startswith("m"):
        kind = "hex" if g.seat_kind == "pocket" else "bore"
        sid = f"{kind}_{g.seat_size}"
        if sid in seats:
            return sid
    if g.seat_size in ("smallest", "smaller", "largest", "larger", "biggest", "bigger", "middle"):
        kind = "hex_pocket" if g.seat_kind == "pocket" else "hole_vertical"
        ss = sorted((s for s in seats.values() if s.kind == kind), key=lambda s: s.diameter or s.across_flats)
        if ss:
            return (ss[0] if g.seat_size in ("smallest", "smaller") else ss[1] if g.seat_size == "middle" else ss[-1]).seat_id
    return MATCH_SEAT.get(part.part_id, "")


def resolve(parsed: ParsedInstruction, parts: list[PartState], seats: dict) -> list[Goal]:
    """Abstract goals -> concrete Goals over the seen parts (by part name)."""
    used: set[str] = set()
    out: list[Goal] = []
    names: dict[int, str] = {}
    expanded: list[AbstractGoal] = []
    for g in parsed.goals:
        if g.sel.every and g.sel.kind:
            n = len([p for p in parts if p.kind == g.sel.kind and (g.sel.size or p.part_id not in CLUTTER)])
            expanded.extend(AbstractGoal(sel=Selector(kind=g.sel.kind, size=g.sel.size), seat=g.seat,
                                         seat_size=g.seat_size, seat_kind=g.seat_kind, on=g.on, pose=g.pose)
                            for _ in range(max(1, n)))
        else:
            expanded.append(g)
    parsed = ParsedInstruction(goals=expanded, ordered=parsed.ordered, text=parsed.text)
    for i, g in enumerate(parsed.goals):
        p = select(g.sel, parts, seats, used)
        if p is None:
            continue
        used.add(p.name)
        names[i] = p.name
        if g.on is not None and not g.seat:  # washer onto a bolt
            base = select(g.on, parts, seats, used)
            if base is None:
                continue
            out.append(Goal(p.name, "", base.name, ""))
            continue
        seat = _seat_for(g, p, seats)
        on = ""
        if g.on is not None:  # bolt through a washer placed earlier: into the hole the washer covers
            prev = [names[j] for j in names if j != i and parsed.goals[j].sel.kind == "washer"]
            support = select(g.on, parts, seats, set())
            on = prev[-1] if prev else (support.name if support is not None else "")
            under = next((x.seat for x in out if x.part == on and x.seat), "")
            if under and not g.seat_size:
                seat = under
        out.append(Goal(p.name, seat, on, g.pose))
    return out

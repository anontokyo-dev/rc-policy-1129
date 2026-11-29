"""Language-grounded goal ordering for Reality Check instructions.

Pure Python + numpy (the optional neural tagger in `lang_order_net.py` needs torch + safetensors, both in
the judged image). No rc_engine import, no network.

    orderer = LangOrderer()                         # loads lang_order.safetensors if it can find it
    goals = orderer.order_goals(instruction, scene) # scene.goals (from the goal images) in execution order
    goals = orderer.goals_from_text(instruction, scene)  # goals grounded from the words + 3D parts alone
    orderer.parse(instruction).events               # the placement events, execution order

Why: from the current and goal images two independent seated parts carry no temporal arrow, and an
ordered hidden task counts only placements made in order. The instruction's order is valid for every
task (an unordered task accepts any order), so the policy follows it, subject to physical stacking (the
base of an `on` goal first).

The parser finds one *event* per moved part (a part noun phrase that is not inside a destination or a
relation phrase), reads each event's destination (tray, a hole, a hex pocket, over a hole, through a
washer, onto a standing bolt, standing in the tray) and collects temporal markers around it:
 * subordinators: "before X" (X later), "after / once / when / until / having X" (X earlier); a negated
   main clause flips before/after ("do not insert the bolt before the nut");
 * adverbs on their own clause: first / to begin / starting with (earliest), then / next / afterwards /
   second / followed by (after the previous clause), last / finally (latest), "before that" / "but first"
   / "beforehand" (before the previous clause), "already";
 * plural groups ("both bolts ... the larger one first", "from smallest to largest").
The execution order is the permutation that violates the least constraint weight, ties broken by the
written order. Each event's part phrase (kind, comparative / superlative size, nearest-to tray / robot,
pose, M-designation, "the other") is grounded against the scene's 3D parts and KIT dimensions.
"""
from __future__ import annotations

import itertools
import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .scene import CLUTTER_PARTS, INTENDED, KIT, GoalEst, SceneEst, fits_bolt_washer, fits_seat, seats_for, washer_bore

# ====================================================================== tokens
_SUBS = (("’", "'"), ("‘", "'"), ("×", "x"), ("–", " , "), ("—", " , "), ("`", "'"),
         ("“", " "), ("”", " "), ('"', " "))
_TOKEN = re.compile(r"m\d+(?:x\d+)?|\d+(?:\.\d+)?mm|\d+(?:\.\d+)?|[a-z]+|'s|[,;.:!?()]")


def unfront_destination(text: str) -> str:
    """Attach a fronted destination to its placement verb before clause splitting."""
    return re.sub(
        r"(^|[.;]\s*|\bthen\s+)((?:in|into|onto|inside|over)\s+[^,.;!?]+),\s*"
        r"((?:please\s+)?(?:place|put|set|drop|insert|seat|lay|slide|stand)\b[^,.;!?]*?)"
        r"(?=\s+(?:and then|then)\b|[,.;!?]|$)",
        lambda m: f"{m[1]}{m[3].strip()} {m[2]}", text, flags=re.I)


def tokenize(text: str) -> list[str]:
    t = unfront_destination(str(text)).lower()
    for a, b in _SUBS:
        t = t.replace(a, b)
    t = re.sub(r"\bcan't\b", "can not", t)
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"\bcannot\b", "can not", t)
    t = re.sub(r"\b(that|it|this|there|here|what|who|which|where|everything|nothing)'s\b", r"\1 is", t)
    t = re.sub(r"\bi'm\b", "i am", t)
    t = re.sub(r"'re\b", " are", t)
    t = re.sub(r"'ve\b", " have", t)
    t = re.sub(r"'ll\b", " will", t)
    t = re.sub(r"'d\b", " would", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:mm|millimet(?:er|re)s?)\b", r"\1mm", t)
    t = re.sub(r"\bm\s+(\d)", r"m\1", t)
    t = re.sub(r"\b(m\d+)\s*x\s*(\d+)", r"\1x\2", t)
    t = re.sub(r"(?<=[a-z0-9])[-/](?=[a-z])", " ", t)
    return _TOKEN.findall(t)


# ====================================================================== lexicon
KIND_NOUNS = {
    "bolt": "bolt", "bolts": "bolt", "screw": "bolt", "screws": "bolt", "hexbolt": "bolt",
    "nut": "nut", "nuts": "nut", "hexnut": "nut",
    "washer": "washer", "washers": "washer",
    "fastener": "any", "fasteners": "any", "part": "any", "parts": "any", "piece": "any", "pieces": "any",
    "item": "any", "items": "any", "object": "any", "objects": "any", "component": "any", "components": "any",
}
PLURAL_NOUNS = {"bolts", "screws", "nuts", "washers", "fasteners", "parts", "pieces", "items", "objects",
                "components", "ones"}
ONE_NOUNS = {"one", "ones"}
TRAY_N = {"tray", "trays", "bin"}
HOLE_N = {"hole", "holes", "bore", "bores", "opening", "openings", "borehole"}
POCKET_N = {"pocket", "pockets", "recess", "recesses", "socket", "sockets", "cavity", "cavities", "cutout",
            "cutouts", "hexagon", "nest", "well"}
GENERIC_SEAT_N = {"seat", "place", "spot", "home", "position", "slot", "receptacle", "location", "berth"}
SEAT_NOUN_DETS = {"its", "their", "the", "a", "own", "proper", "right", "correct", "matching", "respective",
                  "designated", "assigned", "appropriate", "corresponding", "intended", "usual"}

SMALL = {"smaller": "cmp", "shorter": "cmp", "thinner": "cmp", "tinier": "cmp", "littler": "cmp",
         "narrower": "cmp", "slimmer": "cmp", "skinnier": "cmp", "lighter": "cmp", "lesser": "cmp",
         "slighter": "cmp", "smallest": "sup", "shortest": "sup", "thinnest": "sup", "tiniest": "sup",
         "littlest": "sup", "narrowest": "sup", "slimmest": "sup", "skinniest": "sup", "lightest": "sup",
         "least": "sup", "small": "pos", "short": "pos", "thin": "pos", "tiny": "pos", "little": "pos",
         "narrow": "pos", "slim": "pos", "mini": "pos", "skinny": "pos", "smaller sized": "cmp"}
LARGE = {"larger": "cmp", "bigger": "cmp", "longer": "cmp", "wider": "cmp", "heavier": "cmp", "thicker": "cmp",
         "fatter": "cmp", "taller": "cmp", "greater": "cmp", "chunkier": "cmp", "beefier": "cmp",
         "broader": "cmp", "huger": "cmp", "stouter": "cmp", "bulkier": "cmp", "largest": "sup",
         "biggest": "sup", "longest": "sup", "widest": "sup", "heaviest": "sup", "thickest": "sup",
         "fattest": "sup", "tallest": "sup", "greatest": "sup", "chunkiest": "sup", "beefiest": "sup",
         "broadest": "sup", "hugest": "sup", "bulkiest": "sup", "large": "pos", "big": "pos", "long": "pos",
         "wide": "pos", "heavy": "pos", "thick": "pos", "fat": "pos", "tall": "pos", "huge": "pos",
         "chunky": "pos", "beefy": "pos", "broad": "pos", "giant": "pos", "bulky": "pos", "hefty": "pos"}
MEDIUM = {"medium", "mid", "intermediate", "midsize", "midsized", "moderate", "average", "middle"}
POSE_ADJ = {"standing": "standing", "upright": "standing", "vertical": "standing", "erect": "standing",
            "lying": "lying", "flat": "lying", "horizontal": "lying", "prone": "lying", "toppled": "lying",
            "leaning": "leaning", "tilted": "leaning", "slanted": "leaning", "propped": "leaning",
            "inclined": "leaning", "slanting": "leaning"}
REL_NEAR = {"near": "pos", "nearer": "cmp", "nearest": "sup", "close": "pos", "closer": "cmp",
            "closest": "sup", "next": "pos", "beside": "pos", "adjacent": "pos"}
REL_FAR = {"far": "pos", "farther": "cmp", "farthest": "sup", "further": "cmp", "furthest": "sup",
           "away": "pos", "distant": "pos", "remote": "pos"}
REF_NOUNS = {"tray": "tray", "robot": "robot", "base": "robot", "arm": "robot", "me": "robot", "you": "robot",
             "gripper": "robot", "ur12e": "robot", "pedestal": "robot", "fixture": "fixture", "block": "fixture",
             "jig": "fixture"}
DETS = {"the", "a", "an", "this", "that", "these", "those", "its", "their", "both", "each", "either", "every",
        "all", "two", "three", "four", "2", "3", "4", "other", "another", "remaining", "leftover", "second",
        "last", "lone", "single", "only", "same", "one", "hex", "hexagonal", "hexagon", "metal", "printed",
        "grey", "gray", "plastic", "iso", "loose", "free", "spare", "of", "sized", "size", "more", "less",
        "most", "very", "slightly", "much", "relatively", "comparatively", "rather", "larger", "smaller",
        "your", "our", "my", "first", "big", "little", "currently", "now", "already", "still"}
OTHER_WORDS = {"other", "remaining", "leftover", "another", "second", "last", "rest"}
COUNT_WORDS = {"both": 2, "two": 2, "2": 2, "three": 3, "3": 3, "four": 4, "4": 4, "all": 0, "each": 0}
# Governors that make a following part noun a destination / reference, not the moved part.
PART_DEST_GOV = {"through", "onto", "over", "around", "on", "down", "along", "upon", "atop", "round", "about", "to", "against",
                 "fits", "fit", "fitting", "matches", "match", "suits", "suit", "takes", "accepts", "for",
                 "than", "from", "beside", "near", "nearer", "nearest", "close", "closer", "closest", "beneath",
                 "under", "underneath", "below", "above", "alongside", "behind", "past", "toward", "towards",
                 "inside", "within", "into", "in"}
STACK_ONTO = {"onto", "over", "around", "on", "upon", "atop", "round", "about", "to", "down", "along"}
VERB_STAND = {"stand", "stands", "standing", "upright", "vertically", "vertical", "erect", "head down",
              "headdown"}
NEG = {"not", "never", "no"}
SEAT_VERBS = {"seat", "seating", "seated", "insert", "inserting", "inserted", "slot", "slotting", "slotted", "plug",
              "plugging", "plugged", "fit", "fitting", "fitted", "nest", "nesting", "nested", "mount", "mounting",
              "install", "installing", "installed", "screw", "thread", "threading", "sink", "sinking", "drive"}
AUX_VERBS = {"is", "are", "be", "been", "has", "have", "had", "do", "does", "should", "must", "will", "can",
             "need", "needs", "make", "ensure", "check", "wait", "go", "goes", "going", "done", "get", "lies", "lie",
             "lying", "stands", "seats", "belongs", "belong", "fits", "matches", "match", "come", "comes", "follow",
             "follows", "followed", "precede", "precedes", "preceded", "proceed", "continue", "start", "begin",
             "starting", "beginning", "finish", "finished", "complete", "completed", "handle", "deal"}
PRONOUNS = {"it", "them", "this", "that"}

# Temporal markers (searched in a clause's prefix / own region, multiword first)
_MARK_PATTERNS = [
    (r"\b(?:before|prior to) (?:you|we|i) (?:do|do so|do that|do this|do it|start|begin|proceed|go ahead)\b"
     r"(?! anything| something| with| to)", "ana_earlier"),
    (r"\b(?:when|once|after|as soon as)(?: (?:you|we|i) (?:are|have|am))?(?: (?:that|this|it) (?:is|has been))?"
     r" (?:done|finished|through|complete|completed|over)\b(?: with (?:that|this|it))?(?= *$| [,.;:!?]| and\b| then\b)",
     "adv_later"),
    (r"\b(?:not|never) (?:before|prior to|ahead of)\b", "sub_earlier_nf"),
    (r"\b(?:has|have|takes|take|gets|get|given|with|is the|is a) (?:top |first |highest )?(?:priority|precedence)\b|"
     r"\bprioriti[sz]e\b|\b(?:top|first|highest) priority\b|\bcomes? before (?:the other|anything|everything)\b|"
     r"\bgoes? before (?:the other|anything|everything)\b|\bbefore the others?\b", "adv_first"),
    (r"\b(?:for|until|till|to) (?:the )?(?:last|end|very end)\b|\b(?:lower|lowest|least|last) priority\b|"
     r"\bcan wait\b|\bafter (?:the other|everything|all the rest|the rest)\b", "adv_last"),
    # anaphoric "before/after that" etc. (relative to the previous clause)
    (r"\b(?:before|prior to|ahead of) (?:that|this|it|then|doing so|doing that|doing this|those|these|all else|anything else|everything else)\b",
     "ana_earlier"),
    (r"\b(?:but|though|however) (?:first|firstly)\b", "ana_earlier"),
    (r"\b(?:first|firstly) though\b", "ana_earlier"),
    (r"\bbeforehand\b|\bearlier\b|\balready\b|\bpreviously\b|\bin advance\b|\bpreceded by\b|\bprior\b(?! to)",
     "ana_earlier"),
    (r"\b(?:after|following) (?:that|this|it|which|doing so|doing that|doing this|those|these|them)\b", "adv_later"),
    (r"\bonce (?:that|this|it|done|finished|complete|completed)\b(?! (?:is|has|nut|bolt|washer))", "adv_later"),
    (r"\bwhen (?:that|this|it) is (?:done|finished|complete|in)\b", "adv_later"),
    (r"\b(?:then|next|afterwards|afterward|later|subsequently|thereafter|second|secondly|followed by|"
     r"after which|and after|only then|in turn|after this|after that|now)\b", "adv_later"),
    (r"\b(?:last|lastly|finally|at the end|in the end|to finish|to end|third|thirdly)\b", "adv_last"),
    (r"\b(?:first|firstly|initially|to begin|to start|begin by|start by|begin with|start with|starting with|"
     r"beginning with|start off|start out|at first|first of all|kick off|open with|lead with|leading with|"
     r"before anything else|before everything else|before all else)\b", "adv_first"),
    (r"\b(?:before|prior to|ahead of|in advance of|preceding)\b", "sub_later"),
    (r"\b(?:once|when|whenever|until|till|as soon as|now that|upon|on completing|on finishing|only once|"
     r"only when|so long as|provided)\b", "sub_earlier_nf"),
    (r"\b(?:after|following|having|only after)\b", "sub_earlier"),
]
_MARK_RE = [(re.compile(p), tag) for p, tag in _MARK_PATTERNS]
BOUNDARY = {",", ";", ".", ":", "!", "?", "(", ")", "and", "then", "before", "after", "once", "when",
            "whenever", "until", "till", "but", "followed", "preceded", "having", "prior", "while", "next",
            "afterwards", "afterward", "finally", "lastly", "subsequently", "thereafter", "so", "following",
            "plus", "also", "as", "upon", "ahead", "preceding", "only"}
FUNCTION_WORDS = {"the", "a", "an", "and", "or", "to", "of", "in", "into", "on", "onto", "it", "its", "is", "be",
                  "then", "that", "this", "with", "by", "for", "at", "from", "so", "as", "up", "down", "out",
                  "please", "you", "your", "can", "could", "would", "should", "must", "will", "do", "does",
                  "has", "have", "been", "are", "was", "were", "same", "there", "here", "which", "what",
                  "make", "sure", "job", "task", "goal", "go", "goes", "get", "gets", "let", "lets", "s", "'s",
                  "need", "needs", "want", "like", "i", "we", "us", "our", "my", "me", "just", "also"}


# ====================================================================== data model
@dataclass
class PartRef:
    kind: str = "any"  # bolt / nut / washer / any
    size: str = ""  # small / large / medium
    degree: str = ""  # cmp / sup / pos
    rel: tuple = ()  # (ref: tray/robot/fixture/<kind>, polarity: near/far, degree)
    pose: str = ""
    designation: str = ""  # "24", "24x70" ...
    other: bool = False
    count: int = 1  # plural groups: 2+ (0 = "all")
    subset: tuple = ()  # plural with a size: ("small", 2) = the two smallest of the kind
    span: tuple = (0, 0)  # token span [start, end)

    def key(self) -> tuple:
        return (self.kind, self.size, self.degree, self.rel, self.pose, self.designation, self.other)


@dataclass
class Dest:
    kind: str = ""  # tray / hole / pocket / seat (generic matching) / "" (none)
    size: str = ""  # small / large / medium / middle (positional) / matching
    designation: str = ""
    of_part: PartRef | None = None  # "the bolt's hole", "the hole that fits the bolt"
    through: PartRef | None = None  # "through the washer"
    onto: PartRef | None = None  # "onto the standing bolt"
    through_prev: bool = False  # "through it"
    onto_prev: bool = False  # "slide the washer over it"
    same_as_prev: bool = False  # "that hole", "the same hole"
    standing: bool = False  # a bolt standing on its head (tray)
    inherited: bool = False


@dataclass
class Event:
    ref: PartRef
    dest: Dest
    surface: int  # index in written order
    anchor: int  # token index of the part noun
    markers: list[str] = field(default_factory=list)
    negated: bool = False
    pronoun_group: bool = False
    verb: str = ""
    exclude: bool = False
    describe: bool = False
    words: list[str] = field(default_factory=list)
    part: str = ""  # grounded scene part name
    candidates: list[str] = field(default_factory=list)
    seat: str = ""
    on: str = ""
    pose: str = ""


@dataclass
class Parse:
    text: str
    tokens: list[str]
    events: list[Event]  # execution order
    confidence: str  # explicit / default / single / conflict / none / neural
    constraints: list[tuple[int, int, float]]  # (earlier surface idx, later surface idx, weight)
    violated: float = 0.0
    unknown: list[str] = field(default_factory=list)
    stacking: bool = False
    source: str = "symbolic"
    mentions: list = field(default_factory=list)

    def order_surface(self) -> list[int]:
        return [e.surface for e in self.events]


# ====================================================================== parsing helpers
def _is_designation(tok: str) -> str:
    m = re.fullmatch(r"m(\d+)(?:x(\d+))?", tok)
    if m:
        return m.group(1) + (("x" + m.group(2)) if m.group(2) else "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)mm", tok)
    if m:
        return str(int(float(m.group(1))))
    return ""


def _seat_noun(toks: list[str], i: int) -> str:
    """tray / hole / pocket / seat if toks[i] is a destination noun here, else ''."""
    t = toks[i]
    if t in TRAY_N:
        return "tray"
    if t in HOLE_N:
        return "hole"
    if t in POCKET_N:
        if t in ("well", "nest", "hexagon") and not (i > 0 and toks[i - 1] in SEAT_NOUN_DETS | {"hex", "hexagonal"}):
            return ""
        return "pocket"
    if t in GENERIC_SEAT_N and i > 0 and toks[i - 1] in SEAT_NOUN_DETS:
        return "seat"
    return ""


def _part_noun(toks: list[str], i: int) -> str | None:
    """Kind if toks[i] heads a part noun phrase here."""
    t = toks[i]
    if t in KIND_NOUNS:
        # "hex bolt" ok; "part" in "the part of" / "in part" is not a fastener
        if t in ("part", "parts") and (i + 1 < len(toks) and toks[i + 1] == "of" and not
                                        (i > 0 and toks[i - 1] in SMALL | LARGE)):
            return None
        if t in ("part", "parts", "piece", "pieces") and i > 0 and toks[i - 1] in ("in", "first", "second",
                                                                                   "this", "that", "next", "last"):
            return None
        return KIND_NOUNS[t]
    if t in ONE_NOUNS:
        if i + 1 < len(toks) and toks[i + 1] == "of":
            return None  # "one of the bolts" -> the noun after "of" heads it
        prev = toks[i - 1] if i > 0 else ""
        if prev in SMALL or prev in LARGE or prev in MEDIUM or prev in OTHER_WORDS or prev in POSE_ADJ or \
                prev in ("the", "that", "this", "each") or prev in REL_NEAR or prev in REL_FAR:
            return "one"
        return None
    return None


def _np_start(toks: list[str], i: int) -> int:
    j = i
    while j > 0:
        p = toks[j - 1]
        if p in DETS or p in SMALL or p in LARGE or p in MEDIUM or p in POSE_ADJ or _is_designation(p) or \
                p in REL_NEAR or p in REL_FAR or p in ("hex", "hexagonal", "sized", "size", "most", "more") or \
                re.fullmatch(r"\d+(?:\.\d+)?", p):
            if p == "of" and not (j - 2 >= 0 and (toks[j - 2] in SMALL or toks[j - 2] in LARGE or toks[j - 2] in
                                                   MEDIUM or toks[j - 2] in ONE_NOUNS or toks[j - 2] in
                                                   REL_NEAR or toks[j - 2] in REL_FAR or toks[j - 2] in
                                                   ("either", "each", "both", "all", "other"))):
                break
            if p in ("that", "this") and j - 2 >= 0 and toks[j - 2] in ("fits", "matches", "is", "after",
                                                                         "before"):
                break
            if (p in POSE_ADJ or p in ("that", "this", "which")) and toks[j] in ("the", "a", "an", "its", "this",
                                                                                  "that", "both", "each", "their"):
                break  # "standing the bolt ..." (a verb), "the hole that the bolt fits"
            if p in ("that", "which") and j - 2 >= 0 and _seat_noun(toks, j - 2):
                break
            j -= 1
            continue
        break
    return j


def _rel_at(toks: list[str], k: int) -> tuple[tuple, int] | None:
    """A relation phrase starting at k ("nearer (to) the tray", "closest to the robot", "farther from the
    tray", "next to the tray"): ((ref, polarity, degree), end index)."""
    t = toks[k]
    if t in REL_NEAR:
        pol, deg = "near", REL_NEAR[t]
    elif t in REL_FAR:
        pol, deg = "far", REL_FAR[t]
    else:
        return None
    j = k + 1
    while j < len(toks) and toks[j] in ("to", "from", "away", "than", "by", "the", "a", "of", "robot's", "'s",
                                        "fixture's", "your", "my"):
        j += 1
    if j < len(toks):
        r = toks[j]
        if r in REF_NOUNS:
            ref = REF_NOUNS[r]
            if ref == "fixture" and j + 1 < len(toks) and toks[j + 1] == "'s" and j + 2 < len(toks) and \
                    toks[j + 2] in TRAY_N:
                return (("tray", pol, deg), j + 3)
            if j + 1 < len(toks) and toks[j + 1] == "'s" and j + 2 < len(toks) and toks[j + 2] in REF_NOUNS:
                return ((REF_NOUNS[toks[j + 2]], pol, deg), j + 3)
            return ((ref, pol, deg), j + 1)
        if r in TRAY_N:
            return (("tray", pol, deg), j + 1)
        if r in KIND_NOUNS and toks[k] not in ("next",):
            return ((KIND_NOUNS[r], pol, deg), j + 1)
    if t == "away" or t == "next":
        return None
    return None


# ====================================================================== the parser
class Parser:
    """Symbolic instruction parser (see the module docstring)."""

    def parse(self, text: str) -> Parse:
        toks = tokenize(text)
        n = len(toks)
        rel_spans: list[tuple[int, int, tuple]] = []
        k = 0
        while k < n:
            r = _rel_at(toks, k)
            if r is not None:
                rel_spans.append((k, r[1], r[0]))
                k = r[1]
            else:
                k += 1
        in_rel = np.zeros(n, bool)
        for a, b, _ in rel_spans:
            in_rel[a:b] = True

        # ---- part noun phrases: anchors (moved parts), destination / reference mentions
        anchors: list[tuple[int, PartRef, str]] = []  # (noun idx, ref, flag: ""/"exclude"/"partitive")
        dest_parts: dict[int, tuple[str, PartRef]] = {}  # noun idx -> (governor, ref)
        mentions: list[tuple[int, PartRef]] = []
        consumed = np.zeros(n, bool)
        for i in range(n):
            if consumed[i] or in_rel[i]:
                continue
            kind = _part_noun(toks, i)
            ellip = False
            if kind is None:
                kind = self._elliptical(toks, i)
                ellip = kind is not None
            if kind is None:
                continue
            s = i if ellip else _np_start(toks, i)
            if ellip and s > 0 and toks[s - 1] == "the":
                s -= 1
            ref = self._partref(toks, s, i, kind, rel_spans)
            if ellip:
                ref.kind = "one"
                w = toks[i]
                if w in SMALL:
                    ref.size, ref.degree = "small", SMALL[w]
                elif w in LARGE:
                    ref.size, ref.degree = "large", LARGE[w]
                elif w in MEDIUM:
                    ref.size, ref.degree = "medium", "sup"
                elif w in OTHER_WORDS:
                    ref.other = True
            mentions.append((i, ref))
            gov = toks[s - 1] if s > 0 else ""
            gov2 = toks[s - 2] if s > 1 else ""
            possessive = i + 1 < n and toks[i + 1] == "'s"
            is_dest = False
            if gov in PART_DEST_GOV and not (gov == "to" and gov2 in ("next", "close", "closer", "closest", "near",
                                                                       "nearer", "nearest", "how", "want",
                                                                       "need", "have", "going", "is", "has",
                                                                       "back")):
                if gov in ("in", "into", "inside", "within"):
                    is_dest = kind in ("washer",) and any(a[1].kind != "washer" for a in anchors)
                elif gov in ("on", "down", "along", "with") and gov2 in ("off", "hold", "wait", "focus", "work", "start",
                                                                         "concentrate", "begin", "go", "move", "get"):
                    is_dest = False  # "hold off on the longer bolt", "start on the nut"
                elif gov in ("fit", "match", "suit", "fitting"):
                    # "the hole that will fit the bolt" vs the imperative "fit the nut into ..."
                    is_dest = gov2 in ("that", "which", "to", "will", "can", "would", "should") or \
                        bool(s >= 2 and _seat_noun(toks, s - 2))
                else:
                    is_dest = True
            if gov == "of" and s >= 2 and (_seat_noun(toks, s - 2) or toks[s - 2] in ("size", "head", "shank")):
                is_dest = True
            if gov in ("that", "which") and s >= 2 and _seat_noun(toks, s - 2):
                is_dest = True  # "the hole that the larger bolt fits"
                gov = "fits"
            if possessive:
                is_dest = True
            if gov == "with" and s >= 2 and toks[s - 2] in ("together", "along", "it", "them"):
                is_dest = True
            if is_dest:
                seat_after = possessive and i + 2 < n and bool(_seat_noun(toks, i + 2) or toks[i + 2] in
                                                               ("own", "matching", "hex"))
                dest_parts[i] = (gov if not possessive or (gov in STACK_ONTO | {"through"} and not seat_after)
                                 else "'s", ref)
                consumed[s:ref.span[1]] = True
                continue
            flag = ""
            pre_txt = " " + " ".join(toks[max(0, s - 4):s]) + " "
            if re.search(r" (?:not|nor|neither|except|except for|but not|instead of|rather than|other than|no) $",
                         pre_txt) or re.search(r" without (?:touching|moving|disturbing|using|handling) $", pre_txt):
                flag = "exclude"  # "the larger nut, not the smaller one"; "without touching the bolt"
            elif gov == "of" and ref.count != 1 and ref.span[1] < n and toks[ref.span[1]] == ",":
                flag = "partitive"  # "Of the two remaining bolts, insert the shorter one ..."
            elif re.search(r" there (?:is|are|was|were|stands|lies) $", pre_txt):
                flag = "describe"
            anchors.append((i, ref, flag))
            consumed[s:ref.span[1]] = True

        # "the former / the latter" point back at the last two mentions (which are then only descriptions)
        for a_i, (i, ref, flag) in enumerate(anchors):
            if toks[i] in ("former", "latter"):
                prev = [a for a in anchors[:a_i] if toks[a[0]] not in ("former", "latter")]
                if len(prev) >= 2:
                    src = prev[-2] if toks[i] == "former" else prev[-1]
                    sref = src[1]
                    ref.kind, ref.size, ref.degree, ref.rel, ref.pose, ref.designation = (
                        sref.kind, sref.size, sref.degree, sref.rel, sref.pose, sref.designation)
                    ref.other = False
                    for a in prev[-2:]:
                        anchors[anchors.index(a)] = (a[0], a[1], "describe")
        # partitives qualify the next anchor
        clean: list[tuple[int, PartRef, str]] = []
        part_q: PartRef | None = None
        for i, ref, flag in anchors:
            if flag == "partitive":
                part_q = ref
                continue
            if part_q is not None:
                if ref.kind in ("one", "any"):
                    ref.kind = part_q.kind
                if part_q.other:
                    ref.other = True
                part_q = None
            clean.append((i, ref, flag))
        anchors = clean
        # "the smallest and medium nuts" / "the smallest and the largest nut": coordinated references
        for (i1, r1, f1), (i2, r2, f2) in zip(anchors, anchors[1:]):
            between = toks[r1.span[1]:r2.span[0]]
            if r1.kind == "one" and set(between) <= {"and", "the", ","} and "and" in between:
                r1.kind = r2.kind
                mods = toks[r2.span[0]:i2]
                if r2.count != 1 and not any(t in ("both", "two", "three", "all") for t in mods):
                    r2.count = 1

        events: list[Event] = []
        for i, ref, flag in anchors:
            ev = Event(ref=ref, dest=Dest(), surface=len(events), anchor=i)
            ev.exclude = flag == "exclude"
            ev.describe = flag == "describe"
            events.append(ev)

        # ---- clause regions
        m = len(events)
        regions: list[tuple[int, int]] = []  # own region (after the noun phrase) [a, b)
        prefixes: list[tuple[int, int]] = []
        prev_end = 0
        for e_i, ev in enumerate(events):
            s = ev.ref.span[0]
            prefixes.append((prev_end, s))
            nxt = events[e_i + 1].ref.span[0] if e_i + 1 < m else n
            a = ev.ref.span[1]
            if e_i + 1 < m:
                # an object pronoun after a verb continues this clause ("pick up the nut and drop it into its
                # pocket"); a subject pronoun ("once it is in place, ...") starts the next one
                last_pron = -1
                for g in range(a, nxt):
                    if toks[g] in ("it", "them") and not in_rel[g] and not consumed[g] and \
                            not (g > 0 and toks[g - 1] in ("through", "onto", "over", "around", "on", "with",
                                                           "after", "before", "against", "beside", "once", "when",
                                                           "until", "till", "as", "that", "if", "while", "whenever",
                                                           "soon", "down", "along")):
                        last_pron = g
                start = last_pron + 1 if last_pron >= 0 else a
                b = nxt
                for g in range(start, nxt):
                    if self._is_boundary(toks, g) and not in_rel[g] and not consumed[g]:
                        if toks[g] in (":", ",") and self._continues(toks, g, nxt, consumed):
                            continue
                        b = g
                        break
                regions.append((a, b))
                prev_end = b
            else:
                regions.append((a, n))
                prev_end = n

        # ---- markers, negation, verb and exclusion per event
        for e_i, ev in enumerate(events):
            p0, p1 = prefixes[e_i]
            r0, r1 = regions[e_i]
            pre = [toks[g] for g in range(p0, p1) if not consumed[g] and not in_rel[g]]
            own = [toks[g] for g in range(r0, r1) if not consumed[g] and not in_rel[g]]
            ev.markers = self._markers(pre, own)
            ev.words = pre + own
            ev.negated = any(t in NEG for t in pre + own)
            ev.verb = next((t for t in reversed(pre) if t in KNOWN_VERBS and t not in AUX_VERBS), "")
            pj, oj = " " + " ".join(pre) + " ", " " + " ".join(own) + " "
            if re.search(r"^ (?:for|until|till|to) (?:the )?(?:last|end|very end)\b", oj) or \
                    re.search(r"^ (?:for later|until later|till later)\b", oj):
                if "adv_last" not in ev.markers:
                    ev.markers.append("adv_last")
            elif re.search(r" (?:leave|leaving|ignore|ignoring|skip|skipping|avoid|avoiding) $", pj) or \
                    re.search(r" not (?:touch|move|use|pick|disturb|handle|grab|take) $", pj) or \
                    re.search(r"^ (?:alone|untouched|where it is|where they are|in its place|as it is|as is)\b", oj) or \
                    re.search(r"^ (?:stays|remains|should stay|must stay|stay|is a decoy|is not needed|is not used|"
                              r"moves|should not move|must not move|does not move|is not moved|stays put)\b", oj):
                ev.exclude = True

        # ---- destinations
        for e_i, ev in enumerate(events):
            p0, p1 = prefixes[e_i]
            r0, r1 = regions[e_i]
            idxs = [g for g in range(p0, p1)] + [g for g in range(r0, r1)]
            ev.dest = self._dest(toks, idxs, in_rel, dest_parts, ev)

        # a mention only described ("there is a bolt standing ...") or used as a destination by a pronoun
        # ("slide the washer over it") is not an event
        for e_i, ev in enumerate(events):
            if ev.dest.onto_prev or ev.dest.through_prev:
                src = next((events[j] for j in range(e_i - 1, -1, -1)
                            if (events[j].ref.kind in ("bolt", "any", "one") if ev.dest.onto_prev
                                else events[j].ref.kind in ("washer", "any", "one"))), None)
                if src is not None and (src.exclude or src.describe or not (src.dest.kind or src.dest.onto)):
                    if ev.dest.onto_prev:
                        ev.dest.onto, ev.dest.onto_prev = src.ref, False
                    if not (src.dest.kind or src.dest.onto):
                        src.exclude = True
        for ev in events:
            if ev.describe and not (ev.dest.kind or ev.dest.onto or ev.dest.through):
                ev.exclude = True
        self.excluded = [e for e in events if e.exclude]
        events = [e for e in events if not e.exclude]
        # ---- plural groups ("both bolts ... the larger one first")
        events = self._expand_plurals(toks, events, regions)
        # ---- "one" / elliptical references take their kind from context
        for e_i, ev in enumerate(events):
            if ev.ref.kind == "one":
                nxt = next((events[j].ref.kind for j in range(e_i + 1, len(events))
                            if events[j].ref.kind not in ("one",) and events[j].anchor - ev.anchor <= 6
                            and "and" in toks[ev.anchor:events[j].anchor]), None)
                prv = next((events[j].ref.kind for j in range(e_i - 1, -1, -1)
                            if events[j].ref.kind not in ("one",)), None)
                ev.ref.kind = nxt or prv or "any"
                if not (ev.ref.size or ev.ref.rel or ev.ref.pose or ev.ref.designation or ev.ref.other) and prv:
                    ev.ref.other = True
        # ---- a reference that only adds an order ("..., the nut first"; "starting with the bolt")
        events = self._merge_references(events)
        for s_i, ev in enumerate(events):
            ev.surface = s_i
        cons = self._constraints(events)
        # ---- a destination-less earlier mention of a part that gets its destination later is the same event
        # ("pick up the nut, then put the nut in its pocket"; "before you do anything with the nut, ...")
        events, cons = self._merge_duplicates(events, cons)
        # destination inheritance ("Put the bolt in the tray, then the nut")
        for e_i, ev in enumerate(events):
            if not ev.dest.kind and not ev.dest.through and not ev.dest.onto and ev.verb not in SEAT_VERBS:
                src = next((events[j] for j in range(e_i - 1, -1, -1) if events[j].dest.kind), None) or \
                      next((events[j] for j in range(e_i + 1, len(events)) if events[j].dest.kind), None)
                if src is not None:
                    d = src.dest
                    ev.dest = Dest(kind="tray" if d.kind == "tray" else "seat", size="matching" if d.kind != "tray"
                                   else "", standing=d.standing and ev.ref.kind == "bolt", inherited=True)

        if re.search(r"\b(?:in (?:the )?reverse(?:d)? order|in (?:the )?opposite order|in reverse|reverse the order|"
                     r"the other way (?:a)?round|backwards order|in reversed order)\b", " ".join(toks)):
            cons = [c for c in cons if c[2] >= 2.0] + [(i + 1, i, 2.5) for i in range(len(events) - 1)]
        order, violated = self._best_order(len(events), cons)
        if not events:
            conf = "none"
        elif len(events) == 1:
            conf = "single"
        elif violated > 0:
            conf = "conflict"
        elif cons:
            conf = "explicit"
        else:
            conf = "default"
        lex = set(KIND_NOUNS) | TRAY_N | HOLE_N | POCKET_N | GENERIC_SEAT_N | set(SMALL) | set(LARGE) | MEDIUM | \
            set(POSE_ADJ) | set(REL_NEAR) | set(REL_FAR) | set(REF_NOUNS) | DETS | BOUNDARY | FUNCTION_WORDS | \
            PART_DEST_GOV | NEG | ONE_NOUNS | KNOWN_VERBS | MISC_KNOWN
        unknown = [t for t in toks if t not in lex and not _is_designation(t) and not re.fullmatch(r"[\d.]+", t)
                   and not any(rx.search(t) for rx, _ in _MARK_RE)]
        ordered = [events[i] for i in order]
        stacking = any(e.dest.through or e.dest.through_prev or e.dest.onto for e in events)
        out = Parse(text, toks, ordered, conf, cons, violated, unknown, stacking)
        out.mentions = mentions
        return out

    @staticmethod
    def _continues(toks, g, nxt, consumed) -> bool:
        """'Shorter bolt: tray.' / 'Do the largest nut last, into its pocket;' / 'The longer bolt, which goes
        in its hole, is first': the punctuation does not end the clause."""
        if g + 1 >= nxt:
            return False
        if toks[g] == "," and toks[g + 1] in ("which", "that"):
            return True
        seg = []
        for h in range(g + 1, nxt):
            if toks[h] in (",", ";", ".", ":", "!", "?") or consumed[h]:
                break
            seg.append(h)
        if not seg or any(toks[h] in KNOWN_VERBS and toks[h] not in AUX_VERBS for h in seg):
            return False
        words = [toks[h] for h in seg]
        has_seat = any(_seat_noun(toks, h) for h in seg) or "tray" in words
        if toks[g] == ":" and has_seat and len(words) <= 5:
            return True
        return toks[g] == "," and has_seat and words[0] in ("into", "in", "inside", "to", "onto", "over", "through")

    @staticmethod
    def _is_boundary(toks, g) -> bool:
        t = toks[g]
        if t == "as":
            return g + 1 < len(toks) and toks[g + 1] in ("soon",)
        if t == "only":
            return g + 1 < len(toks) and toks[g + 1] in ("then", "after", "once", "when")
        return t in BOUNDARY

    @staticmethod
    def _elliptical(toks, i) -> str | None:
        """'then the shortest.' / 'starting with the largest' / 'then the other': an adjective standing for
        a part noun (kind resolved later from context)."""
        t = toks[i]
        if t in ("former", "latter") and i > 0 and toks[i - 1] == "the":
            return "one"
        if not (t in SMALL and SMALL[t] in ("cmp", "sup") or t in LARGE and LARGE[t] in ("cmp", "sup") or
                t in ("medium", "middle") or t in ("other", "remaining")):
            return None
        if i == 0 or toks[i - 1] != "the":
            return None
        before = toks[i - 2] if i >= 2 else ""
        if before in ("neither", "nor", "than", "is", "are", "not", "be", "was", "of", "fits", "into", "in", "over",
                      "onto", "to", "on", "through", "around", "matches"):
            return None
        nxt = toks[i + 1] if i + 1 < len(toks) else "."
        if nxt in KIND_NOUNS or nxt in ONE_NOUNS or nxt in SMALL or nxt in LARGE or nxt in MEDIUM or \
                nxt in POSE_ADJ or nxt == "of" or _seat_noun(toks, i + 1) or nxt in ("sized", "size", "hex") or \
                nxt in REL_NEAR or nxt in REL_FAR:
            return None
        if nxt in (",", ".", ";", ":", "!", "?", "into", "in", "inside", "onto", "to", "first", "last", "second",
                   "next", "then", "and", "is", "goes", "should", "must", "after", "before", "once", "too", "after",
                   "at", "over", "through", "afterwards", "afterward", "later", "with", "follows", "comes", "has",
                   "takes", "gets", "can", "will", "needs", "belongs", "go", "come", "has", "should", "(", ")", "-"):
            return "one"
        return None

    # ------------------------------------------------------------------ pieces
    def _partref(self, toks, s, i, kind, rel_spans) -> PartRef:
        ref = PartRef(kind=kind, span=(s, i + 1))
        mods = toks[s:i]
        for t in mods:
            if t in SMALL:
                ref.size, ref.degree = "small", SMALL[t]
            elif t in LARGE:
                ref.size, ref.degree = "large", LARGE[t]
            elif t in MEDIUM:
                ref.size, ref.degree = "medium", "sup"
            elif t in POSE_ADJ:
                ref.pose = POSE_ADJ[t]
            elif t in OTHER_WORDS:
                ref.other = True
            elif t in COUNT_WORDS and toks[i] in PLURAL_NOUNS:
                ref.count = COUNT_WORDS[t]
            elif _is_designation(t):
                ref.designation = _is_designation(t)
            elif re.fullmatch(r"\d+", t) and t not in COUNT_WORDS:
                ref.designation = t
            elif t in REL_NEAR or t in REL_FAR:  # "the nearest bolt to the tray"
                pol = "near" if t in REL_NEAR else "far"
                deg = REL_NEAR.get(t) or REL_FAR.get(t)
                for a, b, r in rel_spans:
                    if a > i and a <= i + 2:
                        ref.rel = (r[0], pol, deg)
                if not ref.rel:
                    j = i + 1
                    while j < len(toks) and toks[j] in ("to", "from", "the", "a"):
                        j += 1
                    if j < len(toks) and (toks[j] in REF_NOUNS or toks[j] in TRAY_N):
                        ref.rel = (REF_NOUNS.get(toks[j], "tray"), pol, deg)
                        ref.span = (s, j + 1)
        if toks[i] in PLURAL_NOUNS and ref.count == 1:
            ref.count = 0 if any(t in ("all", "each", "every") for t in mods) else (
                2 if "both" in mods or "two" in mods or "the" in mods or not mods else 2)
        # "the smaller of the two bolts": the kind is the plural noun, but the phrase is singular
        if "of" in mods and (ref.size or "one" in mods or ref.other or ref.rel):
            ref.count = 1
        if ref.count != 1 and ref.size:
            ref.subset = (ref.size, ref.count if ref.count > 0 else 2)
        if kind == "one" and i + 2 < len(toks) and toks[i + 1] == "of":
            pass
        # post-nominal modifiers: relation phrases, "that is smaller", "standing on its head", designations
        j = i + 1
        end = i + 1
        while j < len(toks) and j <= i + 7:
            t = toks[j]
            hit = next(((a, b, r) for a, b, r in rel_spans if a == j), None)
            if hit is not None:
                ref.rel = hit[2]
                end = hit[1]
                j = hit[1]
                continue
            if t in ("that", "which", "who", "is", "are", "lies", "lying", "sits", "sitting", "rests", "resting",
                     "located", "placed", "positioned", "currently", "now", "lie", "sit", "set", "found", "of",
                     "the", "two", "both", "three", "ones", "presently", "right", "situated"):
                if t == "of" and not (j + 1 < len(toks) and toks[j + 1] in ("the", "two", "both", "three")):
                    break
                if t in ("lying",) and j + 1 < len(toks) and toks[j + 1] in ("flat", "down", "on") and not ref.pose and \
                        not re.search(r"\b(?:in|into|inside) (?:the |its |their )", " ".join(toks[j:j + 6])):
                    ref.pose = "lying"
                j += 1
                continue
            if t in SMALL and toks[j - 1] in ("is", "are", "that", "which"):
                ref.size, ref.degree = "small", SMALL[t]
                end = j + 1
                j += 1
                continue
            if t in LARGE and toks[j - 1] in ("is", "are", "that", "which"):
                ref.size, ref.degree = "large", LARGE[t]
                end = j + 1
                j += 1
                continue
            if t in ("stands", "standing", "stand", "sits", "sitting", "rests", "resting", "lies", "lying", "on",
                     "tipped", "turned", "tilted", "propped") and \
                    (toks[j - 1] in ("that", "which", "is", "currently", "now", "already", "still", "stands",
                                     "standing", "sitting", "sits", "resting", "rests", "lying", "lies", "tipped", "up",
                                     "over", "turned") or j == i + 1):
                look = " ".join(toks[j:j + 5])
                me = re.match(r"(?:(?:stands|standing|sits|sitting|rests|resting|lies|lying|tipped|turned|tilted|propped)"
                              r"(?: up| over)? )?on (?:its |a |one |an )?(edge|side|flat|flank|head|end)\b", look)
                rel_clause = any(x in ("that", "which") for x in toks[i + 1:j])
                after = " ".join(toks[j:j + 8])
                if not rel_clause and re.search(r"\b(?:in|into|inside|to|onto) (?:the |its )?(?:tray|bin)\b", after):
                    break  # "once the bolt is standing on its head in the tray": the goal pose
                if t == "on" and j == i + 1 and not (me and me.group(1) in ("edge", "flank")):
                    break
                if j == i + 1 and t != "on" and not me and t not in ("standing", "leaning"):
                    break
                if me:
                    w = me.group(1)
                    if w in ("edge", "flank") or (w in ("side", "flat") and ref.kind == "nut" and "stand" in look):
                        ref.pose = "on_edge"
                    elif w in ("head", "end"):
                        ref.pose = "standing"
                    else:
                        ref.pose = "lying"
                    end = j + len(me.group(0).split())
                    j = end
                    continue
                if t in ("stands", "standing", "stand") and toks[j - 1] in ("that", "which", "is", "currently",
                                                                            "now", "already", "still"):
                    ref.pose = "standing"
                    end = j + 1
                    j += 1
                    continue
            if t == "neither":
                mn = re.match(r"neither (?:the )?(\w+) nor (?:the )?(\w+)", " ".join(toks[j:j + 6]))
                if mn and ((mn.group(1) in SMALL and mn.group(2) in LARGE) or (mn.group(1) in LARGE and mn.group(2) in SMALL)):
                    ref.size, ref.degree = "medium", "sup"
                    end = j + len(mn.group(0).split())
                    j = end
                    continue
            if t in ("leans", "leaning") and toks[j - 1] in ("that", "which", "is", "currently", "now",
                                                             "still") or t == "leaning":
                ref.pose = "leaning"
                end = j + 1
                j += 1
                continue
            if t in KIND_NOUNS and toks[j - 1] in ("two", "both", "three", "the", "of"):
                if ref.kind == "one":
                    ref.kind = KIND_NOUNS[t]
                end = j + 1
                j += 1
                continue
            break
        if end > i + 1:
            ref.span = (ref.span[0], max(ref.span[1], end))
        return ref

    @staticmethod
    def _markers(pre: list[str], own: list[str]) -> list[str]:
        out: list[str] = []
        pj = " " + " ".join(pre) + " "
        mnum = re.search(r"(?:^|[ ;.:,]) ?\( ?(\d|[a-e]) \) |(?:^|[;.:,] )(\d) [.:)] |\bstep (\d|one|two|three|four) |"
                         r"^ (\d) \) ", pj)
        if mnum:
            v = next(g for g in mnum.groups() if g)
            k = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "one": 1, "two": 2, "three": 3, "four": 4}.get(v, None) or int(v)
            out.append(f"num_{k}")
        for words, where in ((pre, "pre"), (own, "own")):
            s = " " + " ".join(words) + " "
            used = np.zeros(len(s), bool)
            for rx, tag in _MARK_RE:
                for mt in rx.finditer(s):
                    if used[mt.start():mt.end()].any():
                        continue
                    if where == "own" and tag in ("sub_later", "sub_earlier", "sub_earlier_nf"):
                        continue  # subordinators introduce the next clause, never their own region
                    if tag == "sub_earlier" and mt.group(0) == "upon" and where == "pre":
                        pass
                    used[mt.start():mt.end()] = True
                    out.append(tag)
        return out

    def _dest(self, toks, idxs, in_rel, dest_parts, ev: Event) -> Dest:
        d = Dest()
        idxs = [g for g in idxs if not in_rel[g] and not (ev.ref.span[0] <= g < ev.ref.span[1])]
        words = [toks[g] for g in idxs]
        joined = " " + " ".join(words) + " "
        for g in idxs:
            if g in dest_parts:
                gov, pref = dest_parts[g]
                if gov == "through":
                    d.through = pref
                elif gov in STACK_ONTO and pref.kind == "bolt" and ev.ref.kind in ("washer", "any", "one"):
                    d.onto = pref
                elif gov in ("'s", "for", "fits", "fit", "fitting", "matches", "match", "suits", "takes", "of",
                             "accepts"):
                    d.of_part = pref
        if re.search(r"\bthrough (?:it|them|that|this)\b", joined):
            d.through_prev = True
        if ev.ref.kind in ("washer", "any", "one") and not d.onto and \
                re.search(r"\b(?:onto|over|around|on|upon|atop|on top of|down over|down onto|round) (?:it|them)\b", joined):
            d.onto_prev = True
        seat_idx = None
        for g in idxs:
            sk = _seat_noun(toks, g)
            if sk:
                if d.kind in ("hole", "pocket", "tray") and sk == "seat":
                    continue
                if d.kind and d.kind != "seat":
                    break
                d.kind = sk
                seat_idx = g
                if sk != "seat":
                    break
        if seat_idx is not None:
            pre = []
            g = seat_idx - 1
            while g >= 0 and g >= seat_idx - 5 and toks[g] not in ("into", "in", "to", "onto", "on", "over",
                                                                   "inside", "through", "at", "within", "atop",
                                                                   "upon", ",", ";", "."):
                pre.append(toks[g])
                g -= 1
            post = toks[seat_idx + 1: seat_idx + 7]
            for t in pre:
                if t in SMALL:
                    d.size = "small"
                elif t in LARGE:
                    d.size = "large"
                elif t in ("medium", "mid", "midsize", "midsized", "intermediate"):
                    d.size = "medium"
                elif t in ("middle", "center", "centre", "central", "centermost", "centremost") and d.size != "medium":
                    d.size = "middle" if "sized" not in pre and "size" not in pre else "medium"
                elif _is_designation(t):
                    designation = _is_designation(t)
                    if t.endswith("mm"):
                        dimensions = {"hole": {"20":"16", "28":"24", "35":"30"},
                                      "pocket": {"41":"24", "51":"30", "60":"36"}}
                        designation = dimensions.get(d.kind, {}).get(designation, designation)
                    d.designation = designation
                elif re.fullmatch(r"\d+", t):
                    d.designation = t
                elif t in ("its", "their", "own", "matching", "correct", "right", "proper", "corresponding",
                           "appropriate", "respective", "designated", "assigned", "intended", "dedicated",
                           "suitable", "fitting", "corresponding"):
                    d.size = d.size or "matching"
            if (pre[:1] in (["that"], ["this"], ["same"]) or "same" in pre) and not d.size:
                d.same_as_prev = True
            ptxt = " " + " ".join(post) + " "
            if re.search(r"^ (?:that|which) (?:matches|fits|suits|is right for|corresponds to|takes|accepts) "
                         r"(?:its|their|the) (?:size|diameter|width|thread)", ptxt) or \
                    re.search(r"^ (?:that|which) (?:matches|fits|suits|takes|accepts) (?:it|them)\b", ptxt) or \
                    re.search(r"^ (?:for|of) (?:it|them|its size|their size|the right size|the same size|matching size|"
                              r"its own size)\b", ptxt) or re.search(r"^ (?:sized|made|meant|intended|designed) for",
                                                                    ptxt) or \
                    re.search(r"^ (?:it|they) (?:fits|fit|belongs|belong|matches|match)", ptxt) or \
                    re.search(r"^ (?:matching|that matches|of matching|that corresponds)", ptxt):
                d.size = d.size or "matching"
        # standing goal pose (bolt on its head in the tray)
        stand_words = re.search(r"\b(?:stand|stands|standing|upright|vertically|vertical|erect|on its head|on their"
                                r" heads|head down|head first|headfirst|head side down)\b", joined)
        main_verb_stand = ev.ref.span[0] > 0 and toks[ev.ref.span[0] - 1] in ("stand", "standing", "stands")
        if ev.ref.pose == "standing" and re.search(r"\bkeep(?:ing)? (?:it|them) (?:that way|standing|upright|vertical|"
                                                   r"on its head|as it is)\b|\bstill standing\b|\bwithout (?:tipping|"
                                                   r"knocking|laying) it (?:over|down)\b|\bstays? upright\b", joined):
            main_verb_stand = True
        if ev.ref.kind in ("bolt", "any", "one") and (stand_words or main_verb_stand) and d.kind in ("tray", ""):
            if not (ev.ref.pose == "standing" and not main_verb_stand and not re.search(
                    r"\b(?:on its head|upright|standing up|stand)\b", joined)):
                d.standing = True
                if not d.kind:
                    d.kind = "tray" if "tray" in words else d.kind
        if not d.kind and (d.through or d.through_prev):
            d.kind = "hole"
        return d

    def _expand_plurals(self, toks, events: list[Event], regions) -> list[Event]:
        out: list[Event] = []
        groups: list[tuple[str, list[Event]]] = []
        for e_i, ev in enumerate(events):
            r = ev.ref
            if r.count != 1 and r.kind not in ("one",):
                cnt = r.count if r.count > 0 else 2
                members = []
                for k in range(cnt):
                    mem = Event(ref=PartRef(kind=r.kind, pose=r.pose, designation=r.designation, span=r.span,
                                            subset=r.subset),
                                dest=ev.dest, surface=0, anchor=ev.anchor, markers=list(ev.markers),
                                negated=ev.negated, pronoun_group=True)
                    members.append(mem)
                # order spec inside the remaining sentence: "the larger one first", "smallest to largest"
                rest = " " + " ".join(toks[ev.ref.span[1]:]) + " "
                order = self._group_order(rest)
                if order:
                    size_seq = order
                    for k, mem in enumerate(members):
                        if k < len(size_seq):
                            mem.ref.size, mem.ref.degree = size_seq[k], "sup" if cnt > 2 else "cmp"
                        mem.markers = list(ev.markers) + (["adv_later"] if k > 0 else [])
                    members[0].ref.other = False
                    for mem in members[1:]:
                        if not mem.ref.size:
                            mem.ref.other = True
                else:
                    for k, mem in enumerate(members):
                        if k > 0:
                            mem.ref.other = True
                            mem.markers = list(ev.markers)
                groups.append((r.kind, members))
                out.extend(members)
                continue
            if r.kind == "one" or (groups and r.other and any(g[0] == r.kind for g in groups)) or \
                    (groups and any(g[0] == r.kind for g in groups) and
                                   (r.size or r.rel) and not ev.dest.kind and
                                   any(mk in ev.markers for mk in ("adv_first", "adv_last"))):
                # "the smaller one first" refers into the latest plural group
                grp = next((g for g in reversed(groups) if r.kind in ("one", g[0])), None)
                if grp is not None and (r.size or r.rel or r.pose):
                    members = grp[1]
                    target = next((mm for mm in members if mm.ref.size == r.size and r.size), None) or members[0]
                    if target.ref.size != r.size or not r.size:
                        target.ref.size, target.ref.degree = r.size, r.degree or "cmp"
                        target.ref.rel = r.rel or target.ref.rel
                        target.ref.pose = r.pose or target.ref.pose
                        target.ref.other = False
                        for mm in members:
                            if mm is not target:
                                mm.ref.other = True
                    if "adv_first" in ev.markers:
                        for mm in members:
                            if mm is not target:
                                mm.markers = [x for x in mm.markers if x != "adv_first"]
                        target.markers.append("adv_first")
                        for mm in members:
                            if mm is not target and "adv_later" not in mm.markers:
                                mm.markers.append("adv_later_group")
                    elif "adv_last" in ev.markers:
                        target.markers.append("adv_last")
                    continue
                if grp is not None and r.other and not (r.size or r.rel or r.pose) and \
                        (not ev.dest.kind or ev.dest.kind == grp[1][0].dest.kind):
                    continue  # "..., then the other": the group's remaining member
                if grp is None and r.kind == "one":
                    prev = out[-1] if out else None
                    if prev is not None:
                        r.kind = prev.ref.kind
                        if not r.other and not r.size and not r.rel:
                            r.other = True
            out.append(ev)
        # second pass: group members after an "adv_first" target go after it
        for _, members in groups:
            first = next((mm for mm in members if "adv_first" in mm.markers), None)
            if first is not None:
                rest = [mm for mm in members if mm is not first]
                for mm in rest:
                    mm.markers = [x if x != "adv_later_group" else "group_after_first" for x in mm.markers]
                # put the target first among the group in written order
                pos = [out.index(mm) for mm in members]
                lo = min(pos)
                for mm in members:
                    out.remove(mm)
                for k, mm in enumerate([first] + rest):
                    out.insert(lo + k, mm)
                for mm in rest:
                    if "adv_later" not in mm.markers:
                        mm.markers.append("adv_later")
        return out

    @staticmethod
    def _group_order(rest: str) -> list[str]:
        sm = r"(?:smaller|smallest|shorter|shortest|thinner|thinnest|small|short|little|tiny|tinier|tiniest|lighter|lightest)"
        lg = r"(?:larger|largest|bigger|biggest|longer|longest|wider|widest|heavier|heaviest|thicker|thickest|large|big|long|heavy)"
        if re.search(rf"\b(?:from )?(?:the )?{sm}(?: one)? to (?:the )?{lg}\b", rest) or \
                re.search(r"\b(?:in )?(?:increasing|ascending|growing) (?:order of )?size\b", rest) or \
                re.search(r"\bin order of (?:increasing |ascending )?size\b", rest) or \
                re.search(rf"\b(?:the )?{sm}(?: one| bolt| nut| washer)? (?:goes |comes |should go |must go )?first\b", rest) or \
                re.search(rf"\b(?:starting|beginning|start|begin) with (?:the )?{sm}\b", rest) or \
                re.search(rf"\b(?:the )?{lg}(?: one| bolt| nut| washer)? (?:goes |comes |should go |must go )?(?:last|second)\b", rest):
            return ["small", "large"]
        if re.search(rf"\b(?:from )?(?:the )?{lg}(?: one)? to (?:the )?{sm}\b", rest) or \
                re.search(r"\b(?:in )?(?:decreasing|descending|shrinking) (?:order of )?size\b", rest) or \
                re.search(rf"\b(?:the )?{lg}(?: one| bolt| nut| washer)? (?:goes |comes |should go |must go )?first\b", rest) or \
                re.search(rf"\b(?:starting|beginning|start|begin) with (?:the )?{lg}\b", rest) or \
                re.search(rf"\b(?:the )?{sm}(?: one| bolt| nut| washer)? (?:goes |comes |should go |must go )?(?:last|second)\b", rest):
            return ["large", "small"]
        return []

    @staticmethod
    def _merge_references(events: list[Event]) -> list[Event]:
        """'..., the nut first' / 'starting with the bolt' / 'the bolt is handled first': a mention without a
        destination whose only content is an order word, compatible with exactly one other event."""
        out = list(events)
        for ev in list(events):
            if ev.dest.kind or ev.dest.through or ev.dest.onto or ev.dest.through_prev or ev.dest.onto_prev or \
                    ev.ref.other or ev.pronoun_group:
                continue
            w = " " + " ".join(ev.words) + " "
            absolute = re.search(r"\b(?:first|firstly|last|lastly|second|finally|starting with|beginning with|start with|"
                                 r"begin with|to begin|to start|at the end|second place|priority|precedence|prioriti[sz]e|for last|"
                                 r"until last|till last|the (?:very )?end|the very last|can wait)\b", w)
            if not absolute or not set(ev.markers) <= {"adv_first", "adv_last", "adv_later"} or not ev.markers:
                continue
            others = [o for o in out if o is not ev and _compatible(o.ref, ev.ref) and
                      (o.dest.kind or o.dest.through or o.dest.onto or o.dest.through_prev or o.dest.onto_prev)]
            if not others:
                # the referent's destination is shared ("put A and B into their holes, leaving A until the end"):
                # any other compatible mention that is not itself an order-only mention
                others = [o for o in out if o is not ev and _compatible(o.ref, ev.ref) and not o.ref.other and
                          not o.pronoun_group and not set(o.markers) & {"adv_first", "adv_last", "adv_later"}]
            if len(others) != 1:
                continue
            tgt = others[0]
            if "adv_first" in ev.markers:
                tgt.markers.append("adv_first")
            elif "adv_last" in ev.markers or "adv_later" in ev.markers:
                tgt.markers.append("adv_last")
            out.remove(ev)
        return out

    @staticmethod
    def _merge_duplicates(events: list[Event], cons) -> tuple[list[Event], list]:
        has_dest = lambda e: bool(e.dest.kind or e.dest.through or e.dest.onto or e.dest.through_prev or
                                  e.dest.onto_prev)
        parent = list(range(len(events)))
        for i, e in enumerate(events):
            if has_dest(e) or e.ref.other or e.pronoun_group:
                continue
            tg = [j for j, t in enumerate(events) if j > i and has_dest(t) and not t.pronoun_group and
                  _compatible(e.ref, t.ref) and not t.ref.other]
            if len(tg) == 1:
                j = tg[0]
                parent[i] = j
                t = events[j]
                for f in ("size", "degree", "rel", "pose", "designation"):  # keep the richer description
                    if getattr(e.ref, f) and not getattr(t.ref, f):
                        setattr(t.ref, f, getattr(e.ref, f))
        if all(parent[i] == i for i in range(len(events))):
            return events, cons
        keep = [i for i in range(len(events)) if parent[i] == i]
        first_pos = {j: min(i for i in range(len(events)) if parent[i] == j) for j in keep}
        keep.sort(key=lambda j: first_pos[j])
        new_idx = {j: k for k, j in enumerate(keep)}
        out = [events[j] for j in keep]
        cons2 = []
        for a, b, w in cons:
            na, nb = new_idx[parent[a]], new_idx[parent[b]]
            if na != nb:
                cons2.append((na, nb, w))
        for k, e in enumerate(out):
            e.surface = k
        return out, cons2

    @staticmethod
    def _constraints(events: list[Event]) -> list[tuple[int, int, float]]:
        n = len(events)
        cons: list[tuple[int, int, float]] = []
        nums = {i: int(x[4:]) for i, ev in enumerate(events) for x in ev.markers if x.startswith("num_")}
        if len(nums) >= 2:
            for i, j in itertools.permutations(nums, 2):
                if nums[i] < nums[j]:
                    cons.append((i, j, 3.0))
        for i, ev in enumerate(events):
            mk = ev.markers
            others = [j for j in range(n) if j != i]
            if "sub_later" in mk or "sub_earlier" in mk or "sub_earlier_nf" in mk:
                partner = i + 1 if i == 0 else i - 1
                if 0 <= partner < n:
                    later = "sub_later" in mk
                    if events[partner].negated and not ev.negated and "sub_earlier_nf" not in mk:
                        later = not later  # "do not insert the bolt before the nut is seated"
                    if "sub_later" in mk and ("sub_earlier" in mk or "sub_earlier_nf" in mk):
                        later = None
                    if later is True:
                        cons.append((partner, i, 1.0))
                    elif later is False:
                        cons.append((i, partner, 1.0))
            if "adv_first" in mk:
                cons += [(i, j, 1.5) for j in others]
            if "adv_last" in mk:
                cons += [(j, i, 1.5) for j in others]
            if "ana_earlier" in mk and i > 0:
                cons.append((i, i - 1, 2.0))
            if ("adv_later" in mk or "group_after_first" in mk) and i > 0 and "ana_earlier" not in mk:
                cons.append((i - 1, i, 1.2))
        return cons

    @staticmethod
    def _best_order(n: int, cons) -> tuple[list[int], float]:
        if n <= 1:
            return list(range(n)), 0.0
        best, best_key = None, None
        for perm in itertools.permutations(range(n)):
            rank = {e: r for r, e in enumerate(perm)}
            viol = sum(w for a, b, w in cons if rank[a] > rank[b])
            inv = sum(1 for x, y in itertools.combinations(range(n), 2) if rank[x] > rank[y])
            key = (round(viol, 6), inv)
            if best_key is None or key < best_key:
                best, best_key = list(perm), key
        return best, float(best_key[0])


def _compatible(a: PartRef, b: PartRef) -> bool:
    if a.kind != b.kind and "any" not in (a.kind, b.kind) and "one" not in (a.kind, b.kind):
        return False
    for f in ("size", "pose", "designation"):
        if getattr(a, f) and getattr(b, f) and getattr(a, f) != getattr(b, f):
            return False
    if a.rel and b.rel and a.rel[:2] != b.rel[:2]:
        return False
    return True


KNOWN_VERBS = {
    "insert", "inserting", "inserted", "put", "putting", "place", "placing", "placed", "seat", "seating", "seated",
    "set", "setting", "drop", "dropping", "dropped", "move", "moving", "moved", "carry", "carrying", "carried",
    "lay", "laying", "laid", "slide", "sliding", "slid", "stand", "standing", "stood", "push", "pushing", "fit",
    "fitting", "fitted", "slot", "slotting", "slotted", "sit", "sits", "sitting", "take", "taking", "bring",
    "bringing", "pick", "picking", "picked", "lift", "lifting", "grab", "grabbing", "grasp", "transfer", "load",
    "pop", "popping", "lower", "lowering", "rest", "resting", "return", "stow", "store", "plug", "thread", "slip",
    "nest", "park", "position", "mount", "deposit", "get", "getting", "go", "goes", "going", "do", "doing",
    "done", "finish", "finished", "complete", "completed", "install", "installing", "installed", "feed", "drive",
    "guide", "lower", "dock", "fill", "filled", "press", "pressed", "settle", "settled", "leave", "transport",
    "relocate", "shift", "hand", "deliver", "arrange", "orient", "turn", "flip", "rotate", "upend", "tip",
    "make", "ensure", "check", "wait", "start", "begin", "starting", "beginning", "handle", "deal", "need",
    "needs", "should", "must", "will", "can", "is", "are", "be", "been", "has", "have", "had", "lies", "lie",
    "lying", "stands", "seats", "goes", "belongs", "belong", "fits", "matches", "match", "fill", "come", "comes",
    "follow", "follows", "followed", "precede", "precedes", "preceded", "proceed", "continue",
}
MISC_KNOWN = {"head", "heads", "shank", "side", "edge", "table", "up", "down", "please", "carefully", "gently",
              "now", "over", "around", "through", "then", "first", "last", "size", "sizes", "each", "every",
              "own", "matching", "correct", "right", "proper", "respective", "same", "other", "remaining",
              "hex", "hexagonal", "order", "fixture", "tray", "while", "keeping", "keep", "make", "sure",
              "already", "inside", "within", "top", "into", "onto", "once", "when", "until", "after", "before",
              "having", "following", "followed", "prior", "next", "second", "finally", "lastly", "afterwards",
              "but", "and", "or", "also", "both", "either", "one", "ones", "two", "three", "fits", "it", "them",
              "they", "itself", "themselves", "there", "where", "belongs", "away", "from", "near", "close",
              "to", "with", "without", "by", "via", "time", "step", "steps", "way", "end", "start", "begin",
              "corresponding", "appropriate", "suitable", "designated", "is", "are", "be", "done", "complete"}


# ====================================================================== grounding
@dataclass
class _Ctx:
    names: list[str]
    pid: dict[str, str]
    xy: dict[str, np.ndarray]
    pose: dict[str, str]
    goal_parts: set[str]
    tray_xy: np.ndarray
    fixture_xy: np.ndarray


def _kind(pid: str) -> str:
    return KIT[pid]["kind"] if pid in KIT else pid.split("_")[0]


def _size(pid: str) -> float:
    return float(KIT[pid]["volume_m3"])


def _designation_match(pid: str, des: str) -> bool:
    if not des:
        return True
    if "x" in des:
        return pid.endswith("_m" + des)
    return f"_m{des}" in pid or pid.endswith(f"x{des}") or f"_m{des}x" in pid


def _ctx_from_scene(scene: SceneEst) -> _Ctx:
    names = list(scene.parts)
    pid = {n: p.part_id for n, p in scene.parts.items()}
    xy = {n: np.asarray(p.pos, float)[:2] for n, p in scene.parts.items()}
    pose = {n: p.pose for n, p in scene.parts.items()}
    goal_parts = {g.part for g in scene.goals}
    tray = seats_for(scene.fixture)["tray"].xy
    return _Ctx(names, pid, xy, pose, goal_parts, np.asarray(tray, float),
                np.array([scene.fixture.x, scene.fixture.y]))


def _ref_xy(ctx: _Ctx, ref: str) -> np.ndarray | None:
    if ref == "tray":
        return ctx.tray_xy
    if ref == "robot":
        return np.zeros(2)
    if ref == "fixture":
        return ctx.fixture_xy
    cands = [n for n in ctx.names if _kind(ctx.pid[n]) == ref]
    if len(cands) == 1:
        return ctx.xy[cands[0]]
    return None


def ground_ref(ref: PartRef, ctx: _Ctx, taken: set[str] = frozenset(), prefer_goal: bool = True,
               strict: bool = False) -> list[str]:
    """Scene part names matching a part reference, best first (one name when unambiguous)."""
    kind = ref.kind if ref.kind not in ("one",) else "any"
    c = [n for n in ctx.names if kind == "any" or _kind(ctx.pid[n]) == kind]
    if not ref.designation:
        c = [n for n in c if ctx.pid[n] not in CLUTTER_PARTS or n in ctx.goal_parts] or c
    if kind == "any" and not (ref.size or ref.rel or ref.designation):
        c = [n for n in c if n in ctx.goal_parts] or c
    if ref.subset and len(c) > ref.subset[1]:
        srt = sorted(c, key=lambda n: _size(ctx.pid[n]))
        c = srt[:ref.subset[1]] if ref.subset[0] == "small" else (srt[-ref.subset[1]:] if ref.subset[0] == "large"
                                                                 else c)
    if ref.designation:
        c = [n for n in c if _designation_match(ctx.pid[n], ref.designation)]
    if ref.pose:
        cp = [n for n in c if ctx.pose.get(n) == ref.pose]
        c = cp if strict else cp or c
    comparison_count = len(c)
    if ref.other and taken:
        c = [n for n in c if n not in taken]
    if ref.rel:
        rxy = _ref_xy(ctx, ref.rel[0])
        if strict and (rxy is None or len(c) < 2):
            return []
        if rxy is not None and len(c) > 1:
            d = {n: float(np.linalg.norm(ctx.xy[n] - rxy)) for n in c}
            sel = min(c, key=d.get) if ref.rel[1] == "near" else max(c, key=d.get)
            c = [sel] + [n for n in c if n != sel and abs(d[n] - d[sel]) < 0.005]
    if strict and ref.size and not ref.designation and comparison_count < (3 if ref.size == "medium" else 2):
        return []
    if ref.size and len(c) > 1:
        pool = c
        if ref.degree in ("cmp", "pos") and len(c) > 2:
            gp = [n for n in c if n in ctx.goal_parts and n not in taken]
            if len(gp) >= 2:
                pool = gp
        srt = sorted(pool, key=lambda n: _size(ctx.pid[n]))
        if ref.size == "small":
            c = [srt[0]] + [n for n in srt[1:] if _size(ctx.pid[n]) == _size(ctx.pid[srt[0]])]
        elif ref.size == "large":
            c = [srt[-1]] + [n for n in srt[:-1] if _size(ctx.pid[n]) == _size(ctx.pid[srt[-1]])]
        else:
            c = [srt[len(srt) // 2]] if len(srt) % 2 == 1 else srt[len(srt) // 2 - 1: len(srt) // 2 + 1]
    if len(c) > 1 and prefer_goal and ctx.goal_parts:
        c = [n for n in c if n in ctx.goal_parts] or c
    if len(c) > 1 and taken:
        c = [n for n in c if n not in taken] or c
    return c


def needs_reference_view(text, scene, observed_goals=None):
    ctx = _ctx_from_scene(scene)
    parser = Parser()
    parsed = parser.parse(text)
    taken = set()
    for event in [*parser.excluded, *sorted(parsed.events, key=lambda e: e.surface)]:
        if event.negated and not event.exclude:
            continue
        for ref in (event.ref, event.dest.onto, event.dest.through, event.dest.of_part):
            if ref is None or ref.kind not in ("bolt", "nut", "washer"):
                continue
            source_pose = "" if ref is event.ref and event.dest.standing else ref.pose
            eligible = [n for n in ctx.names if _kind(ctx.pid[n]) == ref.kind and
                        (ref.designation or ctx.pid[n] not in CLUTTER_PARTS or n in ctx.goal_parts)]
            if ref.other or ref.rel or (ref.size and ref.degree == "cmp"):
                if len(eligible) < 2:
                    return True
            if ref.rel and _ref_xy(ctx, ref.rel[0]) is None:
                return True
            matches = [n for n in eligible if (not source_pose or ctx.pose[n] == source_pose)
                       and (not ref.designation or _designation_match(ctx.pid[n], ref.designation))]
            if ref.size and ref.degree == "pos" and not ref.designation:
                confirmed = ctx.goal_parts if observed_goals is None else observed_goals
                if len(matches) >= 2:
                    sizes = sorted({_size(ctx.pid[n]) for n in matches})
                elif not ref.other and not ref.rel and any(n in confirmed for n in matches):
                    sizes = [_size(ctx.pid[n]) for n in matches]
                else:
                    # A lone unconfirmed candidate can be an off-camera target's decoy.
                    sizes = sorted({_size(pid) for pid in KIT if _kind(pid) == ref.kind and pid not in CLUTTER_PARTS})
                if sizes:
                    wanted = sizes[{"small": 0, "medium": len(sizes) // 2, "large": -1}[ref.size]]
                    matches = [n for n in matches if _size(ctx.pid[n]) == wanted]
            if ref.other:
                matches = [n for n in matches if n not in taken]
            if len(matches) < (max(2, ref.count) if ref.count != 1 else 1):
                return True
            if ref is event.ref:
                grounded = ground_ref(replace(ref, pose=source_pose), ctx, taken, prefer_goal=False)
                if len(grounded) == 1:
                    taken.add(grounded[0])
    return False


_BORES = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30"}
_HEXES = {"nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36"}
_BORE_BY_SIZE = {"small": "bore_m16", "medium": "bore_m24", "large": "bore_m30", "middle": "bore_m24"}
_HEX_BY_SIZE = {"small": "hex_m24", "medium": "hex_m30", "large": "hex_m36", "middle": "hex_m30"}


def _matching_seat(pid: str, kind: str) -> str:
    if kind in ("hole", "seat") and pid in _BORES:
        return _BORES[pid]
    if kind in ("pocket", "seat") and pid in _HEXES:
        return _HEXES[pid]
    if kind in ("seat", "hole") and pid.startswith("washer"):
        return washer_bore(pid)
    return ""


class LangOrderer:
    """Instruction -> ordered goals. `weights`: path to lang_order.safetensors (optional neural tagger)."""

    def __init__(self, weights: str | os.PathLike | None = None, use_net: bool = True,
                 override_prob: float = 0.97) -> None:
        self.parser = Parser()
        self.override_prob = override_prob
        self.net = None
        self.net_error = ""
        if use_net:
            path = _find_weights(weights)
            if path is not None:
                try:
                    from .lang_order_net import LangOrderTagger
                    self.net = LangOrderTagger(path)
                except Exception as exc:  # torch missing or a bad file: symbolic only
                    self.net, self.net_error = None, f"{type(exc).__name__}: {exc}"
        self.last: Parse | None = None
        self.last_report: dict = {}

    # ------------------------------------------------------------------ parse (+ neural check)
    def parse(self, instruction: str) -> Parse:
        p = self.parser.parse(instruction)
        p.source = "symbolic"
        if self.net is not None and len(p.events) >= 1:
            try:
                nn_out = self.net.predict(p.tokens)
            except Exception as exc:  # never fail the policy on the optional net
                self.net_error = f"{type(exc).__name__}: {exc}"
                nn_out = None
            if nn_out is not None:
                self._fuse(p, nn_out)
        self.last = p
        return p

    def _fuse(self, p: Parse, nn_out: dict) -> None:
        """Neural cross-check on the execution order of the symbolic events. The symbolic order stands
        when it rests on explicit markers; with no marker (or contradicting markers) and words the lexicon
        does not know, a confident neural order wins."""
        rank_prob = nn_out["rank_prob"]  # [T, R]: P(token belongs to the event executed r-th)
        if len(p.events) < 2:
            p.nn_agree = True
            return
        surf = sorted(p.events, key=lambda e: e.surface)
        scores = []
        R = rank_prob.shape[1]
        for perm in itertools.permutations(range(len(surf))):
            if max(perm) >= R:
                continue
            s = 0.0
            for ev, r in zip(surf, perm):
                a, b = ev.ref.span
                s += float(np.log(np.clip(rank_prob[a:b, r].mean(), 1e-6, 1.0)))
            scores.append((s, perm))
        if not scores:
            return
        scores.sort(key=lambda x: -x[0])
        best = scores[0][1]
        z = np.array([s for s, _ in scores])
        prob = float(np.exp(z[0] - np.logaddexp.reduce(z)))
        nn_order = [surf[i] for i in sorted(range(len(surf)), key=lambda i: best[i])]
        agree = [e.surface for e in nn_order] == [e.surface for e in p.events]
        p.nn_agree, p.nn_prob = agree, prob
        if agree:
            return
        if p.confidence == "conflict" and prob >= self.override_prob:
            p.events = nn_order
            p.source = "neural"
            p.confidence = "neural"

    # ------------------------------------------------------------------ grounding
    def ground(self, instruction: str, scene: SceneEst) -> Parse:
        p = self.parse(instruction)
        ctx = _ctx_from_scene(scene)
        taken: set[str] = set()
        prev_seat = ""
        by_surface = sorted(p.events, key=lambda e: e.surface)
        # parts first, in written order (so "the other bolt" excludes the earlier mention)
        for ev in by_surface:
            ev.candidates = ground_ref(ev.ref, ctx, taken)
            ev.part = ev.candidates[0] if ev.candidates else ""
            if ev.part and len(ev.candidates) == 1:
                taken.add(ev.part)
        for ev in by_surface:
            if ev.part and len(ev.candidates) > 1:
                rest = [n for n in ev.candidates if n not in taken]
                if rest:
                    ev.part = rest[0]
                taken.add(ev.part)
        # destinations, in execution order ("that hole" = the previous event's seat)
        for ev in p.events:
            d = ev.dest
            pid = ctx.pid.get(ev.part, "")
            seat, on, pose = "", "", ""
            if d.onto is not None:
                cands = ground_ref(d.onto, ctx, set(), prefer_goal=False)
                cands = [c for c in cands if c != ev.part] or cands
                on = cands[0] if cands else ""
            if d.through is not None or d.through_prev:
                if d.through is not None:
                    cands = [c for c in ground_ref(d.through, ctx, set(), prefer_goal=False) if c != ev.part]
                    on = cands[0] if cands else ""
                else:
                    prev_w = next((e.part for e in p.events if e is not ev and _kind(ctx.pid.get(e.part, "nut_m24"))
                                   == "washer"), "")
                    on = prev_w
            if on and len(ev.candidates) > 1 and pid.startswith("bolt"):
                # A named washer on a known bore supplies the referent for
                # "the bolt". Keep all explicit size or spatial restrictions.
                support_seat = next((e.seat for e in p.events if e.part == on and e.seat), "")
                target = scene.seats.get(support_seat)
                if target and ctx.pid.get(on, "").startswith("washer"):
                    matches = [name for name in ev.candidates if ctx.pid.get(name, "").startswith("bolt")
                               and fits_seat(ctx.pid[name], target) and fits_bolt_washer(ctx.pid[name], ctx.pid[on])]
                    if len(matches) == 1:
                        ev.part = matches[0]
                        pid = ctx.pid[ev.part]
            if d.kind == "tray":
                seat = "tray"
                pose = "standing" if d.standing and pid.startswith("bolt") else ""
            elif d.kind in ("hole", "pocket", "seat"):
                if d.same_as_prev and prev_seat:
                    seat = prev_seat
                elif d.designation:
                    seat = ("bore_m" if d.kind == "hole" or (d.kind == "seat" and pid.startswith("bolt")) else "hex_m") \
                        + d.designation.split("x")[0]
                    if seat not in scene.seats:
                        seat = ""
                elif d.of_part is not None:
                    oc = ground_ref(d.of_part, ctx, set(), prefer_goal=False)
                    seat = _matching_seat(ctx.pid[oc[0]], "seat") if oc else ""
                elif d.size in ("small", "large", "medium", "middle"):
                    seat = (_BORE_BY_SIZE if d.kind == "hole" or (d.kind == "seat" and pid.startswith("bolt"))
                            else _HEX_BY_SIZE)[d.size]
                else:
                    seat = _matching_seat(pid, d.kind) if pid else ""
                    if not seat and on:
                        seat = prev_seat
            elif not d.kind and on and _kind(ctx.pid.get(on, "nut_m24")) == "bolt" and pid.startswith("washer"):
                seat = ""  # washer onto a standing bolt
            elif not d.kind and pid:
                seat = _matching_seat(pid, "seat")
            if on and _kind(ctx.pid.get(on, "nut_m24")) == "washer" and not seat:
                seat = next((e.seat for e in p.events if e.part == on and e.seat), "") or _matching_seat(pid, "hole")
            ev.seat, ev.on, ev.pose = seat, on, pose
            if seat:
                prev_seat = seat
        # washer over "the hole" with a bolt going through it: the bolt's hole
        for ev in p.events:
            if ctx.pid.get(ev.part, "").startswith("washer") and ev.dest.kind == "hole" and \
                    ev.dest.size in ("", "matching") and not ev.dest.of_part and not ev.dest.designation:
                bolt = next((e for e in p.events if e.on == ev.part and ctx.pid.get(e.part, "").startswith("bolt")),
                            None)
                if bolt is not None:
                    ev.seat = _BORES.get(ctx.pid[bolt.part], ev.seat)
                    if bolt.dest.same_as_prev or bolt.dest.size in ("", "matching"):
                        bolt.seat = ev.seat
        self.last = p
        return p

    def goals_from_text(self, instruction: str, scene: SceneEst) -> list[GoalEst]:
        p = self.ground(instruction, scene)
        out = []
        for ev in p.events:
            if not ev.part:
                continue
            out.append(GoalEst(part=ev.part, seat=ev.seat, on=ev.on, pose=ev.pose))
        return stack_order(out)

    # ------------------------------------------------------------------ ordering perception goals
    def order_goals(self, instruction: str, scene: SceneEst, *, fix_parts: bool = True) -> list[GoalEst]:
        """`scene.goals` (any order) in the instruction's execution order, base-before-stack."""
        goals = list(scene.goals)
        if not goals:
            return []
        try:
            p = self.ground(instruction, scene)
        except Exception as exc:  # never fail the policy on parsing
            self.last_report = {"error": f"{type(exc).__name__}: {exc}"}
            return stack_order(goals)
        ev = p.events
        if not ev:
            self.last_report = {"confidence": p.confidence, "matched": []}
            return stack_order(goals)
        pid = {n: q.part_id for n, q in scene.parts.items()}
        best, best_s = _assign(goals, ev, pid)
        n_g, n_e = len(goals), len(ev)
        rank = {}
        for gi, e_i in enumerate(best):
            rank[gi] = (e_i if e_i is not None else n_e + gi)
        ordered_idx = sorted(range(n_g), key=lambda gi: (rank[gi], gi))
        out = [goals[gi] for gi in ordered_idx]
        # A plain conjunction permits either sequence. Finish the larger
        # standing-bolt swing before seating a neighbouring precision pocket.
        if (len(out)==2 and any(g.pose=="standing" and g.seat=="tray" for g in out)
                and any(g.seat.startswith("hex_") for g in out)
                and re.search(r"\band\b", instruction,re.I)
                and not re.search(r"\b(first|before|after|afterwards|then|next|last|finally|once|followed|until)\b",
                                  instruction,re.I)):
            out.sort(key=lambda g:g.pose!="standing")
        out = stack_order(out)
        self.last_report = {"confidence": p.confidence, "source": p.source, "score": best_s,
                            "matched": [(goals[gi].part, None if best[gi] is None else ev[best[gi]].part)
                                        for gi in range(n_g)],
                            "order": [g.part for g in out]}
        return out

    def reconcile(self, instruction: str, scene: SceneEst) -> list[GoalEst]:
        """Perception goals (from the goal images) + text goals -> one ordered goal list.

        * a placement the text grounds unambiguously (one candidate part, a resolved seat / stack) but the goal
          images missed is added (a part hidden or dropped in every goal view);
        * a bolt / nut put in a hole / pocket that does not fit it moves to the seat the text names; a washer
          moves to the hole the text names explicitly, or to the hole of the bolt the text puts through it;
        * when every text event matched a perception goal, further perception goals are dropped (a gross
          error, or a decoy seen "seated": a decoy in a seat zeroes the episode);
        * then `order_goals` orders the merged list.
        """
        goals = [GoalEst(g.part, g.seat, g.on, g.pose) for g in scene.goals]
        added, fixed, dropped = [], [], []
        try:
            p = self.ground(instruction, scene)
        except Exception as exc:
            self.last_report = {"error": f"{type(exc).__name__}: {exc}"}
            return stack_order(goals)
        pid = {n: q.part_id for n, q in scene.parts.items()}
        assign, _ = _assign(goals, p.events, pid) if goals else ((), 0.0)
        match_g: dict[int, GoalEst] = {}  # event index -> matched perception goal object
        for gi, e_i in enumerate(assign):
            if e_i is not None and _match_score(goals[gi], p.events[e_i], pid) > 0:
                match_g[e_i] = goals[gi]
        # drop perception goals the instruction does not account for
        if p.events and len(match_g) == len(p.events) and p.confidence != "conflict" and len(goals) > len(p.events):
            keep = {id(g) for g in match_g.values()}
            dropped = [(g.part, g.seat, g.on, g.pose) for g in goals if id(g) not in keep]
            goals = [g for g in goals if id(g) in keep]
        have = {g.part for g in goals}
        placeholder_kinds = {_kind(g.part.split("#")[0]) for g in goals if g.part not in pid and
                             g.part.split("#")[0] in KIT}
        for e_i, ev in enumerate(p.events):
            g = match_g.get(e_i)
            if g is not None:
                gp = _goal_pid(g, pid)
                d = ev.dest
                matched = bool(re.search(r"\b(?:matching|own)\b", " ".join(ev.words)))
                named = bool(d.designation or d.of_part or d.size and (d.size != "matching" or matched))
                if (g.part == ev.part and g.seat and g.seat != "tray" and g.seat != ev.seat and named
                        and ev.seat in scene.seats and gp and gp.startswith(("bolt", "nut"))):
                    fixed.append((g.part, g.seat, ev.seat))
                    g.seat = ev.seat
                explicit = bool(d.designation or d.of_part is not None or d.size in ("small", "large", "medium",
                                                                                      "middle"))
                if gp.startswith("washer") and ev.seat.startswith("bore") and g.seat.startswith("bore") and \
                        g.seat != ev.seat and explicit:
                    fixed.append((g.part, g.seat, ev.seat))
                    g.seat = ev.seat
                continue
            if not ev.part or len(ev.candidates) != 1 or not (ev.seat or ev.on) or ev.part in have:
                continue
            if any(g.part.split("#")[0] == pid.get(ev.part) for g in goals):
                continue
            if (ev.ref.size or ev.ref.rel or ev.ref.other) and ev.ref.kind in placeholder_kinds | {"any", "one"}:
                continue  # a comparison against parts the current views missed: not safe
            if len(goals) >= len(p.events):
                continue
            g = GoalEst(ev.part, ev.seat, ev.on, ev.pose)
            goals.append(g)
            match_g[e_i] = g
            added.append((ev.part, ev.seat, ev.on, ev.pose))
            have.add(ev.part)
        # the goal images put a part the instruction never mentions where the instruction names another part of
        # the same kind (e.g. a seated bolt snapped to the neighbouring hole, naming the decoy): follow the text
        mentioned = {ev.part for ev in p.events if ev.part and len(ev.candidates) == 1}
        goal_parts = {g.part for g in goals}
        for e_i, g in list(match_g.items()):
            ev = p.events[e_i]
            if not ev.part or len(ev.candidates) != 1 or g.part == ev.part or g.part in mentioned or \
                    ev.part in goal_parts or _kind(pid.get(ev.part, "nut_m24")) != _kind(_goal_pid(g, pid) or "x_"):
                continue
            if g.part not in pid or (ev.ref.size or ev.ref.rel or ev.ref.other) and \
                    _kind(pid[ev.part]) in placeholder_kinds:
                continue  # the text compared against an incomplete set of parts: perception stands
            if not (ev.seat or ev.on):
                continue
            fixed.append((g.part, g.seat, ev.part, ev.seat))
            g.part, g.seat, g.on, g.pose = ev.part, ev.seat or g.seat, ev.on or g.on, ev.pose or g.pose
            goal_parts = {h.part for h in goals}
        # a bolt the text puts through the washer: the washer lies over that bolt's hole
        for e_i, g in match_g.items():
            ev = p.events[e_i]
            if (ev.dest.through is not None or ev.dest.through_prev) and g.seat.startswith("bore"):
                w = next((h for h in goals if _goal_pid(h, pid).startswith("washer")), None)
                if w is not None and w.seat.startswith("bore") and w.seat != g.seat:
                    fixed.append((w.part, w.seat, g.seat))
                    w.seat = g.seat
        link_stacks(goals, pid)
        scene2 = SceneEst(scene.fixture, scene.parts, goals, scene.obstacles)
        out = self.order_goals(instruction, scene2)
        self.last_report = dict(self.last_report, added_from_text=added, seat_fixed_from_text=fixed,
                                dropped_by_text=dropped)
        return out

    def apply(self, scene: SceneEst, instruction: str) -> SceneEst:
        """The scene with its goals ordered (in place) and returned."""
        scene.goals = self.order_goals(instruction, scene)
        return scene


def _goal_pid(g: GoalEst, pid: dict[str, str]) -> str:
    return pid.get(g.part, "") or (g.part.split("#")[0] if g.part.split("#")[0] in KIT else "")


def _assign(goals: list[GoalEst], ev: list[Event], pid: dict[str, str]) -> tuple[tuple, float]:
    """Best one-to-one assignment goal -> event index (or None)."""
    # size rank of each goal among the goals of its kind (lets "the smallest bolt" pick between goals whose
    # parts the current views did not ground)
    rank = {}
    for gi, g in enumerate(goals):
        gp = _goal_pid(g, pid)
        if not gp:
            continue
        same = sorted({_goal_pid(h, pid) for h in goals if _goal_pid(h, pid) and _kind(_goal_pid(h, pid)) == _kind(gp)},
                      key=_size)
        if len(same) >= 2:
            rank[gi] = "small" if gp == same[0] else ("large" if gp == same[-1] else "medium")
    from functools import lru_cache
    scores = []
    for gi,g in enumerate(goals):
        row=[]
        for e in ev:
            score=_match_score(g,e,pid)
            if not e.part and e.ref.size and gi in rank:
                score += 2.0 if rank[gi] == e.ref.size else -2.0
            row.append(score)
        scores.append(row)

    @lru_cache(maxsize=None)
    def best(gi,used):
        if gi==len(goals):
            return (), 0.
        winner, value = (), -float("inf")
        for i in range(len(ev)+1):
            missing = i == len(ev)
            if not missing and used & (1 << i):
                continue
            tail, total = best(gi+1, used if missing else used | (1 << i))
            total += -1. if missing else scores[gi][i]
            if total > value:
                winner, value = (None if missing else i,)+tail, total
        return winner, value
    return best(0,0)


def _match_score(g: GoalEst, ev: Event, pid: dict[str, str]) -> float:
    s = 0.0
    gp = pid.get(g.part, "") or (g.part.split("#")[0] if g.part.split("#")[0] in KIT else "")
    gk = _kind(gp) if gp else ""
    if ev.part and ev.part == g.part:
        s += 10.0
    elif ev.part and gp and pid.get(ev.part) == gp:
        s += 8.0
    elif ev.candidates and g.part in ev.candidates:
        s += 6.0
    elif ev.ref.kind in ("any", "one") or ev.ref.kind == gk:
        s += 3.0
        if not ev.part and gp and ev.ref.designation and _designation_match(gp, ev.ref.designation):
            s += 2.0
    else:
        s -= 6.0
    if g.seat and ev.seat:
        s += 3.0 if g.seat == ev.seat else (-1.0 if _seat_family(g.seat) == _seat_family(ev.seat) else -3.0)
    elif g.seat and ev.dest.kind:
        s += 1.0 if _seat_family(g.seat) == ev.dest.kind or ev.dest.kind == "seat" else -2.0
    if g.on and ev.on:
        s += 2.0 if g.on == ev.on else -1.0
    elif bool(g.on) != bool(ev.on or ev.dest.through or ev.dest.onto or ev.dest.through_prev):
        s -= 1.0
    return s


def _seat_family(seat: str) -> str:
    return "tray" if seat == "tray" else ("hole" if seat.startswith("bore") else "pocket")


def link_stacks(goals: list[GoalEst], pid: dict[str, str]) -> None:
    """A bolt goal in a hole that a washer goal lies over goes `on` that washer (in place)."""
    def kind(name: str) -> str:
        p = pid.get(name) or name.split("#")[0]
        return KIT[p]["kind"] if p in KIT else ""
    for g in goals:
        if g.seat.startswith("bore") and not g.on and kind(g.part) == "bolt":
            w = next((h for h in goals if h.seat == g.seat and h is not g and kind(h.part) == "washer"
                      and fits_bolt_washer(pid.get(g.part, g.part.split("#")[0]), pid.get(h.part, h.part.split("#")[0]))), None)
            if w is not None:
                g.on = w.part


def stack_order(goals: list[GoalEst]) -> list[GoalEst]:
    """Stable topological order: a goal whose `on` is another goal's part goes after that goal."""
    out: list[GoalEst] = []
    rem = list(goals)
    while rem:
        for g in rem:
            if not (g.on and any(h is not g and h.part == g.on for h in rem)):
                out.append(g)
                rem.remove(g)
                break
        else:
            out.extend(rem)
            break
    return out


def _find_weights(weights) -> Path | None:
    cands = []
    if weights:
        cands.append(Path(weights))
    env = os.environ.get("RC_WEIGHTS_DIR")
    if env:
        cands += [Path(env) / "lang_order.safetensors", Path(env) / "lang" / "lang_order.safetensors"]
    cands += [Path("/weights/lang_order.safetensors"), Path(__file__).resolve().parent / "lang_order.safetensors"]
    for c in cands:
        if c.is_file():
            return c
    return None


_DEFAULT: LangOrderer | None = None


def default_orderer() -> LangOrderer:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = LangOrderer()
    return _DEFAULT


def order_goals(instruction: str, scene: SceneEst) -> list[GoalEst]:
    return default_orderer().order_goals(instruction, scene)


def stacking_hint(instruction: str) -> bool:
    """Whether the instruction stacks parts (a bolt through a washer, a washer onto a bolt): the goal
    wrist view of a stacked task is captured with wrist_3 - 0.4 (kinematics.GOAL_ARM_Q note)."""
    try:
        return Parser().parse(instruction).stacking
    except Exception:
        t = instruction.lower()
        return bool(re.search(r"through (?:the|a|it)|onto the .*bolt|over the .*bolt|around the .*bolt", t))


def survey_requirements(instruction: str) -> tuple[int, dict[str, int]]:
    """Minimum visible candidates needed to resolve the positive action references."""
    events = [e for e in Parser().parse(instruction).events if not (e.negated or e.exclude or e.describe)]
    ranks = {}
    for event in events:
        ref = event.ref
        if ref.kind in ("bolt", "nut", "washer") and ((ref.size and not ref.designation and ref.degree != "pos")
                                                     or ref.rel or ref.other or ref.count != 1):
            count = 3 if ref.size == "medium" or ref.subset else 2
            ranks[ref.kind] = max(ranks.get(ref.kind, 0), count)
    count = len(events)
    collective = re.search(r"\b(?:each|every) (bolt|nut|washer)\b", instruction, re.I)
    if collective and not re.search(r"\bexcept\b", instruction, re.I):
        kind = collective[1].lower()
        ranks[kind] = max(ranks.get(kind, 0), 2)
        count = max(count, 2)
    if re.search(r"\b(?:both|remaining|second)\b", instruction, re.I) and events:
        count = max(count, 2)
    return count, ranks

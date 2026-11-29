"""Ground part selection and destinations against observed parts and visual goal hypotheses."""
from __future__ import annotations

import re
from pathlib import Path

from .lang_order import LangOrderer, stack_order, unfront_destination
from .scene import GoalEst, SceneEst, fits_bolt_washer, fits_seat
from .spatial_instruction import CLUTTER, LEAVE_RE, NEG_RE, _clauses, _selector, parse, resolve, select


def temporal_clauses(text):
    """For an explicit two-clause construction, return prerequisite and successor text."""
    text = text.strip().rstrip(".!?")
    infix = re.search(r"\b(?:subsequent to|preceded by|upon|following|once)\b", text, re.I)
    if infix and infix.start() and re.search(r"\b(?:bolt|nut|washer)\b", text[:infix.start()], re.I):
        return text[infix.end():], text[:infix.start()]
    precedes = re.search(r"\bprecedes?\b", text, re.I)
    if precedes:
        return text[:precedes.start()], text[precedes.end():]
    clauses = re.split(r"[.;,]|\bthen\b", text, maxsplit=1, flags=re.I)
    if len(clauses) == 2:
        first, second = clauses
        if re.search(r"\b(?:save|reserve|leave|keep)\b.*\bfor last\b|\bfinish (?:by|with)\b", first, re.I):
            return second, first
        if re.search(r"^\s*(?:start with|begin with|with|upon|following|once|subsequent to)\b", first, re.I):
            return first, second
    return ()


def named_temporal_order(text, chosen, parts):
    if len(chosen) != 2:
        return []
    resolved = []
    for clause in temporal_clauses(text):
        matches = []
        for goal in chosen:
            part = parts[goal.part]
            for mention in re.finditer(r"\b(?:m(\d+)(?:x\d+)?\s+)?(bolt|washer|nut)\b", clause, re.I):
                if mention[2].lower() == part.kind and (not mention[1] or
                        part.part_id.split("_m")[1].split("x")[0] == mention[1]):
                    matches.append(goal)
        if len(matches) != 1:
            return []
        resolved.append(matches[0])
    return resolved if len(resolved) == 2 and resolved[0].part != resolved[1].part else []


def normalize_goal_text(text, parts):
    """Put fronted destinations after the verb and resolve explicit size ranks against the visible kit."""
    text = re.sub(r"\bbasket\b", "tray", text, flags=re.I)
    text = re.sub(r"\b(middle|medium)(bolt|nut)\b", r"\1 \2", text, flags=re.I)
    text = re.sub(r"\b(?:threaded end|shank|shaft|tip) (?:pointing|facing|points) (?:up|upwards)\b",
                  "upright", text, flags=re.I)
    text = re.sub(r"\b(?:along|together) with (?:the )?", "and the ", text, flags=re.I)
    text = re.sub(r"\bleave (the [^,;.]+?) standing\b", r"place \1 upright", text, flags=re.I)
    text = re.sub(r",?\s+and afterwards\b", ", then", text, flags=re.I)
    shared_seat = re.search(r"\b((?:in|into|onto) (?:the |its )?(?:matching )?(?:tray|hex pocket|pocket|bore|hole))"
                            r"\s+and do the same (?:with|for) (the [\w -]+)[.!]?\s*$", text, re.I)
    if shared_seat:
        text = text[:shared_seat.start()] + f"{shared_seat[1]} and put {shared_seat[2].strip()} {shared_seat[1]}."
    other = re.fullmatch(r"\s*(?:leave|keep) (.+?) (?:on the table|untouched|alone)[.;,]\s*"
                         r"(?:put|place|seat) the other (nut|bolt|washer) (.+)", text, re.I)
    if other:
        excluded = set(re.findall(r"\bm(\d+)(?:x\d+)?\b", other[1], re.I))
        kind = other[2].lower()
        remaining = [p for p in parts if p.kind == kind and p.part_id not in CLUTTER and
                     p.part_id.split("_m")[1].split("x")[0] not in excluded]
        eligible = {p.part_id for p in remaining}
        if excluded and len(eligible) == 1:
            size = next(iter(eligible)).split("_m")[1].split("x")[0]
            return f"Place the M{size} {kind} {other[3]}"
    text = unfront_destination(text)
    standing = re.fullmatch(r"\s*stand\s+(.+?)\s+in\s+(the\s+tray)\s*[.!]?\s*", text, re.I)
    if standing:
        text = f"Place {standing[1]} in {standing[2]} standing upright."
    ranked = re.fullmatch(r"\s*(?:put|place|seat|insert)\s+(?:(?:the )?two (smaller|larger) (bolts|nuts)|"
                          r"(?:every|all) (bolts?|nuts?) except the (smallest|largest)(?: one| bolt| nut)?|"
                          r"both the smallest and largest (bolts|nuts)) (?:in|into) (?:their|the) matching (?:hex )?(holes|pockets)[.!]?\s*", text, re.I)
    if ranked:
        kind = (ranked[2] or ranked[3] or ranked[5]).rstrip("s").lower()
        sizes = sorted({int(p.part_id.split("_m")[1].split("x")[0]) for p in parts if p.kind==kind})
        standard=({16,24,30} if kind=="bolt" else {24,30,36})
        if standard.issubset(sizes):sizes=sorted(standard)
        if len(sizes)==3:
            subset_sizes = [sizes[0],sizes[-1]] if ranked[5] else (sizes[:2] if (ranked[1] or ranked[4]).lower() in ("smaller","largest") else sizes[1:])
            seat = "hole" if kind=="bolt" else "hex pocket"
            return " and ".join(f"put the M{n} {kind} in its matching {seat}" for n in subset_sizes)+"."
    subset = re.fullmatch(r"\s*(?:put|place)\s+(?:the two (smaller|larger) (bolts|nuts)|"
                          r"all (bolts|nuts) except the (largest|smallest)(?: bolt| nut)?)"
                          r"\s+in(?:to)? the tray[.!]?\s*", text, re.I)
    middle = re.search(r"\b(?:middle|medium) (bolt|nut)\b", text, re.I)
    if not (subset or middle):
        return text
    kind = (subset[2] or subset[3])[:-1].lower() if subset else middle[1].lower()
    sizes = sorted(int(p.part_id.split("_m")[1].split("x")[0]) for p in parts if p.kind == kind)
    if len(sizes) != 3 or len(set(sizes)) != 3:
        return text
    if subset:
        small = (subset[1] or subset[4]).lower() in ("smaller", "largest")
        return " and ".join(f"put the M{n} {kind} in the tray" for n in (sizes[:2] if small else sizes[1:])) + "."
    return text[:middle.start()] + f"M{sizes[1]} {kind}" + text[middle.end():]


class InstructionOrderer:
    def __init__(self, weights_dir, log=None):
        self.weights_dir = Path(weights_dir)
        self.log = log or (lambda *a: None)
        self.last = {}

    def load(self):
        from .llm_grounder import LLMGrounder
        tagger = self.weights_dir / "lang_order.safetensors"
        self.rules = LangOrderer(weights=tagger, use_net=tagger.is_file())
        self.llm = LLMGrounder(self.weights_dir.parent / "lang_llm").load()
        return self

    def order(self, instruction: str, scene: SceneEst, occupied=None):
        seats = scene.seats
        def valid(g):
            p = scene.parts.get(g.part)
            if p is None or g.pose and (g.seat != "tray" or p.kind != "bolt"):
                return False
            if g.on and (g.on not in scene.parts or {p.kind, scene.parts[g.on].kind} != {"bolt", "washer"}):
                return False
            if g.on:
                other = scene.parts[g.on]
                bolt, washer = (p, other) if p.kind == "bolt" else (other, p)
                if not fits_bolt_washer(bolt.part_id, washer.part_id):
                    return False
            return (g.seat in seats and fits_seat(p.part_id, seats[g.seat])) or (not g.seat and bool(g.on))
        blocked = re.search(r"\b(?:leave|keep) (.+?) (?:on the table|untouched|alone)[.;,]\s*"
                            r"(?:put|place|seat) the other (nut|bolt|washer)\b", instruction, re.I)
        if blocked:
            excluded = set(re.findall(r"\bm(\d+)(?:x\d+)?\b", blocked[1], re.I))
            kind = blocked[2].lower()
            eligible = [p for p in scene.parts.values() if p.kind == kind and p.part_id not in CLUTTER and
                        p.part_id.split("_m")[1].split("x")[0] not in excluded]
            if not eligible:
                self.last = {"source":"unseen reference", "only_exclusions":True, "resolved":[]}
                return []
            if len({p.part_id for p in eligible}) == 1:
                instruction = normalize_goal_text(instruction, scene.parts.values())
                ids = {p.name for p in eligible}
                scene = SceneEst(scene.fixture, {p.name:p for p in eligible},
                                 [g for g in scene.goals if g.part in ids], scene.obstacles)
                occupied = None
        # Restrict a single unqualified reference to the independently observed moving
        # instance. Spatial, temporal and model readers all receive the same source set.
        if occupied:
            selected = {k:g for k,g in occupied.items() if valid(g)}
            if selected:
                parts = {n:p for n,p in scene.parts.items() if p.kind not in selected or selected[p.kind].part == n}
                goals = [g for g in scene.goals if g.part in parts and scene.parts[g.part].kind not in selected]
                scene = SceneEst(scene.fixture, parts, goals + list(selected.values()), scene.obstacles)
        visual = {g.part: g for g in scene.goals if valid(g)}
        if not instruction.strip() or re.fullmatch(r".*\b(?:goal|reference|target) (?:photo|image|picture)\b[.! ]*",
                                                   instruction, re.I) and not parse(instruction).goals:
            if len(visual) > 1 and not any(g.on for g in visual.values()):
                # There is no temporal evidence in this instruction. Keep the
                # independently observed placement set when consulting the model.
                query = SceneEst(scene.fixture, scene.parts, [])
                ordered = self.llm.select_and_order_goals(instruction, query, list(visual.values()))
                if instruction.strip() and set(visual) == {g.part for g in ordered}:
                    self.last = {"source":"image+model-order", "resolved":[g.part for g in ordered]}
                    return stack_order([visual[g.part] for g in ordered])
            self.last = {"source": "image", "resolved": list(visual)}
            return stack_order(list(visual.values()))
        text = normalize_goal_text(instruction, scene.parts.values())
        reading = self._rules(text, SceneEst(scene.fixture, scene.parts, [], scene.obstacles))
        if self.last.get("only_exclusions") and re.match(r"^\s*(?:do not|don't|never|ignore|leave|keep)\b", text, re.I):
            remaining = self._rules(text, scene)
            if len(remaining) > 1 and not any(g.on for g in remaining):
                query = SceneEst(scene.fixture, scene.parts, [])
                ordered = self.llm.select_and_order_goals(text, query, remaining)
                if {g.part for g in remaining} == {g.part for g in ordered}:
                    return stack_order(ordered)
            return remaining
        rules = {g.part: g for g in reading if valid(g)}
        def key(g):
            return (g.part, g.seat, g.on, g.pose) if g else None
        explicit_clauses = parse(text).goals
        model = {}
        def finish(gs, source):
            chosen = [g for g in gs if g and valid(g)]
            if len(explicit_clauses) == 1 and len(re.findall(r"\b(?:bolt|nut|washer)\b", text, re.I)) == 1:
                selector = explicit_clauses[0].sel
                if selector.size and selector.kind and not selector.every:
                    chosen = [g for g in chosen if scene.parts[g.part].kind != selector.kind
                              or scene.parts[g.part].part_id.split("_")[1].split("x")[0] == selector.size]
            for i, g in enumerate(chosen):
                v = visual.get(g.part)
                if v and v.pose == "standing" and g.seat == v.seat == "tray" and not g.pose:
                    chosen[i] = GoalEst(g.part, g.seat, g.on, "standing")
            for kind, measured in (occupied or {}).items():
                if not valid(measured):
                    continue
                chosen = [g for g in chosen if scene.parts[g.part].kind != kind]
                chosen.append(measured)
            washers = {g.seat: g.part for g in chosen if g.seat.startswith("bore") and scene.parts[g.part].kind == "washer"}
            for i, g in enumerate(chosen):
                if g.seat in washers and scene.parts[g.part].kind == "bolt" and not g.on:
                    chosen[i] = GoalEst(g.part, g.seat, washers[g.seat], g.pose)
            if len(chosen) > 1:
                chosen = self.rules.order_goals(text, SceneEst(scene.fixture, scene.parts, chosen), fix_parts=False)
                if not any(g.on for g in chosen):
                    explicit_order = named_temporal_order(instruction, chosen, scene.parts)
                    if explicit_order:
                        chosen = explicit_order
                    elif (model and set(model) == {g.part for g in chosen} and
                          self.rules.last.confidence not in ("explicit", "neural") and
                          not re.search(r"\band\b", text, re.I)):
                        by_part = {g.part:g for g in chosen}
                        chosen = [by_part[n] for n in model]
            self.last = {"source": source, "resolved": [g.part for g in chosen]}
            return stack_order(chosen)
        agree = bool(rules) and {key(g) for g in rules.values()} == {key(g) for g in visual.values()}
        if agree and (len(rules) == 1 or any(g.on for g in rules.values())):
            return finish(reading, "rules+image")
        # Small kit objects can be either targets or clutter. Keep them when named,
        # pictured in a seat, or the only observed member of their kind.
        model_parts = {n: p for n, p in scene.parts.items() if p.part_id not in CLUTTER or n in visual or n in rules
                       or not any(q.kind == p.kind and q.part_id not in CLUTTER for q in scene.parts.values())}
        query = SceneEst(scene.fixture, model_parts, [])
        if agree:
            model = {g.part:g for g in self.llm.select_and_order_goals(instruction, query, list(rules.values()))}
            return finish(reading, "rules+model-order+image")
        model = {g.part: g for g in self.llm.select_and_order_goals(text, query) if valid(g)}
        spatial = parse(text)
        explicit = {g.part: g for clause in spatial.goals if clause.seat_size or clause.pose
                    for g in resolve(type(spatial)([clause]), list(model_parts.values()), scene.seats)}
        open_seat = re.search(r"\b(?:open|vacant|empty) (?:round |hex(?:agonal)? )?(hole|bore|pocket|recess|socket)\b",
                              text, re.I)
        result = []
        for name in dict.fromkeys([*model, *rules, *visual]):
            r, m, v = rules.get(name), model.get(name), visual.get(name)
            if v and scene.parts[name].conf < .5 and any(p.name != name and p.part_id == scene.parts[name].part_id
                    and p.conf > 1.5 and p.name in rules for p in model_parts.values()) and name not in rules:
                pick = None
            elif name in explicit and r is not None and (r.seat, r.pose) == (explicit[name].seat, explicit[name].pose):
                pick = r
            elif (v and v.seat and v.seat != "tray" and r and r.seat and r.seat != "tray"
                  and name not in explicit and not re.search(r"\b(?:matching|own)\b", text, re.I)
                  and not (r.on or v.on) and v.seat.split("_")[0] == r.seat.split("_")[0]):
                pick = v
            elif open_seat and v and v.seat and (r or m) and not v.on:
                pick = v
            elif r is not None and key(r) == key(v) or m is not None and key(m) == key(v):
                pick = v
            elif v and v.seat and r and m and v.seat != r.seat and v.seat != m.seat and not (r.on or m.on):
                # Unqualified "the open hole" does not specify a nominal-size match.
                pick = v if not re.search(r"\b(?:matching|own)\b", text, re.I) else m
            elif r and m and key(r) == key(m):
                pick = r
            elif m is not None:
                pick = m
            elif v and not rules and not re.search(r"\b(?:do not|never|untouched|leave alone)\b", text, re.I):
                pick = v
            elif not model or r and (v or name in explicit):
                pick = r or v
            else:
                pick = None
            if pick is not None:
                result.append(pick)
        return finish(result, "rules+model+image")

    def _rules(self, instruction: str, scene: SceneEst):
        original = instruction
        instruction = normalize_goal_text(instruction, scene.parts.values())
        plural = re.search(r"\b(?:two (?:smaller|larger) (bolts|nuts)|(?:all|every) (bolts?|nuts?) except)\b",original,re.I)
        if plural and instruction == original:
            kind=(plural[1] or plural[2]).lower().rstrip("s")
            visible=[g for g in scene.goals if g.part in scene.parts and scene.parts[g.part].kind==kind]
            if len(visible)==2 and len({g.part for g in visible})==2 and all(g.seat for g in visible):
                self.last={"source":"plural+vision","resolved":[g.part for g in visible]}
                return stack_order(visible)
        parsed = parse(instruction)
        if original!=instruction and ("matching" in original.lower() or "in the tray" in original.lower()) and re.search(r"\btwo |\bexcept |\bsmallest and largest",original,re.I):
            resolved=resolve(parsed,list(scene.parts.values()),scene.seats)
            if len(resolved)==2 and len({g.part for g in resolved})==2:
                self.last={"source":"ranked visible sizes","resolved":[g.part for g in resolved]}
                return stack_order(resolved)
        visual = {g.part: g for g in scene.goals}
        # With no size or spatial qualifier, prefer visually active parts of that kind.
        parts = sorted(scene.parts.values(), key=lambda part: part.name not in visual)
        grounded = resolve(parsed, parts, scene.seats)
        until = re.search(r"\buntil\b", instruction, re.I)
        if not parsed.goals and not until:
            clauses,_ = _clauses(instruction)
            negatives = [c for c in clauses if NEG_RE.search(c) or LEAVE_RE.search(c)]
            if negatives:
                forbidden = set()
                for clause in negatives:
                    ref = _selector(clause)
                    if ref.every:
                        forbidden.update(p.name for p in parts if ref.kind in ("", "any", p.kind))
                    else:
                        banned = select(ref, parts, scene.seats, set())
                        if banned is not None:
                            forbidden.add(banned.name)
                out = [g for g in scene.goals if g.part not in forbidden]
                self.last = {"source":"exclusion+vision","only_exclusions":True,"visual":list(visual),
                             "resolved":[g.part for g in out]}
                return out
        temporal = self.rules.reconcile(instruction, scene)
        text_excludes = re.search(r"\b(do not|don't|leave|avoid|never|ignore)\b", instruction, re.I)
        key = lambda g: (g.part, g.seat, g.on, g.pose)
        agrees = visual and {key(g) for g in temporal} == {key(g) for g in visual.values()}
        if agrees and (not text_excludes or until):
            # Preserve two corroborating goal sets when the compact spatial grammar has only a partial parse.
            # Additional fully grounded clauses can still contribute a visually obscured part.
            result = list(temporal)
            seen = {g.part for g in result}
            kinds = {scene.parts[n].kind for n in seen if n in scene.parts}
            quantified = {g.sel.kind for g in parsed.goals if g.sel.every}
            extras = [g for g in grounded if g.part not in seen and g.part in scene.parts and
                      (scene.parts[g.part].kind not in kinds or scene.parts[g.part].kind in quantified)]
            if not extras:
                self.last = {"source":"temporal+vision","visual":list(visual),"resolved":[g.part for g in result]}
                return stack_order(result)
            result.extend(extras)
            source = "temporal+vision"
        elif visual:
            # The temporal parser can ground clauses omitted by the compact spatial grammar.
            # A physical seat observed and named in both views and text is stronger than a default match.
            corroborated = {g.part for g in temporal if g.part in visual and
                            (visual[g.part].seat, visual[g.part].on) == (g.seat, g.on)}
            result = list(grounded)
            seen = {g.part for g in result}
            for g in temporal:
                if g.part in corroborated:
                    if g.part in seen:
                        result = [g if h.part == g.part else h for h in result]
                    else:
                        result.append(g)
                        seen.add(g.part)
            source = "spatial+temporal+vision"
        else:
            result = list(grounded)
            source = "spatial+temporal"
        excluded = text_excludes
        if excluded and grounded:
            result = list(grounded)
        if not result or (not excluded and len(temporal) > len(result) and not re.search(r"\b(both|each|all)\b", instruction, re.I)):
            result = list(temporal or scene.goals)
        if len(result) > 1:
            ordered_scene = SceneEst(scene.fixture, scene.parts, list(result), scene.obstacles)
            result = self.rules.order_goals(instruction, ordered_scene, fix_parts=False)
        result = stack_order(result)
        self.last = {"source": source, "visual": list(visual), "resolved": [g.part for g in result]}
        return result

from __future__ import annotations
import itertools
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
try:
    from .scene import INTENDED, KIT, GoalEst, PartEst, SceneEst, fits_seat
except ImportError:
    from scene import INTENDED, KIT, GoalEst, PartEst, SceneEst, fits_seat
WEIGHTS = Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')
DEFAULT_DIR = WEIGHTS / 'lang_llm'
ROBOT_XY = np.zeros(2)
MARGIN = 0.03
MATCH = {pid: seat for seat, pid in INTENDED.items()}
HOLES = ('bore_m16', 'bore_m24', 'bore_m30')
POCKETS = ('hex_m24', 'hex_m30', 'hex_m36')
RANK3 = ('smallest', 'middle-sized', 'largest')
END = 'END'

def _kind(pid: str) -> str:
    return KIT[pid]['kind']

def _spec(pid: str) -> str:
    s = pid.split('_', 1)[1]
    return 'M' + s[1:]

def _size_key(pid: str) -> tuple:
    k = KIT[pid]
    if k['kind'] == 'bolt':
        return (k['length'], k['diameter'])
    if k['kind'] == 'nut':
        return (k['across_flats'],)
    return (k.get('outer_diameter', 0.0),)
_SIZE_WORDS = {2: ('smaller', 'larger'), 3: ('smallest', 'middle-sized', 'largest')}
_BOLT_SYN = {'smaller': 'shorter', 'larger': 'longer', 'smallest': 'shortest', 'largest': 'longest', 'middle-sized': 'medium-length'}

def _size_words(n: int) -> tuple[str, ...]:
    if n in _SIZE_WORDS:
        return _SIZE_WORDS[n]
    if n == 1:
        return ('',)
    mids = tuple((f'{i + 1}th-smallest' for i in range(1, n - 1)))
    return ('smallest',) + mids + ('largest',)
_POSE_TEXT = {'lying': 'lying on its side on the table', 'standing': 'standing upright on its head on the table', 'leaning': 'leaning against the fixture', 'on_edge': 'standing on its edge on the table'}

@dataclass
class PartFact:
    key: str
    pid: str
    kind: str
    name: str
    line: str
    seat: str
    pose: str
    n_kind: int = 1
    tray_tag: str = ''
    robot_tag: str = ''

def _dist_tags(facts_kind: list[tuple[str, float]], ref: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if len(facts_kind) < 2:
        return out
    srt = sorted(facts_kind, key=lambda kv: kv[1])
    two = len(srt) == 2
    near_w, far_w = ('nearer', 'farther') if two else ('nearest', 'farthest')
    to = 'the tray' if ref == 'tray' else 'the robot'
    if srt[1][1] - srt[0][1] >= MARGIN:
        out[srt[0][0]] = f'{near_w} to {to}'
    if srt[-1][1] - srt[-2][1] >= MARGIN:
        out[srt[-1][0]] = f'{far_w} from {to}'
    return out

def build_facts(scene: SceneEst) -> dict[str, PartFact]:
    tray_xy = np.asarray(scene.seats['tray'].xy, float)
    by_kind: dict[str, list[str]] = {}
    for key, p in scene.parts.items():
        by_kind.setdefault(_kind(p.part_id), []).append(key)
    facts: dict[str, PartFact] = {}
    for kind, keys in by_kind.items():
        keys = sorted(keys, key=lambda k: (_size_key(scene.parts[k].part_id), k))
        n = len(keys)
        words = _size_words(n)
        names = {k: f'{words[i]} {kind}'.strip() for i, k in enumerate(keys)}
        same: dict[str, list[str]] = {}
        for k in keys:
            same.setdefault(scene.parts[k].part_id, []).append(k)
        for ks in same.values():
            if len(ks) > 1:
                for j, k in enumerate(ks):
                    names[k] = f'{kind} #{j + 1}' if len(ks) == n else f'{names[k]} #{j + 1}'
        d_tray = [(k, float(np.linalg.norm(np.asarray(scene.parts[k].pos[:2]) - tray_xy))) for k in keys]
        d_robot = [(k, float(np.linalg.norm(np.asarray(scene.parts[k].pos[:2]) - ROBOT_XY))) for k in keys]
        t_tray, t_robot = (_dist_tags(d_tray, 'tray'), _dist_tags(d_robot, 'robot'))
        for i, k in enumerate(keys):
            p = scene.parts[k]
            spec = _spec(p.part_id)
            bits = [f'{spec} {kind}']
            w = words[i] if n > 1 else ''
            if n == 1:
                bits.append(f'the only {kind}')
            elif w:
                rank = f'the {w}' + (f' ({_BOLT_SYN[w]})' if kind == 'bolt' and w in _BOLT_SYN else '')
                bits.append(f'{rank} of the {n} {kind}s')
            pose = p.pose or 'lying'
            bits.append('lying flat on the table' if pose == 'lying' and kind != 'bolt' else _POSE_TEXT.get(pose, pose))
            dt = dict(d_tray)[k]
            dr = dict(d_robot)[k]
            tray_s = f'{dt:.2f} m from the tray' + (f' ({t_tray[k]})' if k in t_tray else '')
            robot_s = f'{dr:.2f} m from the robot' + (f' ({t_robot[k]})' if k in t_robot else '')
            bits += [tray_s, robot_s]
            seat = MATCH.get(p.part_id, '')
            if seat:
                bits.append(f'matching {('hole' if seat.startswith('bore') else 'hex pocket')}: {seat}')
            facts[k] = PartFact(k, p.part_id, kind, names[k], f'- {names[k]}: ' + '; '.join(bits), seat, p.pose or 'lying', n, t_tray.get(k, ''), t_robot.get(k, ''))
    return facts

def _seat_lines() -> list[str]:
    fits = {seat: pid for seat, pid in INTENDED.items()}
    holes = ', '.join((f'{h} ({RANK3[i]}, fits the {_spec(fits[h])} bolt)' for i, h in enumerate(HOLES)))
    pockets = ', '.join((f'{h} ({RANK3[i]}, fits the {_spec(fits[h])} nut)' for i, h in enumerate(POCKETS)))
    return [f'- holes: {holes}', f'- hex pockets: {pockets}', '- the tray']

@dataclass(frozen=True)
class Act:
    part: str
    seat: str = ''
    on: str = ''
    pose: str = ''

    def goal(self) -> GoalEst:
        return GoalEst(self.part, self.seat, self.on, self.pose)

def _key(g) -> tuple:
    return (g.part, g.seat or '', g.on or '', g.pose or '')

def _washer_covers(wpid: str, hole: str) -> bool:
    try:
        from .scene import FIXTURE
    except ImportError:
        from scene import FIXTURE
    b = next((x for x in FIXTURE['bores'] if x['id'] == hole))
    od = KIT[wpid].get('outer_diameter', 0.0)
    return od > (b['diameter'] + 2 * b['mouth_chamfer']) * 0.001

def _washer_fits_bolt(wpid: str, bpid: str) -> bool:
    w, b = (KIT[wpid], KIT[bpid])
    hole = w.get('inner_diameter', w.get('hole', 0.0))
    return b['diameter'] < hole < b['across_flats']

def candidate_acts(scene: SceneEst) -> list[Act]:
    acts: list[Act] = []
    parts = scene.parts
    washers = [k for k, p in parts.items() if _kind(p.part_id) == 'washer']
    bolts = [k for k, p in parts.items() if _kind(p.part_id) == 'bolt']
    seats = scene.seats
    for k, p in parts.items():
        kind = _kind(p.part_id)
        if kind == 'bolt':
            holes = [h for h in HOLES if fits_seat(p.part_id, seats[h])]
            acts.extend(Act(k, h) for h in holes)
            acts.append(Act(k, 'tray'))
            acts.append(Act(k, 'tray', pose='standing'))
            for h in holes:
                for w in washers:
                    if _washer_fits_bolt(parts[w].part_id, p.part_id) and fits_seat(parts[w].part_id, seats[h]):
                        acts.append(Act(k, h, on=w))
        elif kind == 'nut':
            acts.extend(Act(k, h) for h in POCKETS if fits_seat(p.part_id, seats[h]))
            acts.append(Act(k, 'tray'))
        else:
            acts.append(Act(k, 'tray'))
            for h in HOLES:
                if _washer_covers(p.part_id, h):
                    acts.append(Act(k, h))
            for b in bolts:
                if parts[b].pose == 'standing' and _washer_fits_bolt(p.part_id, parts[b].part_id):
                    acts.append(Act(k, '', on=b))
    return acts

def plan_valid(plan: tuple[Act, ...], scene: SceneEst) -> bool:
    seen_parts = set()
    seats_used = set()
    by_part = {}
    for i, a in enumerate(plan):
        if a.part in seen_parts:
            return False
        seen_parts.add(a.part)
        by_part[a.part] = (i, a)
        if a.seat and a.seat != 'tray' and (not a.on):
            if a.seat in seats_used:
                return False
            seats_used.add(a.seat)
    for i, a in enumerate(plan):
        if not a.on:
            continue
        if a.seat:
            base = by_part.get(a.on)
            if base is None:
                return False
            j, b = base
            if b.seat != a.seat or b.on or j > i:
                return False
        elif a.on in by_part:
            return False
    for a in plan:
        if a.seat in HOLES and _kind(scene.parts[a.part].part_id) == 'washer':
            for b in plan:
                if b.part != a.part and b.seat == a.seat and (b.on != a.part):
                    return False
    return True

def stack_locked_order(goals: list[GoalEst], scene: SceneEst) -> list[GoalEst] | None:
    n = len(goals)
    if n <= 1:
        return list(goals)
    idx = {g.part: i for i, g in enumerate(goals)}
    after = {i: set() for i in range(n)}
    for i, g in enumerate(goals):
        if g.on and g.on in idx:
            after[i].add(idx[g.on])
        if g.seat and g.seat.startswith('bore'):
            for j, h in enumerate(goals):
                if j != i and h.seat == g.seat and (h.part in scene.parts) and (_kind(scene.parts[h.part].part_id) == 'washer'):
                    after[i].add(j)
    orders = [p for p in itertools.permutations(range(n)) if all((all((p.index(j) < p.index(i) for j in after[i])) for i in range(n)))]
    if len(orders) == 1:
        return [goals[i] for i in orders[0]]
    return None

def _dest(a: Act, facts: dict[str, PartFact]) -> str:
    f = facts[a.part]
    if a.on and a.seat:
        return f'{a.seat}, through the {facts[a.on].name}'
    if a.on:
        return f'down over the standing {facts[a.on].name}'
    if a.seat == 'tray':
        return 'tray, standing on its head' if a.pose == 'standing' else 'tray'
    if f.kind == 'washer':
        return f'flat on the fixture over hole {a.seat}'
    return a.seat

def render_step(i: int, a: Act, facts: dict[str, PartFact]) -> str:
    return f'{i}. {facts[a.part].name} -> {_dest(a, facts)}\n'

def render_plan(plan: tuple[Act, ...], facts: dict[str, PartFact]) -> str:
    return ''.join((render_step(i + 1, a, facts) for i, a in enumerate(plan))) + END

def distance_lines(facts: dict[str, PartFact]) -> list[str]:
    out = []
    kinds: dict[str, list[PartFact]] = {}
    for f in facts.values():
        kinds.setdefault(f.kind, []).append(f)
    for kind, fs in kinds.items():
        if len(fs) < 2:
            continue
        bits = []
        for ref, attr in (('tray', 'tray_tag'), ('robot', 'robot_tag')):
            tagged = [(getattr(f, attr), f.name) for f in fs if getattr(f, attr)]
            if not tagged:
                bits.append(f'all about equally far from the {ref}')
            for tag, name in sorted(tagged):
                word = tag.split()[0]
                syn = {'nearer': 'nearer / closer', 'nearest': 'nearest / closest', 'farther': 'farther / further', 'farthest': 'farthest / furthest'}[word]
                bits.append(f'the {kind} {syn}{tag[len(word):]} = {name}')
        out.append(f'- {kind}s: ' + '; '.join(bits))
    return out

def render_scene(scene: SceneEst, facts: dict[str, PartFact], instruction: str) -> str:
    lines = ['Parts on the table:']
    lines += [facts[k].line for k in scene.parts]
    dl = distance_lines(facts)
    if dl:
        lines.append('Distance comparisons (the robot = the robot base = the arm):')
        lines += dl
    lines.append('Seats in the fixture:')
    lines += _seat_lines()
    lines.append(f'Instruction: "{instruction.strip()}"')
    return '\n'.join(lines)
SYSTEM = 'You are the language module of a robot arm that puts fasteners (bolts, nuts, washers) into a fixture.\nYou get the parts on the table, with their sizes and distances already worked out, and one instruction.\nWrite the plan: the steps in the order the robot must EXECUTE them, one per line, then END.\n\nStep format: "<part name> -> <destination>". Part names are the names before the colon in the parts list.\nDestinations:\n  <hole id>                    a bolt inserted into a hole\n  <pocket id>                  a nut seated in a hex pocket\n  tray                         anything put in the tray\n  tray, standing on its head   a bolt stood upright on its head in the tray\n  flat on the fixture over hole <hole id>   a washer laid flat on the fixture, covering the mouth of a hole\n  <hole id>, through the washer            a bolt pushed down through that washer into the hole under it\n  down over the standing <bolt name>       a washer slid down over a bolt that is standing upright on the table\n\nRules:\n- Only move the parts the instruction asks to move. Leave every other part where it is.\n- "its hole", "its own hole", "its matching hole", "the hole that fits it" mean the part\'s matching hole; the same for hex pockets.\n- Size words: bolts compare by length (shorter = smaller, longer = larger). For "the bolt nearer the tray", "the nut closest to the robot" etc. read the part off the distance comparisons.\n- Write exactly one step for each part the instruction moves, and no step for any other part. Words like "last" or "final" do not mean there are extra steps.\n- If the second part has no destination of its own ("put X in the tray, then Y"), it goes to the same kind of place as the first (the tray, or its own matching seat).\n- Execution order is NOT always the order of mention. Words that fix the order beat the order of mention:\n  X is done first in: "X, then Y" | "X before Y" | "After X, Y" | "Once X is done, Y" | "Before Y, X" | "Y after X" | "Y, but first X" | "Y; before that, X" | "Don\'t Y until X" | "Y only once X is done".\n  Position words ("first", "second", "last", "final", "start/begin with", "finish/end with", "for last", "until the end") say where a step goes, even at the end of the sentence: "do A and B, B first" means B then A.\n- A washer put on / onto / over / down a STANDING (upright) bolt -> "down over the standing <bolt name>". "flat on the fixture over hole <hole id>" is only for a washer laid over a hole (its mouth, its opening).\n- A washer laid flat over a hole always comes before the bolt pushed through it into that hole.'

@dataclass
class _Example:
    parts: list[tuple[str, str, str, tuple[float, float]]]
    text: str
    plan: list[tuple]
EXAMPLES = [_Example([('p1', 'bolt_m24x70', 'lying', (0.62, -0.26)), ('p2', 'bolt_m30x100', 'lying', (0.7, -0.45)), ('p3', 'nut_m36', 'lying', (0.84, -0.3))], 'Before you put the nut in its pocket, slide the longer bolt into its hole.', [('p2', 'bore_m30', '', ''), ('p3', 'hex_m36', '', '')]), _Example([('p1', 'nut_m24', 'lying', (0.8, -0.2)), ('p2', 'nut_m30', 'on_edge', (0.66, -0.42)), ('p3', 'washer_m33', 'lying', (0.55, -0.3))], 'Set the washer down in the tray. Only do that once the bigger nut sits in its hex pocket.', [('p2', 'hex_m30', '', ''), ('p3', 'tray', '', '')]), _Example([('p1', 'bolt_m16x50', 'lying', (0.6, -0.4)), ('p2', 'bolt_m30x100', 'lying', (0.75, -0.22)), ('p3', 'nut_m30', 'lying', (0.86, -0.42))], 'Stand the bolt that is nearer the robot upright on its head in the tray.', [('p1', 'tray', '', 'standing')]), _Example([('p1', 'washer_m33', 'lying', (0.8, -0.26)), ('p2', 'bolt_m24x70', 'leaning', (0.64, -0.17)), ('p3', 'nut_m30', 'lying', (0.86, -0.44))], "Cover the mouth of the bolt's hole with the washer; afterwards drive the bolt down through it.", [('p1', 'bore_m24', '', ''), ('p2', 'bore_m24', 'p1', '')]), _Example([('p1', 'nut_m24', 'lying', (0.81, -0.21)), ('p2', 'nut_m36', 'lying', (0.62, -0.44)), ('p3', 'bolt_m30x100', 'standing', (0.64, -0.3))], 'Leave the bolt alone. Both nuts go into their hex pockets, but the larger one has to wait until the other is seated.', [('p1', 'hex_m24', '', ''), ('p2', 'hex_m36', '', '')]), _Example([('p1', 'bolt_m30x100', 'standing', (0.63, -0.33)), ('p2', 'washer_m33', 'lying', (0.82, -0.24)), ('p3', 'nut_m24', 'lying', (0.85, -0.44))], 'Get the nut into the tray, then put the washer on the standing bolt.', [('p3', 'tray', '', ''), ('p2', '', 'p1', '')]), _Example([('p1', 'bolt_m16x50', 'lying', (0.58, -0.24)), ('p2', 'bolt_m24x70', 'lying', (0.74, -0.42)), ('p3', 'nut_m30', 'lying', (0.86, -0.24)), ('p4', 'washer_m33', 'lying', (0.54, -0.44))], 'Drop the washer and the shorter bolt into the tray, the bolt first.', [('p1', 'tray', '', ''), ('p4', 'tray', '', '')]), _Example([('p1', 'nut_m24', 'lying', (0.82, -0.2)), ('p2', 'nut_m36', 'lying', (0.64, -0.46)), ('p3', 'bolt_m30x100', 'lying', (0.58, -0.25))], 'Seat the smaller nut in its pocket and put the bolt in its hole, but do the nut at the very end.', [('p3', 'bore_m30', '', ''), ('p1', 'hex_m24', '', '')]), _Example([('p1', 'bolt_m24x70', 'lying', (0.6, -0.22)), ('p2', 'bolt_m30x100', 'lying', (0.76, -0.44)), ('p3', 'nut_m24', 'lying', (0.86, -0.26))], 'Put the bolt closer to the robot in the tray, and then the nut.', [('p1', 'tray', '', ''), ('p3', 'tray', '', '')])]

def _example_scene(ex: _Example) -> SceneEst:
    try:
        from .scene import FixturePose
    except ImportError:
        from scene import FixturePose
    parts = {}
    for key, pid, pose, xy in ex.parts:
        z = 0.02
        parts[key] = PartEst(key, pid, pose, np.array([xy[0], xy[1], z]), np.array([1.0, 0.0, 0.0]))
    return SceneEst(FixturePose(), parts, [])

@dataclass
class Result:
    goals: list[GoalEst]
    source: str
    scores: list[tuple[str, float]] = field(default_factory=list)
    ms: float = 0.0

class LLMGrounder:

    def __init__(self, path: str | Path | None=None, device: str | None=None, beam: int=4, max_goals: int=3):
        self.path = Path(path) if path else DEFAULT_DIR
        self.device = device
        self.beam = beam
        self.max_goals = max_goals
        self.model = None
        self.tok = None
        self.last: Result | None = None
        self.load_s = 0.0
        self.errors = 0

    def load(self, warmup: bool=True) -> 'LLMGrounder':
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        t0 = time.perf_counter()
        if self.device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype = torch.bfloat16 if self.device.startswith('cuda') else torch.float32
        self.tok = AutoTokenizer.from_pretrained(str(self.path), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(str(self.path), dtype=dtype, attn_implementation='sdpa', local_files_only=True, device_map=self.device).eval()
        self._torch = torch
        self._pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        self._msgs = self._example_messages()
        self._static = self._static_text()
        self._static_ids = self._encode(self._static)
        with torch.inference_mode():
            out = self.model(input_ids=self._ids_tensor(self._static_ids), use_cache=True)
        self._static_kv = [(k, v) for k, v, *_ in out.past_key_values]
        self.load_s = time.perf_counter() - t0
        if warmup:
            self._warmup()
        return self

    def _warmup(self) -> None:
        ex = EXAMPLES[0]
        sc = _example_scene(ex)
        for _ in range(2):
            self.select_and_order_goals(ex.text, sc)
            self.order(ex.text, sc, [Act(*g).goal() for g in ex.plan])

    def _chat(self, messages: list[dict], gen: bool) -> str:
        kw = {'tokenize': False, 'add_generation_prompt': gen}
        try:
            return self.tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except TypeError:
            return self.tok.apply_chat_template(messages, **kw)

    def _example_messages(self) -> list[dict]:
        msgs = [{'role': 'system', 'content': SYSTEM}]
        for ex in EXAMPLES:
            sc = _example_scene(ex)
            facts = build_facts(sc)
            plan = tuple((Act(*g) for g in ex.plan))
            msgs.append({'role': 'user', 'content': render_scene(sc, facts, ex.text)})
            msgs.append({'role': 'assistant', 'content': 'PLAN:\n' + render_plan(plan, facts)})
        return msgs

    def _static_text(self) -> str:
        full = self._chat(self._msgs + [{'role': 'user', 'content': '@@SPLIT@@'}], gen=True)
        return full[:full.index('@@SPLIT@@')]

    def _prompt_text(self, scene: SceneEst, facts, instruction: str) -> str:
        if getattr(self, '_wrap', None) is None:
            full = self._chat(self._msgs + [{'role': 'user', 'content': '@@USER@@'}], gen=True) + 'PLAN:\n'
            if not full.startswith(self._static):
                raise RuntimeError('chat template does not extend the static prefix')
            self._wrap = full[len(self._static):].split('@@USER@@')
        return render_scene(scene, facts, instruction).join(self._wrap)

    def _encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)['input_ids']

    def _ids_tensor(self, ids):
        return self._torch.tensor([ids], dtype=self._torch.long, device=self.device)

    def _cache(self, kv):
        from transformers import DynamicCache
        return DynamicCache(ddp_cache_data=kv)

    def _run(self, kv, P: int, dyn: list[int], conts: list[list[int]], last=None, want_cache: bool=False):
        torch = self._torch
        dev = self.device
        D = len(dyn)
        # Vocabulary logits dominate peak memory. Each suffix attends only to its
        # own tokens and the shared prompt, so suffixes can be scored in batches.
        if len(conts) > 1 and sum(len(c) - 1 for c in conts) > 96:
            if D:
                prompt = self.model(input_ids=self._ids_tensor(dyn), past_key_values=self._cache(kv),
                                    use_cache=True, logits_to_keep=1)
                last = torch.log_softmax(prompt.logits[0, -1].float(), -1)
                kv = [(k, v) for k, v, *_ in prompt.past_key_values]
                P += D
            scores, batch, count = [], [], 0
            for c in conts:
                if batch and count + len(c) - 1 > 96:
                    scores.append(self._run(kv, P, [], batch, last)[0])
                    batch, count = [], 0
                batch.append(c)
                count += len(c) - 1
            if batch:
                scores.append(self._run(kv, P, [], batch, last)[0])
            return np.concatenate(scores), kv if want_cache else None, last
        flat, tgt, seg, pos = (list(dyn), [], [-1] * D, list(range(D)))
        for i, c in enumerate(conts):
            flat += c[:-1]
            tgt += c[1:]
            seg += [i] * (len(c) - 1)
            pos += [D + o for o in range(len(c) - 1)]
        N = len(flat)
        total = torch.zeros(len(conts), device=dev)
        new_kv = kv
        if N:
            seg_t = torch.tensor(seg, device=dev)
            ar = torch.arange(N, device=dev)
            causal = ar[None, :] <= ar[:, None]
            dyn_col = (seg_t < 0)[None, :]
            row_dyn = (seg_t < 0)[:, None]
            blk = torch.where(row_dyn, causal & dyn_col, dyn_col | (seg_t[:, None] == seg_t[None, :]) & causal)
            mask = torch.cat([torch.ones((N, P), dtype=torch.bool, device=dev), blk], 1)[None, None]
            keep = N - D + 1 if D else N
            out = self.model(input_ids=torch.tensor([flat], device=dev), attention_mask=mask, position_ids=torch.tensor([[P + x for x in pos]], device=dev), past_key_values=self._cache(kv), use_cache=want_cache, logits_to_keep=keep)
            logits = out.logits[0].float()
            if D:
                last = torch.log_softmax(logits[0], -1)
                logits = logits[1:]
            if want_cache:
                new_kv = [(k[..., :P + D, :], v[..., :P + D, :]) for k, v, *_ in out.past_key_values]
            if tgt:
                t = torch.tensor(tgt, device=dev)
                lp = logits.gather(-1, t[:, None])[:, 0] - torch.logsumexp(logits, -1)
                total = total.index_add(0, seg_t[D:], lp)
        total = total + last[torch.tensor([c[0] for c in conts], device=dev)]
        return (total.cpu().numpy(), new_kv if want_cache else None, last)

    def order(self, instruction: str, scene: SceneEst, goals: list[GoalEst]) -> list[GoalEst]:
        return self.select_and_order_goals(instruction, scene, goals)

    def select_and_order_goals(self, instruction: str, scene: SceneEst, visual_goals: list[GoalEst] | None=None) -> list[GoalEst]:
        try:
            return self._select_and_order(instruction, scene, visual_goals)
        except Exception as exc:
            self.errors += 1
            print(f'[llm_grounder] {type(exc).__name__}: {exc}; keeping the given goal order', file=sys.stderr, flush=True)
            self.last = Result(list(visual_goals or []), 'error')
            return list(visual_goals or [])

    def _select_and_order(self, instruction: str, scene: SceneEst, visual_goals: list[GoalEst] | None) -> list[GoalEst]:
        t0 = time.perf_counter()
        if visual_goals is not None and len(visual_goals) <= 1:
            self.last = Result(list(visual_goals), 'single', ms=(time.perf_counter() - t0) * 1000.0)
            return self.last.goals
        if visual_goals is not None:
            locked = stack_locked_order(list(visual_goals), scene)
            if locked is not None:
                self.last = Result(locked, 'stack_lock', ms=(time.perf_counter() - t0) * 1000.0)
                return locked
        if self.model is None:
            raise RuntimeError('load() was not called')
        unknown = [k for k, p in scene.parts.items() if p.part_id not in KIT]
        if unknown:
            scene = SceneEst(scene.fixture, {k: p for k, p in scene.parts.items() if p.part_id in KIT}, scene.goals, scene.obstacles)
        if visual_goals is not None:
            missing = [g.part for g in visual_goals if g.part not in scene.parts or (g.on and g.on not in scene.parts)]
            if missing:
                raise KeyError(f'goal parts {missing} are not in scene.parts')
        facts = build_facts(scene)
        dyn = self._encode(self._prompt_text(scene, facts, instruction))
        with self._torch.inference_mode():
            if visual_goals is not None:
                res = self._order_known(dyn, scene, facts, list(visual_goals))
            else:
                res = self._recover(dyn, scene, facts)
        res.ms = (time.perf_counter() - t0) * 1000.0
        self.last = res
        return res.goals

    def _plan_ids(self, plan: tuple[Act, ...], facts, end: bool) -> list[int]:
        ids: list[int] = []
        for i, a in enumerate(plan):
            ids += self._encode(render_step(i + 1, a, facts))
        if end:
            ids += self._encode(END)
        return ids

    def _order_known(self, dyn, scene, facts, goals: list[GoalEst]) -> Result:
        acts = [Act(g.part, g.seat or '', g.on or '', g.pose or '') for g in goals]
        perms = [p for p in itertools.permutations(acts) if plan_valid(p, scene)]
        if not perms:
            return Result(list(goals), 'llm_order')
        if len(perms) == 1:
            return Result([a.goal() for a in perms[0]], 'stack_lock')
        conts = [self._plan_ids(p, facts, end=True) for p in perms]
        s = self._run(self._static_kv, len(self._static_ids), dyn, conts)[0]
        order = np.argsort(-s)
        best = perms[int(order[0])]
        return Result([a.goal() for a in best], 'llm_order', [(render_plan(perms[i], facts), float(s[i])) for i in order[:3]])

    def _recover(self, dyn, scene, facts) -> Result:
        acts = candidate_acts(scene)
        kv, last, P = (None, None, len(self._static_ids))
        beams: list[tuple[tuple[Act, ...], float]] = [((), 0.0)]
        finished: list[tuple[tuple[Act, ...], float]] = []
        for depth in range(self.max_goals + 1):
            conts, keys = ([], [])
            for plan, _ in beams:
                if plan and plan_valid(plan, scene):
                    conts.append(self._plan_ids(plan, facts, end=True))
                    keys.append((plan, True))
                if depth < self.max_goals:
                    for a in acts:
                        nxt = plan + (a,)
                        if plan_valid(nxt, scene):
                            conts.append(self._plan_ids(nxt, facts, end=False))
                            keys.append((nxt, False))
            if not conts:
                break
            if kv is None:
                s, kv, last = self._run(self._static_kv, P, dyn, conts, want_cache=True)
                P += len(dyn)
            else:
                s = self._run(kv, P, [], conts, last)[0]
            ext = []
            for (plan, done), sc in zip(keys, s):
                (finished if done else ext).append((plan, float(sc)))
            ext.sort(key=lambda x: -x[1])
            best_done = max((f[1] for f in finished), default=-math.inf)
            beams = [e for e in ext[:self.beam] if e[1] > best_done]
            if not beams:
                break
        finished.sort(key=lambda x: -x[1])
        if not finished:
            return Result([], 'llm_recover')
        best = finished[0][0]
        return Result([a.goal() for a in best], 'llm_recover', [(render_plan(p, facts), sc) for p, sc in finished[:3]])

    def generate_plan(self, instruction: str, scene: SceneEst, max_new_tokens: int=40) -> tuple[str, float]:
        torch = self._torch
        facts = build_facts(scene)
        text = self._static + self._prompt_text(scene, facts, instruction)
        ids = self._ids_tensor(self._encode(text))
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self._pad, temperature=None, top_p=None, top_k=None)
        dt = (time.perf_counter() - t0) * 1000.0
        return (self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), dt)

def parse_plan(text: str, scene: SceneEst) -> list[GoalEst] | None:
    facts = build_facts(scene)
    table = {render_step(0, a, facts)[3:].strip(): a for a in candidate_acts(scene)}
    goals = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('PLAN'):
            continue
        if line.startswith(END):
            break
        body = line.split('.', 1)[1].strip() if line[:1].isdigit() and '.' in line else line
        a = table.get(body)
        if a is None:
            return None
        goals.append(a.goal())
    return goals
_SINGLETON: LLMGrounder | None = None

def get_grounder() -> LLMGrounder:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = LLMGrounder().load()
    return _SINGLETON

def select_and_order_goals(instruction: str, scene: SceneEst, visual_goals: list[GoalEst] | None=None) -> list[GoalEst]:
    return get_grounder().select_and_order_goals(instruction, scene, visual_goals)

from __future__ import annotations
import os
import re
import time
import traceback
from pathlib import Path
from .scene import GoalEst, SceneEst
SUBORD = {'sub_later', 'sub_earlier', 'sub_earlier_nf', 'ana_earlier'}
_ABS_WORD = re.compile('\\b(?:first|firstly|second|last|lastly|finally|for last|at the end|(?:until|till|to|for) the (?:very )?end)\\b')
_SUB_WORD = re.compile('\\b(?:before|after|afterwards|once|when|whenever|while|as soon as|prior|subsequent|following|(?:until|till)(?! the (?:very )?end))\\b')

def trailing_order_word(parse, text: str) -> bool:
    if parse is None:
        return False
    if any((set(e.markers) & SUBORD or any((k.startswith('num_') for k in e.markers)) for e in parse.events)):
        return False
    segs = [x.strip() for x in re.split('[;,.:!?]', str(text).lower()) if x.strip()]
    if len(segs) < 2:
        return False
    last = segs[-1]
    names_part = re.search('\\b(?:bolt|nut|washer)s?\\b', last) is not None
    return names_part and bool(_ABS_WORD.search(last)) and (not _SUB_WORD.search(last))

def _key(goals: list[GoalEst]) -> list[tuple]:
    return [(g.part, g.seat or '', g.on or '', g.pose or '') for g in goals]

class InstructionOrderer:

    def __init__(self, weights_dir: str | os.PathLike | None=None, use_llm: bool | None=None, log=None) -> None:
        self.wd = Path(weights_dir or os.environ.get('RC_WEIGHTS_DIR') or '/weights')
        if use_llm is None:
            use_llm = os.environ.get('RC_USE_LLM', '1') != '0'
        self.use_llm = use_llm
        self.log = log or (lambda *a: None)
        self.rules = None
        self.llm = None
        self.llm_error = ''
        self.last: dict = {}

    def load(self) -> 'InstructionOrderer':
        t0 = time.time()
        from .lang_order import LangOrderer
        tagger = self.wd / 'lang_order.safetensors'
        self.rules = LangOrderer(weights=tagger if tagger.is_file() else None, use_net=tagger.is_file())
        self.log(f'[instr] rules loaded (tagger {('on' if self.rules.net is not None else 'off')}{(' ' + self.rules.net_error if self.rules.net_error else '')}) in {time.time() - t0:.2f}s')
        llm_dir = self.wd / 'lang_llm'
        if self.use_llm and (llm_dir / 'config.json').is_file():
            try:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError('no CUDA device: the 4B scorer is skipped on CPU')
                from .llm_grounder import LLMGrounder
                t1 = time.time()
                self.llm = LLMGrounder(llm_dir).load(warmup=True)
                self.log(f'[instr] Qwen3-4B scorer loaded from {llm_dir} in {time.time() - t1:.1f}s')
            except Exception as exc:
                self.llm = None
                self.llm_error = f'{type(exc).__name__}: {exc}'
                self.log(f'[instr] LLM scorer unavailable ({self.llm_error}); rules only')
        else:
            self.log(f'[instr] no {llm_dir}/config.json (or RC_USE_LLM=0); rules only')
        return self

    def order(self, instruction: str, scene: SceneEst) -> list[GoalEst]:
        t0 = time.time()
        visual = list(scene.goals)
        try:
            out = self._order(str(instruction or ''), scene)
        except Exception:
            self.log('[instr] ordering failed; stack order of the visual goals:\n' + traceback.format_exc())
            from .lang_order import stack_order
            out = stack_order(visual)
            self.last = {'source': 'error'}
        self.last['ms'] = round((time.time() - t0) * 1000.0, 1)
        self.log(f'[instr] {self.last}')
        return out

    def _order(self, instruction: str, scene: SceneEst) -> list[GoalEst]:
        visual = [GoalEst(g.part, g.seat, g.on, g.pose) for g in scene.goals]
        rules_goals = self.rules.reconcile(instruction, scene)
        rep = dict(self.rules.last_report)
        conf = self.rules.last.confidence if self.rules.last is not None else 'none'
        self.last = {'visual': [g.part for g in visual], 'rules': [g.part for g in rules_goals], 'confidence': conf, 'added': rep.get('added_from_text'), 'fixed': rep.get('seat_fixed_from_text'), 'dropped': rep.get('dropped_by_text'), 'source': 'rules'}
        rules_goals = self._arbitrate_set(instruction, scene, visual, rules_goals, conf)
        conf = self.rules.last.confidence if self.rules.last is not None else 'none'
        self.last['confidence'] = conf
        if self.llm is None or len(rules_goals) < 2:
            return rules_goals
        sc = SceneEst(scene.fixture, scene.parts, list(rules_goals), scene.obstacles)
        llm_goals = self.llm.order(instruction, sc, list(rules_goals))
        src = self.llm.last.source if self.llm.last is not None else '?'
        self.last.update(llm=[g.part for g in llm_goals], llm_source=src)
        if sorted(_key(llm_goals)) != sorted(_key(rules_goals)):
            self.last['source'] = 'rules (llm changed the set)'
            return rules_goals
        if _key(llm_goals) == _key(rules_goals):
            self.last['source'] = 'agree'
            return rules_goals
        if len(rules_goals) == 2 and trailing_order_word(self.rules.last, instruction):
            self.last['source'] = 'rules (trailing order word)'
            return rules_goals
        self.last['source'] = 'llm'
        return llm_goals

    def _arbitrate_set(self, instruction: str, scene: SceneEst, visual: list[GoalEst], rules_goals: list[GoalEst], conf: str) -> list[GoalEst]:
        from .scene import kind_of
        vis_by = {g.part: g for g in visual}
        rec_by = {g.part: g for g in rules_goals}
        added = [p for p in rec_by if p not in vis_by]
        dropped = [p for p in vis_by if p not in rec_by]
        if not visual or (not added and (not dropped)):
            return rules_goals

        def kind(name: str) -> str:
            p = scene.parts.get(name)
            return kind_of(p.part_id) if p is not None else name.split('_')[0]
        swaps = []
        for b in list(added):
            a = next((a for a in dropped if kind(a) == kind(b)), None)
            if a is not None:
                swaps.append((a, b))
                added.remove(b)
                dropped.remove(a)
        if self.llm is not None:
            llm_goals = self.llm.select_and_order_goals(instruction, scene)
            llm_parts = {g.part for g in llm_goals}
            self.last['llm_recover'] = [g.part for g in llm_goals]
            ok_swaps = [(a, b) for a, b in swaps if b in llm_parts]
            ok_add = [b for b in added if b in llm_parts]
            ok_drop = [a for a in dropped if a not in llm_parts]
        else:
            ok_swaps, ok_add = (swaps, added)
            ok_drop = dropped if conf == 'explicit' else []
        if len(ok_swaps) == len(swaps) and len(ok_add) == len(added) and (len(ok_drop) == len(dropped)):
            self.last['set'] = 'text changes confirmed'
            return rules_goals
        swap_to = dict(ok_swaps)
        base = []
        for g in visual:
            if g.part in ok_drop:
                continue
            base.append(rec_by.get(swap_to.get(g.part, g.part), g))
        base += [rec_by[b] for b in ok_add]
        self.last['set'] = f'kept visual goals: rejected add {sorted(set(added) - set(ok_add))} drop {sorted(set(dropped) - set(ok_drop))} swap {[s for s in swaps if s not in ok_swaps]}'
        return self.rules.order_goals(instruction, SceneEst(scene.fixture, scene.parts, base, scene.obstacles))

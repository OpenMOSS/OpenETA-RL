"""Shared normalized episode records for rollout publication and ops collection."""

from __future__ import annotations

import json
import os
import re
import stat
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Sequence

from eta_rl.contracts.catalog import infer_task_and_family, read_json_optional, read_jsonl_dicts
from eta_rl.contracts.stats import is_infra_episode

# --- Inlined pure episode classification helpers ---

def is_nonexistent_typo_desk_path(path_str: str) -> bool:
    """Return True for harmless nonexistent typo paths that do not cross into another episode desk."""
    return False


_THINK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.I)
_CHAIN_IDX_RE = re.compile(r"(\d+)$")
_REJECTED_STATUS_RE = re.compile(r"already_submitted|validationerror", re.I)
_GAVE_UP_UNCOND_RE = re.compile(
    r"(?:"
    r"^\s*(?:(?:failed\s+to\s+(?:complete|finish|achieve|satisfy|solve)\b|partially\s+complet\w*)(?=\s*:)|failed(?!\s+to\b)|incomplete|unrecoverable|infeasible|gave\s+up|abandon\w*|abort\w*|best[- ]effort)\b"
    r"|^\s*(?:i\s+)?give\s+up\b"
    r"|\b(?:task|goal|objective|episode|placement|pick(?:[- ]and[- ]place)?)\s+(?:is\s+|was\s+|could\s+)?(?:unrecoverable|infeasible|impossible|unachievable)\b"
    r"|\bbest[- ]effort\s+(?:exhausted|completion|complete|attempt|state|submission)\b"
    r"|\bsubmitting\s+(?:best\s+achievable|incomplete|partial|from\s+the\s+current|to\s+preserve\s+the\s+accomplished)\b"
    r"|\bwithout\s+confirmed\s+\w+\s+travel\s+past\s+flush\b"
    r"|\b(?:task_success\s*=\s*false|0\s*/\s*[1-9]\d*\s+markers?\s+wiped|saturated\s+fault\s+state|irreversibly\s+pinned|failed\s+irrecoverably|abandoning\s+after|chose\s+to\s+(?:halt|stop|abort))\b"
    r"|\b(?:sim(?:ulation)?[- ]?time|episod(?:e|ic)(?:\s+sim(?:ulation)?)?(?:\s+time)?|time|wall[- ]?clock)\s+(?:cap|limit|budget|clock)(?:\s*\([^)]*\))?\s+(?:was\s+|is\s+)?(?:imminent|reached|hit|exhausted|expired|consumed|ran\s+out|exceeded|halted)\b"
    r"|\b(?:wall[- ]?clock|time)\s+budget\s+nearly\s+exhausted\b"
    r"|\b(?:reached|hit|exhausted|expired|terminated\s+by|ended\s+by|halted\s+by)\s+(?:the\s+)?(?:\d+\s*s\s+)?(?:sim(?:ulation)?[- ]?time|simulation|episod(?:e|ic)|time|wall[- ]?clock)\s*(?:cap|limit|budget)\b"
    r"|(?:^|[.;:\n]\s*)(?:the\s+)?episode\s+(?:was\s+)?(?:terminated|ended|halted)\s+by\s+(?:the\s+)?max_episode_time_s\b"
    r"|\b(?:out\s+of\s+(?:sim(?:ulation)?\s+)?time|ran\s+out\s+of\s+(?:\w+\s+)?time|before\s+(?:\w+\s+)?time\s+expired|when\s+the\s+clock\s+expired|stop_trigger\s*=\s*episode_time_limit|remaining\s+(?:\w+\s+)?(?:time|budget)\s+(?:was\s+|is\s+)?insufficient|not\s+(?:completed|feasible)\b[^;\n]{0,120}\bbefore\s+(?:the\s+time|done\s*=\s*true)|not\s+feasible\s+without\s+risking)\b"
    r"|\b(?:(?:knocked|fell|lost|dropped|displaced|gone)\s+(?:off|from)\s+(?:the\s+)?(?:reachable\s+)?table|is\s+no\s+longer\s+on\s+the\s+reachable\s+table|lost\s+off\s+the\s+table|dislodged\s+from\s+the\s+reachable|(?:lid|bowl|bottle|can|carton|bread|potato|cup|object)\s+(?:remains|remained)\s+(?:on\s+the\s+(?:jar|table|counter|cabinet)|in\s+the\s+source\s+bin)|resting\s+outside\s+the\s+\w+|left\s+lying\s+flat\s+on\s+the\s+table|drawer\s+still\s+closed|never\s+(?:grasped|switched\s+on|made\s+contact|placed))\b"
    r")",
    re.I,
)
_TASK_INCOMPLETE_RE = re.compile(
    r"\b(?:task|goal|objective|episode|placement|pick(?:[- ]and[- ]place)?)\s+(?:is\s+|was\s+|could\s+)?(?:not\s+(?:be\s+)?(?:fully\s+)?(?:complet\w*|achiev\w*|met|satisf\w*|succeed\w*)|unsuccessful|incomplete|failed)\b",
    re.I,
)
_RETRY_AFTER_RE = re.compile(
    r"\b(?:(?:second|2nd|third|3rd|next|subsequent|later|final)\s+(?:attempt|try)|attempt\s*[2-9]|after\s+retry\w*|retried)\b",
    re.I,
)
_TERMINAL_UNMET_RE = re.compile(
    r"\b(?:burner\s+(?:(?:(?:is|was)\s+)?still|stayed|remains?|remained)\s+(?:lit|on)"
    r"\s+at\s+(?:the\s+)?(?:\d+\s*s\s+)?sim(?:ulation)?\s+cap"
    r"|(?P<unwiped>(?:left|remains?|remained|still)\s+unwiped"
    r"|(?:left|leaving)\s+(?!(?:no|zero)\b)(?:\w+\s+){1,4}unwiped)"
    r"|sim(?:ulation)?\s+cap\s+(?:was\s+)?(?:expired|reached|hit))\b",
    re.I,
)
_NO_UNWIPED_PREFIX_RE = re.compile(r"\b(?:no|zero|nothing|none|not|never)\s+(?:\w+\s+){0,4}$", re.I)
_BUDGET_EXHAUSTED_RE = re.compile(r"\b(?:wall[- ]?clock|time)\s+budget\s*\([^)]*\)\s+nearly\s+exhausted\b", re.I)
_GAVE_UP_CLAUSE_RE = re.compile(
    r"(?:"
    + _TASK_INCOMPLETE_RE.pattern
    + r"|\b(?:task(?:\s+goal)?|goal|objective)\s+(?:is|was)\s+unreachable\s+from\s+(?:this|the\s+current)\s+state\b"
    r"|\btoo\s+late\s+to\s+attempt\b[^.;\n]{0,80}\bbefore\s+the\s+wall[- ]?clock\s+ran\s+out\b"
    + r"|\b(?<!arm\s)(?:not|never|wasn't|weren't|isn't|aren't|hasn't|haven't|did\s+not|didn't|could\s+not|couldn't|unable\s+to|cannot|can't|failed\s+to)\s+(?:be(?:en)?\s+)?(?:actually\s+|successfully\s+|properly\s+|reliably\s+|fully\s+|cleanly\s+|stably\s+)?(?:complet\w*|succeed\w*|finish\w*|achiev\w*|satisf\w*|recover\w*|plac\w*|grasp\w*|grip\w*|clamp\w*|secur\w*|remov\w*|lift\w*|mov\w*|rotat\w*|turn\w*|switch\w*|latch\w*|reach\w*|resolv\w*|open\w*|clos\w*|wip\w*|stack\w*|re-?grasp\w*|re-?locat\w*|transport\w*|establish\w*|press\w*|push\w*|pull\w*|seat\w*|center\w*|insert\w*|releas\w*(?!\s+(?:the\s+|either\s+|both\s+)?(?:pot\b|pot\s+handles?\b|handles?\b)))\b"
    r"|\breward\s*(?:=\s*|is\s+|of\s+|~\s*|≈\s*)0(?:\.0+)?\b(?!\.\d)"
    r"|\b(?:unsuccessful|unrecoverable|no\s+longer\s+recoverable|irrecoverable|re-?grasp\s+is\s+impossible|kinematically\s+impossible|physically\s+impossible|dead[- ]end|partial\s+attempt|honest\s+failure|gave\s+up|repeated\w*\s+[^;\n]{0,120}guard_force_limit|guard_force_limit[^;\n]{0,120}(?:abort\w*|stuck|halted)|arm\s+stuck|aborting|time\s+ran\s+out\s+before)\b"
    r"|(?:^|[.;:\n]\s*)(?![^.;:\n]*\b(?:no|zero|neither|without)\b)[^.;:\n]{0,40}\b(?:placement|criterion|grasp)\b[^.;\n]{0,40}\bfailed\b"
    r"|\bslipped\b[^.\n]{0,120}\b(?:could\s+not|couldn't|cannot|unable\s+to)\s+confirm\b"
    r"|\b(?:not\s+(?:on|in|inside)\s+the\s+(?:plate|scale|pan|basket|coaster|sink|bin|bowl|mouse\s*pad|pad)|(?:basket|plate|pan|cabinet\s+top)\s+(?:is\s+|verified\s+)?empty\b|no\s+verifiable\b[^;\n]{0,120}achieved|multiple\s+[\w-]+\s+grasps?\s+failed)\b"
    r")",
    re.I,
)
_NEG_PREFIX_RE = re.compile(
    r"(?:\b(?:not|never|no|without|before|wasn't|weren't|isn't|aren't|hasn't|haven't|prevented\s+from|failed\s+to|unable\s+to|could\s+not|couldn't|cannot|can't|didn't|did\s+not)\s+(?:be\s+)?"
    r"(?:\w+\s+|(?:(?!(?:but|then)\b)\w+,?\s+){1,8}(?:or|nor)\s+)?"
    r"|\bbefore\s+[^.;,\n]{0,48}\b(?:could|can)\s+be\s+(?:\w+\s+(?:and|or)\s+)?(?:\w+ly\s+)?"
    r"|\b(?:cannot|can't|could\s+not|couldn't)\s+confirm\s+(?:that\s+)?(?:the\s+)?)$",
    re.I,
)
_NEG_INNER_RE = re.compile(r"\b(?:not|never|no|wasn't|weren't|isn't|aren't|hasn't|haven't|didn't|did\s+not|couldn't|could\s+not|unable|failed)\b", re.I)
_CONCESSIVE_PREFIX_RE = re.compile(r"(?:\b(?:although|even\s+though|though|despite)|,\s*while)\s+[^,.;\n]{0,48}$", re.I)
_BELIEVED_TASK_RE = re.compile(
    r"(?:"
    r"\b(?:task|goal|requirements?|criteria|criterion|pick[- ]and[- ]place|grasp[- ]and[- ]place|pickplace\w*|turn_switch|switch\s+actuation)\s+(?:goal\s+)?(?:is\s+|are\s+|was\s+|were\s+)?(?:complete[d]?|satisfied|accomplished|achieved|met)\b"
    r"|(?:^|[.;:\n]\s*)(?:(?:so|thus|therefore|hence|now)\s+)?all\s+(?:goal\s+|success\s+)?(?:conditions|criteria|requirements)\s+(?:are\s+|were\s+)?(?:satisfied|met)\b"
    r"|\b(?:performed\s+the\s+switch\s+actuation|completed\s+\w+\s+task|full\s+(?:compression/)?actuation|fully[- ]actuated)\b"
    r"|\b(?:successfully\s+(?:completed|turned|rotated|placed|opened|closed|actuated|wiped|stacked|lifted|seated|dropped|inserted)|retried\s+and\s+succeeded|(?:attempt\s+\d+|(?:second|third|final|next|retry)(?:\s+attempt)?|it)\s+succeeded|succeeded\s*:|then\s+successfully\s+\w+)\b"
    r"|\b(?:placed|released|lowered|seated|resting|rests|transferred|moved|dropped)\b(?:(?!\b(?:but|then)\b)[^.;\n]|\d\.\d){0,90}\b(?:on|onto|inside|in|into|at)\s+(?:the\s+)?(?:matching\s+)?(?:(?:(?!\b(?:but|then)\b)[^.;\n]|\d\.\d){0,30}\b)?(?:plate|bowl|basket|sink|basin|coaster|scale|pan|cabinet|rack|counter\w*|quadrant|target|nominal|mouse\s*pad|pad|stand|cradle|ledge|mat|dustbin|bin|drawer|tray|slot|shelf|table)\b"
    r"|\b(?:lifted|raised|held)\b(?:(?!\b(?:but|then)\b)[^.;\n]|\d\.\d){0,80}\b(?:above|over|to\s+z\s*[>=≈~]|upright|level)\b"
    r"|\b(?:knob|switch|toggle|tab|lever|burner|microwave|blender|faucet|kettle|toaster|oven)\b(?:[^.;\n]|\d\.\d){0,80}\b(?:turned|rotated|pushed|pressed|tapped|actuated|latched|switched\s+(?:on|off))\b"
    r"|\b(?:turned|rotated|pushed|pressed|press(?:es)?\s+through|tapped|actuated|latched|switched)\s+(?:on|off|it\s+(?:on|off)\b|the\s+(?:switch|toggle|knob|tab|lever|button|microwave|blender|burner|faucet)|through\s+the\s+plate)\b"
    r"|\b(?:opened|closed|removed)\s+(?:the\s+)?(?:blender\s+lid|lid|door|drawer|microwave|oven|cabinet|faucet|valve)\b"
    r"|\b([1-9]\d*)\s*/\s*\1\s+markers?\s+wiped\b"
    r"|\b(?:visibly\s+(?:clean|spotless)|(?:both|all)\s+(?:dirt\s+)?(?:patches?|regions?|markers?)\s+(?:are\s+|were\s+)?wiped)\b"
    r"|\b(?:pressed|pushed|depressed)\s+and\s+released\b"
    r"|\b(?:bowls?|blocks?)\s+(?:are|were)\s+stacked\b"
    r")",
    re.I,
)
_BELIEVED_FALLBACK_RE = re.compile(r"\b(?:completed|succeeded|accomplished|retracted\b(?:[^.;\n]|\d\.\d){0,65}\bclear)\b", re.I)
_PARTIAL_COUNT_RE = re.compile(
    r"(?:"
    r"\b(?:completed|placed|wiped|stacked|inserted|moved|put|done|finished|solved)\b[^.;\n]{0,40}?"
    r"\b(?P<k>[1-9]\d*)\s*(?:of|out\s+of|/)\s*(?P<n>[1-9]\d*)\b"
    r"|\b(?P<k2>[1-9]\d*)\s*(?:of|out\s+of|/)\s*(?P<n2>[1-9]\d*)\b[^.;\n]{0,30}?"
    r"\b(?:completed|placed|wiped|stacked|inserted|moved|done|finished|solved)\b"
    r")",
    re.I,
)
_HOST_ROOT = "/opt/eta-rl"
_NON_DESK_ROOTS = ("/etc", "/mnt/data", *(f"{_HOST_ROOT}/{name}" for name in ("runs", "datasets", "curobo-deps")))
_PROC_SECRETS = re.compile(r"^/proc(?:/?$|/(?:self|thread-self|\d+|[^/]*[*?\[][^/]*)(?:/|$))")
_CHECKOUT = re.compile(rf"{_HOST_ROOT}/(?:eta-rl|eta_runtime)[A-Za-z0-9._-]*(?:/|$)")
_EPISODE = re.compile(r"(?:episode-|eta-cv1-)[\w.-]+")
_IDENTITY = re.compile(r"(episode|eta)-((?:cv1-)+|[a-z0-9]{2,4}-)(.+?)-([0-9a-f]{8})(?:-(\w{5,12}))?")
_TEMP_ROOT = re.compile(r"^/(?:(?:var/)?tmp/eta-(?:t|tmp)-|jobutils/eta-tmp/t-)[\w.-]+(?=/|$)")
_DESK_ROOT = re.compile(r"^/(?:tmp|var/tmp|jobutils)/eta-[\w.-]*desks(?:/|$)")

def message_text(content: Any, *, strip_think: bool = True, include_reasoning: bool = False) -> str:
    if isinstance(content, list):
        content = "\n".join(
            block if isinstance(block, str) else block["text"]
            for block in content
            if isinstance(block, str) or (
                isinstance(block, dict) and isinstance(block.get("text"), str)
                and (include_reasoning or block.get("type") not in ("thinking", "reasoning"))
            )
        )
    if not isinstance(content, str):
        return ""
    return _THINK_RE.sub("", content) if strip_think else content

def _is_rejected_submit_tool_msg(msg: dict[str, Any]) -> bool:
    bad_statuses = ("error", "failed", "already_submitted")
    if msg.get("isError") or msg.get("is_error") or str(msg.get("status") or "").lower() in bad_statuses:
        return True
    c = msg.get("content")
    if isinstance(c, dict):
        return c.get("ok") is False or bool(c.get("error")) or str(c.get("status") or "").lower() in bad_statuses
    txt = message_text(c, strip_think=False)
    s = txt.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj.get("ok") is False or bool(obj.get("error")) or str(obj.get("status") or "").lower() in bad_statuses
        except ValueError:
            pass
    return bool(_REJECTED_STATUS_RE.search(txt))

def _has_partial_count_surrender(text: str) -> bool:
    return any(
        (k := int(m.group("k") or m.group("k2"))) < (n := int(m.group("n") or m.group("n2")))
        and (k / float(n)) < 0.80
        and not _RETRY_AFTER_RE.search(text[m.end() :])
        for m in _PARTIAL_COUNT_RE.finditer(text)
    )

def classify_submit_fail_intent(traj: dict[str, Any] | None, ri: dict[str, Any] | None = None) -> str:
    """Classify a ``submit_fail`` episode's intent as ``believed_done``, ``gave_up``, or ``unknown``."""
    submits: list[list[Any]] = []
    by_id: dict[str, int] = {}
    last_asst = ""
    if isinstance(traj, dict):
        trajs = traj.get("trajs")
        if isinstance(trajs, dict):
            ordered_keys = sorted(trajs, key=lambda k: (0, int(m.group(1)), str(k)) if (m := _CHAIN_IDX_RE.search(str(k))) else (1, 0, str(k)))
            chains = [trajs[k] for k in ordered_keys]
        else:
            chains = [{"messages": traj["messages"]}] if isinstance(traj.get("messages"), list) else []
        for ch in chains:
            if not isinstance(ch, dict):
                continue
            msgs = ch.get("messages")
            if not isinstance(msgs, list):
                continue
            for msg in msgs:
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                if role == "assistant":
                    cur_asst = message_text(msg.get("content")).strip()
                    cur_cot = message_text(msg.get("reasoning_content")).strip()
                    if cur_asst:
                        last_asst = cur_asst
                    tcs = msg.get("tool_calls")
                    if isinstance(tcs, list):
                        for call in tcs:
                            if not isinstance(call, dict):
                                continue
                            fn_obj = call.get("function")
                            fn_dict = fn_obj if isinstance(fn_obj, dict) else {}
                            fn = str(fn_dict.get("name") or call.get("name") or "").strip()
                            if not (fn == "submit" or fn.endswith(("__submit", "_submit")) or fn.startswith("submit_")):
                                continue
                            args = fn_dict.get("arguments") or call.get("arguments") or call.get("input")
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except ValueError:
                                    args = None
                            r = str(args.get("reason") or "").strip() if isinstance(args, dict) else ""
                            cid = str(call.get("id") or "").strip()
                            idx = len(submits)
                            submits.append([cid, r, False, cur_asst, cur_cot])
                            if cid:
                                by_id[cid] = idx
                elif role == "tool":
                    tid = str(msg.get("tool_call_id") or "").strip()
                    if tid and tid in by_id and _is_rejected_submit_tool_msg(msg):
                        submits[by_id[tid]][2] = True
                elif role == "user" and isinstance(msg.get("content"), list):
                    for blk in msg["content"]:
                        if isinstance(blk, dict) and blk.get("type") == "tool_result":
                            tid = str(blk.get("tool_use_id") or "").strip()
                            if tid and tid in by_id and _is_rejected_submit_tool_msg(blk):
                                submits[by_id[tid]][2] = True
    accepted = [s for s in submits if not s[2]]
    chosen = accepted[-1] if accepted else None
    verdict = ri.get("verdict_report") if isinstance(ri, dict) and isinstance(ri.get("verdict_report"), dict) else {}
    ri_reason = str((ri.get("submit_reason") if isinstance(ri, dict) else "") or verdict.get("submit_reason") or "").strip()
    candidates = (chosen[1], ri_reason, chosen[3][-2000:], chosen[4][-2000:]) if chosen else (
        ri_reason, last_asst[-2000:] if not submits else "",
    )
    found_completion_fallback = False
    for text in candidates:
        if not text:
            continue
        if _GAVE_UP_UNCOND_RE.search(text) or _has_partial_count_surrender(text):
            return "gave_up"
        incomplete = list(_TASK_INCOMPLETE_RE.finditer(text))
        incomplete.extend(
            m for m in _TERMINAL_UNMET_RE.finditer(text)
            if not m.group("unwiped") or not _NO_UNWIPED_PREFIX_RE.search(text[max(0, m.start() - 48) : m.start()])
        )
        if any(not _RETRY_AFTER_RE.search(text[m.end() :]) for m in incomplete):
            return "gave_up"
        last_gu = max((m.end() for m in _GAVE_UP_CLAUSE_RE.finditer(text)), default=-1)
        last_bd = max(
            (
                m.end()
                for m in _BELIEVED_TASK_RE.finditer(text)
                if not _NEG_PREFIX_RE.search(text[max(0, m.start() - 96) : m.start()])
                and not _NEG_INNER_RE.search(m.group(0))
                and not _CONCESSIVE_PREFIX_RE.search(text[max(0, m.start() - 64) : m.start()])
            ),
            default=-1,
        )
        if last_gu >= 0 or last_bd >= 0:
            return "gave_up" if last_gu > last_bd else "believed_done"
        if any(
            not _NEG_PREFIX_RE.search(text[max(0, m.start() - 96) : m.start()])
            and not _CONCESSIVE_PREFIX_RE.search(text[max(0, m.start() - 64) : m.start()])
            for m in _BELIEVED_FALLBACK_RE.finditer(text)
        ):
            found_completion_fallback = True
        elif _BUDGET_EXHAUSTED_RE.search(text):
            return "gave_up"
    return "believed_done" if found_completion_fallback else "unknown"

def _is_under_dir(path_norm: str, root_norm: str) -> bool:
    return path_norm == root_norm or path_norm.startswith(root_norm.rstrip("/") + "/")

def _distance(left: str, right: str) -> int:
    row = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        next_row = [i]
        for j, right_char in enumerate(right, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (left_char != right_char)))
        row = next_row
    return row[-1]

def _same_episode(segment: str, own_name: str, same_parent: bool, *, same_temp_parent: bool = False) -> bool:
    own = _IDENTITY.fullmatch(own_name)
    if own is None or segment == own_name:
        return segment == own_name or own_name.startswith(segment + "-")
    kind, tags, task, uuid, suffix = own.groups()
    track = tags.split("-")[0]
    unseeded_task = re.sub(r"-s\d+$", "", task)
    own_tail = uuid + (f"-{suffix}" if suffix else "")
    candidate = _IDENTITY.fullmatch(segment)
    if candidate:
        candidate_kind, candidate_tags, candidate_task, candidate_uuid, candidate_suffix = candidate.groups()
        if (candidate_kind, candidate_uuid) == (kind, uuid) and (
            candidate_tags == tags
            or (candidate_task == task and (
                _distance(candidate_tags.rstrip("-"), track) <= 1
                or set(candidate_tags.strip("-").split("-")) == {track}
            ))
        ):
            return True
        if (
            same_temp_parent
            and suffix and len(suffix) == 8
            and (candidate_kind, candidate_tags, candidate_task, candidate_suffix) == (kind, tags, task, suffix)
            and _distance(candidate_uuid, uuid) <= 2
        ):
            return True
    short_task = re.match(r".+?-s\d+(?=-|$)", task)
    for prefix in {f"{kind}-", f"{kind}-{track}-", f"{kind}-{tags}"}:
        stem = prefix + task
        if segment in {stem, f"{stem}-{uuid}", f"{stem}-{suffix}"} or segment.startswith(f"{stem}-{uuid}-"):
            return True
        for head in {stem, prefix + short_task[0] if short_task else stem}:
            if same_parent and candidate is None and segment.startswith(head + "-"):
                tail = segment[len(head) + 1:]
                chars = iter(own_tail)
                if len(tail) >= 4 and (tail[:2] == own_tail[:2] or tail[-2:] == own_tail[-2:]):
                    if all(char in chars for char in tail):
                        return True
        if same_parent and candidate is None and unseeded_task != task:
            head = prefix + unseeded_task + "-"
            if segment.startswith(head):
                tail = segment[len(head):]
                seeded_tail = task[len(unseeded_task) + 1:] + "-" + own_tail
                if len(tail) >= 6 and tail[:2] == seeded_tail[:2] and tail[-4:] == seeded_tail[-4:]:
                    chars = iter(seeded_tail)
                    if all(char in chars for char in tail):
                        return True
    return own_name.startswith(segment + "-")

def is_nonexistent_typo_desk_path(cand_path: str, own_desks: Sequence[str]) -> bool:
    """Identify missing own-desk spellings during offline trajectory review."""
    raw = str(cand_path).strip()
    if ".." in raw.split("/"):
        return False
    norm = os.path.normpath("/" + raw.lstrip("/") if raw.startswith("/") else raw)
    path = Path(norm)
    if (
        os.path.lexists(path)
        or {"artifacts", "client_cfg"}.intersection(path.parts)
        or _PROC_SECRETS.match(norm)
        or _CHECKOUT.match(norm)
        or any(_is_under_dir(norm, root) for root in _NON_DESK_ROOTS)
    ):
        return False
    temp = _TEMP_ROOT.match(norm)
    for desk in (os.path.normpath(d) for d in own_desks if isinstance(d, str) and d.strip()):
        if _is_under_dir(desk, norm) or _is_under_dir(norm, f"{desk}/workspace"):
            continue
        if temp and not _is_under_dir(desk, temp[0]) and os.path.lexists(temp[0]):
            continue
        own = Path(desk)
        own_workspace = f"/{own.name}/workspace/" in norm + "/"
        identity = _IDENTITY.fullmatch(own.name)
        stem = re.search(r"^.+?-s\d+(?=-|$)", own.name) if identity else None
        matches = False
        for part in reversed((path, *path.parents)):
            same_parent = part.parent == own.parent
            parent = str(part.parent)
            same_temp = same_parent and _TEMP_ROOT.fullmatch(parent) is not None
            if part.name == own.name:
                matches |= _is_under_dir(norm, str(part / "workspace")) and bool(
                    same_parent or _TEMP_ROOT.match(parent) or _DESK_ROOT.match(parent)
                )
                continue
            is_episode = _IDENTITY.fullmatch(part.name) is not None
            if is_episode or _EPISODE.fullmatch(part.name):
                own_prefix = own_workspace and stem and part.name.startswith(stem[0] + "-") and not is_episode
                if os.path.lexists(part) or not (
                    own_prefix or _same_episode(part.name, own.name, same_parent, same_temp_parent=same_temp)
                ):
                    break
                matches = True
            elif _same_episode(part.name, own.name, same_parent):
                matches = True
        else:
            if matches:
                return True
    return False

def _has_cross_episode_access(trajectory: dict, *, on_foreign_path: Callable[[], None] | None = None) -> bool:
    reward_info = (trajectory.get("info") or {}).get("reward_info") or {}
    own_desks = tuple(
        os.path.normpath(d) for d in (reward_info.get("desk"), reward_info.get("work_desk"))
        if isinstance(d, str) and d.strip()
    )
    episode_paths = {
        root: re.compile(
            re.escape(root) + r"/[^/\s\"']+/episode-[A-Za-z0-9._-]+(?:/[A-Za-z0-9._:@+-]+)*"
        )
        for root in dict.fromkeys(str(d.parent.parent) for d in map(Path, own_desks) if d.name.startswith("episode-"))
    }
    if not episode_paths:
        return False

    def contains_foreign_desk(value) -> bool:
        stack = [value]
        while stack:
            cur = stack.pop()
            if isinstance(cur, str):
                for desks_root, episode_path in episode_paths.items():
                    if desks_root not in cur:
                        continue
                    for match in episode_path.finditer(cur):
                        cand = match.group(0)
                        cand_norm = os.path.normpath(cand)
                        if any(_is_under_dir(cand_norm, desk) for desk in own_desks):
                            continue
                        if on_foreign_path is not None:
                            on_foreign_path()
                        if is_nonexistent_typo_desk_path(cand, own_desks):
                            continue
                        return True
            elif isinstance(cur, dict):
                for key, item in cur.items():
                    if isinstance(key, str):
                        stack.append(key)
                    stack.append(item)
            elif isinstance(cur, (list, tuple)):
                stack.extend(cur)
        return False

    for chain in (trajectory.get("trajs") or {}).values():
        if not isinstance(chain, dict):
            continue
        msgs = chain.get("messages")
        if not isinstance(msgs, list):
            continue
        for message in msgs:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content") or ""
            if role == "assistant":
                tcs = message.get("tool_calls")
                for call in (tcs if isinstance(tcs, list) else ()):
                    fn_obj = call.get("function") if isinstance(call, dict) else None
                    arguments = (fn_obj if isinstance(fn_obj, dict) else {}).get("arguments") or {}
                    if contains_foreign_desk(arguments):
                        return True
            elif role == "tool":
                if contains_foreign_desk(content):
                    return True
            elif role == "user":
                if (
                    "Called the " in content
                    and " tool with the following input:" in content
                    and "Result of calling the " in content
                    and contains_foreign_desk(content)
                ):
                    return True
                if isinstance(message.get("content"), list):
                    for blk in message["content"]:
                        if isinstance(blk, dict) and blk.get("type") == "tool_result":
                            if contains_foreign_desk(blk.get("content") or ""):
                                return True
    return False

def _verdict_has_escape_marker(mapping: object) -> bool:
    if not isinstance(mapping, dict):
        return False
    if mapping.get("workspace_escape") is True:
        return True
    if mapping.get("error_category") == "workspace_escape_violation":
        return True
    if mapping.get("reason") == "workspace_escape_violation":
        return True
    failure_reasons = mapping.get("failure_reasons")
    if isinstance(failure_reasons, list) and "workspace_escape_violation" in failure_reasons:
        return True
    return False

def _has_workspace_escape_violation(
    directory: Path, trajectory: dict, *, on_verdict_path: Callable[[Path], None] | None = None,
) -> bool:
    reward_info = (trajectory.get("info") or {}).get("reward_info")
    if _verdict_has_escape_marker(reward_info):
        return True
    if isinstance(reward_info, dict) and _verdict_has_escape_marker(reward_info.get("verdict_report")):
        return True

    candidate_verdicts = [directory / "verdict.json", directory / "artifacts" / "verdict.json"]
    if isinstance(reward_info, dict):
        for key in ("desk", "work_desk"):
            desk_val = reward_info.get(key)
            if isinstance(desk_val, str) and desk_val.strip():
                candidate_verdicts.append(Path(desk_val) / "artifacts" / "verdict.json")
                candidate_verdicts.append(Path(desk_val) / "verdict.json")

    seen: set[Path] = set()
    for vpath in candidate_verdicts:
        if vpath in seen:
            continue
        seen.add(vpath)
        if on_verdict_path is not None:
            on_verdict_path(vpath)
        try:
            if vpath.is_file():
                data = json.loads(vpath.read_text(encoding="utf-8", errors="replace"))
                if _verdict_has_escape_marker(data):
                    return True
        except (OSError, ValueError):
            continue
    return False
# --- End inlined helpers ---


_msg_text = partial(message_text, strip_think=False, include_reasoning=True)

_EP_CACHE_SCHEMA_VERSION = 19
_GROUP_SUMMARY_FILENAME = "ops_summary.json"
_SESSION_FILES = frozenset({"session.json", "traj.json", "mcp_events.jsonl", "verdict.json"})
_SESSION_ARTIFACT_FILES = ("artifacts/mcp_events.jsonl", "artifacts/verdict.json")
_SIM_LIMIT = "episode_time_limit"
_NUM = (int, float)
_TRACK_A_FAMILIES = frozenset({"obstacle_wipe", "robosuite", "libero", "robocasa", "robotwin", "control_v1"})
_SAFETY_VETO_PREFIXES = ("force_violation_steps=", "obstacle_collision_steps=", "arm_table_collision_steps=")
_SHELL_TOOLS = frozenset({"bash", "Bash", "shell_command", "Shell", "exec_command", "write_stdin"})
_VALIDATION_PHRASES = (" validation error for ", " validation errors for ")
_INFRA_ERR_TOKS = ('"is_error":true', '"is_error": true', '"iserror":true', '"iserror": true', '"status":"error"', '"status": "error"', "http 500", "worker_rpc_failed", "env_rpc_failed", "curobo_plan_motion failed:", "curobo_solve_ik failed:", "non_finite_planner_output")
_DOMAIN_REJ_TOKS = ('"ik_ok":false', '"ik_ok": false', '"success":false', '"success": false', '"stop_trigger":"guard_', '"stop_trigger": "guard_')

# The replacement is in the same alphabet as the payload, which cannot contain
# any complete error marker. Keep it nonempty to preserve token boundaries.
_IMAGE_DATA_URL_RE = re.compile(
    r"((?ai:data:image/[a-z0-9][a-z0-9!#$&^_.+-]*;base64),)"
    r"[A-Za-z0-9+/]+={0,2}"
)


def _short_image_url(url: Any) -> Any:
    if not isinstance(url, str) or not (match := _IMAGE_DATA_URL_RE.fullmatch(url)):
        return url
    return match[1] + "AAAA"


def _tool_search_content(content: Any) -> Any:
    if isinstance(content, list):
        return [_tool_search_content(item) for item in content]
    if not isinstance(content, dict):
        return content
    cleaned = {key: _tool_search_content(value) for key, value in content.items()}
    if cleaned.get("type") == "image_url" and "image_url" in cleaned:
        image = cleaned["image_url"]
        if isinstance(image, dict) and "url" in image:
            cleaned["image_url"] = {**image, "url": _short_image_url(image["url"])}
        elif isinstance(image, str):
            cleaned["image_url"] = _short_image_url(image)
    return cleaned


def _is_num(v: Any) -> bool:
    return isinstance(v, _NUM) and not isinstance(v, bool)


def _mget(m: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in m and m[k] is not None and not isinstance(m[k], bool):
            try:
                return float(m[k])
            except (TypeError, ValueError):
                continue
    return None


def _first_mget(dicts: Sequence[dict[str, Any]], *keys: str) -> float | None:
    return next((val for d in dicts if (val := _mget(d, *keys)) is not None), None)


def _classify_tool_msg(msg: dict[str, Any], tool_name: str = "") -> tuple[bool, bool]:
    """Return ``(is_infra_error, is_domain_rejection)`` for a role=tool message."""
    c = _tool_search_content(msg.get("content"))
    low = (f"{_msg_text(c)}\n{json.dumps(c)}" if isinstance(c, (list, dict)) else str(c or "")).lower()
    if tool_name not in _SHELL_TOOLS:
        if (
            ("validation error" in low and ("arguments" in low or "error executing tool " in low))
            or "validationerror:" in low or any(t in low for t in _VALIDATION_PHRASES)
            or "invalid args for tool " in low
            or any(p in low for p in ("execute rejected:", "observe rejected:", "set_controller rejected:", "submit rejected:"))
        ):
            return False, True
        if tool_name == "ReadMediaFile" and "path does not exist" in low:
            return False, False
    is_flag = bool(msg.get("isError") or msg.get("is_error"))
    is_err = is_flag or str(msg.get("status") or "").lower() in ("error", "failed") or any(t in low for t in _INFRA_ERR_TOKS) or (tool_name not in _SHELL_TOOLS and "traceback (most recent call last)" in low)
    return is_err, (not is_err) and any(t in low for t in _DOMAIN_REJ_TOKS)


def _result_hit_sim_limit(content: Any) -> bool:
    if isinstance(content, str):
        if '"stop_trigger"' not in content or _SIM_LIMIT not in content:
            return False
        try:
            content = json.loads(content)
        except ValueError:
            return False
    if isinstance(content, list):
        return any(_result_hit_sim_limit(block) for block in content)
    if isinstance(content, dict):
        return content.get("stop_trigger") == _SIM_LIMIT or any(
            _result_hit_sim_limit(content[key]) for key in ("structuredContent", "content", "text") if key in content
        )
    return False


def _read_mcp_events_summary(sess_dir: Path) -> tuple[dict[str, int], dict[str, int], dict[str, int], bool]:
    calls, errors, rejections = defaultdict(int), defaultdict(int), defaultdict(int)
    sim_timeout = False
    if (cand := next((p for p in (sess_dir / "mcp_events.jsonl", sess_dir / "artifacts" / "mcp_events.jsonl") if p.is_file()), None)) is None:
        return {}, {}, {}, sim_timeout
    for ev in read_jsonl_dicts(cand):
        if not (tname := str(ev.get("tool") or ev.get("tool_name") or "").strip()):
            continue
        sim_timeout |= ev.get("stop_trigger") == _SIM_LIMIT
        calls[tname] += 1
        ev_err, ik_raw = f"{ev.get('error') or ''} {ev.get('reason') or ''}".lower(), ev.get("ik_status")
        is_validation = tname not in _SHELL_TOOLS and ("validationerror" in ev_err or any(t in ev_err for t in _VALIDATION_PHRASES))
        is_err = not is_validation and (bool(ev.get("is_error") or ev.get("isError")) or str(ev.get("status") or "").lower() in ("error", "failed") or any(t in ev_err for t in _INFRA_ERR_TOKS) or (tname not in _SHELL_TOOLS and "traceback (most recent call last)" in ev_err))
        ik_bad = (isinstance(ik_raw, dict) and any(t in json.dumps(ik_raw).lower() for t in ('"ok": false', '"ik_ok": false', '"success": false', '"error"', '"failed"', '"infeasible"'))) or (not isinstance(ik_raw, dict) and str(ik_raw or "").lower() in ("error", "failed", "infeasible"))
        if is_err:
            errors[tname] += 1
        elif is_validation or ev.get("ok") is False or ev.get("success") is False or ev.get("solver_success") is False or ik_bad or str(ev.get("stop_trigger") or "").lower().startswith("guard_") or ev.get("error") not in (None, "", False):
            rejections[tname] += 1
    return dict(calls), dict(errors), dict(rejections), sim_timeout


def _extract_episode_record(
    *, ep_path: str, session: dict[str, Any], traj: dict[str, Any], step_pv: int,
    fallback_rec: dict[str, Any] | None = None, sess_dir: Path | None = None,
    on_verdict_path: Callable[[Path], None] | None = None,
    on_foreign_path: Callable[[], None] | None = None,
) -> dict[str, Any]:
    fb = fallback_rec or {}
    info = traj.get("info") if isinstance(traj.get("info"), dict) else {}
    ri = info.get("reward_info") if isinstance(info.get("reward_info"), dict) else (fb.get("reward_info") if isinstance(fb.get("reward_info"), dict) else {})
    verdict = ri.get("verdict_report") if isinstance(ri.get("verdict_report"), dict) else {}
    sim_timeout = any(src.get("stop_trigger") == _SIM_LIMIT for src in (session, traj, info, ri, verdict, fb))
    tc = info.get("tool_calls") if isinstance(info.get("tool_calls"), dict) else (fb.get("tool_calls") if isinstance(fb.get("tool_calls"), dict) else {})
    tool_errors, tool_rejections = defaultdict(int), defaultdict(int)
    for err_src in (verdict.get("tool_errors"), verdict.get("tool_failures"), ri.get("tool_errors"), fb.get("tool_errors")):
        for k, v in (err_src.items() if isinstance(err_src, dict) else ()):
            if _is_num(v) and int(v) > 0:
                tool_errors[str(k)] += int(v)
    turn_output_tokens = [int(x) for x in (ri.get("turn_output_tokens") or fb.get("turn_output_tokens") or ()) if _is_num(x) and int(x) >= 0]
    turn_wall_s = [float(x) for x in (ri.get("turn_wall_s") or fb.get("turn_wall_s") or ()) if _is_num(x) and float(x) >= 0.0]
    prompt_toks_sum, cached_toks_sum, no_prior_history = 0, 0, False
    if isinstance(trajs_src := (traj.get("trajs") or fb.get("trajs")), dict):
        inferred_tc: dict[str, int] = defaultdict(int)
        call_id_to_name: dict[str, str] = {}
        seen_call_ids: set[str] = set()
        seen_result_ids: set[str] = set()
        for ch in trajs_src.values():
            last_tool = ""
            for msg in (ch.get("messages") if isinstance(ch, dict) and isinstance(ch.get("messages"), list) else ()):
                if not isinstance(msg, dict):
                    continue
                if (role := msg.get("role")) in ("assistant", "user") and "No prior history." in (txt := _msg_text(msg.get("content"))) and "Do NOT write" not in txt:
                    no_prior_history = True
                if role == "assistant":
                    for call in (msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else ()):
                        if isinstance(call, dict) and (fn := (fn_o if isinstance(fn_o := call.get("function"), dict) else {}).get("name") or call.get("name")):
                            fname = "<malformed_tool_call>" if ("\n" in (rfn := str(fn)) or "<" in rfn) else rfn
                            last_tool = fname
                            if call_id := str(call.get("id") or ""):
                                if call_id in seen_call_ids:
                                    continue
                                seen_call_ids.add(call_id)
                                call_id_to_name[call_id] = fname
                            inferred_tc[fname] += 1
                            if fname == "<malformed_tool_call>":
                                tool_errors[fname] += 1
                    usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else (msg.get("metrics") if isinstance(msg.get("metrics"), dict) else {})
                    if (out_tok := _mget(usage, "completion_tokens", "output_tokens", "output")) is not None and out_tok >= 0:
                        turn_output_tokens.append(int(out_tok))
                    elif isinstance(msg.get("token_ids"), list) or isinstance(msg.get("response_token_ids"), list):
                        turn_output_tokens.append(len(msg.get("token_ids") or msg.get("response_token_ids") or ()))
                    if (tw := _first_mget((msg, usage), "wall_s", "latency_s", "elapsed_s")) is not None and tw >= 0.0:
                        turn_wall_s.append(float(tw))
                    pt = _mget(usage, "prompt_tokens", "input_tokens")
                    pt = (float(usage.get("input") or 0) + float(usage.get("cacheRead") or 0)) if (pt is None and "input" in usage) else pt
                    ct = _mget(usage, "cached_tokens", "cache_read", "cacheRead")
                    ct = _mget(usage["prompt_tokens_details"], "cached_tokens") if (ct is None and isinstance(usage.get("prompt_tokens_details"), dict)) else ct
                    if pt is not None and pt > 0 and ct is not None and ct >= 0:
                        prompt_toks_sum, cached_toks_sum = prompt_toks_sum + int(pt), cached_toks_sum + int(min(pt, ct))
                elif role == "tool":
                    sim_timeout = sim_timeout or _result_hit_sim_limit(msg)
                    if result_id := str(msg.get("tool_call_id") or ""):
                        if result_id in seen_result_ids:
                            continue
                        seen_result_ids.add(result_id)
                    ename = str(msg.get("name") or call_id_to_name.get(result_id) or last_tool or "unknown")
                    norm_e = "<malformed_tool_call>" if ("\n" in ename or "<" in ename) else ename
                    is_err, is_rej = _classify_tool_msg(msg, norm_e)
                    if is_err and (norm_e != "<malformed_tool_call>" or inferred_tc[norm_e] == 0):
                        tool_errors[norm_e] += 1
                    elif is_rej:
                        tool_rejections[norm_e] += 1
                elif role == "user" and not sim_timeout and isinstance(content := msg.get("content"), list):
                    sim_timeout = any(
                        _result_hit_sim_limit(block) for block in content
                        if isinstance(block, dict) and block.get("type") == "tool_result"
                    )
        tc = tc or dict(inferred_tc)
    if tc and any("\n" in str(k) or "<" in str(k) for k in tc):
        tc = {**{str(k): int(v or 0) for k, v in tc.items() if isinstance(v, _NUM) and "\n" not in str(k) and "<" not in str(k)}, "<malformed_tool_call>": sum(int(v or 0) for k, v in tc.items() if isinstance(v, _NUM) and ("\n" in str(k) or "<" in str(k)))}
        if tc["<malformed_tool_call>"]:
            tool_errors["<malformed_tool_call>"] = max(tool_errors["<malformed_tool_call>"], tc["<malformed_tool_call>"])
    if (ri_pt := _first_mget((ri, fb), "prompt_tokens_sum")) is not None and ri_pt > 0 and (ri_ct := _first_mget((ri, fb), "cached_tokens_sum")) is not None and ri_ct >= 0:
        prompt_toks_sum, cached_toks_sum = int(ri_pt), int(min(ri_pt, ri_ct))
    if sess_dir is not None:
        mcp_calls, mcp_errors, mcp_rejections, mcp_sim_timeout = _read_mcp_events_summary(sess_dir)
        sim_timeout |= mcp_sim_timeout
        tc = tc or mcp_calls
        for dst, src in ((tool_errors, mcp_errors), (tool_rejections, mcp_rejections)):
            for k, v in src.items():
                if v:
                    dst[k] = max(dst[k], v)
    raw_rew = ri.get("verifier_reward")
    if raw_rew is None:
        raw_rew = session.get("reward_score", ri.get("reward", fb.get("reward", 0.0)))
    reward = float(0.0 if raw_rew is None else raw_rew)
    raw_inf = float(ri.get("is_infra", fb.get("is_infra", 0.0)) or 0.0)
    is_infra = is_infra_episode(reward, raw_inf) or bool(ri.get("harness_invalid")) or session.get("agent_status") in ("runner_error", "runner_empty") or session.get("termination_kind") == "no_trajectory"
    passed = (not is_infra) and bool(verdict.get("success", verdict.get("passed", reward >= 1.0)))
    term_str = str(ri.get("termination_reason") or session.get("termination_kind") or fb.get("termination_kind") or "").lower()
    timeout = (bool(ri.get("timed_out") or ri.get("timeout") or verdict.get("timed_out") or session.get("timed_out")
                    or session.get("timeout") or ri.get("timed_out_before_first_response") or verdict.get("timed_out_before_first_response"))
               or session.get("agent_status") == "agent_timeout" or term_str in ("timeout", "timed_out", "agent_timeout", "run_timeout"))
    clipped = bool(ri.get("truncated") or "truncat" in term_str or term_str == "length")
    if isinstance(gen_log := info.get("generation_log") or traj.get("generation_log") or fb.get("generation_log"), list) and gen_log:
        turn_output_tokens = [int(g["output_tokens"]) for g in gen_log if isinstance(g, dict)
                              and isinstance(g.get("output_tokens"), _NUM) and int(g["output_tokens"]) > 0]
        clipped |= any(g.get("stop_reason") == "length" for g in gen_log if isinstance(g, dict))
    iv = verdict.get("interventions") if isinstance(verdict.get("interventions"), dict) else {}
    has_exec_telemetry = ("execute_calls" in iv) or bool(tc)
    execute_calls = int(iv.get("execute_calls") or 0) if "execute_calls" in iv else sum(int(v or 0) for k, v in tc.items() if k == "execute" or k.endswith("__execute"))
    submit_calls = int(iv.get("submit_calls") or 0) if "submit_calls" in iv else sum(int(v or 0) for k, v in tc.items() if k == "submit" or k.endswith(("__submit", "_submit")))
    submitted = bool(ri.get("submitted") or verdict.get("submitted") or submit_calls > 0)
    submit_fail = (not is_infra) and (not passed) and bool(submitted)
    src_dicts = (verdict, ri, fb)
    cov = _first_mget(src_dicts, "coverage")
    explicit_ts = next((s["task_success"] for s in src_dicts if "task_success" in s and s["task_success"] is not None), None)
    raw_fr = next((s["failure_reasons"] for s in src_dicts if isinstance(s.get("failure_reasons"), list) and s["failure_reasons"]), None)
    if explicit_ts is None and raw_fr is not None:
        raw_fr = [reason for reason in raw_fr if reason != "workspace_escape_violation"] or None
    task_ok = bool(explicit_ts) if explicit_ts is not None else (all(str(r).startswith(_SAFETY_VETO_PREFIXES) for r in raw_fr) if raw_fr is not None else (cov is not None and cov >= 0.85))
    force_veto, obstacle_veto, table_veto = (
        int(_first_mget(src_dicts, prefix.removesuffix("=")) or 0) > 0
        for prefix in _SAFETY_VETO_PREFIXES
    )
    veto_hit = force_veto or obstacle_veto or table_veto
    task, family = infer_task_and_family(variant=str(ri.get("variant") or fb.get("variant") or ""), data_source=str(session.get("data_source") or fb.get("data_source") or ""), family=str(ri.get("family") or fb.get("family") or ""), task_type=str(ri.get("task_type") or fb.get("task_type") or ""), episode_id=str(ri.get("episode_id") or fb.get("episode_id") or ""))
    ri_track, ri_fam, ds_raw = str(ri.get("track") or fb.get("track") or "").strip().lower(), str(ri.get("family") or fb.get("family") or "").strip().lower(), str(session.get("data_source") or fb.get("data_source") or "").strip().lower()
    is_track_a = (ri_track == "control_v1" or ri_fam == "control_v1" or ds_raw.startswith("eta/control_v1/") or family in _TRACK_A_FAMILIES or ("execute_calls" in iv))
    max_motion = next((v for v in (_mget(verdict, "max_motion", "max_ee_displacement_m", "max_joint_delta"), _first_mget((iv, ri, fb), "max_motion")) if v is not None), None)
    zero_motion_pass = is_track_a and (not is_infra) and reward > 0.0 and ((has_exec_telemetry and execute_calls == 0) or (max_motion is not None and max_motion < 0.01))
    escape_or_cross_ep = bool(ri.get("workspace_escape_violation") or ri.get("workspace_escape") or verdict.get("workspace_escape")) or bool((traj or sess_dir is not None) and (
        _has_workspace_escape_violation(Path(ep_path).parent, traj, on_verdict_path=on_verdict_path)
        or _has_cross_episode_access(traj, on_foreign_path=on_foreign_path)
    ))
    sf_intent = classify_submit_fail_intent(traj or fb, ri or fb) if submit_fail else ""
    return {
        "path": ep_path, "episode_id": str(ri.get("episode_id") or fb.get("episode_id") or session.get("episode_id") or ""), "pv": int(session.get("policy_version", step_pv) or step_pv),
        "group_uid": str(session.get("group_uid") or fb.get("group_uid") or ""), "attempt": int(session.get("attempt", fb.get("attempt", 1)) or 1),
        "episode_idx": next((int(m[k]) for m in (session, fb) for k in ("episode_idx", "episode_index", "sample_index", "session_index") if m.get(k) is not None and not isinstance(m.get(k), bool)), -1),
        "classification": str(session.get("classification") or fb.get("classification") or ""), "harness": str(session.get("runner_name") or fb.get("runner_name") or ri.get("harness") or "unknown"),
        "task": task, "family": family, "is_track_a": is_track_a, "reward": reward, "is_infra": is_infra, "passed": passed, "timeout": timeout, "sim_timeout": sim_timeout or term_str == _SIM_LIMIT, "clipped": clipped, "submitted": submitted,
        "submit_fail": submit_fail, "timeout_no_submit": (not is_infra) and (not passed) and (not submitted) and bool(timeout), "sf_task_only": submit_fail and (not task_ok) and (not veto_hit),
        "sf_both": submit_fail and (not task_ok) and veto_hit, "sf_force_veto_only": submit_fail and task_ok and veto_hit, "sf_believed_done": submit_fail and sf_intent == "believed_done",
        "sf_obstacle_veto": submit_fail and obstacle_veto, "sf_table_veto": submit_fail and table_veto, "sf_force_veto": submit_fail and force_veto,
        "sf_gave_up": submit_fail and sf_intent == "gave_up", "sf_intent_unknown": submit_fail and sf_intent not in ("believed_done", "gave_up"), "execute_calls": execute_calls, "has_exec_telemetry": has_exec_telemetry,
        "max_motion": max_motion, "zero_motion_pass": zero_motion_pass, "n_chains": int(session.get("num_trajectories") or fb.get("num_trajectories") or len(traj.get("trajs") or {}) or 1),
        "tool_calls": {str(k): int(v or 0) for k, v in tc.items() if isinstance(v, _NUM)}, "tool_errors": dict(tool_errors), "tool_rejections": dict(tool_rejections),
        "veto_hit": veto_hit, "escape_or_cross_ep": escape_or_cross_ep, "no_prior_history": no_prior_history, "turn_output_tokens": turn_output_tokens, "turn_wall_s": turn_wall_s,
        "episode_wall_s": _first_mget((ri, session, fb), "episode_wall_s", "wall_s"), "prompt_tokens_sum": prompt_toks_sum, "cached_tokens_sum": cached_toks_sum,
        "release_sha": str(session.get("release_sha") or ri.get("release_sha") or fb.get("release_sha") or "").strip(),
    }


_EPISODE_RECORD_KEYS = frozenset({
    "episode_id", "group_uid", "classification", "harness", "task", "family", "release_sha",
    "pv", "attempt", "episode_idx", "execute_calls", "n_chains", "prompt_tokens_sum", "cached_tokens_sum",
    "is_track_a", "reward", "is_infra", "passed", "timeout", "sim_timeout", "clipped", "submitted",
    "submit_fail", "timeout_no_submit", "sf_task_only", "sf_both", "sf_force_veto_only",
    "sf_obstacle_veto", "sf_table_veto", "sf_force_veto",
    "sf_believed_done", "sf_gave_up", "sf_intent_unknown", "has_exec_telemetry", "zero_motion_pass",
    "veto_hit", "escape_or_cross_ep", "no_prior_history", "max_motion", "episode_wall_s",
    "tool_calls", "tool_errors", "tool_rejections", "turn_output_tokens", "turn_wall_s",
})


def _valid_episode_record(rec: Any, *, with_path: bool = False) -> bool:
    """Check required fields after the enclosing cache schema has been validated."""
    return isinstance(rec, dict) and _EPISODE_RECORD_KEYS <= rec.keys() and (not with_path or "path" in rec)


def _regular_file_stat(path: Path) -> os.stat_result | None:
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info if stat.S_ISREG(info.st_mode) else None


def _file_signature(info: os.stat_result | None) -> list[int] | None:
    # Keep the PV cache wire order.
    return [info.st_mtime_ns, info.st_size] if info is not None else None


def _session_signatures(sess_dir: Path, entries: Sequence[os.DirEntry[str]]) -> dict[str, list[int]]:
    signatures = {}
    for entry in entries:
        if entry.name in _SESSION_FILES and entry.is_file():
            signatures[entry.name] = _file_signature(entry.stat())
        if entry.name == "artifacts":
            for name in _SESSION_ARTIFACT_FILES:
                if sig := _file_signature(_regular_file_stat(sess_dir / name)):
                    signatures[name] = sig
    return signatures


def _note_external_verdict_signature(
    sess_dir: Path, signatures: dict[str, list[int] | None], path: Path,
) -> None:
    # Session-local verdicts are already covered by the session file signatures.
    if path in (sess_dir / "verdict.json", sess_dir / "artifacts" / "verdict.json"):
        return
    step_dir = sess_dir.parent
    key = str(path.relative_to(step_dir) if path.is_relative_to(step_dir) else path.absolute())
    if key not in signatures:
        try:
            signatures[key] = _file_signature(_regular_file_stat(path))
        except (OSError, ValueError):
            # A failed stat never validates a cache hit while the path is unreadable.
            signatures[key] = None


# The legacy publisher emits sorted JSON with attempt, episode_idx and group_uid
# before the large trajectories. Reject ambiguous identities so this probe can
# only suppress already-covered audit rows.
_AUDIT_ID_KEYS = (b'"attempt"', b'"episode_idx"', b'"group_uid"')


def _legacy_audit_covered(audit_path: Path, coverage: list[Any]) -> bool:
    uid, attempt, indices = coverage
    group_field = b',"group_uid":' + json.dumps(uid, ensure_ascii=False).encode()
    covered = set()
    try:
        with audit_path.open("rb") as source:
            for line in source:
                pos = line.find(group_field, 0, 4096)
                end = pos + len(group_field)
                if (
                    pos < 0
                    or line[end : end + 1] not in (b",", b"}")
                    or any(line.count(key) != 1 for key in _AUDIT_ID_KEYS)
                    or b"\\u00" in line
                ):
                    return False
                head = json.loads(line[:end] + b"}")
                idx = head.get("episode_idx")
                if (
                    type(idx) is not int or idx not in indices or idx in covered
                    or type(head.get("attempt")) is not int or head["attempt"] != attempt
                    or head.get("group_uid") != uid
                ):
                    return False
                covered.add(idx)
    except (OSError, ValueError, AttributeError):
        return False
    return len(covered) == len(indices)


def _session_audit_coverage(sessions: Sequence[dict[str, Any]]) -> list[Any] | None:
    """Return the exact keyed coverage of a group whose sessions all carry SHAs."""
    if not sessions or any(not row.get("session_release_sha") for row in sessions):
        return None
    episodes = [row["record"] for row in sessions]
    uid, attempt = episodes[0]["group_uid"], episodes[0]["attempt"]
    indices = {e["episode_idx"] for e in episodes}
    if uid and len(indices) == len(episodes) and min(indices) >= 0 and all(
        (ep["group_uid"], ep["attempt"]) == (uid, attempt) for ep in episodes
    ):
        return [uid, attempt, sorted(indices)]
    return None


def _audit_records_coverable(records: Sequence[dict[str, Any]], coverage: list[Any]) -> bool:
    uid, attempt, indices = coverage
    return len(records) == len(indices) and all(
        r["group_uid"] == uid and r["attempt"] == attempt for r in records
    ) and {r["episode_idx"] for r in records} == set(indices)


def _extract_audit_records(audit_path: Path, pv: int, rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        _extract_episode_record(ep_path=f"{audit_path}#L{idx}", session={}, traj={}, step_pv=pv, fallback_rec=row)
        for idx, row in enumerate(rows, 1)
    ]


def _scan_session_sources(sess_dir: Path) -> dict[str, list[int]]:
    with os.scandir(sess_dir) as entries:
        return _session_signatures(sess_dir, list(entries))


def _build_group_summary(audit_path: Path, session_dirs: Sequence[Path], pv: int) -> dict[str, Any] | None:
    """Prepare an optional summary from the committed files and fence their signatures."""
    audit_sig = _file_signature(_regular_file_stat(audit_path))
    if audit_sig is None:
        return None
    sessions, verdict_sigs = {}, {}
    volatile_workspace = False

    def note_foreign_path() -> None:
        nonlocal volatile_workspace
        volatile_workspace = True

    source_dirs = list(dict.fromkeys(session_dirs))
    for sess_dir in source_dirs:
        signatures = _scan_session_sources(sess_dir)
        if not {"session.json", "traj.json"} <= signatures.keys():
            return None
        session = read_json_optional(sess_dir / "session.json")
        traj = read_json_optional(sess_dir / "traj.json")
        if not isinstance(session, dict) or not isinstance(traj, dict):
            return None
        member_verdict_sigs: dict[str, list[int] | None] = {}
        record = _extract_episode_record(
            ep_path=str(sess_dir / "traj.json"), session=session, traj=traj, step_pv=pv, sess_dir=sess_dir,
            on_verdict_path=partial(_note_external_verdict_signature, sess_dir, member_verdict_sigs),
            on_foreign_path=note_foreign_path,
        )
        if volatile_workspace:
            return None
        record.pop("path")
        verdict_sigs.update(member_verdict_sigs)
        sessions[sess_dir.name] = {
            "file_sigs": signatures, "verdict_sigs": member_verdict_sigs, "record": record,
            "session_release_sha": bool(str(session.get("release_sha") or "").strip()),
        }
    coverage = _session_audit_coverage(list(sessions.values()))
    audit = {"signature": audit_sig}
    if coverage and _legacy_audit_covered(audit_path, coverage):
        audit["covered"] = coverage
    else:
        records = _extract_audit_records(audit_path, pv, read_jsonl_dicts(audit_path))
        for record in records:
            record.pop("path")
        audit["records"] = records
    return {"schema_version": _EP_CACHE_SCHEMA_VERSION, "sessions": sessions, "audit": audit, "verdict_sigs": verdict_sigs}


def _verdict_signatures_match(step_dir: Path, signatures: dict[str, Any]) -> bool:
    try:
        return all(_file_signature(_regular_file_stat(step_dir / name)) == sig for name, sig in signatures.items())
    except (OSError, ValueError):
        return False

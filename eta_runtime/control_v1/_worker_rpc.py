"""Length-prefixed pickle frames and static checker-source extraction for isolated workers."""

from __future__ import annotations

import ast
import inspect
import pickle
import struct
import textwrap
from typing import Any, BinaryIO, Iterable, List, Tuple

STDIN_EOF_MESSAGE = "Truncated RPC payload on stdin"

DEFAULT_CHECKER_MODULE_PREFIXES: Tuple[str, ...] = (
    "robocasa.",
    "robosuite.",
    "envs.",
    "_robocasa_fixtures",
    "eta_runtime.control_v1._robocasa_fixtures",
)
_SKIP_HELPER_NAMES = frozenset(
    {
        "check_arm_function",
        "get_pose",
        "get_qlimits",
        "get_qpos",
        "get_qvel",
        "get_actor_pose",
        "get_functional_point",
        "get_int_sites",
        "_update_render",
        "step",
        "reset",
    }
)
_CHECKER_HEADER = (
    '"""Read-only static reference source for this episode\'s upstream task success predicate.\n'
    "\n"
    "Extracted strictly from static checker code (no live state, GT coordinates, or seeds).\n"
    '"""\n'
)


def _safe_getattr(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def extract_task_checker_source(
    primary_fn: Any,
    *,
    obj: Any = None,
    extra_callables: Iterable[Any] = (),
    allowed_module_prefixes: Tuple[str, ...] = DEFAULT_CHECKER_MODULE_PREFIXES,
    max_chars: int = 24000,
) -> str:
    """Extract static Python source of ``primary_fn`` and its 1-hop checker helpers.

    Never reads live simulator state, never emits host file paths, and fails closed
    to ``""`` on any introspection error, wrapper indirection, or size cap overflow.
    """
    blocks: List[str] = []
    seen: set[Tuple[str, str]] = set()
    seen_super: set[Tuple[type, Tuple[str, str]]] = set()
    src_cache: dict[Tuple[str, str], str] = {}

    def _raw_callable(target: Any) -> Any:
        fn = getattr(target, "__func__", target)
        # Python's inspect.getsource() unwraps __wrapped__ internally; fail closed so a
        # @functools.wraps decorator can neither hide altered semantics nor spoof __module__.
        if hasattr(fn, "__wrapped__"):
            return None
        return fn

    def _module_allowed(raw: Any) -> bool:
        mod = str(getattr(raw, "__module__", "") or "")
        return any(mod == p or mod.startswith(p) for p in allowed_module_prefixes)

    def _follow_super(owner_cls: type, raw: Any, fn_src: str) -> None:
        try:
            tree = ast.parse(fn_src)
        except SyntaxError:
            return
        mro = getattr(owner_cls, "__mro__", ())
        if not mro:
            return
        raw_name = str(getattr(raw, "__name__", "") or "")
        start_idx: int | None = None
        code_obj = getattr(raw, "__code__", None)
        closure = getattr(raw, "__closure__", None)
        if code_obj is not None and closure and "__class__" in code_obj.co_freevars:
            try:
                lex_cls = closure[code_obj.co_freevars.index("__class__")].cell_contents
                if isinstance(lex_cls, type) and lex_cls in mro:
                    start_idx = mro.index(lex_cls)
            except ValueError:
                pass
        if start_idx is None:
            for idx, cls in enumerate(mro):
                attr = cls.__dict__.get(raw_name)
                if attr is raw or (isinstance(attr, (classmethod, staticmethod)) and attr.__func__ is raw):
                    start_idx = idx
                    break
        if start_idx is None:
            return
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            # Restrict to zero-arg super().<method>(...) so explicit aliased anchors cannot mis-resolve.
            if not (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Call)
                and isinstance(func.value.func, ast.Name)
                and func.value.func.id == "super"
                and not func.value.args
                and not func.value.keywords
            ):
                continue
            method_name = func.attr
            if method_name.startswith("__") or method_name in _SKIP_HELPER_NAMES:
                continue
            for base in mro[start_idx + 1 :]:
                if method_name in base.__dict__:
                    parent_fn = _safe_getattr(base, method_name)
                    _add(
                        f"super({mro[start_idx].__name__}).{method_name} ({base.__name__})",
                        parent_fn,
                        require_allowed=True,
                        owner_cls=owner_cls,
                    )
                    break

    def _add(
        label: str,
        target: Any,
        *,
        require_allowed: bool = False,
        owner_cls: type | None = None,
    ) -> str | None:
        if not callable(target):
            return None
        try:
            raw = _raw_callable(target)
            if raw is None or (require_allowed and not _module_allowed(raw)):
                return None
            key = (str(getattr(raw, "__module__", "") or ""), str(getattr(raw, "__qualname__", "") or ""))
            if not key[1]:
                return None
            src = src_cache.get(key)
            if src is None:
                src = textwrap.dedent(inspect.getsource(raw)).strip()
                if not src:
                    return None
                src_cache[key] = src
        except Exception:
            return None
        emitted = False
        if key not in seen:
            seen.add(key)
            blocks.append(f"# --- {label} ---\n{src}")
            emitted = True
        resolved_cls = owner_cls
        if resolved_cls is None:
            bound_self = getattr(target, "__self__", None)
            if bound_self is not None:
                resolved_cls = bound_self if isinstance(bound_self, type) else type(bound_self)
        if resolved_cls is not None and (resolved_cls, key) not in seen_super:
            seen_super.add((resolved_cls, key))
            _follow_super(resolved_cls, raw, src)
        return src if emitted else None

    def _collect_1hop(fn_obj: Any, fn_src: str) -> None:
        try:
            tree = ast.parse(fn_src)
        except SyntaxError:
            return
        raw = _raw_callable(fn_obj)
        if raw is None:
            return
        receiver = getattr(fn_obj, "__self__", None)
        if receiver is None:
            receiver = obj
        fn_globals = getattr(raw, "__globals__", None) or {}
        freevars: dict[str, Any] = {}
        code_obj = getattr(raw, "__code__", None)
        closure = getattr(raw, "__closure__", None)
        if code_obj is not None and closure:
            for name, cell in zip(code_obj.co_freevars, closure):
                try:
                    freevars[name] = cell.cell_contents
                except ValueError:
                    pass

        def _add_holder_method(prefix: str, holder: Any, method_name: str) -> None:
            holder_cls = holder if isinstance(holder, type) else type(holder)
            target = _safe_getattr(holder, method_name)
            _add(
                f"{prefix}.{method_name} ({holder_cls.__name__})",
                target,
                require_allowed=True,
                owner_cls=holder_cls,
            )
            # Expose static articulated-fixture state-machine logic (e.g. latch/snap-back rules)
            # alongside get_state(); emit both instance override (wrapper) and class method so
            # wrapper closures delegating to orig_update(env) retain the underlying state machine
            # while unpatched fixtures deduplicate to 1 block via `seen`.
            for upd in (
                inspect.getattr_static(holder, "update_state", None),
                _safe_getattr(holder_cls, "update_state"),
            ):
                if callable(upd):
                    _add(
                        f"{prefix}.update_state ({holder_cls.__name__})",
                        upd,
                        require_allowed=True,
                        owner_cls=holder_cls,
                    )

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name):
                target = freevars.get(func.id, fn_globals.get(func.id))
                if callable(target):
                    _add(func.id, target, require_allowed=True)
            elif isinstance(func, ast.Attribute):
                method_name = func.attr
                if method_name.startswith("__") or method_name in _SKIP_HELPER_NAMES:
                    continue
                val = func.value
                # Case 1: <mod>.<fn>(...) or <freevar>.<method>(...) or self.<method>(...)
                if isinstance(val, ast.Name):
                    if val.id == "self" and receiver is not None:
                        # Require a class-defined method so dynamic per-episode instance aliases
                        # bound in reset()/load_actors() (e.g. left vs right arm selector) cannot leak.
                        if callable(_safe_getattr(type(receiver), method_name)):
                            target = _safe_getattr(receiver, method_name)
                            _add(f"self.{method_name}", target, require_allowed=True, owner_cls=type(receiver))
                    elif val.id in freevars:
                        holder = freevars[val.id]
                        if holder is not None:
                            _add_holder_method(val.id, holder, method_name)
                    else:
                        mod = fn_globals.get(val.id)
                        if mod is not None:
                            target = _safe_getattr(mod, method_name)
                            _add(f"{val.id}.{method_name}", target, require_allowed=True)
                # Case 2: self.<attr>.<method>(...)
                elif (
                    receiver is not None
                    and isinstance(val, ast.Attribute)
                    and isinstance(val.value, ast.Name)
                    and val.value.id == "self"
                ):
                    holder = _safe_getattr(receiver, val.attr)
                    if holder is not None:
                        _add_holder_method(f"self.{val.attr}", holder, method_name)

    primary_raw = _raw_callable(primary_fn) if callable(primary_fn) else None
    if primary_raw is None:
        return ""
    primary_label = str(getattr(primary_raw, "__qualname__", "") or "check_success")
    obj_cls = type(obj) if obj is not None else None
    primary_src = _add(primary_label, primary_fn, require_allowed=False, owner_cls=obj_cls)
    if not primary_src:
        return ""
    _collect_1hop(primary_fn, primary_src)
    for extra in extra_callables:
        if extra is None or not callable(extra):
            continue
        extra_raw = _raw_callable(extra)
        if extra_raw is None:
            continue
        extra_label = str(getattr(extra_raw, "__qualname__", "") or "helper")
        extra_src = _add(extra_label, extra, require_allowed=False)
        if extra_src:
            _collect_1hop(extra, extra_src)

    out = _CHECKER_HEADER + "\n" + "\n\n".join(blocks) + "\n"
    if len(out) > max_chars:
        return ""
    return out


def recv_msg(stream: BinaryIO, eof_message: str = STDIN_EOF_MESSAGE) -> Any:
    hdr = stream.read(4)
    if not hdr or len(hdr) < 4:
        return None
    (n,) = struct.unpack(">I", hdr)
    chunks: List[bytes] = []
    remaining = n
    while remaining > 0:
        buf = stream.read(remaining)
        if not buf:
            raise EOFError(eof_message)
        chunks.append(buf)
        remaining -= len(buf)
    return pickle.loads(b"".join(chunks))


def send_msg(stream: BinaryIO, payload: Any) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack(">I", len(data)) + data)

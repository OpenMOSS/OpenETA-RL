"""Linux Landlock LSM (ABI v1) + ``setpriv`` process isolation and transparent ``robot_sdk`` staging."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

_SYS_LANDLOCK_CREATE_RULESET = 444
_LANDLOCK_CREATE_RULESET_VERSION = 1

# Default-Transparent, Denylist-Only: every top-level ``control_v1/*.py`` NOT listed
# here is staged read-only into ``<desk>/robot_sdk/`` alongside ``ROBOT_SDK_SUBDIRS``.
_ROBOT_SDK_DENYLIST_GROUPS: dict[str, tuple[str, ...]] = {
    "RL_CURRICULUM_OR_CRITERIA_DROPOUT": ("success_criteria.py", "_criteria_select.py"),
    "SCENE_GT_OR_SPAWN_EVAL": (
        # Benchmark environment adapters (12) — scene GT, spawn RNG, task eval
        "calvin_env.py", "libero_env.py", "maniskill3_env.py", "metaworld_env.py",
        "molmospaces_env.py", "robocasa_env.py", "robomme_env.py", "robosuite_env.py",
        "robotwin_env.py", "simpler_env.py", "vlabench_env.py", "wipe_env.py",
        # Simulator workers, scene/spawn/fixture builders, internal worker RPC (13)
        "_libero_worker.py", "_maniskill3_worker.py", "_metaworld_worker.py", "_molmospaces_worker.py",
        "_robocasa_fixtures.py", "_robocasa_spawn.py", "_robocasa_worker.py", "_robomme_worker.py",
        "_robosuite_wipe_scene.py", "_robosuite_worker.py", "_robotwin_scene.py", "_robotwin_worker.py",
        "_worker_rpc.py",
    ),
    "HOST_SANDBOX_OR_DAEMON": (
        "_curobo_server.py", "sandbox.py", "_owner_pid_watchdog.py", "pi_runner.py",
        "feedback_resume.py", "visualize.py", "rl_dashboard.py", "_rl_dashboard_episodes.py",
        "_rl_dashboard_view.py",
    ),
}
ROBOT_SDK_DENYLIST_CATEGORIES: frozenset[str] = frozenset(_ROBOT_SDK_DENYLIST_GROUPS)
ROBOT_SDK_DENYLIST: dict[str, str] = {
    fname: category for category, fnames in _ROBOT_SDK_DENYLIST_GROUPS.items() for fname in fnames
}


def iter_public_robot_sdk_files(src_dir: Path | None = None) -> tuple[str, ...]:
    """Return every top-level ``control_v1/*.py`` not excluded by ``ROBOT_SDK_DENYLIST``."""
    base = (
        Path(src_dir).resolve()
        if src_dir is not None
        else (Path(__file__).resolve().parent / "control_v1")
    )
    return tuple(
        fp.name
        for fp in sorted(base.glob("*.py"))
        if fp.is_file() and fp.name not in ROBOT_SDK_DENYLIST
    )


ROBOT_SDK_FILES: tuple[str, ...] = iter_public_robot_sdk_files()
ROBOT_SDK_TOPLEVEL_FILES: tuple[str, ...] = (
    "__init__.py",
    "control_math.py",
    "vision.py",
    "controllers.py",
    "_robotwin_control.py",
    "_ood_bench_control.py",
    "verifier.py",
)
ROBOT_SDK_SUBDIRS: tuple[str, ...] = ("curobo_client_pkg",)

_STATIC_RO_DIRS: tuple[str, ...] = (
    "/usr",
    "/lib",
    "/lib64",
    "/lib32",
    "/libx32",
    "/bin",
    "/sbin",
    "/sys",
)

# Narrow /proc leaves: keep CPU/memory/kernel telemetry working while blocking /proc listing,
# /proc/<other_pid>/cmdline (ps aux), /proc/mounts, and /proc/net.
_NARROW_PROC_RO: tuple[str, ...] = (
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/proc/stat",
    "/proc/uptime",
    "/proc/loadavg",
    "/proc/filesystems",
    "/proc/version",
    "/proc/sys/vm",
    "/proc/sys/kernel",
)

# Narrow /etc leaves: keep TLS, DNS, ld.so, and timezone working while keeping /etc/passwd -> EACCES.
_NARROW_ETC_RO: tuple[str, ...] = (
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/ssl",
    "/etc/pki",
    "/etc/ca-certificates",
    "/etc/resolv.conf",
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/localtime",
    "/etc/timezone",
    "/etc/alternatives",
    "/etc/protocols",
    "/etc/services",
    "/etc/gai.conf",
    "/etc/mime.types",
    "/etc/bash.bashrc",
    "/etc/profile",
    "/etc/profile.d",
)

# Optional non-privileged extra read-only runtime directories (extend via ETA_LANDLOCK_EXTRA_RO_DIRS).
_AUDITED_CLUSTER_RO_LEAVES: tuple[str, ...] = tuple(
    p.strip()
    for p in os.environ.get("ETA_LANDLOCK_EXTRA_RO_DIRS", "").split(os.pathsep)
    if p.strip()
)

_DEV_RW_NODES: tuple[str, ...] = (
    "/dev/null",
    "/dev/zero",
    "/dev/urandom",
    "/dev/random",
    "/dev/full",
    "/dev/tty",
    "/dev/ptmx",
    "/dev/pts",
)

# Broad parent directories that must NEVER be granted wholesale via dynamic resolution.
_BLOCKED_BENCHMARK_PKG_PREFIXES: tuple[str, ...] = (
    "robosuite",
    "robocasa",
    "libero",
    "bddl",
    "robotwin",
    "mimicgen",
    "mani_skill",
    "maniskill",
    "metaworld",
    "vlabench",
    "robomme",
    "calvin",
    "molmo_spaces",
    "molmospaces",
    "simpler_env",
    "vla_eval",
    "eta_rl",
    "eta_runtime",
    "verl",
)

_FORBIDDEN_BROAD_PARENTS: frozenset[str] = frozenset(
    {
        "/",
        "/root",
        "/mnt",
        "/mnt/data",
        "/opt",
        "/tmp",
        "/var",
        "/var/tmp",
        "/home",
        "/etc",
        "/dev",
        "/proc",
    }
)

# Self-contained bootstrap run via `<python> -I -S -c` AFTER setpriv UID drop (zero repo reads required).
_LANDLOCK_BOOTSTRAP = (
    "import ctypes,json,os,stat,sys\n"
    "os.umask(0o077)\n"
    "n=int(sys.argv[1])\n"
    "spec=json.loads(''.join(sys.argv[2:2+n]))\n"
    "argv=sys.argv[2+n:]\n"
    "libc=ctypes.CDLL('libc.so.6',use_errno=True)\n"
    "abi=libc.syscall(444,None,0,1)\n"
    "BASE=(1<<14)-1 if abi>=2 else (1<<13)-1\n"
    "ALL=BASE&~(1<<3) if spec.get('allow_dir_open') else BASE\n"
    "RO=((1<<0)|(1<<2)|(1<<3))&ALL\n"
    "RD=(1<<3)&ALL\n"
    "FILE_MASK=0x7&ALL\n"
    "class RA(ctypes.Structure):\n"
    " _fields_=[('handled_access_fs',ctypes.c_uint64)]\n"
    "class PB(ctypes.Structure):\n"
    " _pack_=1\n"
    " _fields_=[('allowed_access',ctypes.c_uint64),('parent_fd',ctypes.c_int32)]\n"
    "ra=RA(ALL)\n"
    "rfd=libc.syscall(444,ctypes.byref(ra),ctypes.sizeof(ra),0)\n"
    "if rfd<0:\n"
    " raise OSError(ctypes.get_errno(),'landlock_create_ruleset failed')\n"
    "req=set(spec.get('required_rw',[]))\n"
    "def add(p,acc,must):\n"
    " try:\n"
    "  fd=os.open(p,os.O_PATH|os.O_CLOEXEC)\n"
    " except OSError as exc:\n"
    "  if must:\n"
    "   raise RuntimeError(f'required landlock path {p!r}: {exc}') from exc\n"
    "  return\n"
    " try:\n"
    "  m=os.fstat(fd).st_mode\n"
    "  eff=acc if stat.S_ISDIR(m) else (acc&FILE_MASK)\n"
    "  if not eff:\n"
    "   return\n"
    "  pb=PB(eff,fd)\n"
    "  if libc.syscall(445,rfd,1,ctypes.byref(pb),0)!=0:\n"
    "   err=ctypes.get_errno()\n"
    "   if must:\n"
    "    raise OSError(err,f'landlock_add_rule failed for {p!r}')\n"
    " finally:\n"
    "  os.close(fd)\n"
    "for p in spec.get('rw',[]):\n"
    " add(p,ALL,p in req)\n"
    "for p in spec.get('ro',[]):\n"
    " add(p,RO,False)\n"
    "for p in spec.get('ro_dir',[]):\n"
    " add(p,RD,False)\n"
    "add('/proc/self',RO,False)\n"
    "if libc.prctl(38,1,0,0,0)!=0:\n"
    " raise OSError(ctypes.get_errno(),'prctl(PR_SET_NO_NEW_PRIVS) failed')\n"
    "if libc.syscall(446,rfd,0)!=0:\n"
    " raise OSError(ctypes.get_errno(),'landlock_restrict_self failed')\n"
    "os.close(rfd)\n"
    "os.execvp(argv[0],argv)\n"
)


@lru_cache(maxsize=1)
def landlock_abi_version() -> int:
    """Return kernel Landlock ABI version (>= 1), or 0 when unsupported."""
    if sys.platform != "linux":
        return 0
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        ver = int(libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, None, 0, _LANDLOCK_CREATE_RULESET_VERSION))
        return ver if ver > 0 else 0
    except Exception:
        return 0


# Landlock shim for stock @deepseek-ai/dsh:
# 1. ABI v1 (<5.19) lacks LANDLOCK_ACCESS_FS_REFER and returns EXDEV on cross-directory
#    link(2) inside DSH_HOME (tmp/<uuid> -> objects/<2hex>/<sha>). Stage a copy in
#    dirname(newpath), fsync it, and publish via same-dir link() to preserve crash safety
#    and POSIX EEXIST semantics while keeping kernel Landlock ON.
# 2. All ABIs (>=1): dsh-attachment-local ensureDurableHome() walks strict ancestors of
#    DSH_HOME up to '/' calling open(ancestor, O_RDONLY) (WITHOUT O_DIRECTORY) + fsync().
#    With full Landlock READ_DIR enforcement (allow_dir_open=False), open(ancestor, O_RDONLY)
#    returns EACCES. Redirect ONLY non-O_DIRECTORY O_RDONLY EACCES opens on strict ancestors
#    of DSH_HOME to DSH_HOME itself so fsync() returns 0 while ls/find/opendir/os.listdir
#    (which pass O_DIRECTORY) remain 100% kernel-blocked with EACCES.
_LANDLOCK_ABI1_LINK_SHIM_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static _Atomic unsigned long g_seq = 0;

static int has_dotdot_component(const char *path) {
    const char *p = path;
    while (*p) {
        if (p[0] == '/' && p[1] == '.' && p[2] == '.' && (p[3] == '/' || p[3] == '\0')) return 1;
        p++;
    }
    return 0;
}

static int path_strictly_inside_dir(const char *path, const char *root) {
    if (!path || !root || path[0] != '/' || root[0] != '/') return 0;
    size_t rlen = strlen(root);
    while (rlen > 1 && root[rlen - 1] == '/') rlen--;
    if (rlen <= 1) return 0; /* Never allow "/" as DSH_HOME */
    if (strncmp(path, root, rlen) != 0 || path[rlen] != '/') return 0;
    return !has_dotdot_component(path + rlen);
}

static int path_strict_ancestor_of_dir(const char *path, const char *root) {
    if (!path || !root || path[0] != '/' || root[0] != '/') return 0;
    if (has_dotdot_component(path)) return 0;
    size_t rlen = strlen(root);
    while (rlen > 1 && root[rlen - 1] == '/') rlen--;
    if (rlen <= 1) return 0; /* Never allow "/" as DSH_HOME */
    size_t plen = strlen(path);
    while (plen > 1 && path[plen - 1] == '/') plen--;
    if (plen == 1) return 1; /* "/" is a strict ancestor of any valid DSH_HOME */
    return plen < rlen && strncmp(root, path, plen) == 0 && root[plen] == '/';
}

static int is_dsh_ancestor_fsync_open(const char *path, int flags, const char **out_home) {
    if ((flags & O_ACCMODE) != O_RDONLY) return 0;
    int disallowed = O_DIRECTORY | O_CREAT | O_TRUNC | O_APPEND;
#ifdef O_PATH
    disallowed |= O_PATH;
#endif
#ifdef O_TMPFILE
    disallowed |= O_TMPFILE;
#endif
    if (flags & disallowed) return 0;
    const char *home = getenv("DSH_HOME");
    if (!path_strict_ancestor_of_dir(path, home)) return 0;
    *out_home = home;
    return 1;
}

static int atomic_copy_link(
    const char *src,
    const char *dst,
    int (*real_link)(const char *, const char *)
) {
    const char *slash = strrchr(dst, '/');
    if (!slash || slash == dst) { errno = EXDEV; return -1; }
    size_t dlen = (size_t)(slash - dst);
    if (dlen + 64 >= PATH_MAX) { errno = ENAMETOOLONG; return -1; }

    int in_fd = open(src, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (in_fd < 0) return -1;
    struct stat st;
    if (fstat(in_fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(in_fd);
        errno = EXDEV;
        return -1;
    }

    char tmp[PATH_MAX];
    unsigned long seq = atomic_fetch_add_explicit(&g_seq, 1, memory_order_relaxed);
    int n = snprintf(tmp, sizeof(tmp), "%.*s/.eta_ll_exdev_%ld_%lu.tmp",
                     (int)dlen, dst, (long)getpid(), seq);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) {
        close(in_fd);
        errno = ENAMETOOLONG;
        return -1;
    }

    mode_t mode = (st.st_mode & 0777) | 0600;
    int out_fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
    if (out_fd < 0) {
        int e = errno;
        close(in_fd);
        errno = e;
        return -1;
    }

    char buf[65536];
    ssize_t r;
    for (;;) {
        r = read(in_fd, buf, sizeof(buf));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        ssize_t off = 0;
        while (off < r) {
            ssize_t w = write(out_fd, buf + off, (size_t)(r - off));
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) {
                int e = (w < 0) ? errno : EIO;
                close(in_fd); close(out_fd); unlink(tmp);
                errno = e;
                return -1;
            }
            off += w;
        }
    }
    if (r < 0) {
        int e = errno;
        close(in_fd); close(out_fd); unlink(tmp);
        errno = e;
        return -1;
    }
    if (fsync(out_fd) != 0) {
        int e = errno;
        close(in_fd); close(out_fd); unlink(tmp);
        errno = e;
        return -1;
    }
    close(in_fd);
    if (close(out_fd) != 0) {
        int e = errno;
        unlink(tmp);
        errno = e;
        return -1;
    }

    int lr = real_link(tmp, dst);
    int le = errno;
    unlink(tmp);
    if (lr != 0) {
        errno = le;
        return -1;
    }
    return 0;
}

int link(const char *oldpath, const char *newpath) {
    int (*real_link)(const char *, const char *) =
        (int (*)(const char *, const char *))dlsym(RTLD_NEXT, "link");
    if (!real_link) { errno = ENOSYS; return -1; }
    int r = real_link(oldpath, newpath);
    if (r == -1 && errno == EXDEV) {
        const char *home = getenv("DSH_HOME");
        if (path_strictly_inside_dir(oldpath, home) && path_strictly_inside_dir(newpath, home)) {
            return atomic_copy_link(oldpath, newpath, real_link);
        }
        errno = EXDEV;
    }
    return r;
}

int linkat(int olddirfd, const char *oldpath, int newdirfd, const char *newpath, int flags) {
    int (*real_linkat)(int, const char *, int, const char *, int) =
        (int (*)(int, const char *, int, const char *, int))dlsym(RTLD_NEXT, "linkat");
    if (!real_linkat) { errno = ENOSYS; return -1; }
    int r = real_linkat(olddirfd, oldpath, newdirfd, newpath, flags);
    if (r == -1 && errno == EXDEV && olddirfd == AT_FDCWD && newdirfd == AT_FDCWD && flags == 0) {
        const char *home = getenv("DSH_HOME");
        if (path_strictly_inside_dir(oldpath, home) && path_strictly_inside_dir(newpath, home)) {
            int (*real_link)(const char *, const char *) =
                (int (*)(const char *, const char *))dlsym(RTLD_NEXT, "link");
            if (!real_link) { errno = EXDEV; return -1; }
            return atomic_copy_link(oldpath, newpath, real_link);
        }
        errno = EXDEV;
    }
    return r;
}

static int shim_open_impl(const char *sym, const char *path, int flags, mode_t mode) {
    int (*real_open)(const char *, int, ...) = (int (*)(const char *, int, ...))dlsym(RTLD_NEXT, sym);
    if (!real_open) { errno = ENOSYS; return -1; }
    int fd = real_open(path, flags, mode);
    if (fd == -1 && errno == EACCES) {
        const char *home = NULL;
        if (is_dsh_ancestor_fsync_open(path, flags, &home)) {
            int fb = real_open(home, O_RDONLY | (flags & O_CLOEXEC), 0);
            if (fb >= 0) return fb;
        }
        errno = EACCES;
    }
    return fd;
}

static int shim_openat_impl(const char *sym, int dirfd, const char *path, int flags, mode_t mode) {
    int (*real_openat)(int, const char *, int, ...) =
        (int (*)(int, const char *, int, ...))dlsym(RTLD_NEXT, sym);
    if (!real_openat) { errno = ENOSYS; return -1; }
    int fd = real_openat(dirfd, path, flags, mode);
    if (fd == -1 && errno == EACCES && (dirfd == AT_FDCWD || (path && path[0] == '/'))) {
        const char *home = NULL;
        if (is_dsh_ancestor_fsync_open(path, flags, &home)) {
            int fb = real_openat(AT_FDCWD, home, O_RDONLY | (flags & O_CLOEXEC), 0);
            if (fb >= 0) return fb;
        }
        errno = EACCES;
    }
    return fd;
}

#ifdef O_TMPFILE
#define OPEN_NEEDS_MODE(flags) (((flags) & O_CREAT) || (((flags) & O_TMPFILE) == O_TMPFILE))
#else
#define OPEN_NEEDS_MODE(flags) ((flags) & O_CREAT)
#endif

#define EXTRACT_OPEN_MODE(flags, mode_var) do { \
    (mode_var) = 0; \
    if (OPEN_NEEDS_MODE(flags)) { \
        va_list _ap; va_start(_ap, flags); (mode_var) = (mode_t)va_arg(_ap, int); va_end(_ap); \
    } \
} while (0)

int open(const char *path, int flags, ...) {
    mode_t mode;
    EXTRACT_OPEN_MODE(flags, mode);
    return shim_open_impl("open", path, flags, mode);
}

int open64(const char *path, int flags, ...) {
    mode_t mode;
    EXTRACT_OPEN_MODE(flags, mode);
    return shim_open_impl("open64", path, flags, mode);
}

int openat(int dirfd, const char *path, int flags, ...) {
    mode_t mode;
    EXTRACT_OPEN_MODE(flags, mode);
    return shim_openat_impl("openat", dirfd, path, flags, mode);
}

int openat64(int dirfd, const char *path, int flags, ...) {
    mode_t mode;
    EXTRACT_OPEN_MODE(flags, mode);
    return shim_openat_impl("openat64", dirfd, path, flags, mode);
}
"""


@lru_cache(maxsize=1)
def ensure_landlock_abi1_link_shim() -> Path | None:
    """Compile (once per host/version) the Landlock ABI v1 DSH_HOME cross-dir link(2) EXDEV shim.

    Returns a world-readable ``.so`` path suitable for ``LD_PRELOAD`` under ``setpriv`` + Landlock,
    or ``None`` if no C compiler is available on the host.
    """
    if sys.platform != "linux":
        return None
    digest = hashlib.sha256(_LANDLOCK_ABI1_LINK_SHIM_C.encode("utf-8")).hexdigest()[:12]
    so_name = f"libeta_landlock_abi1_link_{digest}.so"

    def _iter_cache_dirs() -> Iterable[Path]:
        yield Path("/var/tmp/eta-landlock-shims")
        try:
            yield Path(tempfile.gettempdir()) / "eta-landlock-shims"
        except OSError:
            return

    cc = shutil.which("gcc") or shutil.which("cc")
    for cache_dir in _iter_cache_dirs():
        target = cache_dir / so_name
        if target.is_file() and os.access(target, os.R_OK):
            return target
        if cc is None:
            continue
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(cache_dir, 0o755)
            except OSError:
                pass
            fd, tmp_name = tempfile.mkstemp(prefix=f".{so_name}.", suffix=".tmp", dir=str(cache_dir))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                proc = subprocess.run(
                    [cc, "-shared", "-fPIC", "-O2", "-x", "c", "-", "-o", str(tmp_path), "-ldl"],
                    input=_LANDLOCK_ABI1_LINK_SHIM_C,
                    text=True,
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                if proc.returncode != 0 or not tmp_path.is_file():
                    continue
                os.chmod(tmp_path, 0o644)
                try:
                    os.link(tmp_path, target)
                except FileExistsError:
                    pass
                if target.is_file() and os.access(target, os.R_OK):
                    return target
            except Exception:
                continue
            finally:
                tmp_path.unlink(missing_ok=True)
        except OSError:
            continue
    return None


def _dedupe_paths(paths: Iterable[str | Path]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        s = str(raw or "").strip()
        if not s:
            continue
        norm = os.path.normpath(s)
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _safe_parent_dir(p: Path) -> Path | None:
    """Return a narrow safe directory root for a resolved binary/library path, avoiding broad parents."""
    cur = p if p.is_dir() else p.parent
    # If binary sits inside `<root>/bin/<exe>`, grant `<root>` when `<root>` is not a forbidden broad parent.
    if cur.name == "bin" and cur.parent != cur:
        cand = str(cur.parent)
        if cand not in _FORBIDDEN_BROAD_PARENTS and not cand.startswith("/etc"):
            return cur.parent
    if str(cur) not in _FORBIDDEN_BROAD_PARENTS:
        return cur
    return p if p.exists() and not p.is_dir() else None


@lru_cache(maxsize=32)
def resolve_python_runtime_roots(py_bin: str) -> tuple[str, ...]:
    """Resolve narrow RO runtime roots (venv, base_prefix, realpath) for ``py_bin`` without exposing broad parents."""
    roots: list[str] = []
    resolved = shutil.which(py_bin) or py_bin
    p = Path(resolved)
    if p.exists():
        roots.append(str(p))
        rp = p.resolve()
        if rp.exists():
            roots.append(str(rp))
            safe = _safe_parent_dir(rp)
            if safe is not None:
                roots.append(str(safe))
        safe_p = _safe_parent_dir(p)
        if safe_p is not None:
            roots.append(str(safe_p))
    try:
        out = subprocess.check_output(
            [
                resolved,
                "-c",
                "import json, os, sys; print(json.dumps([sys.executable, os.path.realpath(sys.executable), sys.prefix, sys.base_prefix]))",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            text=True,
        )
        for item in json.loads(out):
            if not isinstance(item, str) or not item:
                continue
            ip = Path(item)
            if ip.is_dir():
                if str(ip) not in _FORBIDDEN_BROAD_PARENTS:
                    roots.append(str(ip))
            elif ip.exists():
                roots.append(str(ip))
                safe_ip = _safe_parent_dir(ip)
                if safe_ip is not None:
                    roots.append(str(safe_ip))
    except Exception:
        pass
    return tuple(_dedupe_paths(roots))


@lru_cache(maxsize=64)
def resolve_binary_runtime_roots(bin_path: str) -> tuple[str, ...]:
    """Resolve narrow RO runtime roots for a stock CLI binary (e.g., node/bun/kimi/codex/pi)."""
    roots: list[str] = []
    resolved = shutil.which(bin_path) or bin_path
    p = Path(resolved)
    for cand in (p, p.resolve() if p.exists() else p):
        if not cand.exists():
            continue
        roots.append(str(cand))
        safe = _safe_parent_dir(cand)
        if safe is not None:
            roots.append(str(safe))
            # Handle layouts like `<pkg>/lib/node_modules/.../bin/cli.js` -> grant up to `<pkg>` if safe.
            parts = safe.parts
            for marker in ("node_modules", ".venv", "venv", "lib"):
                if marker in parts:
                    idx = parts.index(marker)
                    if idx > 1:
                        anc = Path(*parts[:idx])
                        if str(anc) not in _FORBIDDEN_BROAD_PARENTS:
                            roots.append(str(anc))
    return tuple(_dedupe_paths(roots))


_SDK_CACHE: dict[tuple[str, str], Path] = {}


def stage_robot_sdk(
    *,
    control_v1_dir: Path | None = None,
    stage_parent: Path | None = None,
) -> Path:
    """Stage trusted-owned read-only ``robot_sdk/`` outside any episode-writable tree.

    Default-Transparent, Denylist-Only: stages every top-level ``control_v1/*.py`` module
    not listed in ``ROBOT_SDK_DENYLIST`` (excluding scene GT/spawn/eval, RL curriculum /
    criteria-dropout, and host sandbox/daemon files). Agent-facing modules and
    ``curobo_client_pkg/`` live at the top level. The remaining public modules live in
    ``_runtime/``. All files are owned by the parent UID (``0755``/``0644``) so
    unprivileged episode UIDs can read freely while ABI-v1 ``truncate()`` is impossible.
    """
    if stage_parent is None:
        stage_parent = Path("/var/tmp")
        if not os.access(stage_parent, os.W_OK | os.X_OK):
            stage_parent = Path(tempfile.gettempdir())
    src_dir = (
        Path(control_v1_dir).resolve()
        if control_v1_dir is not None
        else (Path(__file__).resolve().parent / "control_v1")
    )
    cache_key = (str(src_dir), str(Path(stage_parent).resolve()))
    cached = _SDK_CACHE.get(cache_key)
    if cached is not None and (cached / ".sdk_ready").is_file():
        return cached
    entries: list[tuple[str, Path]] = []
    for fname in iter_public_robot_sdk_files(src_dir):
        rel = fname if fname in ROBOT_SDK_TOPLEVEL_FILES else f"_runtime/{fname}"
        entries.append((rel, src_dir / fname))
    for sub in ROBOT_SDK_SUBDIRS:
        sub_dir = src_dir / sub
        if sub_dir.is_dir():
            for fp in sorted(sub_dir.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix != ".pyc":
                    entries.append((fp.relative_to(src_dir).as_posix(), fp))

    need_empty_init = not any(rel == "__init__.py" for rel, _ in entries)
    h = hashlib.sha256()
    for rel, fp in sorted(entries):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(fp.read_bytes())
        h.update(b"\0")
    if need_empty_init:
        h.update(b"__init__.py\0\0")
    h.update(b"__layout_v2__\0")
    digest12 = h.hexdigest()[:12]

    root_dir = stage_parent / f"eta-robot-sdk-{digest12}"
    dest = root_dir / "robot_sdk"
    marker = dest / ".sdk_ready"
    if marker.is_file():
        _SDK_CACHE[cache_key] = dest
        return dest

    stage_parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix=f".eta-robot-sdk-{digest12}-", dir=str(stage_parent)))
    tmp_dir = tmp_root / "robot_sdk"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        for rel, fp in entries:
            out_fp = tmp_dir / rel
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fp, out_fp)
            os.chmod(out_fp, 0o644)
        if need_empty_init:
            init_fp = tmp_dir / "__init__.py"
            init_fp.write_text("", encoding="utf-8")
            os.chmod(init_fp, 0o644)
        (tmp_dir / ".sdk_ready").write_text(f"{digest12}\n", encoding="utf-8")
        os.chmod(tmp_dir / ".sdk_ready", 0o644)
        for root, dirs, _files in os.walk(tmp_root):
            os.chmod(root, 0o755)
            for d in dirs:
                os.chmod(os.path.join(root, d), 0o755)
        try:
            os.rename(tmp_root, root_dir)
        except OSError:
            if marker.is_file():
                shutil.rmtree(tmp_root, ignore_errors=True)
            else:
                raise
    except Exception:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise
    _SDK_CACHE[cache_key] = dest
    return dest


def robot_sdk_pythonpath_entries(robot_sdk_dir: Path) -> tuple[str, ...]:
    """Return read-only PYTHONPATH entries enabling both ``import robot_sdk`` and flat ``import control_math``."""
    resolved = Path(robot_sdk_dir).resolve()
    parent = resolved.parent
    if resolved.name == "robot_sdk" and parent.name.startswith("eta-robot-sdk-"):
        return (str(parent), str(resolved))
    return (str(resolved),)


def _is_blocked_benchmark_entry(name: str) -> bool:
    """Return True if a directory/file name belongs to a blocked benchmark or harness package."""
    low = name.lower()
    for prefix in _BLOCKED_BENCHMARK_PKG_PREFIXES:
        if low == prefix or low.startswith((f"{prefix}-", f"{prefix}_", f"{prefix}.")):
            return True
        if low.endswith((".pth", ".egg-link")) and prefix in low:
            return True
    return False


def _has_blocked_part(p: Path) -> bool:
    return any(_is_blocked_benchmark_entry(part) for part in p.parts)


def _dir_state(d: Path) -> str:
    """Classify a directory as 'unreadable', 'blocked', or 'clean' (fail-closed on OSError)."""
    try:
        with os.scandir(d) as it:
            for entry in it:
                if _is_blocked_benchmark_entry(entry.name):
                    return "blocked"
                if entry.is_symlink():
                    try:
                        if _has_blocked_part(Path(os.path.realpath(entry.path))):
                            return "blocked"
                    except OSError:
                        continue
    except OSError:
        return "unreadable"
    return "clean"


def _collect_target_dirs(d: Path, target_dirs: set[Path]) -> bool:
    """Scan ``d`` and nested Python site/dist-packages for blocked benchmarks; False if ``d`` is unreadable."""
    state = _dir_state(d)
    if state == "unreadable":
        return False
    if state == "blocked":
        target_dirs.add(d)
    prefixes: list[Path] = [d, d / "local"]
    envs_dir = d / "envs"
    if os.path.isdir(envs_dir):
        try:
            prefixes.extend(Path(e.path) for e in sorted(os.scandir(envs_dir), key=lambda x: x.name) if e.is_dir())
        except OSError:
            pass
    for pref in prefixes:
        for lib_name in ("lib", "lib64"):
            lib_dir = pref / lib_name
            if not os.path.isdir(lib_dir):
                continue
            try:
                py_dirs = [Path(e.path) for e in os.scandir(lib_dir) if e.is_dir() and e.name.startswith("python")]
            except OSError:
                continue
            for py_dir in py_dirs:
                for site_name in ("site-packages", "dist-packages"):
                    site_dir = py_dir / site_name
                    if not os.path.isdir(site_dir):
                        continue
                    real_site = Path(os.path.realpath(site_dir))
                    if _dir_state(real_site) != "clean":
                        target_dirs.add(real_site)
    return True


def _carve_ro_dir(
    cur: Path,
    target_dirs: set[Path],
    ro_out: list[str],
    ro_dir_out: list[str],
    visited: set[Path],
) -> None:
    """Grant READ_DIR-only on container dirs covering blocked targets and full RO on safe canonical siblings."""
    if cur in visited:
        return
    visited.add(cur)
    ro_dir_out.append(str(cur))
    try:
        entries = sorted(os.scandir(cur), key=lambda e: e.name)
    except OSError:
        return
    for entry in entries:
        if _is_blocked_benchmark_entry(entry.name):
            continue
        try:
            real_child = Path(os.path.realpath(entry.path))
        except OSError:
            continue
        if not os.path.exists(real_child) or _has_blocked_part(real_child):
            continue
        is_dir = os.path.isdir(real_child)
        if entry.is_symlink() and is_dir:
            if not _collect_target_dirs(real_child, target_dirs):
                continue
        if is_dir and any(td == real_child or td.is_relative_to(real_child) for td in target_dirs):
            _carve_ro_dir(real_child, target_dirs, ro_out, ro_dir_out, visited)
        else:
            ro_out.append(str(real_child))


def _partition_ro_excluding_benchmarks(ro_paths: Sequence[str]) -> tuple[list[str], list[str]]:
    """Strip blocked benchmark packages globally across canonical RO roots while preserving sibling imports."""
    ro_out: list[str] = []
    ro_dir_out: list[str] = []
    file_candidates: list[Path] = []
    dir_roots: list[Path] = []
    seen_dirs: set[Path] = set()
    target_dirs: set[Path] = set()

    for raw in _dedupe_paths(ro_paths):
        raw_p = Path(raw)
        if _has_blocked_part(raw_p):
            continue
        try:
            lexists = os.path.lexists(raw)
        except OSError:
            continue
        if not lexists:
            ro_out.append(raw)
            continue
        if not os.path.exists(raw):
            continue  # Drop broken symlinks fail-closed.
        rp = Path(os.path.realpath(raw))
        if _has_blocked_part(rp):
            continue
        if os.path.isdir(rp):
            if str(rp) in _FORBIDDEN_BROAD_PARENTS or rp in seen_dirs:
                continue
            if not _collect_target_dirs(rp, target_dirs):
                continue  # Unreadable directory: omit fail-closed.
            seen_dirs.add(rp)
            dir_roots.append(rp)
        else:
            file_candidates.append(rp)

    for fp in file_candidates:
        if any(fp.is_relative_to(td) for td in target_dirs):
            continue
        ro_out.append(str(fp))

    visited: set[Path] = set()
    for d in dir_roots:
        if not any(td == d or td.is_relative_to(d) for td in target_dirs):
            ro_out.append(str(d))
            continue
        # Skip carved descendant roots when a strict ancestor in dir_roots already carves through them.
        if any(anc != d and d.is_relative_to(anc) for anc in dir_roots):
            continue
        _carve_ro_dir(d, target_dirs, ro_out, ro_dir_out, visited)

    return _dedupe_paths(ro_out), _dedupe_paths(ro_dir_out)


def build_episode_landlock_rules(
    *,
    workspace_dir: Path,
    tmp_dir: Path,
    client_cfg_dir: Path | None = None,
    py_bin: str | None = None,
    bin_path: str | None = None,
    robot_sdk_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    extra_rw: Sequence[Path | str] = (),
    extra_ro: Sequence[Path | str] = (),
    allow_dir_open: bool = False,
) -> dict[str, Any]:
    """Build Landlock ABI v1 RW/RO rules for an episode CLI or ``custom_torque`` worker."""
    req_rw: list[str] = [str(Path(workspace_dir).resolve()), str(Path(tmp_dir).resolve())]
    if client_cfg_dir is not None:
        req_rw.append(str(Path(client_cfg_dir).resolve()))

    rw_paths: list[str] = [*req_rw, *_DEV_RW_NODES, *(str(Path(p).resolve()) for p in extra_rw)]
    ro_paths: list[str] = [*_STATIC_RO_DIRS, *_NARROW_PROC_RO, *_NARROW_ETC_RO, *_AUDITED_CLUSTER_RO_LEAVES]

    if robot_sdk_dir is not None:
        sdk_res = Path(robot_sdk_dir).resolve()
        if sdk_res.name == "robot_sdk" and sdk_res.parent.name.startswith("eta-robot-sdk-"):
            ro_paths.append(str(sdk_res.parent))
        else:
            ro_paths.append(str(sdk_res))
    if py_bin:
        ro_paths.extend(resolve_python_runtime_roots(py_bin))
    if bin_path:
        ro_paths.extend(resolve_binary_runtime_roots(bin_path))

    # Include sanitized runtime library / Vulkan ICD / PYTHONPATH / PYTHONUSERBASE leaves (never broad parents or repo roots).
    repo_root = str(Path(__file__).resolve().parents[1])
    src_env = env or {}
    for var in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONUSERBASE"):
        for item in str(src_env.get(var, "")).split(os.pathsep):
            item = item.strip()
            if not item:
                continue
            norm = os.path.normpath(os.path.realpath(item)) if os.path.exists(item) else os.path.normpath(item)
            norm_p = Path(norm)
            is_framework = (
                norm == repo_root
                or norm.startswith(repo_root + os.sep)
                or "/releases/" in norm
                or (norm_p / "eta_runtime").is_dir()
            )
            if norm not in _FORBIDDEN_BROAD_PARENTS and not is_framework:
                ro_paths.append(norm)
    vk_icd = str(src_env.get("VK_ICD_FILENAMES", "")).strip()
    if vk_icd:
        for item in vk_icd.split(os.pathsep):
            ip = Path(item.strip())
            if ip.exists():
                safe_vk = _safe_parent_dir(ip.resolve())
                if safe_vk is not None:
                    ro_paths.append(str(safe_vk))

    for p in extra_ro:
        ro_paths.append(str(Path(p).resolve()))

    filtered_ro, ro_dir_only = _partition_ro_excluding_benchmarks(ro_paths)
    rules: dict[str, Any] = {
        "rw": _dedupe_paths(rw_paths),
        "ro": filtered_ro,
        "ro_dir": ro_dir_only,
        "required_rw": _dedupe_paths(req_rw),
    }
    if allow_dir_open:
        rules["allow_dir_open"] = True
    return rules


def wrap_isolated_command(
    argv: Sequence[str],
    *,
    uid: int | None,
    landlock_rules: Mapping[str, Any] | None = None,
    bootstrap_python: str | None = None,
) -> list[str]:
    """Wrap ``argv`` with ``setpriv`` (when ``uid`` is set) and optional Landlock ABI v1 enforcement.

    Applies Landlock even when ``uid is None`` (non-root local runs/tests). Fails closed when
    ``landlock_rules`` is requested on an unsupported kernel unless ``ETA_ALLOW_NO_LANDLOCK=1``.
    """
    cmd = list(argv)
    prefix: list[str] = []
    if uid is not None:
        setpriv = shutil.which("setpriv")
        if setpriv is None:
            raise RuntimeError("ETA desk isolation requires setpriv before model rollout")
        prefix = [
            setpriv,
            f"--reuid={uid}",
            f"--regid={uid}",
            "--clear-groups",
            "--no-new-privs",
        ]

    if landlock_rules is None:
        if not prefix:
            return cmd
        sh_bin = shutil.which("sh") or "/bin/sh"
        return [*prefix, sh_bin, "-c", 'umask 077 && exec "$@"', "--", *cmd]

    if landlock_abi_version() < 1:
        if os.environ.get("ETA_ALLOW_NO_LANDLOCK", "").strip() == "1":
            if not prefix:
                return cmd
            sh_bin = shutil.which("sh") or "/bin/sh"
            return [*prefix, sh_bin, "-c", 'umask 077 && exec "$@"', "--", *cmd]
        raise RuntimeError(
            "Landlock LSM ABI v1 is required for ETA sandbox isolation (set ETA_ALLOW_NO_LANDLOCK=1 only for legacy-kernel unit tests)"
        )

    boot_py = bootstrap_python or sys.executable or shutil.which("python3") or "/usr/bin/python3"
    spec_json = json.dumps(
        {
            "rw": list(landlock_rules.get("rw", ())),
            "ro": list(landlock_rules.get("ro", ())),
            "ro_dir": list(landlock_rules.get("ro_dir", ())),
            "required_rw": list(landlock_rules.get("required_rw", ())),
            **(
                {"allow_dir_open": True}
                if bool(landlock_rules.get("allow_dir_open", False))
                else {}
            ),
        },
        separators=(",", ":"),
    )
    chunks = [spec_json[i : i + 65536] for i in range(0, max(1, len(spec_json)), 65536)]
    return [*prefix, boot_py, "-I", "-S", "-c", _LANDLOCK_BOOTSTRAP, str(len(chunks)), *chunks, *cmd]

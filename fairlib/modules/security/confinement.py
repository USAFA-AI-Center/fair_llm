# <NOT_REVIEWED>
"""Kernel confinement for the isolated child: Landlock and a seccomp filter.

The bounded child loads this file by its path, before anything from the
fairlib package is imported, so the file imports the standard library and
ctypes only and never a fairlib module. Importing it does nothing to the
process: the tables and builders are pure, the support probe only asks the
kernel questions, and the functions that confine are called by the child
alone, in the order the child owns.

A failure to confine is returned as a line of text, never raised: the child
maps it to its confinement-failed status and exit code, and the parent turns
that into a typed refusal. None means the step took effect.

Seccomp program. The program first checks the audit architecture it was
built for and kills the process on any other, then kills every x32 call on
x86_64, then answers with ENOSYS every call number above the highest one it
classifies and every number below it that the reviewed kernel leaves
unassigned, so a call a later kernel adds is closed until it is reviewed.
It refuses with EPERM every socket, every socket pair except a Unix
stream pair (the asyncio self-pipe), the socket address calls, io_uring,
new sessions and process groups, tracing and cross-process memory, the
whole mount family and the mount listing, chroot, namespaces, the key
store, BPF, perf, userfaultfd, handle-based opens, fanotify and inotify,
quotas, the kernel log, path truncation, System V IPC and POSIX message
queues, every change of a file's mode, owner, extended attributes or
times (Landlock does not govern those), and the calls that change the
host itself (reboot, modules, swap, clocks, host names, accounting). It lets
personality only query, answers clone3 with ENOSYS so the C library falls
back to clone, whose flags it can read, and refuses clone with any
new-namespace flag or CLONE_PARENT. The calls that name another process by
pid (resource limits, scheduling, priority, memory placement, the robust
futex list) may name only 0 or the child itself, the fcntl commands that
point a file's signals at a process are refused, ioctl is limited to a
short list of descriptor queries and close-on-exec (every other command is
answered with ENOTTY), and prctl may clear the dumpable flag and never set
it. A program the child executes starts dumpable, because exec sets the flag
again; the child's core size limit (1 where the host's hard limit allows it, see
FIXED_LIMITS), which exec keeps and which no process under the filter may
change, lower included, is what stops its crash reaching the host's crash
handler.
Under a signal scope, kill reaches only the child itself, its own process
group and 0, tgkill only the child's own thread group, and every other
signal call is refused; a pid argument is compared on its low 32 bits,
which is what the kernel reads.

Landlock. Every filesystem right the running ABI knows is handled, TCP bind
and connect are handled with no port granted, and signals are scoped where
the ABI can scope them. What the child may touch is a RuleSet: read roots,
list-only roots, write roots and single-file rules.
"""

import ctypes
import errno
import functools
import os
import stat
import struct
import sys
import sysconfig
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping, Optional, Sequence, Union

_MIN_LANDLOCK_ABI = 4
"""The lowest Landlock ABI the isolated level runs on: the one the escape
suite ran against."""

AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_AARCH64 = 0xC00000B7
X32_SYSCALL_BIT = 0x40000000
BPF_MAXINSNS = 4096

_SIGNAL_SCOPE_ABI = 6
_KNOWN_LANDLOCK_ABI = 9


@dataclass(frozen=True)
class SyscallTable:
    """The call numbers of one architecture, keyed by the audit value the
    kernel reports for it: the calls the filter classifies and the calls the
    child makes itself (Landlock's, openat2 and close_range, which the filter
    lets through). An unverified table is shipped but never used to
    confine: the support probe refuses its architecture. reviewed_through is
    the highest call number the filter classifies, and unassigned holds the
    inclusive ranges below it that the reviewed kernel leaves empty; every
    number above reviewed_through or in one of those ranges is answered
    with ENOSYS, because a later kernel may put a new call there."""

    machine: str
    audit_arch: int
    x32_bit: bool
    verified: bool
    numbers: Mapping[str, int]
    reviewed_through: int
    unassigned: tuple[tuple[int, int], ...]


_X86_64_NUMBERS = {
    "socket": 41,
    "socketpair": 53,
    "io_uring_setup": 425,
    "io_uring_enter": 426,
    "io_uring_register": 427,
    "setsid": 112,
    "setpgid": 109,
    "ptrace": 101,
    "process_vm_readv": 310,
    "process_vm_writev": 311,
    "mount": 165,
    "umount2": 166,
    "fsopen": 430,
    "fsconfig": 431,
    "fsmount": 432,
    "fspick": 433,
    "move_mount": 429,
    "open_tree": 428,
    "mount_setattr": 442,
    "pivot_root": 155,
    "chroot": 161,
    "unshare": 272,
    "setns": 308,
    "keyctl": 250,
    "add_key": 248,
    "request_key": 249,
    "bpf": 321,
    "perf_event_open": 298,
    "userfaultfd": 323,
    "pidfd_getfd": 438,
    "process_madvise": 440,
    "kcmp": 312,
    "name_to_handle_at": 303,
    "open_by_handle_at": 304,
    "fanotify_init": 300,
    "quotactl": 179,
    "syslog": 103,
    "truncate": 76,
    "personality": 135,
    "clone": 56,
    "clone3": 435,
    "kill": 62,
    "tkill": 200,
    "tgkill": 234,
    "pidfd_send_signal": 424,
    "rt_sigqueueinfo": 129,
    "rt_tgsigqueueinfo": 297,
    "prctl": 157,
    "seccomp": 317,
    "landlock_create_ruleset": 444,
    "landlock_add_rule": 445,
    "landlock_restrict_self": 446,
    "openat2": 437,
    "close_range": 436,
    "prlimit64": 302,
    "setrlimit": 160,
    "setpriority": 141,
    "sched_setparam": 142,
    "sched_setscheduler": 144,
    "sched_setaffinity": 203,
    "sched_setattr": 314,
    "ioprio_set": 251,
    "migrate_pages": 256,
    "move_pages": 279,
    "get_robust_list": 274,
    "fcntl": 72,
    "ioctl": 16,
    "shmget": 29,
    "shmat": 30,
    "shmctl": 31,
    "shmdt": 67,
    "semget": 64,
    "semop": 65,
    "semctl": 66,
    "semtimedop": 220,
    "msgget": 68,
    "msgsnd": 69,
    "msgrcv": 70,
    "msgctl": 71,
    "chmod": 90,
    "fchmod": 91,
    "fchmodat": 268,
    "fchmodat2": 452,
    "chown": 92,
    "fchown": 93,
    "lchown": 94,
    "fchownat": 260,
    "setxattr": 188,
    "lsetxattr": 189,
    "fsetxattr": 190,
    "removexattr": 197,
    "lremovexattr": 198,
    "fremovexattr": 199,
    "utime": 132,
    "utimes": 235,
    "futimesat": 261,
    "utimensat": 280,
    "inotify_init": 253,
    "inotify_init1": 294,
    "inotify_add_watch": 254,
    "inotify_rm_watch": 255,
    "bind": 49,
    "listen": 50,
    "connect": 42,
    "accept": 43,
    "accept4": 288,
    "mq_open": 240,
    "mq_unlink": 241,
    "mq_timedsend": 242,
    "mq_timedreceive": 243,
    "mq_notify": 244,
    "mq_getsetattr": 245,
    "statmount": 457,
    "listmount": 458,
    "process_mrelease": 448,
    "reboot": 169,
    "kexec_load": 246,
    "kexec_file_load": 320,
    "init_module": 175,
    "finit_module": 313,
    "delete_module": 176,
    "swapon": 167,
    "swapoff": 168,
    "sethostname": 170,
    "setdomainname": 171,
    "settimeofday": 164,
    "clock_settime": 227,
    "clock_adjtime": 305,
    "adjtimex": 159,
    "acct": 163,
    "vhangup": 153,
    "quotactl_fd": 443,
    "lookup_dcookie": 212,
    "iopl": 172,
    "ioperm": 173,
    "modify_ldt": 154,
    "uselib": 134,
}

# The generic table arm64 uses. Unverified: never run on an arm64 host,
# so the probe refuses it.
_AARCH64_NUMBERS = {
    "socket": 198,
    "socketpair": 199,
    "io_uring_setup": 425,
    "io_uring_enter": 426,
    "io_uring_register": 427,
    "setsid": 157,
    "setpgid": 154,
    "ptrace": 117,
    "process_vm_readv": 270,
    "process_vm_writev": 271,
    "mount": 40,
    "umount2": 39,
    "fsopen": 430,
    "fsconfig": 431,
    "fsmount": 432,
    "fspick": 433,
    "move_mount": 429,
    "open_tree": 428,
    "mount_setattr": 442,
    "pivot_root": 41,
    "chroot": 51,
    "unshare": 97,
    "setns": 268,
    "keyctl": 219,
    "add_key": 217,
    "request_key": 218,
    "bpf": 280,
    "perf_event_open": 241,
    "userfaultfd": 282,
    "pidfd_getfd": 438,
    "process_madvise": 440,
    "kcmp": 272,
    "name_to_handle_at": 264,
    "open_by_handle_at": 265,
    "fanotify_init": 262,
    "quotactl": 60,
    "syslog": 116,
    "truncate": 45,
    "personality": 92,
    "clone": 220,
    "clone3": 435,
    "kill": 129,
    "tkill": 130,
    "tgkill": 131,
    "pidfd_send_signal": 424,
    "rt_sigqueueinfo": 138,
    "rt_tgsigqueueinfo": 240,
    "prctl": 167,
    "seccomp": 277,
    "landlock_create_ruleset": 444,
    "landlock_add_rule": 445,
    "landlock_restrict_self": 446,
    "openat2": 437,
    "close_range": 436,
    "prlimit64": 261,
    "setrlimit": 164,
    "setpriority": 140,
    "sched_setparam": 118,
    "sched_setscheduler": 119,
    "sched_setaffinity": 122,
    "sched_setattr": 274,
    "ioprio_set": 30,
    "migrate_pages": 238,
    "move_pages": 239,
    "get_robust_list": 100,
    "fcntl": 25,
    "ioctl": 29,
    "shmget": 194,
    "shmat": 196,
    "shmctl": 195,
    "shmdt": 197,
    "semget": 190,
    "semop": 193,
    "semctl": 191,
    "semtimedop": 192,
    "msgget": 186,
    "msgsnd": 189,
    "msgrcv": 188,
    "msgctl": 187,
    "fchmod": 52,
    "fchmodat": 53,
    "fchmodat2": 452,
    "fchown": 55,
    "fchownat": 54,
    "setxattr": 5,
    "lsetxattr": 6,
    "fsetxattr": 7,
    "removexattr": 14,
    "lremovexattr": 15,
    "fremovexattr": 16,
    "utimensat": 88,
    "inotify_init1": 26,
    "inotify_add_watch": 27,
    "inotify_rm_watch": 28,
    "bind": 200,
    "listen": 201,
    "connect": 203,
    "accept": 202,
    "accept4": 242,
    "mq_open": 180,
    "mq_unlink": 181,
    "mq_timedsend": 182,
    "mq_timedreceive": 183,
    "mq_notify": 184,
    "mq_getsetattr": 185,
    "statmount": 457,
    "listmount": 458,
    "process_mrelease": 448,
    "reboot": 142,
    "kexec_load": 104,
    "kexec_file_load": 294,
    "init_module": 105,
    "finit_module": 273,
    "delete_module": 106,
    "swapon": 224,
    "swapoff": 225,
    "sethostname": 161,
    "setdomainname": 162,
    "settimeofday": 170,
    "clock_settime": 112,
    "clock_adjtime": 266,
    "adjtimex": 171,
    "acct": 89,
    "vhangup": 58,
    "quotactl_fd": 443,
    "lookup_dcookie": 18,
}

_REVIEWED_THROUGH = 461
"""The highest call number whose every call was classified for this filter:
the last one Linux 6.8 defines, on both architectures. The filter answers
any higher number, and any lower number 6.8 leaves unassigned, with ENOSYS,
so a call a later kernel adds stays closed until it is classified here."""

SYSCALL_TABLES: Mapping[int, SyscallTable] = MappingProxyType(
    {
        AUDIT_ARCH_X86_64: SyscallTable(
            machine="x86_64",
            audit_arch=AUDIT_ARCH_X86_64,
            x32_bit=True,
            verified=True,
            numbers=MappingProxyType(_X86_64_NUMBERS),
            reviewed_through=_REVIEWED_THROUGH,
            unassigned=((335, 423),),
        ),
        AUDIT_ARCH_AARCH64: SyscallTable(
            machine="aarch64",
            audit_arch=AUDIT_ARCH_AARCH64,
            x32_bit=False,
            verified=False,
            numbers=MappingProxyType(_AARCH64_NUMBERS),
            reviewed_through=_REVIEWED_THROUGH,
            unassigned=((244, 259), (295, 423)),
        ),
    }
)


def table_for_machine(machine: str) -> Optional[SyscallTable]:
    """Return the table for a machine name as uname reports it, or None."""
    for table in SYSCALL_TABLES.values():
        if table.machine == machine:
            return table
    return None


# Seccomp program construction.

REFUSED_SYSCALLS: tuple[str, ...] = (
    "socket",
    "io_uring_setup",
    "io_uring_enter",
    "io_uring_register",
    "setsid",
    "setpgid",
    "ptrace",
    "process_vm_readv",
    "process_vm_writev",
    "mount",
    "umount2",
    "fsopen",
    "fsconfig",
    "fsmount",
    "fspick",
    "move_mount",
    "open_tree",
    "mount_setattr",
    "pivot_root",
    "chroot",
    "unshare",
    "setns",
    "keyctl",
    "add_key",
    "request_key",
    "bpf",
    "perf_event_open",
    "userfaultfd",
    "pidfd_getfd",
    "process_madvise",
    "kcmp",
    "name_to_handle_at",
    "open_by_handle_at",
    "fanotify_init",
    "quotactl",
    "syslog",
    "truncate",
    "shmget",
    "shmat",
    "shmctl",
    "shmdt",
    "semget",
    "semop",
    "semctl",
    "semtimedop",
    "msgget",
    "msgsnd",
    "msgrcv",
    "msgctl",
    "mq_open",
    "mq_unlink",
    "mq_timedsend",
    "mq_timedreceive",
    "mq_notify",
    "mq_getsetattr",
    "chmod",
    "fchmod",
    "fchmodat",
    "fchmodat2",
    "chown",
    "fchown",
    "lchown",
    "fchownat",
    "setxattr",
    "lsetxattr",
    "fsetxattr",
    "removexattr",
    "lremovexattr",
    "fremovexattr",
    "utime",
    "utimes",
    "futimesat",
    "utimensat",
    "inotify_init",
    "inotify_init1",
    "inotify_add_watch",
    "inotify_rm_watch",
    "bind",
    "listen",
    "connect",
    "accept",
    "accept4",
    "statmount",
    "listmount",
    "process_mrelease",
    "reboot",
    "kexec_load",
    "kexec_file_load",
    "init_module",
    "finit_module",
    "delete_module",
    "swapon",
    "swapoff",
    "sethostname",
    "setdomainname",
    "settimeofday",
    "clock_settime",
    "clock_adjtime",
    "adjtimex",
    "acct",
    "vhangup",
    "quotactl_fd",
    "lookup_dcookie",
    "iopl",
    "ioperm",
    "modify_ldt",
    "uselib",
)
"""Calls refused with EPERM whatever their arguments. A name an
architecture does not have (the path forms of chmod, chown and utime, the
first inotify_init, the x86 port and descriptor-table calls, uselib) is
absent from its table and needs no rule there.

The System V and POSIX message queue calls are here because their objects
are shared by every process of the same user, outside any filesystem rule.
The metadata calls (mode, owner, extended attributes, times) are here
because Landlock does not govern them: without these rules a child could
change any file its user owns, wherever it lies, and the descriptor forms
reach a file opened under a read rule. inotify would let a child watch any
path's activity, and statmount and listmount would list the host's mounts.
A Unix stream pair is the only socket a child holds, and it is connected
at birth, so the address calls are refused: bind would take a name in the
host's abstract namespace. The rest change the host itself (reboot,
modules, swap, clocks, host names, accounting, port access) and a child
without privilege is refused them anyway; the rules keep that true for a
child started by a privileged agent."""

OWN_PID_SYSCALLS: tuple[str, ...] = (
    "prlimit64",
    "sched_setparam",
    "sched_setscheduler",
    "sched_setaffinity",
    "sched_setattr",
    "migrate_pages",
    "move_pages",
    "get_robust_list",
)
"""Calls whose first argument names a process: allowed only for 0 or the
child's own pid, refused with EPERM for any other process. A thread of the
child other than its first names itself by its thread id, which the filter
cannot know in advance, so such a call from that thread is refused too."""

FIXED_LIMITS: tuple[int, ...] = (4,)  # RLIMIT_CORE
"""Resource limits the child may read and never change, lower included.
The core size limit is set before the filter is installed, to 1 where the
host's hard limit allows it: the kernel hands no dump to a core_pattern
pipe helper at exactly 1, and a program the child executes starts
dumpable, so a lowered limit would let its crash reach the host's crash
handler. setrlimit naming one is refused with EPERM, and so is prlimit64
naming one with a new value; prlimit64 that only reads it passes."""

WHO_PID_SYSCALLS: Mapping[str, int] = MappingProxyType(
    {"setpriority": 0, "ioprio_set": 1}
)
"""Calls that name their target as a (which, who) pair: allowed only when
which is the single-process selector given here and who is 0 or the child's
own pid. A process group or user target is refused with EPERM."""

FCNTL_REFUSED_COMMANDS: tuple[int, ...] = (
    8,  # F_SETOWN
    10,  # F_SETSIG
    15,  # F_SETOWN_EX
)
"""fcntl commands refused with EPERM: each points a file's signals at a
process of the caller's choosing, which would deliver a signal around the
signal scope."""

IOCTL_ALLOWED_COMMANDS: tuple[int, ...] = (
    0x5401,  # TCGETS
    0x5413,  # TIOCGWINSZ
    0x541B,  # FIONREAD
    0x5421,  # FIONBIO
    0x5450,  # FIONCLEX
    0x5451,  # FIOCLEX
)
"""The only ioctl commands the child may make; every other command is
answered with ENOTTY, the answer a library already expects from a file that
does not take it. The child holds no device and no terminal, so these are
the queries the interpreter and its libraries make of a descriptor and the
two that set close-on-exec. Everything else, the commands that set a file's
inode flags or enable fs-verity included, never reaches the kernel: the
kernel checks those against the file's owner, not the descriptor's open
mode, and Landlock governs ioctl only on devices (from ABI 5), never on a
regular file."""

PR_SET_DUMPABLE = 4
"""The prctl option the filter judges by its argument: clearing the dumpable
flag is the one value it lets through. The child clears its flag before the
filter is installed, a run of fairlib's worker a command starts clears it again
under the filter, and no process under the filter can set it: a dumpable
process that crashes feeds the host's core-dump helper, which runs outside the
confinement. exec makes a program dumpable again, so a
program the child executes is dumpable; the fixed core size limit (see
FIXED_LIMITS) keeps that program's crash from the helper, except on a host
whose hard core limit is 0, where that host's own policy governs."""

SIGNAL_REFUSED_SYSCALLS: tuple[str, ...] = (
    "tkill",
    "pidfd_send_signal",
    "rt_sigqueueinfo",
    "rt_tgsigqueueinfo",
)
"""Signal calls refused outright under a signal scope: their target cannot
be checked against the child from the argument registers."""

SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_ALLOW = 0x7FFF0000

# Every new-namespace flag clone(2) can carry. The time namespace flag is
# absent on purpose: in clone(2) that bit is part of the exit signal byte.
CLONE_NAMESPACE_FLAGS = (
    0x00020000  # mount
    | 0x02000000  # cgroup
    | 0x04000000  # uts
    | 0x08000000  # ipc
    | 0x10000000  # user
    | 0x20000000  # pid
    | 0x40000000  # network
)
CLONE_PARENT = 0x00008000
CLONE_REFUSED_FLAGS = CLONE_NAMESPACE_FLAGS | CLONE_PARENT
"""Clone flags refused with EPERM: every new namespace, and CLONE_PARENT,
which would make the new process a child of the agent rather than of the
isolated child, outside its process group and its kill."""
PERSONALITY_QUERY = 0xFFFFFFFF

_AF_UNIX = 1
_SOCK_STREAM = 1
_SOCK_TYPE_MASK = 0xF

_BPF_LD_W_ABS = 0x20
_BPF_ALU_AND_K = 0x54
_BPF_JEQ_K = 0x15
_BPF_JGE_K = 0x35
_BPF_JSET_K = 0x45
_BPF_RET_K = 0x06

# Offsets into struct seccomp_data; the argument words are the low halves
# on the little-endian architectures this module knows.
_DATA_NR = 0
_DATA_ARCH = 4
_DATA_ARG0 = 16
_DATA_ARG1 = 24
_DATA_ARG1_HIGH = 28
_DATA_ARG2 = 32
_DATA_ARG2_HIGH = 36


class _Instruction(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint16),
        ("jt", ctypes.c_uint8),
        ("jf", ctypes.c_uint8),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


@dataclass(frozen=True)
class SignalScope:
    """The only signal targets a scoped child may name: itself and its own
    process group."""

    pid: int
    pgid: int


def signal_scope_needed(landlock_abi: int) -> bool:
    """True when the seccomp program must scope signals: Landlock scopes
    them itself from ABI 6 on."""
    return landlock_abi < _SIGNAL_SCOPE_ABI


def _op(code: int, k: int, jt: int = 0, jf: int = 0) -> tuple[int, int, int, int]:
    return code, jt, jf, k & 0xFFFFFFFF


def _errno(value: int) -> int:
    return SECCOMP_RET_ERRNO | (value & 0xFFFF)


def _guarded(
    number: int, block: list[tuple[int, int, int, int]]
) -> list[tuple[int, int, int, int]]:
    """Run block when the call number matches, else jump past it."""
    return [_op(_BPF_JEQ_K, number, 0, len(block)), *block]


def _allow_values(
    offset: int, values: Sequence[int], refusal: int = errno.EPERM
) -> list[tuple[int, int, int, int]]:
    """Allow the call when the argument word equals one of values, else
    answer with the refusal errno."""
    block = [_op(_BPF_LD_W_ABS, offset)]
    for value in values:
        block.append(_op(_BPF_JEQ_K, value, 0, 1))
        block.append(_op(_BPF_RET_K, SECCOMP_RET_ALLOW))
    block.append(_op(_BPF_RET_K, _errno(refusal)))
    return block


def _refuse_values(
    offset: int, values: Sequence[int]
) -> list[tuple[int, int, int, int]]:
    """Refuse the call with EPERM when the argument word equals one of values,
    else reload the call number and fall through."""
    block = [_op(_BPF_LD_W_ABS, offset)]
    for value in values:
        block.append(_op(_BPF_JEQ_K, value, 0, 1))
        block.append(_op(_BPF_RET_K, _errno(errno.EPERM)))
    block.append(_op(_BPF_LD_W_ABS, _DATA_NR))
    return block


def _allow_selector_and_values(
    selector: int, values: Sequence[int]
) -> list[tuple[int, int, int, int]]:
    """Allow the call when the first argument word is selector and the second
    equals one of values, else EPERM."""
    tail = _allow_values(_DATA_ARG1, values)
    return [
        _op(_BPF_LD_W_ABS, _DATA_ARG0),
        _op(_BPF_JEQ_K, selector, 0, len(tail) - 1),
        *tail,
    ]


def _prlimit_block(own: int) -> list[tuple[int, int, int, int]]:
    """Allow prlimit64 for 0 or own, except a new value for a fixed limit."""
    allow = _op(_BPF_RET_K, SECCOMP_RET_ALLOW)
    eperm = _op(_BPF_RET_K, _errno(errno.EPERM))
    fixed = len(FIXED_LIMITS)
    block = [
        _op(_BPF_LD_W_ABS, _DATA_ARG0),
        _op(_BPF_JEQ_K, 0, 1, 0),
        # Any other pid jumps past the resource checks to the final EPERM.
        _op(_BPF_JEQ_K, own, 0, fixed + 7),
        _op(_BPF_LD_W_ABS, _DATA_ARG1),
    ]
    for index, resource in enumerate(FIXED_LIMITS):
        # A match jumps to the new-value check; the last miss allows.
        block.append(_op(_BPF_JEQ_K, resource, fixed - index, 0))
    block += [
        allow,
        _op(_BPF_LD_W_ABS, _DATA_ARG2),
        _op(_BPF_JEQ_K, 0, 0, 3),
        _op(_BPF_LD_W_ABS, _DATA_ARG2_HIGH),
        _op(_BPF_JEQ_K, 0, 0, 1),
        allow,
        eperm,
    ]
    return block


def _prctl_block() -> list[tuple[int, int, int, int]]:
    """Let PR_SET_DUMPABLE through only when both words of its argument are 0, else EPERM.

    Every other option reloads the call number and falls through.
    """
    return [
        _op(_BPF_LD_W_ABS, _DATA_ARG0),
        _op(_BPF_JEQ_K, PR_SET_DUMPABLE, 0, 6),
        _op(_BPF_LD_W_ABS, _DATA_ARG1),
        _op(_BPF_JEQ_K, 0, 0, 3),
        _op(_BPF_LD_W_ABS, _DATA_ARG1_HIGH),
        _op(_BPF_JEQ_K, 0, 0, 1),
        _op(_BPF_RET_K, SECCOMP_RET_ALLOW),
        _op(_BPF_RET_K, _errno(errno.EPERM)),
        _op(_BPF_LD_W_ABS, _DATA_NR),
    ]


def build_seccomp_program(
    table: SyscallTable, signal_scope: Optional[SignalScope], own_pid: int
) -> bytes:
    """Build the filter for one architecture as the bytes of a sock_filter array.

    own_pid is the pid of the child that installs the filter: the calls that
    name a process may name only it or 0. Each block starts with the call
    number in the accumulator and either returns or reloads the number before
    the next block runs.
    """
    numbers = table.numbers
    eperm = _errno(errno.EPERM)
    own = own_pid & 0xFFFFFFFF
    program = [
        _op(_BPF_LD_W_ABS, _DATA_ARCH),
        _op(_BPF_JEQ_K, table.audit_arch, 1, 0),
        _op(_BPF_RET_K, SECCOMP_RET_KILL_PROCESS),
        _op(_BPF_LD_W_ABS, _DATA_NR),
    ]
    if table.x32_bit:
        program.append(_op(_BPF_JGE_K, X32_SYSCALL_BIT, 0, 1))
        program.append(_op(_BPF_RET_K, SECCOMP_RET_KILL_PROCESS))
    program.append(_op(_BPF_JGE_K, table.reviewed_through + 1, 0, 1))
    program.append(_op(_BPF_RET_K, _errno(errno.ENOSYS)))
    for low, high in table.unassigned:
        program.append(_op(_BPF_JGE_K, low, 0, 2))
        program.append(_op(_BPF_JGE_K, high + 1, 1, 0))
        program.append(_op(_BPF_RET_K, _errno(errno.ENOSYS)))
    program += _guarded(
        numbers["socketpair"],
        [
            _op(_BPF_LD_W_ABS, _DATA_ARG0),
            _op(_BPF_JEQ_K, _AF_UNIX, 0, 4),
            _op(_BPF_LD_W_ABS, _DATA_ARG1),
            _op(_BPF_ALU_AND_K, _SOCK_TYPE_MASK),
            _op(_BPF_JEQ_K, _SOCK_STREAM, 0, 1),
            _op(_BPF_RET_K, SECCOMP_RET_ALLOW),
            _op(_BPF_RET_K, eperm),
        ],
    )
    program += _guarded(numbers["clone3"], [_op(_BPF_RET_K, _errno(errno.ENOSYS))])
    program += _guarded(
        numbers["clone"],
        [
            _op(_BPF_LD_W_ABS, _DATA_ARG0),
            _op(_BPF_JSET_K, CLONE_REFUSED_FLAGS, 0, 1),
            _op(_BPF_RET_K, eperm),
            _op(_BPF_LD_W_ABS, _DATA_NR),
        ],
    )
    program += _guarded(
        numbers["personality"], _allow_values(_DATA_ARG0, [PERSONALITY_QUERY])
    )
    program += _guarded(numbers["prlimit64"], _prlimit_block(own))
    program += _guarded(numbers["setrlimit"], _refuse_values(_DATA_ARG0, FIXED_LIMITS))
    for name in OWN_PID_SYSCALLS:
        if name != "prlimit64":
            program += _guarded(numbers[name], _allow_values(_DATA_ARG0, [0, own]))
    for name, selector in WHO_PID_SYSCALLS.items():
        program += _guarded(
            numbers[name], _allow_selector_and_values(selector, [0, own])
        )
    program += _guarded(
        numbers["fcntl"], _refuse_values(_DATA_ARG1, FCNTL_REFUSED_COMMANDS)
    )
    program += _guarded(
        numbers["ioctl"],
        _allow_values(_DATA_ARG1, IOCTL_ALLOWED_COMMANDS, errno.ENOTTY),
    )
    program += _guarded(numbers["prctl"], _prctl_block())
    if signal_scope is not None:
        scoped = signal_scope.pid & 0xFFFFFFFF
        group = -signal_scope.pgid & 0xFFFFFFFF
        program += _guarded(
            numbers["kill"], _allow_values(_DATA_ARG0, [scoped, 0, group])
        )
        program += _guarded(numbers["tgkill"], _allow_values(_DATA_ARG0, [scoped]))
        for name in SIGNAL_REFUSED_SYSCALLS:
            program += _guarded(numbers[name], [_op(_BPF_RET_K, eperm)])
    for name in REFUSED_SYSCALLS:
        number = numbers.get(name)
        if number is not None:
            program += _guarded(number, [_op(_BPF_RET_K, eperm)])
    program.append(_op(_BPF_RET_K, SECCOMP_RET_ALLOW))
    array = (_Instruction * len(program))(*(_Instruction(*op) for op in program))
    return bytes(array)


# Landlock tables and structures.

LANDLOCK_ACCESS_FS_EXECUTE = 1 << 0
LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
LANDLOCK_ACCESS_FS_REFER = 1 << 13
LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14
LANDLOCK_ACCESS_FS_IOCTL_DEV = 1 << 15
LANDLOCK_ACCESS_FS_RESOLVE_UNIX = 1 << 16
LANDLOCK_ACCESS_NET_BIND_TCP = 1 << 0
LANDLOCK_ACCESS_NET_CONNECT_TCP = 1 << 1
LANDLOCK_SCOPE_SIGNAL = 1 << 1

_ABI_1_FS = (1 << 13) - 1

READ_DIR_ACCESS = (
    LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_READ_FILE
    | LANDLOCK_ACCESS_FS_READ_DIR
)
LIST_DIR_ACCESS = LANDLOCK_ACCESS_FS_READ_DIR
READ_FILE_ACCESS = LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE
WRITE_FILE_ACCESS = (
    LANDLOCK_ACCESS_FS_READ_FILE
    | LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_TRUNCATE
)

_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1


@dataclass(frozen=True)
class LandlockMasks:
    """What one Landlock ABI can handle, and the ruleset attribute size that
    carries it."""

    fs: int
    net: int
    scoped: int
    attr_size: int


def _masks_for(abi: int) -> LandlockMasks:
    fs = _ABI_1_FS
    if abi >= 2:
        fs |= LANDLOCK_ACCESS_FS_REFER
    if abi >= 3:
        fs |= LANDLOCK_ACCESS_FS_TRUNCATE
    if abi >= 5:
        fs |= LANDLOCK_ACCESS_FS_IOCTL_DEV
    if abi >= 9:
        fs |= LANDLOCK_ACCESS_FS_RESOLVE_UNIX
    net = (
        LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP
        if abi >= 4
        else 0
    )
    scoped = LANDLOCK_SCOPE_SIGNAL if abi >= _SIGNAL_SCOPE_ABI else 0
    attr_size = 8 if abi < 4 else 16 if abi < _SIGNAL_SCOPE_ABI else 24
    return LandlockMasks(fs=fs, net=net, scoped=scoped, attr_size=attr_size)


LANDLOCK_MASKS: Mapping[int, LandlockMasks] = MappingProxyType(
    {abi: _masks_for(abi) for abi in range(1, _KNOWN_LANDLOCK_ABI + 1)}
)


def landlock_masks(abi: int) -> Optional[LandlockMasks]:
    """Return the masks for an ABI, the newest known ones for a newer ABI,
    or None when Landlock is absent."""
    if abi < 1:
        return None
    return LANDLOCK_MASKS[min(abi, _KNOWN_LANDLOCK_ABI)]


class LandlockRulesetAttr(ctypes.Structure):
    """struct landlock_ruleset_attr up to the scoped field; the size passed
    to the kernel is the prefix the running ABI knows."""

    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint64),
    ]


class LandlockPathBeneathAttr(ctypes.Structure):
    """struct landlock_path_beneath_attr, packed: twelve bytes.

    The layout is named because a packing without one is deprecated from
    Python 3.14. The MSVC rule packs this structure exactly as the C
    compiler's packed attribute does (there are no bit fields), and the
    GCC layout refuses a packing.
    """

    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


# The rule set.

FAIRLIB_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
)
"""The fairlib package directory this file ships in."""

_FAIRLIB_SUB_PACKAGES = ("core", "modules", "utils", "__pycache__")
_FAIRLIB_CONFIG = "config"
_WHOLE_SYSTEM_ROOTS = ("/", "/usr")
_NEVER_GRANTED_TREES = ("/proc", "/dev/shm")
_VENV_CONFIG = "pyvenv.cfg"


@dataclass(frozen=True)
class InterpreterLayout:
    """Where the running interpreter keeps its code, as sysconfig and sys
    report it."""

    stdlib: str
    platstdlib: str
    purelib: str
    platlib: str
    libdir: str
    multiarch: str
    executable: str
    prefix: str
    base_prefix: str
    sys_path: tuple[str, ...] = field(default=())
    loader: str = ""
    """The dynamic loader the interpreter's file names, empty for none."""

    @classmethod
    def current(cls) -> "InterpreterLayout":
        paths = sysconfig.get_paths()
        return cls(
            stdlib=paths.get("stdlib", ""),
            platstdlib=paths.get("platstdlib", ""),
            purelib=paths.get("purelib", ""),
            platlib=paths.get("platlib", ""),
            libdir=_config_text("LIBDIR"),
            multiarch=_config_text("MULTIARCH"),
            executable=sys.executable,
            prefix=sys.prefix,
            base_prefix=sys.base_prefix,
            sys_path=tuple(sys.path),
            loader=_interpreter_loader(sys.executable),
        )


def _config_text(name: str) -> str:
    value: object = sysconfig.get_config_var(name)
    return value if isinstance(value, str) else ""


@dataclass(frozen=True)
class RuleSet:
    """What a confined child may reach, every path resolved.

    read_dirs grant execute, read and listing beneath; list_dirs grant
    listing names only; write_dirs grant every handled right beneath;
    read_files and write_files are single-file rules.
    """

    read_dirs: tuple[str, ...]
    list_dirs: tuple[str, ...]
    write_dirs: tuple[str, ...]
    read_files: tuple[str, ...]
    write_files: tuple[str, ...]


def _real(path: str) -> str:
    return os.path.realpath(path)


def _within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


# The most links one lookup follows, as the kernel's own lookup allows.
_MAX_LINKS = 40


def lookup_entries(
    path: str,
) -> Union[tuple[tuple[str, ...], str, tuple[str, ...]], str]:
    """Every entry the kernel looks up resolving path, the path it reaches and the links; or why not.

    Each entry is named as its real directory joined with its name, which
    is where a call would have to write to replace it. A link's target,
    absolute or relative, is walked in its place, a link on the way to a
    directory is an entry like any other, and .. leaves the real directory
    reached so far, never the link. An entry that does not exist is looked
    up all the same, so a path a call could create is named too. The links
    are the entries this walk followed as links, in order, as they were
    when it read them. More than 40 links, as the kernel refuses them, and
    a link that cannot be read are reasons.
    """
    if not os.path.isabs(path):
        return f"{path} is not an absolute path"
    pending = [part for part in path.split("/") if part]
    current = "/"
    entries: list[str] = []
    links: list[str] = []
    while pending:
        name = pending.pop(0)
        if name == ".":
            continue
        if name == "..":
            current = os.path.dirname(current)
            continue
        entry = os.path.join(current, name)
        entries.append(entry)
        if not os.path.islink(entry):
            current = entry
            continue
        if len(links) == _MAX_LINKS:
            return f"{path} passes through more than {_MAX_LINKS} links"
        try:
            target = os.readlink(entry)
        except OSError as exc:
            return f"the link {entry} could not be read: {os.strerror(exc.errno or 0)}"
        links.append(entry)
        if os.path.isabs(target):
            current = "/"
        pending[:0] = [part for part in target.split("/") if part]
    return tuple(entries), current, tuple(links)


def link_beneath(
    links: Sequence[str], roots: Sequence[str]
) -> Optional[tuple[str, str]]:
    """The first of links that lies strictly beneath one of roots, and that root; None for none.

    links are the links one walk followed, roots are real paths. A link
    beneath a root can be replaced by whoever may write that root, so what
    the walk reached through it may be elsewhere by the time it is used. A
    link that is a root itself is not beneath it. This is the one test of
    a written link, for the parent's checks and the child's alike.
    """
    for link in links:
        for root in roots:
            if link.startswith(root.rstrip("/") + "/"):
                return link, root
    return None


@dataclass(frozen=True)
class LinkWalk:
    """One walk of a path: where it led, a written link on the way, or why it stopped.

    reached is the real path the walk arrived at, None when it could not
    finish; links are the links it followed, in order; link and root name
    the first of them strictly beneath one of the roots it was checked
    against; unfinished says why the walk stopped (more than 40 links, a
    link that could not be read, a relative path).
    """

    path: str
    reached: Optional[str] = None
    link: Optional[str] = None
    root: Optional[str] = None
    unfinished: Optional[str] = None
    links: tuple[str, ...] = ()

    def against(self, write_roots: Sequence[str]) -> "LinkWalk":
        """This walk with the links it followed checked against write_roots.

        Nothing is looked up again: the test reads the links this walk
        recorded, so a caller that learns its roots from other walks checks
        each walk once they are known.
        """
        if self.unfinished is not None:
            return self
        written = link_beneath(self.links, write_roots)
        if written is None:
            return replace(self, link=None, root=None)
        return replace(self, link=written[0], root=written[1])

    @property
    def rule_path(self) -> Optional[str]:
        """The path a rule may be taken from: what the walk reached, when nothing on it is written."""
        if self.link is not None or self.unfinished is not None:
            return None
        return self.reached

    @property
    def reason(self) -> str:
        """Why no rule may be taken from this walk; empty when one may."""
        if self.unfinished is not None:
            return f"it cannot be checked: {self.unfinished}"
        if self.link is not None:
            return (
                f"it is reached through the link {self.link}, which lies under "
                f"the write root {self.root}"
            )
        return ""


def link_walk(path: str, write_roots: Sequence[str]) -> LinkWalk:
    """Walk path once, as lookup_entries does, and check the links it followed.

    A caller that turns the path into a rule takes the rule path from the
    walk's rule_path, never from a second resolution of path: a second
    lookup could follow a link put there after this one was checked. A walk
    that could not finish reaches no path to check, so it gives no rule
    path either; its failure is never read as a clean walk. What happens
    to the reached path after the walk is the no-follow open's to refuse.
    """
    walked = lookup_entries(path)
    if isinstance(walked, str):
        return LinkWalk(path, unfinished=walked)
    _, reached, links = walked
    return LinkWalk(path, reached, links=links).against(write_roots)


# The loader a program's ELF header names.

ELF_MAGIC = b"\x7fELF"
_ELF_CLASS_32 = 1
_ELF_CLASS_64 = 2
_ELF_LITTLE_ENDIAN = 1
_ELF_BIG_ENDIAN = 2
_PT_INTERP = 3
_MAX_LOADER_BYTES = 4096
_PN_XNUM = 0xFFFF
"""The program header count that means the real count is kept elsewhere,
which no ordinary program uses; such a header is taken as unreadable."""

_SYSTEM_LIBRARY_TREES: tuple[str, ...] = (
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/usr/lib",
    "/usr/lib32",
    "/usr/lib64",
    "/usr/libx32",
)
"""Where a program's loader may lie for its directory to be granted when the
interpreter's own library directories do not hold it. The trees are fixed,
so what a program's header names cannot widen a grant past them."""

_USR_PREFIX = "/usr"


def _elf_loader(path: str) -> tuple[bool, Optional[str]]:
    """Whether an ELF program's headers could be read, and the loader they name.

    The loader is None for a static program. An unknown class or byte
    order, an extended header count, and a header table or loader name
    that does not lie wholly inside the file read as unreadable, so no
    offset is ever sought past the file's end; a short read raises
    struct.error and a failed read OSError, which the caller takes the same
    way.
    """
    with open(path, "rb") as handle:
        file_size = os.fstat(handle.fileno()).st_size
        ident = handle.read(16)
        if len(ident) < 16:
            return False, None
        if ident[4] not in (_ELF_CLASS_32, _ELF_CLASS_64):
            return False, None
        if ident[5] not in (_ELF_LITTLE_ENDIAN, _ELF_BIG_ENDIAN):
            return False, None
        wide = ident[4] == _ELF_CLASS_64
        order = ">" if ident[5] == _ELF_BIG_ENDIAN else "<"
        if wide:
            handle.seek(0x20)
            (table,) = struct.unpack(order + "Q", handle.read(8))
            handle.seek(0x36)
        else:
            handle.seek(0x1C)
            (table,) = struct.unpack(order + "I", handle.read(4))
            handle.seek(0x2A)
        entry_size, count = struct.unpack(order + "HH", handle.read(4))
        smallest = 56 if wide else 32
        if count == _PN_XNUM or (count and entry_size < smallest):
            return False, None
        if count and table + count * entry_size > file_size:
            return False, None
        for index in range(count):
            handle.seek(table + index * entry_size)
            entry = handle.read(entry_size)
            if len(entry) < smallest:
                return False, None
            (kind,) = struct.unpack_from(order + "I", entry, 0)
            if kind != _PT_INTERP:
                continue
            if wide:
                (offset,) = struct.unpack_from(order + "Q", entry, 8)
                (size,) = struct.unpack_from(order + "Q", entry, 32)
            else:
                (offset,) = struct.unpack_from(order + "I", entry, 4)
                (size,) = struct.unpack_from(order + "I", entry, 16)
            if size == 0 or size > _MAX_LOADER_BYTES or offset + size > file_size:
                return False, None
            handle.seek(offset)
            loader = handle.read(size).split(b"\0", 1)[0]
            return True, loader.decode("utf-8", "replace")
    return True, None


def read_loader(real: str) -> tuple[bool, Optional[str]]:
    """_elf_loader for a file already known to be ELF, every read failure unreadable."""
    try:
        return _elf_loader(real)
    except (OSError, struct.error, ValueError, OverflowError):
        return False, None


def _interpreter_loader(executable: str) -> str:
    """The loader the interpreter at executable names; empty for none or no ELF file."""
    if not executable:
        return ""
    real = _real(executable)
    try:
        with open(real, "rb") as handle:
            if handle.read(len(ELF_MAGIC)) != ELF_MAGIC:
                return ""
    except OSError:
        return ""
    return read_loader(real)[1] or ""


def _usr_twin(directory: str) -> str:
    """The same directory on the other side of /usr: /lib/x for /usr/lib/x and back."""
    if directory.startswith(_USR_PREFIX + "/"):
        return directory[len(_USR_PREFIX) :]
    return _USR_PREFIX + directory


def _in_system_library_tree(path: str) -> bool:
    return any(_within(path, tree) for tree in _SYSTEM_LIBRARY_TREES)


def loader_directories(
    loader: str, layout: InterpreterLayout, held: Sequence[str] = ()
) -> Union[tuple[str, ...], str]:
    """The directories to grant so a program's loader can be read, or why none can be.

    None are needed when one of held, resolved directories already granted,
    holds the resolved loader. Otherwise the loader's resolved directory is
    granted with its twin across /usr, since a host whose /usr is not merged
    splits the system libraries between the two. The loader must lie in a
    system library tree, and each directory passes the same refusal as
    every other read root. A loader that is not an absolute path, or whose
    resolved path is not a regular file, is refused.
    """
    if not os.path.isabs(loader):
        return f"it is loaded by {loader!r}, which is not an absolute path"
    resolved = _real(loader)
    if not os.path.isfile(resolved):
        return f"it is loaded by {loader}, which is not a file"
    if any(_within(resolved, root) for root in held):
        return ()
    cause = (
        "the running interpreter's library directories do not hold it (an "
        "interpreter built apart from the system's, as uv, pyenv, conda and "
        "setup-python install, or a host whose /usr is not merged)"
    )
    if not _in_system_library_tree(resolved):
        return (
            f"it is loaded by {loader}, which {cause} and which lies outside the "
            f"system library directories ({', '.join(_SYSTEM_LIBRARY_TREES)}) "
            "whose loader directory an isolated child may be granted"
        )
    directory = os.path.dirname(resolved)
    directories = [directory]
    twin = _real(_usr_twin(directory))
    if (
        twin not in directories
        and os.path.isdir(twin)
        and _in_system_library_tree(twin)
    ):
        directories.append(twin)
    for candidate in directories:
        refusal = directory_grant_refusal(candidate, layout)
        if refusal is not None:
            return (
                f"it is loaded by {loader}, which {cause}, and the directory "
                f"{candidate} cannot be granted in its place: {refusal}"
            )
    return tuple(directories)


def _own_library_paths(layout: InterpreterLayout) -> list[str]:
    """The library directories the interpreter reports, before its loader's."""
    paths = [
        layout.stdlib,
        layout.platstdlib,
        layout.purelib,
        layout.platlib,
        layout.libdir,
    ]
    if layout.libdir and layout.multiarch:
        nested = os.path.join(layout.libdir, layout.multiarch)
        if os.path.isdir(nested):
            paths.append(nested)
    return [path for path in paths if path]


def _loader_grant(
    layout: InterpreterLayout, paths: Sequence[str]
) -> Union[tuple[str, ...], str]:
    """The directories the interpreter's loader adds to paths, or why it adds none."""
    if not layout.loader:
        return ()
    return loader_directories(layout.loader, layout, [_real(path) for path in paths])


def library_paths(layout: InterpreterLayout) -> list[str]:
    """The interpreter's library directories as it reports them, links and all.

    When the interpreter keeps its libraries apart from the system's, its
    loader's directory and that directory's twin across /usr are among
    them: the loader finds the C runtime's companion libraries there, which
    an extension module the child imports may need. A loader outside the
    system library trees, or a directory the read roots refuse, adds none,
    and interpreter_loader_refusal says why.
    """
    paths = _own_library_paths(layout)
    found = _loader_grant(layout, paths)
    if not isinstance(found, str):
        paths += found
    return paths


def interpreter_loader_refusal(layout: InterpreterLayout) -> Optional[str]:
    """Why library_paths holds no directory for the interpreter's loader, or None.

    None when the interpreter names no loader, when its own library
    directories hold the loader, or when the loader's directory is granted.
    The reason is the one the grant itself gave, so the two never disagree.
    """
    found = _loader_grant(layout, _own_library_paths(layout))
    return found if isinstance(found, str) else None


def library_roots(layout: InterpreterLayout) -> list[str]:
    """The interpreter's library directories, resolved, that every isolated child reads."""
    return [_real(path) for path in library_paths(layout)]


def _split_around(
    root: str, kept_out: str, granted: Sequence[str]
) -> Union[tuple[list[str], list[str], list[str]], str]:
    """Grant everything under root except the path to kept_out.

    Returns the list-only directories on the way down, and the directories
    and files beside that path. Each entry beside it is walked once, and
    its rule is on the path that walk reached. An entry that resolves to
    nothing, such as a dangling symlink, gets no rule; nor does one whose
    walk passes a link beneath one of granted, or cannot finish (a loop,
    more than 40 links). granted is every path the bag grants the child,
    and its work directory: another dispatch under the same bag may write a
    path this one only reads. The rules the child's own code needs are not
    among them, since no dispatch writes them. Such an entry is left out
    rather than refusing the run: it is another package beside fairlib's,
    which the child does not need in order to start.
    """
    lists: list[str] = []
    dirs: list[str] = []
    files: list[str] = []
    current = root
    for part in os.path.relpath(kept_out, root).split(os.sep):
        lists.append(current)
        try:
            entries = sorted(os.scandir(current), key=lambda entry: entry.name)
        except OSError as exc:
            return f"The directory {current} could not be listed: {os.strerror(exc.errno or 0)}."
        for entry in entries:
            if entry.name == part:
                continue
            resolved = link_walk(entry.path, granted).rule_path
            if resolved is None or not os.path.exists(resolved):
                continue
            (dirs if os.path.isdir(resolved) else files).append(resolved)
        current = os.path.join(current, part)
    return lists, dirs, files


def _refusal(path: str, kind: str, exact: Sequence[str], config: str) -> Optional[str]:
    if path in exact:
        return f"The {kind} {path} would grant the whole of it."
    for tree in (*_NEVER_GRANTED_TREES, config):
        if _within(path, tree):
            return f"The {kind} {path} lies inside {tree}, which is never granted."
        if kind != "list root" and kind != "file" and _within(tree, path):
            return f"The {kind} {path} holds {tree}, which is never granted."
    return None


def _never_granted(
    layout: InterpreterLayout, fairlib_root: str
) -> tuple[tuple[str, ...], str]:
    """The paths no rule may be, and fairlib's configuration directory, which none may reach."""
    config = os.path.join(_real(fairlib_root), _FAIRLIB_CONFIG)
    return (*_WHOLE_SYSTEM_ROOTS, _real(layout.base_prefix)), config


def file_grant_refusal(
    path: str, layout: InterpreterLayout, *, fairlib_root: str = FAIRLIB_ROOT
) -> Optional[str]:
    """Why a single-file rule on path would be refused, or None when it would not.

    The check is the one build_rule_set applies to every file rule, so a
    caller that turns a path into a rule can refuse it before any child
    starts. path is resolved first.
    """
    exact, config = _never_granted(layout, fairlib_root)
    return _refusal(_real(path), "file", exact, config)


def directory_grant_refusal(
    path: str, layout: InterpreterLayout, *, fairlib_root: str = FAIRLIB_ROOT
) -> Optional[str]:
    """Why a read rule on the directory path would be refused, or None when it would not.

    The check is the one build_rule_set applies to the root: a directory
    that holds the fairlib package, other than the package itself, is a
    list root with everything beside the package granted in its place, and
    any other directory is a read root. path is resolved first.
    """
    exact, config = _never_granted(layout, fairlib_root)
    resolved = _real(path)
    package = _real(fairlib_root)
    holds_package = _within(package, resolved) and resolved != package
    kind = "list root" if resolved not in exact and holds_package else "read root"
    return _refusal(resolved, kind, exact, config)


def reached_grant_refusal(
    path: str,
    layout: InterpreterLayout,
    *,
    directory: bool,
    writes: bool,
    fairlib_root: str = FAIRLIB_ROOT,
) -> Optional[str]:
    """Why the rule build_rule_set makes of a granted path would be refused, or None.

    path is the path a checked walk already reached and is taken as it is,
    never resolved again. A directory is a write root when the dispatch
    writes, else a read root (a list root when it holds the fairlib package
    and is not it); a file is a written file or a file. The check is the
    one build_rule_set applies to that rule, so the parent refuses such a
    grant before any child starts.
    """
    exact, config = _never_granted(layout, fairlib_root)
    if not directory:
        return _refusal(path, "written file" if writes else "file", exact, config)
    if writes:
        return _refusal(path, "write root", exact, config)
    package = _real(fairlib_root)
    holds_package = _within(package, path) and path != package
    kind = "list root" if path not in exact and holds_package else "read root"
    return _refusal(path, kind, exact, config)


def _derived_rule_paths(
    layout: InterpreterLayout,
    fairlib_root: str,
    libraries: Sequence[str],
    venv_config: Optional[str],
    write_roots: Sequence[str],
) -> Union[dict[str, str], str]:
    """The rule path of each path the child derives itself, or why one is not granted.

    Each rule is on the path that path's own checked walk against
    write_roots reached, never on a second resolution of it: the
    interpreter, the fairlib package, each library path and, when there
    is one, the environment file.
    """
    derived = [
        ("interpreter", layout.executable),
        ("fairlib package", fairlib_root),
        *(("library root", path) for path in libraries),
    ]
    if venv_config is not None:
        derived.append(("environment file", venv_config))
    checked: dict[str, str] = {}
    for kind, path in derived:
        walk = link_walk(path, write_roots)
        rule_path = walk.rule_path
        if rule_path is None:
            return f"The {kind} {path} is not granted: {walk.reason}."
        checked[path] = rule_path
    return checked


def build_rule_set(
    work_dir: str,
    layout: InterpreterLayout,
    *,
    fairlib_root: str = FAIRLIB_ROOT,
    read_dirs: Sequence[str] = (),
    read_files: Sequence[str] = (),
    list_dirs: Sequence[str] = (),
    write_dirs: Sequence[str] = (),
    write_files: Sequence[str] = (),
    bag_paths: Sequence[str] = (),
) -> Union[RuleSet, str]:
    """Describe what a confined child may reach, or say why it cannot be.

    The library roots come from the layout, never from the base prefix. A
    root that holds the fairlib package is listed, not read, and everything
    beside the package is granted instead. fairlib itself contributes its
    top-level files and its code sub-packages and never its configuration
    directory. Every sys.path directory outside the read roots is list-only,
    so a project root on the path shows names but no file. In a virtual
    environment its pyvenv.cfg is readable, which an interpreter the child
    starts reads before anything else. The work directory and the null
    device are writable. The extra arguments add the caller's own rules;
    they are checked like the rest. The work directory and the caller's
    paths are taken as given, never resolved again: the parent sends each
    as its real path, and each rule is later opened without following a
    link, so a link put on one after the parent checked it refuses the run
    instead of moving the grant.

    The paths the child derives itself are resolved here, each by one
    walk (link_walk) that also checks the links it follows against the
    write roots, the work directory included, and each rule is on the path
    that same walk reached. The interpreter, its environment file, its
    library directories and the fairlib package refuse the run when a link
    a write root holds is on the way or the walk cannot finish. An entry
    beside the package and a sys.path directory get no rule instead, since
    the child starts without them, and for them a link beneath any path the
    bag grants the child, or its work directory, counts, not only a written
    one: another dispatch under the same bag may write a path this one only
    reads. bag_paths are the bag's grants of every kind; the write roots
    count whether or not they are named there, and a rule the caller adds
    for the child's own code (an origin rule) does not count, since no
    dispatch writes it.
    """
    write_roots = (work_dir, *write_dirs, *write_files)
    granted = (*write_roots, *bag_paths)
    venv_config = os.path.join(layout.prefix, _VENV_CONFIG)
    has_venv_config = _real(layout.prefix) != _real(
        layout.base_prefix
    ) and os.path.isfile(venv_config)
    libraries = library_paths(layout)
    checked = _derived_rule_paths(
        layout,
        fairlib_root,
        libraries,
        venv_config if has_venv_config else None,
        write_roots,
    )
    if isinstance(checked, str):
        return checked
    package = checked[fairlib_root]
    exact, config = _never_granted(layout, package)
    reads: list[str] = []
    lists: list[str] = [package, *list_dirs]
    files: list[str] = [checked[layout.executable], *read_files]
    if has_venv_config:
        files.append(checked[venv_config])
    for root in (*(checked[path] for path in libraries), *read_dirs):
        if root in exact or not (_within(package, root) and root != package):
            reads.append(root)
            continue
        split = _split_around(root, package, granted)
        if isinstance(split, str):
            return split
        lists += split[0]
        reads += split[1]
        files += split[2]
    try:
        entries = sorted(os.scandir(package), key=lambda entry: entry.name)
    except OSError as exc:
        return f"The fairlib package {package} could not be listed: {os.strerror(exc.errno or 0)}."
    for entry in entries:
        if entry.name in _FAIRLIB_SUB_PACKAGES and entry.is_dir(follow_symlinks=False):
            reads.append(entry.path)
        elif entry.name.endswith(".py") and entry.is_file(follow_symlinks=False):
            files.append(entry.path)
    for entry_path in layout.sys_path:
        if not os.path.isabs(entry_path) or not os.path.isdir(entry_path):
            continue
        # An entry whose walk passes a link beneath a path the bag grants
        # the child, or its work directory, which this or another dispatch
        # of the bag could repoint, or cannot finish, gets no rule rather
        # than a refusal: the list rule only shows names, and a run needs
        # none.
        resolved = link_walk(entry_path, granted).rule_path
        if resolved is None:
            continue
        if not any(_within(resolved, root) for root in reads):
            lists.append(resolved)
    writes = [work_dir, *write_dirs]
    written = list(write_files)
    checks = (
        (reads, "read root"),
        (writes, "write root"),
        (lists, "list root"),
        (files, "file"),
        (written, "written file"),
    )
    for paths, kind in checks:
        for path in paths:
            refusal = _refusal(path, kind, exact, config)
            if refusal is not None:
                return refusal
    return RuleSet(
        read_dirs=tuple(sorted(set(reads))),
        list_dirs=tuple(sorted(set(lists))),
        write_dirs=tuple(sorted(set(writes))),
        read_files=tuple(sorted(set(files))),
        write_files=tuple(sorted({os.devnull, *written})),
    )


# Talking to the kernel. Every call goes through syscall(2), or prctl(2)
# through the C library, with each argument wrapped in its C type, so no
# value is truncated to a C int.

_PR_GET_SECCOMP = 21
_PR_SET_NO_NEW_PRIVS = 38
_SECCOMP_SET_MODE_FILTER = 1
_SECCOMP_GET_ACTION_AVAIL = 2
_SECCOMP_FILTER_FLAG_TSYNC = 1
_SECCOMP_MODE_STRICT = 1


@functools.lru_cache(maxsize=1)
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def _syscall(number: int, *arguments: object) -> tuple[int, int]:
    """Make one call; return its result and the errno it left, 0 on success."""
    ctypes.set_errno(0)
    result = int(_libc().syscall(ctypes.c_long(number), *arguments))
    return result, ctypes.get_errno() if result < 0 else 0


def prctl(option: int, value: int = 0) -> tuple[int, int]:
    """Make one prctl(2) call; return its result and the errno it left.

    The remaining arguments are zero. The answer is -1 with ENOSYS off
    Linux or when the C library cannot be reached, so a caller never sees
    a raise.
    """
    if not sys.platform.startswith("linux"):
        return -1, errno.ENOSYS
    zero = ctypes.c_ulong(0)
    try:
        call = _libc().prctl
        ctypes.set_errno(0)
        result = int(
            call(ctypes.c_int(option), ctypes.c_ulong(value), zero, zero, zero)
        )
    except (OSError, AttributeError):
        return -1, errno.ENOSYS
    return result, ctypes.get_errno() if result < 0 else 0


def syscall(number: int, *arguments: object) -> tuple[int, int]:
    """Make one syscall(2) call; return its result and the errno it left.

    The arguments are ctypes values. The answer is -1 with ENOSYS off Linux
    or when the C library cannot be reached, so a caller never sees a raise.
    """
    if not sys.platform.startswith("linux"):
        return -1, errno.ENOSYS
    try:
        return _syscall(number, *arguments)
    except (OSError, AttributeError):
        return -1, errno.ENOSYS


def _failure(step: str, code: int) -> str:
    return f"{step} failed: {os.strerror(code) if code else 'unknown error'}."


@dataclass(frozen=True)
class ConfinementSupport:
    """What this host offers the isolated level; reason is empty when the
    host is verified and names the missing piece otherwise."""

    arch: str
    landlock_abi: int
    seccomp: bool
    reason: str

    @property
    def verified(self) -> bool:
        """True only when no reason is given and the facts themselves
        qualify: a verified syscall table, the minimum Landlock ABI and the
        seccomp filter mode."""
        table = table_for_machine(self.arch)
        return (
            not self.reason
            and table is not None
            and table.verified
            and self.landlock_abi >= _MIN_LANDLOCK_ABI
            and self.seccomp
        )


def assess_support(
    machine: str, landlock_abi: int, seccomp: bool
) -> ConfinementSupport:
    """Decide from the three facts whether the isolated level may run."""
    table = table_for_machine(machine)
    if table is None:
        reason = f"The {machine} architecture has no syscall table."
    elif not table.verified:
        reason = f"The {machine} architecture has no recorded escape-suite run."
    elif landlock_abi < 1:
        reason = "Landlock is not available in this kernel."
    elif landlock_abi < _MIN_LANDLOCK_ABI:
        reason = (
            f"Landlock ABI {landlock_abi} is below the required {_MIN_LANDLOCK_ABI}."
        )
    elif not seccomp:
        reason = "The seccomp filter mode is not available."
    else:
        reason = ""
    return ConfinementSupport(machine, landlock_abi, seccomp, reason)


# The errors that mean this kernel has no Landlock: not built in, or built
# in but not enabled at boot.
_LANDLOCK_ABSENT_ERRNOS = frozenset({errno.ENOSYS, errno.EOPNOTSUPP})


def _landlock_abi_and_errno(table: SyscallTable) -> tuple[int, int]:
    result, code = _syscall(
        table.numbers["landlock_create_ruleset"],
        ctypes.c_void_p(None),
        ctypes.c_size_t(0),
        ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION),
    )
    return max(result, 0), code


def read_landlock_abi(table: SyscallTable) -> int:
    """Return the kernel's Landlock ABI, or 0 when it cannot be read."""
    return _landlock_abi_and_errno(table)[0]


def seccomp_filter_available(table: SyscallTable) -> bool:
    """True when this process may install a filter using the actions the
    program returns. Only asks; installs nothing."""
    mode, code = prctl(_PR_GET_SECCOMP)
    if code or mode == _SECCOMP_MODE_STRICT:
        return False
    for action in (SECCOMP_RET_KILL_PROCESS, SECCOMP_RET_ERRNO, SECCOMP_RET_ALLOW):
        value = ctypes.c_uint32(action)
        result, _code = _syscall(
            table.numbers["seccomp"],
            ctypes.c_uint(_SECCOMP_GET_ACTION_AVAIL),
            ctypes.c_uint(0),
            ctypes.byref(value),
        )
        if result != 0:
            return False
    return True


def _unasked(machine: str, kind: str) -> ConfinementSupport:
    """The support of a kernel the C library could not ask, naming the kind of failure.

    The except clause names the kind, so the caught exception itself is
    never read.
    """
    return ConfinementSupport(
        machine,
        0,
        False,
        f"The kernel could not be asked through the C library: {kind}.",
    )


def probe_support() -> ConfinementSupport:
    """Ask this kernel what the isolated level needs. Changes nothing."""
    machine = os.uname().machine
    table = table_for_machine(machine) if sys.platform.startswith("linux") else None
    if table is None:
        return assess_support(machine, 0, False)
    try:
        abi, code = _landlock_abi_and_errno(table)
        seccomp = seccomp_filter_available(table)
    except OSError:
        return _unasked(machine, "OSError")
    except AttributeError:
        return _unasked(machine, "AttributeError")
    if abi == 0 and code and code not in _LANDLOCK_ABSENT_ERRNOS:
        return ConfinementSupport(
            machine, 0, seccomp, _failure("Reading the Landlock ABI", code)
        )
    return assess_support(machine, abi, seccomp)


# Applying confinement. Called by the isolated child only, never here.


def set_no_new_privs(table: SyscallTable) -> Optional[str]:
    """Forbid privilege gain across exec, which both confinements need."""
    result, code = prctl(_PR_SET_NO_NEW_PRIVS, 1)
    return None if result == 0 else _failure("Setting no_new_privs", code)


_AT_FDCWD = -100
_RESOLVE_NO_MAGICLINKS = 0x02
_RESOLVE_NO_SYMLINKS = 0x04


class _OpenHow(ctypes.Structure):
    """The open_how argument of openat2."""

    _fields_ = [
        ("flags", ctypes.c_uint64),
        ("mode", ctypes.c_uint64),
        ("resolve", ctypes.c_uint64),
    ]


def _openat2(table: SyscallTable, path: str) -> tuple[int, int]:
    """Open path as an O_PATH descriptor following no link on the way; (fd or -1, errno).

    A kernel or C library that cannot make the call answers ENOSYS.
    """
    how = _OpenHow(
        flags=os.O_PATH | os.O_CLOEXEC,
        mode=0,
        resolve=_RESOLVE_NO_SYMLINKS | _RESOLVE_NO_MAGICLINKS,
    )
    return syscall(
        table.numbers["openat2"],
        ctypes.c_int(_AT_FDCWD),
        ctypes.c_char_p(os.fsencode(path)),
        ctypes.byref(how),
        ctypes.c_size_t(ctypes.sizeof(how)),
    )


def _link_refusal(path: str, link: str) -> str:
    """The refusal of a rule path with a link on it, naming the link."""
    if link == path.rstrip("/"):
        where = "is a link"
    else:
        where = f"passes through the link {link}"
    return (
        f"The rule path {path} {where}. A rule is added only on the object "
        "at the path the parent checked, never through a link, so the run "
        "is refused."
    )


def _walk_open(path: str) -> Union[int, str]:
    """open_rule_path one component at a time: a kernel without openat2, or a link openat2 met."""
    try:
        fd = os.open("/", os.O_PATH | os.O_CLOEXEC | os.O_DIRECTORY)
    except OSError as exc:
        return _failure(f"Opening {path} for a Landlock rule", exc.errno or 0)
    walked = "/"
    try:
        for part in (part for part in path.split("/") if part):
            walked = os.path.join(walked, part)
            try:
                opened = os.open(
                    part, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd
                )
            except OSError as exc:
                return _failure(f"Opening {path} for a Landlock rule", exc.errno or 0)
            os.close(fd)
            fd = opened
            if stat.S_ISLNK(os.fstat(fd).st_mode):
                return _link_refusal(path, walked)
        found, fd = fd, -1
        return found
    finally:
        if fd >= 0:
            os.close(fd)


def open_rule_path(table: SyscallTable, path: str) -> Union[int, str]:
    """An O_PATH descriptor of the object at path, following no link; or why not.

    path must be absolute, with no . or .. part. No link is followed at any
    component, the last one and one written with a trailing slash included:
    a link met on the way is a refusal that names it. openat2, by the
    table's number, resolves the path in one call; a kernel without it, or
    one that meets a link, is walked one component at a time, each opened
    beneath the last without following a link, so the refusal names the
    component that is a link.
    """
    if (
        "\0" in path
        or not path.startswith("/")
        or any(part in (".", "..") for part in path.split("/"))
    ):
        return f"The rule path {path!r} is not an absolute path free of . and .. parts."
    fd, code = _openat2(table, path)
    if fd >= 0:
        return fd
    if code not in (errno.ENOSYS, errno.ELOOP):
        return _failure(f"Opening {path} for a Landlock rule", code)
    return _walk_open(path)


def work_root_refusal(table: SyscallTable, work_dir: str) -> Optional[str]:
    """Why work_dir is not the directory this process runs in; None when it is.

    work_dir is opened as a rule path is, following no link, and must be
    the same object as the working directory: the rule the child grants on
    it is then a rule on the directory it runs in, whatever was renamed
    after the parent made it.
    """
    opened = open_rule_path(table, work_dir)
    if isinstance(opened, str):
        return opened
    try:
        held = os.fstat(opened)
        here = os.stat(".")
    except OSError as exc:
        return _failure(
            f"Comparing {work_dir} with the working directory", exc.errno or 0
        )
    finally:
        os.close(opened)
    if (held.st_dev, held.st_ino) != (here.st_dev, here.st_ino):
        return (
            f"The work directory {work_dir} the request names is not the "
            "working directory this child runs in."
        )
    return None


def _add_rule(
    table: SyscallTable, ruleset_fd: int, path: str, access: int, directory: bool
) -> Optional[str]:
    fd = open_rule_path(table, path)
    if isinstance(fd, str):
        return fd
    try:
        if stat.S_ISDIR(os.fstat(fd).st_mode) != directory:
            kind = "directory" if directory else "file"
            return f"The Landlock rule for {path} expects a {kind}."
        attr = LandlockPathBeneathAttr(allowed_access=access, parent_fd=fd)
        result, code = _syscall(
            table.numbers["landlock_add_rule"],
            ctypes.c_int(ruleset_fd),
            ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH),
            ctypes.byref(attr),
            ctypes.c_uint32(0),
        )
        return (
            None
            if result == 0
            else _failure(f"Adding the Landlock rule for {path}", code)
        )
    finally:
        os.close(fd)


def apply_landlock(
    table: SyscallTable, rules: RuleSet, landlock_abi: int
) -> Optional[str]:
    """Create the ruleset, add every rule, and restrict the calling thread.

    Needs no_new_privs first. Landlock binds the calling thread and the
    threads it starts later, never a thread already running.
    """
    masks = landlock_masks(landlock_abi)
    if masks is None:
        return "Landlock is not available in this kernel."
    attr = LandlockRulesetAttr(
        handled_access_fs=masks.fs, handled_access_net=masks.net, scoped=masks.scoped
    )
    ruleset_fd, code = _syscall(
        table.numbers["landlock_create_ruleset"],
        ctypes.byref(attr),
        ctypes.c_size_t(masks.attr_size),
        ctypes.c_uint32(0),
    )
    if ruleset_fd < 0:
        return _failure("Creating the Landlock ruleset", code)
    try:
        grants = (
            (rules.read_dirs, READ_DIR_ACCESS, True),
            (rules.list_dirs, LIST_DIR_ACCESS, True),
            (rules.write_dirs, masks.fs, True),
            (rules.read_files, READ_FILE_ACCESS, False),
            (rules.write_files, WRITE_FILE_ACCESS, False),
        )
        for paths, access, directory in grants:
            for path in paths:
                failure = _add_rule(
                    table, ruleset_fd, path, access & masks.fs, directory
                )
                if failure is not None:
                    return failure
        result, code = _syscall(
            table.numbers["landlock_restrict_self"],
            ctypes.c_int(ruleset_fd),
            ctypes.c_uint32(0),
        )
        return (
            None
            if result == 0
            else _failure("Restricting to the Landlock ruleset", code)
        )
    finally:
        os.close(ruleset_fd)


def apply_seccomp(table: SyscallTable, program: bytes) -> Optional[str]:
    """Install the program on every thread of the process at once.

    Needs no_new_privs first. A thread that cannot take the filter fails
    the whole install, and the kernel names that thread.
    """
    count, remainder = divmod(len(program), ctypes.sizeof(_Instruction))
    if remainder or not 0 < count <= BPF_MAXINSNS:
        return f"The seccomp program is malformed: {len(program)} bytes."
    buffer = ctypes.create_string_buffer(program, len(program))
    fprog = _SockFprog(len=count, filter=ctypes.addressof(buffer))
    result, code = _syscall(
        table.numbers["seccomp"],
        ctypes.c_uint(_SECCOMP_SET_MODE_FILTER),
        ctypes.c_uint(_SECCOMP_FILTER_FLAG_TSYNC),
        ctypes.byref(fprog),
    )
    if result > 0:
        return (
            f"Installing the seccomp filter failed: thread {result} could not take it."
        )
    return None if result == 0 else _failure("Installing the seccomp filter", code)

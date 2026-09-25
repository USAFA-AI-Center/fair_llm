"""Tests for the pure construction half of the child's confinement.

Nothing here applies a filter or a ruleset to any process. The seccomp
program is run through a small classic BPF evaluator over synthetic
seccomp_data records, the Landlock tables and rule sets are compared as
values, and the one test that loads the module does so in a throwaway
interpreter and reads that interpreter's kernel state back.
"""

from __future__ import annotations

import ast
import ctypes
import dataclasses
import errno
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from fairlib.modules.security import confinement
from fairlib.modules.security.confinement import (
    AUDIT_ARCH_AARCH64,
    AUDIT_ARCH_X86_64,
    BPF_MAXINSNS,
    LANDLOCK_MASKS,
    SYSCALL_TABLES,
    ConfinementSupport,
    InterpreterLayout,
    LandlockPathBeneathAttr,
    LandlockRulesetAttr,
    RuleSet,
    SignalScope,
    assess_support,
    build_rule_set,
    build_seccomp_program,
    landlock_masks,
    probe_support,
)

MODULE_PATH = Path(confinement.__file__).resolve()
FAIRLIB_ROOT = MODULE_PATH.parents[2]
CONFIG_DIR = FAIRLIB_ROOT / "config"

ALLOW = 0x7FFF0000
KILL_PROCESS = 0x80000000
EPERM = 0x00050000 | errno.EPERM
ENOSYS = 0x00050000 | errno.ENOSYS

AUDIT_ARCH_I386 = 0x40000003
AUDIT_ARCH_ARM = 0x40000028
X32_BIT = 0x40000000

AF_UNIX, AF_INET, AF_INET6, AF_NETLINK, AF_PACKET = 1, 2, 10, 16, 17
SOCK_STREAM, SOCK_DGRAM, SOCK_SEQPACKET = 1, 2, 5
SOCK_NONBLOCK, SOCK_CLOEXEC = 0o4000, 0o2000000
SIGCHLD = 17

CLONE_NEW_FLAGS = {
    "CLONE_NEWNS": 0x00020000,
    "CLONE_NEWCGROUP": 0x02000000,
    "CLONE_NEWUTS": 0x04000000,
    "CLONE_NEWIPC": 0x08000000,
    "CLONE_NEWUSER": 0x10000000,
    "CLONE_NEWPID": 0x20000000,
    "CLONE_NEWNET": 0x40000000,
}
CLONE_THREAD_FLAGS = 0x003D0F00

PID = 4242
PGID = 4242
PARENT_PID = 4100

# The kernel's own numbers (syscall_64.tbl and asm-generic unistd.h at v6.8).
X86_64_NUMBERS = {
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
    "prlimit64": 302,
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
}
AARCH64_NUMBERS = {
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
    "prlimit64": 261,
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
}

# Every call the program refuses by name alone, whatever its arguments.
REFUSED_BY_NAME = (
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
)
# Calls whose first argument names a process: 0 or the child only.
OWN_PID_CALLS = (
    "prlimit64",
    "sched_setparam",
    "sched_setscheduler",
    "sched_setaffinity",
    "sched_setattr",
    "migrate_pages",
    "move_pages",
    "get_robust_list",
)
CLONE_PARENT = 0x00008000
F_SETOWN, F_GETOWN, F_SETSIG, F_SETOWN_EX, F_GETFL = 8, 9, 10, 15, 3
FIOSETOWN, SIOCSPGRP, FIONREAD = 0x8901, 0x8902, 0x541B
SIGNAL_REFUSED = ("tkill", "pidfd_send_signal", "rt_sigqueueinfo", "rt_tgsigqueueinfo")


# A classic BPF evaluator for the opcodes a seccomp program may use here.

_LD_W_ABS = 0x20
_ALU_AND_K = 0x54
_JEQ_K = 0x15
_JGE_K = 0x35
_JSET_K = 0x45
_RET_K = 0x06


def run_bpf(program: bytes, data: bytes) -> int:
    """Run the program over one seccomp_data record and return its verdict."""
    assert len(program) % 8 == 0
    count = len(program) // 8
    instructions = [struct.unpack_from("=HBBI", program, 8 * i) for i in range(count)]
    accumulator = 0
    pc = 0
    steps = 0
    while True:
        assert 0 <= pc < count, f"jump out of the program at {pc}"
        steps += 1
        assert steps <= count, "a classic BPF program only jumps forward"
        code, jt, jf, k = instructions[pc]
        pc += 1
        if code == _LD_W_ABS:
            assert k % 4 == 0 and k + 4 <= len(data)
            accumulator = struct.unpack_from("=I", data, k)[0]
        elif code == _ALU_AND_K:
            accumulator &= k
        elif code == _JEQ_K:
            pc += jt if accumulator == k else jf
        elif code == _JGE_K:
            pc += jt if accumulator >= k else jf
        elif code == _JSET_K:
            pc += jt if accumulator & k else jf
        elif code == _RET_K:
            return k
        else:
            raise AssertionError(f"unexpected opcode {code:#x} at {pc - 1}")


def seccomp_data(nr: int, arch: int = AUDIT_ARCH_X86_64, *args: int) -> bytes:
    """Pack struct seccomp_data: nr, arch, instruction pointer, six arguments."""
    padded = [a & 0xFFFFFFFFFFFFFFFF for a in args] + [0] * (6 - len(args))
    return struct.pack("=IIQ6Q", nr & 0xFFFFFFFF, arch, 0, *padded)


X86 = SYSCALL_TABLES[AUDIT_ARCH_X86_64]
ARM = SYSCALL_TABLES[AUDIT_ARCH_AARCH64]
SCOPED = build_seccomp_program(X86, SignalScope(pid=PID, pgid=PGID), PID)
UNSCOPED = build_seccomp_program(X86, None, PID)
ARM_SCOPED = build_seccomp_program(ARM, SignalScope(pid=PID, pgid=PGID), PID)


def verdict(name: str, *args: int, program: bytes = SCOPED) -> int:
    return run_bpf(program, seccomp_data(X86.numbers[name], AUDIT_ARCH_X86_64, *args))


class TestSyscallTables:
    def test_x86_64_numbers_match_the_kernel_table(self) -> None:
        assert dict(X86.numbers) == X86_64_NUMBERS
        assert X86.machine == "x86_64"
        assert X86.audit_arch == 0xC000003E
        assert X86.x32_bit is True
        assert X86.verified is True

    def test_aarch64_numbers_match_the_kernel_table(self) -> None:
        assert dict(ARM.numbers) == AARCH64_NUMBERS
        assert ARM.machine == "aarch64"
        assert ARM.audit_arch == 0xC00000B7
        assert ARM.x32_bit is False

    def test_aarch64_ships_unverified(self) -> None:
        assert ARM.verified is False

    def test_tables_are_keyed_by_their_own_audit_arch(self) -> None:
        assert set(SYSCALL_TABLES) == {AUDIT_ARCH_X86_64, AUDIT_ARCH_AARCH64}
        for arch, table in SYSCALL_TABLES.items():
            assert table.audit_arch == arch

    def test_one_number_names_different_calls_on_each_arch(self) -> None:
        assert X86.numbers["rt_sigqueueinfo"] == 129
        assert ARM.numbers["kill"] == 129
        x86_by_number = {n: name for name, n in X86.numbers.items()}
        arm_by_number = {n: name for name, n in ARM.numbers.items()}
        assert x86_by_number[129] != arm_by_number[129]

    def test_tables_are_read_only(self) -> None:
        with pytest.raises(TypeError):
            X86.numbers["socket"] = 1  # type: ignore[index]
        with pytest.raises(dataclasses.FrozenInstanceError):
            X86.verified = False  # type: ignore[misc]


class TestSeccompProgram:
    @pytest.mark.parametrize("program", [SCOPED, UNSCOPED, ARM_SCOPED])
    def test_program_fits_the_kernel_limit(self, program: bytes) -> None:
        assert len(program) % 8 == 0
        assert 0 < len(program) // 8 <= BPF_MAXINSNS

    @pytest.mark.parametrize(
        "arch", [AUDIT_ARCH_AARCH64, AUDIT_ARCH_I386, AUDIT_ARCH_ARM, 0]
    )
    def test_foreign_arch_kills(self, arch: int) -> None:
        assert run_bpf(SCOPED, seccomp_data(0, arch)) == KILL_PROCESS
        assert run_bpf(SCOPED, seccomp_data(41, arch, AF_INET)) == KILL_PROCESS

    @pytest.mark.parametrize("nr", [X32_BIT, X32_BIT | 41, X32_BIT | 521, 0xFFFFFFFF])
    def test_x32_numbers_kill(self, nr: int) -> None:
        assert run_bpf(SCOPED, seccomp_data(nr)) == KILL_PROCESS

    @pytest.mark.parametrize(
        "family", [AF_UNIX, AF_INET, AF_INET6, AF_NETLINK, AF_PACKET]
    )
    def test_socket_of_every_family_is_refused(self, family: int) -> None:
        assert verdict("socket", family, SOCK_STREAM, 0) == EPERM

    @pytest.mark.parametrize(
        "socket_type",
        [
            SOCK_STREAM,
            SOCK_STREAM | SOCK_CLOEXEC,
            SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC,
        ],
    )
    def test_unix_stream_socketpair_is_allowed(self, socket_type: int) -> None:
        assert verdict("socketpair", AF_UNIX, socket_type, 0) == ALLOW

    @pytest.mark.parametrize(
        ("family", "socket_type"),
        [
            (AF_UNIX, SOCK_DGRAM),
            (AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC),
            (AF_UNIX, SOCK_SEQPACKET),
            (AF_INET, SOCK_STREAM),
            (AF_INET6, SOCK_STREAM | SOCK_CLOEXEC),
        ],
    )
    def test_other_socketpairs_are_refused(self, family: int, socket_type: int) -> None:
        assert verdict("socketpair", family, socket_type, 0) == EPERM

    @pytest.mark.parametrize("name", REFUSED_BY_NAME)
    def test_named_call_is_refused(self, name: str) -> None:
        assert verdict(name, 0, 0, 0) == EPERM
        assert verdict(name, 0, 0, 0, program=UNSCOPED) == EPERM

    def test_clone3_reports_enosys(self) -> None:
        assert verdict("clone3", 0, 88) == ENOSYS

    def test_plain_fork_and_thread_clone_are_allowed(self) -> None:
        assert verdict("clone", SIGCHLD) == ALLOW
        assert verdict("clone", CLONE_THREAD_FLAGS) == ALLOW

    @pytest.mark.parametrize("flag", sorted(CLONE_NEW_FLAGS.values()))
    def test_clone_with_a_namespace_flag_is_refused(self, flag: int) -> None:
        assert verdict("clone", flag | SIGCHLD) == EPERM

    def test_personality_query_only(self) -> None:
        assert verdict("personality", 0xFFFFFFFF) == ALLOW
        assert verdict("personality", 0x0040000) == EPERM
        assert verdict("personality", 0) == EPERM

    def test_kill_of_self_group_and_zero_is_allowed(self) -> None:
        assert verdict("kill", PID, 9) == ALLOW
        assert verdict("kill", 0, 9) == ALLOW
        assert verdict("kill", -PGID, 9) == ALLOW

    def test_killpg_with_a_zero_high_word_is_allowed(self) -> None:
        assert verdict("kill", (-PGID) & 0xFFFFFFFF, 9) == ALLOW

    def test_kill_compares_the_low_word_only(self) -> None:
        assert verdict("kill", PID | (0xDEAD << 32), 9) == ALLOW
        assert verdict("kill", PARENT_PID | (PID << 32), 9) == EPERM

    @pytest.mark.parametrize("target", [PARENT_PID, -1, 1, -PARENT_PID, PID + 1])
    def test_kill_of_anyone_else_is_refused(self, target: int) -> None:
        assert verdict("kill", target, 0) == EPERM

    def test_tgkill_only_for_own_thread_group(self) -> None:
        assert verdict("tgkill", PID, PID + 3, 9) == ALLOW
        assert verdict("tgkill", PARENT_PID, PARENT_PID, 9) == EPERM

    @pytest.mark.parametrize("name", SIGNAL_REFUSED)
    def test_other_signal_calls_are_refused(self, name: str) -> None:
        assert verdict(name, PID, 9) == EPERM

    def test_signals_are_unscoped_without_a_scope(self) -> None:
        assert verdict("kill", PARENT_PID, 0, program=UNSCOPED) == ALLOW
        assert verdict("tkill", PARENT_PID, 9, program=UNSCOPED) == ALLOW
        assert verdict("tgkill", PARENT_PID, PARENT_PID, 9, program=UNSCOPED) == ALLOW

    @pytest.mark.parametrize("program", [SCOPED, UNSCOPED])
    def test_clone_parent_is_refused(self, program: bytes) -> None:
        assert verdict("clone", CLONE_PARENT | SIGCHLD, program=program) == EPERM

    @pytest.mark.parametrize("program", [SCOPED, UNSCOPED])
    @pytest.mark.parametrize("name", OWN_PID_CALLS)
    def test_process_calls_reach_only_zero_or_the_child(
        self, name: str, program: bytes
    ) -> None:
        assert verdict(name, 0, 7, program=program) == ALLOW
        assert verdict(name, PID, 7, program=program) == ALLOW
        assert verdict(name, PARENT_PID, 7, program=program) == EPERM
        assert verdict(name, 1, 7, program=program) == EPERM

    @pytest.mark.parametrize(
        ("name", "single"), [("setpriority", 0), ("ioprio_set", 1)]
    )
    def test_priority_calls_reach_only_the_child_process(
        self, name: str, single: int
    ) -> None:
        for program in (SCOPED, UNSCOPED):
            assert verdict(name, single, 0, 5, program=program) == ALLOW
            assert verdict(name, single, PID, 5, program=program) == ALLOW
            assert verdict(name, single, PARENT_PID, 5, program=program) == EPERM
            assert verdict(name, single + 1, 0, 5, program=program) == EPERM
            assert verdict(name, single + 2, 0, 5, program=program) == EPERM

    @pytest.mark.parametrize("program", [SCOPED, UNSCOPED])
    def test_fcntl_signal_ownership_is_refused(self, program: bytes) -> None:
        for command in (F_SETOWN, F_SETSIG, F_SETOWN_EX):
            assert verdict("fcntl", 3, command, PID, program=program) == EPERM
        for command in (F_GETFL, F_GETOWN):
            assert verdict("fcntl", 3, command, 0, program=program) == ALLOW

    @pytest.mark.parametrize("program", [SCOPED, UNSCOPED])
    def test_ioctl_signal_ownership_is_refused(self, program: bytes) -> None:
        for command in (FIOSETOWN, SIOCSPGRP):
            assert verdict("ioctl", 3, command, 0, program=program) == EPERM
        assert verdict("ioctl", 3, FIONREAD, 0, program=program) == ALLOW

    def test_aarch64_program_scopes_process_calls_too(self) -> None:
        def arm(name: str, *args: int) -> int:
            return run_bpf(
                ARM_SCOPED, seccomp_data(ARM.numbers[name], AUDIT_ARCH_AARCH64, *args)
            )

        assert arm("prlimit64", PARENT_PID, 7) == EPERM
        assert arm("prlimit64", 0, 7) == ALLOW
        assert arm("shmget", 0, 4096, 0) == EPERM
        assert arm("clone", CLONE_PARENT | SIGCHLD) == EPERM

    @pytest.mark.parametrize(
        "name",
        ["prctl", "seccomp", "landlock_create_ruleset", "landlock_restrict_self"],
    )
    def test_confinement_calls_themselves_pass(self, name: str) -> None:
        assert verdict(name, 0) == ALLOW

    @pytest.mark.parametrize("nr", [0, 1, 3, 9, 39, 59, 231, 257, 318])
    def test_ordinary_calls_pass(self, nr: int) -> None:
        assert run_bpf(SCOPED, seccomp_data(nr)) == ALLOW

    def test_aarch64_program_checks_its_own_arch_and_numbers(self) -> None:
        def arm(name: str, *args: int) -> int:
            return run_bpf(
                ARM_SCOPED, seccomp_data(ARM.numbers[name], AUDIT_ARCH_AARCH64, *args)
            )

        assert run_bpf(ARM_SCOPED, seccomp_data(41, AUDIT_ARCH_X86_64)) == KILL_PROCESS
        assert arm("socket", AF_INET) == EPERM
        assert arm("socketpair", AF_UNIX, SOCK_STREAM) == ALLOW
        assert arm("kill", PID, 9) == ALLOW
        assert arm("kill", PARENT_PID, 9) == EPERM
        assert arm("rt_sigqueueinfo", PID) == EPERM
        assert arm("clone3") == ENOSYS
        for name in REFUSED_BY_NAME:
            assert arm(name) == EPERM, name

    def test_aarch64_has_no_x32_rule(self) -> None:
        assert run_bpf(ARM_SCOPED, seccomp_data(X32_BIT, AUDIT_ARCH_AARCH64)) == ALLOW

    def test_signal_scope_is_needed_below_landlock_signal_scoping(self) -> None:
        assert confinement.signal_scope_needed(4) is True
        assert confinement.signal_scope_needed(5) is True
        assert confinement.signal_scope_needed(6) is False
        assert confinement.signal_scope_needed(9) is False


class TestLandlockTables:
    def test_mask_table_covers_every_known_abi(self) -> None:
        assert sorted(LANDLOCK_MASKS) == list(range(1, 10))

    def test_filesystem_rights_fall_through_per_abi(self) -> None:
        base = (1 << 13) - 1
        expected = {
            1: base,
            2: base | 1 << 13,
            3: base | 1 << 13 | 1 << 14,
            4: base | 1 << 13 | 1 << 14,
            5: base | 1 << 13 | 1 << 14 | 1 << 15,
            6: base | 1 << 13 | 1 << 14 | 1 << 15,
            7: base | 1 << 13 | 1 << 14 | 1 << 15,
            8: base | 1 << 13 | 1 << 14 | 1 << 15,
            9: base | 1 << 13 | 1 << 14 | 1 << 15 | 1 << 16,
        }
        assert {abi: masks.fs for abi, masks in LANDLOCK_MASKS.items()} == expected

    def test_network_rights_start_at_abi_4(self) -> None:
        for abi, masks in LANDLOCK_MASKS.items():
            assert masks.net == (0b11 if abi >= 4 else 0), abi

    def test_signal_scoping_starts_at_abi_6(self) -> None:
        for abi, masks in LANDLOCK_MASKS.items():
            assert masks.scoped == (0b10 if abi >= 6 else 0), abi

    def test_ruleset_attr_size_per_abi(self) -> None:
        sizes = {abi: masks.attr_size for abi, masks in LANDLOCK_MASKS.items()}
        assert sizes == {1: 8, 2: 8, 3: 8, 4: 16, 5: 16, 6: 24, 7: 24, 8: 24, 9: 24}

    def test_unknown_abis(self) -> None:
        assert landlock_masks(0) is None
        assert landlock_masks(-38) is None
        assert landlock_masks(12) == LANDLOCK_MASKS[9]

    def test_struct_layouts(self) -> None:
        assert ctypes.sizeof(LandlockRulesetAttr) == 24
        assert LandlockRulesetAttr.handled_access_net.offset == 8
        assert LandlockRulesetAttr.scoped.offset == 16
        assert ctypes.sizeof(LandlockPathBeneathAttr) == 12
        assert LandlockPathBeneathAttr.parent_fd.offset == 8


def _layout(prefix: str, **overrides: object) -> InterpreterLayout:
    values: dict[str, object] = {
        "stdlib": f"{prefix}/lib/python3.12",
        "platstdlib": f"{prefix}/lib/python3.12",
        "purelib": f"{prefix}/lib/python3.12/site-packages",
        "platlib": f"{prefix}/lib/python3.12/site-packages",
        "libdir": f"{prefix}/lib/python3.12/config-3.12-x86_64-linux-gnu",
        "multiarch": "x86_64-linux-gnu",
        "executable": f"{prefix}/bin/python3.12",
        "prefix": prefix,
        "base_prefix": prefix,
        "sys_path": (),
    }
    values.update(overrides)
    return InterpreterLayout(**values)  # type: ignore[arg-type]


def _inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _assert_never_exposes_config(rules: RuleSet) -> None:
    config = str(CONFIG_DIR)
    for root in (*rules.read_dirs, *rules.write_dirs):
        assert not _inside(config, root), root
        assert not _inside(root, config), root
    for path in (*rules.read_files, *rules.write_files, *rules.list_dirs):
        assert not _inside(path, config), path


def _all_paths(rules: RuleSet) -> list[str]:
    return [
        *rules.read_dirs,
        *rules.list_dirs,
        *rules.write_dirs,
        *rules.read_files,
        *rules.write_files,
    ]


class TestRuleSet:
    def test_synthetic_prefix_yields_its_own_roots(self, tmp_path: Path) -> None:
        prefix = "/opt/hostedtoolcache/Python/3.12.3/x64"
        rules = build_rule_set(str(tmp_path), _layout(prefix))
        assert isinstance(rules, RuleSet)
        assert f"{prefix}/lib/python3.12" in rules.read_dirs
        assert (
            f"{prefix}/lib/python3.12/config-3.12-x86_64-linux-gnu" in rules.read_dirs
        )
        assert f"{prefix}/bin/python3.12" in rules.read_files
        assert rules.write_dirs == (str(tmp_path.resolve()),)
        assert rules.write_files == ("/dev/null",)
        for path in _all_paths(rules):
            assert path not in ("/", "/usr", prefix, "/proc"), path
            assert not _inside(path, "/proc")
            assert not _inside(path, "/dev/shm")
        _assert_never_exposes_config(rules)

    def test_fairlib_gets_its_sub_packages_and_top_level_files_only(
        self, tmp_path: Path
    ) -> None:
        rules = build_rule_set(str(tmp_path), _layout("/opt/py"))
        assert isinstance(rules, RuleSet)
        assert str(FAIRLIB_ROOT) in rules.list_dirs
        assert str(FAIRLIB_ROOT) not in rules.read_dirs
        for name in ("core", "modules", "utils"):
            assert str(FAIRLIB_ROOT / name) in rules.read_dirs
        assert str(FAIRLIB_ROOT / "__init__.py") in rules.read_files
        _assert_never_exposes_config(rules)

    @pytest.mark.parametrize("bad", ["/", "/usr", "/usr/"])
    def test_whole_system_roots_are_refused(self, tmp_path: Path, bad: str) -> None:
        refusal = build_rule_set(str(tmp_path), _layout("/opt/py", stdlib=bad))
        assert isinstance(refusal, str)
        assert (bad.rstrip("/") or "/") in refusal

    def test_base_prefix_as_a_root_is_refused(self, tmp_path: Path) -> None:
        refusal = build_rule_set(
            str(tmp_path),
            _layout("/opt/py", libdir="/opt/base", base_prefix="/opt/base"),
        )
        assert isinstance(refusal, str)
        assert "/opt/base" in refusal

    def test_proc_and_dev_shm_are_refused(self, tmp_path: Path) -> None:
        for bad in ("/proc", "/proc/self", "/dev/shm", "/dev"):
            refusal = build_rule_set(
                str(tmp_path), _layout("/opt/py"), read_dirs=(bad,)
            )
            assert isinstance(refusal, str), bad

    def test_config_dir_is_refused_as_an_extra_root(self, tmp_path: Path) -> None:
        for bad in (
            str(CONFIG_DIR),
            str(FAIRLIB_ROOT),
            str(CONFIG_DIR / "settings.yml"),
        ):
            refusal = build_rule_set(
                str(tmp_path), _layout("/opt/py"), read_dirs=(bad,)
            )
            assert isinstance(refusal, str), bad
        refusal = build_rule_set(
            str(tmp_path),
            _layout("/opt/py"),
            read_files=(str(CONFIG_DIR / "settings.yml"),),
        )
        assert isinstance(refusal, str)

    def test_sys_path_roots_outside_the_library_roots_are_list_only(
        self, tmp_path: Path
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / ".env").write_text("KEY=1")
        work = tmp_path / "work"
        work.mkdir()
        layout = _layout(
            "/opt/py", sys_path=("", str(project), "/opt/py/lib/python3.12")
        )
        rules = build_rule_set(str(work), layout)
        assert isinstance(rules, RuleSet)
        assert str(project) in rules.list_dirs
        assert str(project) not in rules.read_dirs
        assert "/opt/py/lib/python3.12" not in rules.list_dirs

    def test_a_library_root_that_holds_fairlib_is_split_around_it(
        self, tmp_path: Path
    ) -> None:
        site = tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
        package = site / "fairlib"
        for sub in ("core", "modules", "utils", "config", "__pycache__"):
            (package / sub).mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "config" / "settings.yml").write_text("api_keys: {}")
        (site / "numpy").mkdir()
        (site / "six.py").write_text("")
        work = tmp_path / "work"
        work.mkdir()
        lib = str(site.parent)
        layout = _layout(
            "/opt/py", platstdlib=lib, purelib=str(site), platlib=str(site), libdir=""
        )
        rules = build_rule_set(str(work), layout, fairlib_root=str(package))
        assert isinstance(rules, RuleSet)
        assert str(site) in rules.list_dirs and str(site) not in rules.read_dirs
        assert lib in rules.list_dirs and lib not in rules.read_dirs
        assert str(site / "numpy") in rules.read_dirs
        assert str(site / "six.py") in rules.read_files
        assert str(package / "core") in rules.read_dirs
        config = str(package / "config")
        for root in (*rules.read_dirs, *rules.write_dirs):
            assert not _inside(config, root) and not _inside(root, config), root
        for path in rules.read_files:
            assert not _inside(path, config), path

    def test_a_symlink_into_the_config_dir_is_refused(self, tmp_path: Path) -> None:
        site = tmp_path / "site-packages"
        package = site / "fairlib"
        (package / "config").mkdir(parents=True)
        (package / "core").mkdir()
        (site / "sneaky").symlink_to(package / "config")
        work = tmp_path / "work"
        work.mkdir()
        layout = _layout("/opt/py", purelib=str(site), platlib=str(site), libdir="")
        refusal = build_rule_set(str(work), layout, fairlib_root=str(package))
        assert isinstance(refusal, str)

    def test_the_running_interpreter_layout(self, tmp_path: Path) -> None:
        layout = InterpreterLayout.current()
        rules = build_rule_set(str(tmp_path), layout)
        assert isinstance(rules, RuleSet)
        assert os.path.realpath(layout.stdlib) in rules.read_dirs
        assert os.path.realpath(sys.executable) in rules.read_files
        assert os.path.realpath(sys.base_prefix) not in _all_paths(rules)
        _assert_never_exposes_config(rules)

    def test_a_virtual_environment_grants_its_config_file_only(
        self, tmp_path: Path
    ) -> None:
        venv = tmp_path / "venv"
        venv.mkdir()
        (venv / "pyvenv.cfg").write_text("home = /opt/base/bin\n", encoding="ascii")
        (venv / ".env").write_text("KEY=x\n", encoding="ascii")
        work = tmp_path / "work"
        work.mkdir()
        layout = _layout(str(venv), base_prefix="/opt/base")
        rules = build_rule_set(str(work), layout)
        assert isinstance(rules, RuleSet)
        assert str(venv / "pyvenv.cfg") in rules.read_files
        assert str(venv) not in (*rules.read_dirs, *rules.list_dirs)
        assert str(venv / ".env") not in rules.read_files

    def test_no_config_file_is_granted_outside_a_virtual_environment(
        self, tmp_path: Path
    ) -> None:
        prefix = tmp_path / "py"
        prefix.mkdir()
        (prefix / "pyvenv.cfg").write_text("home = /x\n", encoding="ascii")
        work = tmp_path / "work"
        work.mkdir()
        rules = build_rule_set(str(work), _layout(str(prefix)))
        assert isinstance(rules, RuleSet)
        assert str(prefix / "pyvenv.cfg") not in rules.read_files

    def test_rule_set_is_frozen_and_sorted(self, tmp_path: Path) -> None:
        rules = build_rule_set(str(tmp_path), _layout("/opt/py"))
        assert isinstance(rules, RuleSet)
        with pytest.raises(dataclasses.FrozenInstanceError):
            rules.read_dirs = ()  # type: ignore[misc]
        for group in (rules.read_dirs, rules.list_dirs, rules.read_files):
            assert list(group) == sorted(set(group))


class TestSupport:
    def test_verified_host_shape(self) -> None:
        support = assess_support("x86_64", 4, True)
        assert support == ConfinementSupport("x86_64", 4, True, "")
        assert support.verified is True

    def test_higher_abi_is_accepted(self) -> None:
        assert assess_support("x86_64", 9, True).verified is True

    @pytest.mark.parametrize(
        ("machine", "abi", "seccomp", "named"),
        [
            ("aarch64", 4, True, "aarch64"),
            ("riscv64", 4, True, "riscv64"),
            ("x86_64", 3, True, "3"),
            ("x86_64", 0, True, "Landlock"),
            ("x86_64", 4, False, "seccomp"),
        ],
    )
    def test_refusals_name_the_missing_piece(
        self, machine: str, abi: int, seccomp: bool, named: str
    ) -> None:
        support = assess_support(machine, abi, seccomp)
        assert support.verified is False
        assert named in support.reason

    def test_minimum_abi_constant(self) -> None:
        assert confinement._MIN_LANDLOCK_ABI == 4

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="Linux kernel probe"
    )
    def test_probe_on_this_host(self) -> None:
        support = probe_support()
        machine = os.uname().machine
        assert support.arch == machine
        lsm = Path("/sys/kernel/security/lsm")
        landlock_on = lsm.exists() and "landlock" in lsm.read_text().split(",")
        if machine == "x86_64" and landlock_on and support.landlock_abi >= 4:
            assert support.verified is True, support.reason
            assert support.seccomp is True
        else:
            assert support.verified is False
            assert support.reason


class TestModuleIsInert:
    def test_imports_only_the_standard_library(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, "no relative import"
                assert node.module is not None
                imported.append(node.module)
        assert imported
        for name in imported:
            top = name.split(".")[0]
            assert top != "fairlib", name
            assert top in sys.stdlib_module_names or top == "__future__", name

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="reads /proc/self/status"
    )
    def test_loading_by_path_changes_no_process_state(self, tmp_path: Path) -> None:
        script = f"""
import importlib.util, json, resource, sys

def state():
    fields = {{}}
    with open("/proc/self/status") as status:
        for line in status:
            key, _, value = line.partition(":")
            if key in ("NoNewPrivs", "Seccomp", "Seccomp_filters"):
                fields[key] = value.strip()
    limits = {{name: resource.getrlimit(getattr(resource, name))
              for name in ("RLIMIT_AS", "RLIMIT_CORE", "RLIMIT_FSIZE", "RLIMIT_NOFILE")}}
    return {{"status": fields, "limits": limits}}

before = state()
spec = importlib.util.spec_from_file_location("confinement", {str(MODULE_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
support = module.probe_support()
table = module.table_for_machine(support.arch)
if table is not None:
    module.build_seccomp_program(table, module.SignalScope(pid=1, pgid=1), 1)
module.build_rule_set({str(tmp_path)!r}, module.InterpreterLayout.current())
after = state()
print(json.dumps({{
    "before": before,
    "after": after,
    "fairlib": sorted(n for n in sys.modules if n.split(".")[0] == "fairlib"),
}}))
"""
        completed = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        report = json.loads(completed.stdout)
        assert report["fairlib"] == []
        assert report["before"] == report["after"]
        assert report["after"]["status"]["NoNewPrivs"] == "0"
        assert report["after"]["status"]["Seccomp"] == "0"


class TestWriteFileRules:
    def test_a_write_file_is_a_single_file_rule_beside_the_null_device(
        self, tmp_path: Path
    ) -> None:
        granted = tmp_path / "granted.txt"
        granted.write_text("x")
        rules = build_rule_set(
            str(tmp_path / "work"), _layout("/opt/py"), write_files=(str(granted),)
        )
        assert isinstance(rules, RuleSet)
        assert rules.write_files == ("/dev/null", str(granted.resolve()))
        assert str(granted.resolve()) not in rules.write_dirs

    def test_a_write_file_inside_the_config_directory_is_refused(
        self, tmp_path: Path
    ) -> None:
        refusal = build_rule_set(
            str(tmp_path),
            _layout("/opt/py"),
            write_files=(str(CONFIG_DIR / "settings.yml"),),
        )
        assert isinstance(refusal, str)
        assert str(CONFIG_DIR) in refusal


class TestADanglingEntryBesideThePackage:
    def test_an_entry_that_resolves_to_nothing_gets_no_rule(
        self, tmp_path: Path
    ) -> None:
        site = tmp_path / "site-packages"
        package = site / "fairlib"
        (package / "core").mkdir(parents=True)
        (package / "config").mkdir()
        (site / "numpy").mkdir()
        (site / "gone").symlink_to(tmp_path / "removed-long-ago")
        work = tmp_path / "work"
        work.mkdir()
        layout = _layout("/opt/py", purelib=str(site), platlib=str(site), libdir="")
        rules = build_rule_set(str(work), layout, fairlib_root=str(package))
        assert isinstance(rules, RuleSet)
        assert str(site / "numpy") in rules.read_dirs
        missing = str(tmp_path / "removed-long-ago")
        assert missing not in _all_paths(rules)
        assert str(site / "gone") not in _all_paths(rules)


class TestTheFactsDecideVerified:
    @pytest.mark.parametrize(
        ("machine", "abi", "seccomp"),
        [
            ("aarch64", 6, True),
            ("riscv64", 6, True),
            ("x86_64", 3, True),
            ("x86_64", 0, True),
            ("x86_64", 6, False),
        ],
    )
    def test_an_empty_reason_does_not_make_facts_that_fall_short_verified(
        self, machine: str, abi: int, seccomp: bool
    ) -> None:
        assert ConfinementSupport(machine, abi, seccomp, "").verified is False

    def test_a_reason_refuses_even_facts_that_qualify(self) -> None:
        assert ConfinementSupport("x86_64", 6, True, "no").verified is False

    def test_facts_that_qualify_with_no_reason_are_verified(self) -> None:
        assert ConfinementSupport("x86_64", 4, True, "").verified is True


def _fake_syscalls(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, tuple[int, int]]
) -> list[str]:
    """Answer every raw call by name from answers; no call reaches the kernel."""
    table = confinement.table_for_machine("x86_64")
    assert table is not None
    names = {number: name for name, number in table.numbers.items()}
    made: list[str] = []

    def fake(number: int, *arguments: object) -> tuple[int, int]:
        name = names[number]
        made.append(name)
        return answers.get(name, (0, 0))

    monkeypatch.setattr(confinement, "_syscall", fake)
    return made


def _one_rule(tmp_path: Path) -> RuleSet:
    return RuleSet(
        read_dirs=(str(tmp_path),),
        list_dirs=(),
        write_dirs=(),
        read_files=(),
        write_files=(),
    )


class TestLandlockApplyFailures:
    """Each failing step returns its reason; nothing is restricted in this process."""

    def _table(self) -> confinement.SyscallTable:
        table = confinement.table_for_machine("x86_64")
        assert table is not None
        return table

    def test_no_landlock_abi_is_a_refusal(self, tmp_path: Path) -> None:
        failure = confinement.apply_landlock(self._table(), _one_rule(tmp_path), 0)
        assert failure == "Landlock is not available in this kernel."

    def test_a_ruleset_that_cannot_be_created_names_its_errno(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        made = _fake_syscalls(
            monkeypatch, {"landlock_create_ruleset": (-1, errno.ENOMEM)}
        )
        failure = confinement.apply_landlock(self._table(), _one_rule(tmp_path), 4)
        assert failure is not None
        assert failure.startswith("Creating the Landlock ruleset failed")
        assert os.strerror(errno.ENOMEM) in failure
        assert "landlock_restrict_self" not in made

    def test_a_rule_that_cannot_be_added_stops_before_the_restriction(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ruleset = os.open(os.devnull, os.O_RDONLY)
        made = _fake_syscalls(
            monkeypatch,
            {
                "landlock_create_ruleset": (ruleset, 0),
                "landlock_add_rule": (-1, errno.EINVAL),
            },
        )
        failure = confinement.apply_landlock(self._table(), _one_rule(tmp_path), 4)
        assert failure is not None
        assert f"Adding the Landlock rule for {tmp_path} failed" in failure
        assert "landlock_restrict_self" not in made
        with pytest.raises(OSError):
            os.fstat(ruleset)

    def test_a_restriction_that_does_not_take_names_its_errno(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ruleset = os.open(os.devnull, os.O_RDONLY)
        _fake_syscalls(
            monkeypatch,
            {
                "landlock_create_ruleset": (ruleset, 0),
                "landlock_restrict_self": (-1, errno.EPERM),
            },
        )
        failure = confinement.apply_landlock(self._table(), _one_rule(tmp_path), 4)
        assert failure is not None
        assert failure.startswith("Restricting to the Landlock ruleset failed")

    def test_a_rule_path_that_does_not_exist_is_named(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ruleset = os.open(os.devnull, os.O_RDONLY)
        made = _fake_syscalls(monkeypatch, {"landlock_create_ruleset": (ruleset, 0)})
        rules = _one_rule(tmp_path / "absent")
        failure = confinement.apply_landlock(self._table(), rules, 4)
        assert failure is not None
        assert "Opening" in failure and "absent" in failure
        assert "landlock_restrict_self" not in made

    def test_a_directory_rule_on_a_file_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ruleset = os.open(os.devnull, os.O_RDONLY)
        made = _fake_syscalls(monkeypatch, {"landlock_create_ruleset": (ruleset, 0)})
        plain = tmp_path / "plain.txt"
        plain.write_text("x")
        failure = confinement.apply_landlock(self._table(), _one_rule(plain), 4)
        assert failure == f"The Landlock rule for {plain} expects a directory."
        assert "landlock_add_rule" not in made


class TestTheProbeNamesItsCause:
    def test_a_landlock_read_that_fails_otherwise_names_the_errno(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(os, "uname", lambda: _Uname("x86_64"))
        monkeypatch.setattr(sys, "platform", "linux")
        _fake_syscalls(monkeypatch, {"landlock_create_ruleset": (-1, errno.EFAULT)})
        monkeypatch.setattr(confinement, "seccomp_filter_available", lambda t: True)
        support = probe_support()
        assert support.verified is False
        assert "Reading the Landlock ABI failed" in support.reason
        assert os.strerror(errno.EFAULT) in support.reason

    @pytest.mark.parametrize("code", [errno.ENOSYS, errno.EOPNOTSUPP])
    def test_a_kernel_without_landlock_says_so(
        self, monkeypatch: pytest.MonkeyPatch, code: int
    ) -> None:
        monkeypatch.setattr(os, "uname", lambda: _Uname("x86_64"))
        monkeypatch.setattr(sys, "platform", "linux")
        _fake_syscalls(monkeypatch, {"landlock_create_ruleset": (-1, code)})
        monkeypatch.setattr(confinement, "seccomp_filter_available", lambda t: True)
        assert probe_support().reason == "Landlock is not available in this kernel."

    def test_a_c_library_that_cannot_be_reached_is_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(os, "uname", lambda: _Uname("x86_64"))
        monkeypatch.setattr(sys, "platform", "linux")

        def unreachable(number: int, *arguments: object) -> tuple[int, int]:
            raise OSError("no libc")

        monkeypatch.setattr(confinement, "_syscall", unreachable)
        support = probe_support()
        assert support.verified is False
        assert "C library" in support.reason and "OSError" in support.reason


class _Uname:
    def __init__(self, machine: str) -> None:
        self.machine = machine


class TestTheSharedPrctl:
    def test_off_linux_it_answers_enosys_without_a_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        assert confinement.prctl(21) == (-1, errno.ENOSYS)

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux prctl")
    def test_it_reads_this_process_state_and_changes_nothing(self) -> None:
        get_no_new_privs = 39
        result, code = confinement.prctl(get_no_new_privs)
        assert code == 0
        assert result == 0

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux prctl")
    def test_an_unknown_option_returns_its_errno(self) -> None:
        result, code = confinement.prctl(0x7FFF_FFFF)
        assert result == -1
        assert code == errno.EINVAL

    def test_the_child_modules_load_no_c_library_of_their_own(self) -> None:
        security = MODULE_PATH.parent
        for name in ("code_run.py", "sandbox_worker.py"):
            source = (security / name).read_text(encoding="utf-8")
            assert "CDLL" not in source, name

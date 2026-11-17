# tests/modules/security/test_confinement.py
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
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from fairlib.core import sandbox_worker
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
    build_seccomp_program,
    landlock_masks,
    probe_support,
)
from tests.modules.conftest import host_loader
from tests.test_no_inprocess_exec import _imported_roots

_REFUSE = sandbox_worker.rule_refusal
build_rule_set = partial(
    confinement.build_rule_set, walk=sandbox_worker.link_walk, refuse=_REFUSE
)
library_paths = partial(confinement.library_paths, refuse=_REFUSE)
library_roots = partial(confinement.library_roots, refuse=_REFUSE)
loader_directories = partial(confinement.loader_directories, refuse=_REFUSE)
interpreter_loader_refusal = partial(
    confinement.interpreter_loader_refusal, refuse=_REFUSE
)


def _read_root_refusal(path: str, layout: InterpreterLayout) -> Any:
    """The answer the loader's directory gets: the worker's check of a read root."""
    return _REFUSE(
        os.path.realpath(path),
        directory=True,
        writes=False,
        base_prefix=os.path.realpath(layout.base_prefix),
        package=confinement.FAIRLIB_ROOT,
    )


def _no_read_root_may_be(path: str, **facts: Any) -> str:
    return f"The read root {path} is never granted."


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
# Every x86_64 call Linux 6.8 defines (arch/x86/entry/syscalls/syscall_64.tbl,
# the common and 64-bit rows), as name=number.
_KERNEL_X86_64_ROWS = """
read=0 write=1 open=2 close=3 stat=4 fstat=5 lstat=6 poll=7 lseek=8 mmap=9
mprotect=10 munmap=11 brk=12 rt_sigaction=13 rt_sigprocmask=14 rt_sigreturn=15
ioctl=16 pread64=17 pwrite64=18 readv=19 writev=20 access=21 pipe=22 select=23
sched_yield=24 mremap=25 msync=26 mincore=27 madvise=28 shmget=29 shmat=30 shmctl=31
dup=32 dup2=33 pause=34 nanosleep=35 getitimer=36 alarm=37 setitimer=38 getpid=39
sendfile=40 socket=41 connect=42 accept=43 sendto=44 recvfrom=45 sendmsg=46
recvmsg=47 shutdown=48 bind=49 listen=50 getsockname=51 getpeername=52 socketpair=53
setsockopt=54 getsockopt=55 clone=56 fork=57 vfork=58 execve=59 exit=60 wait4=61
kill=62 uname=63 semget=64 semop=65 semctl=66 shmdt=67 msgget=68 msgsnd=69 msgrcv=70
msgctl=71 fcntl=72 flock=73 fsync=74 fdatasync=75 truncate=76 ftruncate=77
getdents=78 getcwd=79 chdir=80 fchdir=81 rename=82 mkdir=83 rmdir=84 creat=85
link=86 unlink=87 symlink=88 readlink=89 chmod=90 fchmod=91 chown=92 fchown=93
lchown=94 umask=95 gettimeofday=96 getrlimit=97 getrusage=98 sysinfo=99 times=100
ptrace=101 getuid=102 syslog=103 getgid=104 setuid=105 setgid=106 geteuid=107
getegid=108 setpgid=109 getppid=110 getpgrp=111 setsid=112 setreuid=113 setregid=114
getgroups=115 setgroups=116 setresuid=117 getresuid=118 setresgid=119 getresgid=120
getpgid=121 setfsuid=122 setfsgid=123 getsid=124 capget=125 capset=126
rt_sigpending=127 rt_sigtimedwait=128 rt_sigqueueinfo=129 rt_sigsuspend=130
sigaltstack=131 utime=132 mknod=133 uselib=134 personality=135 ustat=136 statfs=137
fstatfs=138 sysfs=139 getpriority=140 setpriority=141 sched_setparam=142
sched_getparam=143 sched_setscheduler=144 sched_getscheduler=145
sched_get_priority_max=146 sched_get_priority_min=147 sched_rr_get_interval=148
mlock=149 munlock=150 mlockall=151 munlockall=152 vhangup=153 modify_ldt=154
pivot_root=155 _sysctl=156 prctl=157 arch_prctl=158 adjtimex=159 setrlimit=160
chroot=161 sync=162 acct=163 settimeofday=164 mount=165 umount2=166 swapon=167
swapoff=168 reboot=169 sethostname=170 setdomainname=171 iopl=172 ioperm=173
create_module=174 init_module=175 delete_module=176 get_kernel_syms=177
query_module=178 quotactl=179 nfsservctl=180 getpmsg=181 putpmsg=182 afs_syscall=183
tuxcall=184 security=185 gettid=186 readahead=187 setxattr=188 lsetxattr=189
fsetxattr=190 getxattr=191 lgetxattr=192 fgetxattr=193 listxattr=194 llistxattr=195
flistxattr=196 removexattr=197 lremovexattr=198 fremovexattr=199 tkill=200 time=201
futex=202 sched_setaffinity=203 sched_getaffinity=204 set_thread_area=205
io_setup=206 io_destroy=207 io_getevents=208 io_submit=209 io_cancel=210
get_thread_area=211 lookup_dcookie=212 epoll_create=213 epoll_ctl_old=214
epoll_wait_old=215 remap_file_pages=216 getdents64=217 set_tid_address=218
restart_syscall=219 semtimedop=220 fadvise64=221 timer_create=222 timer_settime=223
timer_gettime=224 timer_getoverrun=225 timer_delete=226 clock_settime=227
clock_gettime=228 clock_getres=229 clock_nanosleep=230 exit_group=231 epoll_wait=232
epoll_ctl=233 tgkill=234 utimes=235 vserver=236 mbind=237 set_mempolicy=238
get_mempolicy=239 mq_open=240 mq_unlink=241 mq_timedsend=242 mq_timedreceive=243
mq_notify=244 mq_getsetattr=245 kexec_load=246 waitid=247 add_key=248
request_key=249 keyctl=250 ioprio_set=251 ioprio_get=252 inotify_init=253
inotify_add_watch=254 inotify_rm_watch=255 migrate_pages=256 openat=257 mkdirat=258
mknodat=259 fchownat=260 futimesat=261 newfstatat=262 unlinkat=263 renameat=264
linkat=265 symlinkat=266 readlinkat=267 fchmodat=268 faccessat=269 pselect6=270
ppoll=271 unshare=272 set_robust_list=273 get_robust_list=274 splice=275 tee=276
sync_file_range=277 vmsplice=278 move_pages=279 utimensat=280 epoll_pwait=281
signalfd=282 timerfd_create=283 eventfd=284 fallocate=285 timerfd_settime=286
timerfd_gettime=287 accept4=288 signalfd4=289 eventfd2=290 epoll_create1=291
dup3=292 pipe2=293 inotify_init1=294 preadv=295 pwritev=296 rt_tgsigqueueinfo=297
perf_event_open=298 recvmmsg=299 fanotify_init=300 fanotify_mark=301 prlimit64=302
name_to_handle_at=303 open_by_handle_at=304 clock_adjtime=305 syncfs=306
sendmmsg=307 setns=308 getcpu=309 process_vm_readv=310 process_vm_writev=311
kcmp=312 finit_module=313 sched_setattr=314 sched_getattr=315 renameat2=316
seccomp=317 getrandom=318 memfd_create=319 kexec_file_load=320 bpf=321 execveat=322
userfaultfd=323 membarrier=324 mlock2=325 copy_file_range=326 preadv2=327
pwritev2=328 pkey_mprotect=329 pkey_alloc=330 pkey_free=331 statx=332
io_pgetevents=333 rseq=334 pidfd_send_signal=424 io_uring_setup=425
io_uring_enter=426 io_uring_register=427 open_tree=428 move_mount=429 fsopen=430
fsconfig=431 fsmount=432 fspick=433 pidfd_open=434 clone3=435 close_range=436
openat2=437 pidfd_getfd=438 faccessat2=439 process_madvise=440 epoll_pwait2=441
mount_setattr=442 quotactl_fd=443 landlock_create_ruleset=444 landlock_add_rule=445
landlock_restrict_self=446 memfd_secret=447 process_mrelease=448 futex_waitv=449
set_mempolicy_home_node=450 cachestat=451 fchmodat2=452 map_shadow_stack=453
futex_wake=454 futex_wait=455 futex_requeue=456 statmount=457 listmount=458
lsm_get_self_attr=459 lsm_set_self_attr=460 lsm_list_modules=461
"""
KERNEL_X86_64 = {
    name: int(number)
    for name, number in (row.split("=") for row in _KERNEL_X86_64_ROWS.split())
}

# The calls the filter lets through whatever their arguments, each one
# reviewed. A call that is neither here nor in the filter's table fails the
# completeness case below, so a newly classified range is reviewed call by
# call. The metadata reads (stat, access, readlink, the xattr getters) are
# here on purpose: Landlock does not govern them, and the threat model says so.
REVIEWED_ALLOWED = tuple(
    """
read write open close stat fstat lstat poll lseek mmap mprotect munmap brk
rt_sigaction rt_sigprocmask rt_sigreturn pread64 pwrite64 readv writev access pipe
select sched_yield mremap msync mincore madvise dup dup2 pause nanosleep getitimer
alarm setitimer getpid sendfile sendto recvfrom sendmsg recvmsg shutdown getsockname
getpeername setsockopt getsockopt fork vfork execve exit wait4 uname flock fsync
fdatasync ftruncate getdents getcwd chdir fchdir rename mkdir rmdir creat link
unlink symlink readlink umask gettimeofday getrlimit getrusage sysinfo times getuid
getgid setuid setgid geteuid getegid getppid getpgrp setreuid setregid getgroups
setgroups setresuid getresuid setresgid getresgid getpgid setfsuid setfsgid getsid
capget capset rt_sigpending rt_sigtimedwait rt_sigsuspend sigaltstack mknod ustat
statfs fstatfs sysfs getpriority sched_getparam sched_getscheduler
sched_get_priority_max sched_get_priority_min sched_rr_get_interval mlock munlock
mlockall munlockall _sysctl arch_prctl sync create_module get_kernel_syms
query_module nfsservctl getpmsg putpmsg afs_syscall tuxcall security gettid
readahead getxattr lgetxattr fgetxattr listxattr llistxattr flistxattr time futex
sched_getaffinity set_thread_area io_setup io_destroy io_getevents io_submit
io_cancel get_thread_area epoll_create epoll_ctl_old epoll_wait_old remap_file_pages
getdents64 set_tid_address restart_syscall fadvise64 timer_create timer_settime
timer_gettime timer_getoverrun timer_delete clock_gettime clock_getres
clock_nanosleep exit_group epoll_wait epoll_ctl vserver mbind set_mempolicy
get_mempolicy waitid ioprio_get openat mkdirat mknodat newfstatat unlinkat renameat
linkat symlinkat readlinkat faccessat pselect6 ppoll set_robust_list splice tee
sync_file_range vmsplice epoll_pwait signalfd timerfd_create eventfd fallocate
timerfd_settime timerfd_gettime signalfd4 eventfd2 epoll_create1 dup3 pipe2 preadv
pwritev recvmmsg fanotify_mark syncfs sendmmsg getcpu sched_getattr renameat2
getrandom memfd_create execveat membarrier mlock2 copy_file_range preadv2 pwritev2
pkey_mprotect pkey_alloc pkey_free statx io_pgetevents rseq pidfd_open close_range
openat2 faccessat2 epoll_pwait2 memfd_secret futex_waitv set_mempolicy_home_node
cachestat map_shadow_stack futex_wake futex_wait futex_requeue lsm_get_self_attr
lsm_set_self_attr lsm_list_modules
""".split()
)
# The calls the tables name because the child makes them itself, which the
# filter lets through like any other reviewed call.
CALLED_AND_ALLOWED = ("openat2", "close_range")
# The refused names an architecture without the legacy path forms lacks.
X86_ONLY_REFUSED = (
    "chmod",
    "chown",
    "lchown",
    "utime",
    "utimes",
    "futimesat",
    "inotify_init",
    "iopl",
    "ioperm",
    "modify_ldt",
    "uselib",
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
ENOTTY = 0x00050000 | errno.ENOTTY
# TCGETS, TIOCGWINSZ, FIONREAD, FIONBIO, FIONCLEX, FIOCLEX.
IOCTL_ALLOWED = (0x5401, 0x5413, 0x541B, 0x5421, 0x5450, 0x5451)
IOCTL_REFUSED_EXAMPLES = {
    "FS_IOC_GETFLAGS": 0x80086601,
    "FS_IOC_SETFLAGS": 0x40086602,
    "FS_IOC32_SETFLAGS": 0x40046602,
    "FS_IOC_SETVERSION": 0x40087602,
    "FS_IOC_FSSETXATTR": 0x401C5820,
    "FS_IOC_ENABLE_VERITY": 0x40806685,
    "FICLONE": 0x40049409,
    "TCSETS": 0x5402,
    "TIOCSTI": 0x5412,
    "FIOASYNC": 0x5452,
}
PR_GET_DUMPABLE, PR_SET_DUMPABLE, PR_GET_SECCOMP = 3, 4, 21
RLIMIT_CORE, RLIMIT_NOFILE = 4, 7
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

    def test_every_x86_64_number_is_the_kernels(self) -> None:
        for name, number in X86.numbers.items():
            assert KERNEL_X86_64.get(name) == number, name

    def test_every_x86_64_call_through_the_reviewed_number_is_classified(
        self,
    ) -> None:
        assert X86.reviewed_through == max(KERNEL_X86_64.values())
        classified = set(X86.numbers) - set(CALLED_AND_ALLOWED)
        allowed = set(REVIEWED_ALLOWED)
        assert len(allowed) == len(REVIEWED_ALLOWED)
        assert set(CALLED_AND_ALLOWED) <= allowed
        assert not classified & allowed
        assert classified | allowed == set(KERNEL_X86_64)

    def test_every_x86_64_number_through_the_reviewed_one_is_a_call_or_unassigned(
        self,
    ) -> None:
        calls = set(KERNEL_X86_64.values())
        assert len(calls) == len(KERNEL_X86_64)
        empty = {
            number for low, high in X86.unassigned for number in range(low, high + 1)
        }
        assert not calls & empty
        assert calls | empty == set(range(X86.reviewed_through + 1))

    def test_both_tables_are_reviewed_through_the_same_number(self) -> None:
        assert ARM.reviewed_through == X86.reviewed_through
        assert max(ARM.numbers.values()) <= ARM.reviewed_through

    def test_aarch64_lacks_only_the_legacy_refused_calls(self) -> None:
        refused = set(confinement.REFUSED_SYSCALLS)
        assert refused <= set(X86.numbers)
        assert refused - set(ARM.numbers) == set(X86_ONLY_REFUSED)

    def test_tables_are_read_only(self) -> None:
        with pytest.raises(TypeError):
            X86.numbers["socket"] = 1  # pyright: ignore[reportIndexIssue]
        with pytest.raises(dataclasses.FrozenInstanceError):
            X86.verified = False  # pyright: ignore[reportAttributeAccessIssue]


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
            assert verdict("ioctl", 3, command, 0, program=program) == ENOTTY
        assert verdict("ioctl", 3, FIONREAD, 0, program=program) == ALLOW

    @pytest.mark.parametrize("program", [SCOPED, UNSCOPED])
    def test_only_the_listed_ioctl_commands_pass(self, program: bytes) -> None:
        for command in IOCTL_ALLOWED:
            assert verdict("ioctl", 3, command, 0, program=program) == ALLOW
            high = command | 0xFFFF_FFFF_0000_0000
            assert verdict("ioctl", 3, high, 0, program=program) == ALLOW

    @pytest.mark.parametrize("command", sorted(IOCTL_REFUSED_EXAMPLES.values()))
    def test_every_other_ioctl_command_reports_enotty(self, command: int) -> None:
        assert verdict("ioctl", 3, command, 0) == ENOTTY
        assert verdict("ioctl", 3, command, 0, program=UNSCOPED) == ENOTTY

    @pytest.mark.parametrize("program", [SCOPED, UNSCOPED])
    def test_the_core_limit_can_be_read_and_never_changed(self, program) -> None:
        pointer = 0x7FFF_0000_1000
        for pid in (0, PID):
            read = verdict("prlimit64", pid, RLIMIT_CORE, 0, pointer, program=program)
            assert read == ALLOW
            for new in (pointer, 1 << 32, pointer & 0xFFFF_FFFF):
                change = verdict("prlimit64", pid, RLIMIT_CORE, new, 0, program=program)
                assert change == EPERM
            other = verdict(
                "prlimit64", pid, RLIMIT_NOFILE, pointer, 0, program=program
            )
            assert other == ALLOW
        assert verdict("prlimit64", PARENT_PID, RLIMIT_CORE, 0, pointer) == EPERM
        assert verdict("setrlimit", RLIMIT_CORE, pointer, program=program) == EPERM
        assert verdict("setrlimit", RLIMIT_NOFILE, pointer, program=program) == ALLOW

    @pytest.mark.parametrize(
        "program", [SCOPED, UNSCOPED], ids=["signal scope", "no signal scope"]
    )
    def test_the_child_can_clear_its_dumpable_flag_and_never_set_it(
        self, program: bytes
    ) -> None:
        assert verdict("prctl", PR_SET_DUMPABLE, 0, program=program) == ALLOW
        for value in (1, 2, 1 << 32, (1 << 32) | 1, 1 << 63):
            assert verdict("prctl", PR_SET_DUMPABLE, value, program=program) == EPERM
        assert verdict("prctl", PR_GET_DUMPABLE, program=program) == ALLOW
        assert verdict("prctl", PR_GET_SECCOMP, program=program) == ALLOW

    def test_the_option_high_word_is_ignored_as_the_kernel_ignores_it(self) -> None:
        high = (1 << 32) | PR_SET_DUMPABLE
        assert verdict("prctl", high, 1) == EPERM
        assert verdict("prctl", high, 0) == ALLOW

    def test_the_prctl_rule_after_the_dumpable_check_reaches_the_next_rule(
        self,
    ) -> None:
        assert verdict("prctl", 38, 1) == ALLOW
        assert verdict("socket", 2, 1, 0) == EPERM

    def test_the_arm_filter_judges_the_flag_the_same_way(self) -> None:
        def arm(*args: int) -> int:
            return run_bpf(
                ARM_SCOPED,
                seccomp_data(ARM.numbers["prctl"], AUDIT_ARCH_AARCH64, *args),
            )

        assert arm(PR_SET_DUMPABLE, 0) == ALLOW
        for value in (1, 2, 1 << 32, (1 << 32) | 1):
            assert arm(PR_SET_DUMPABLE, value) == EPERM
        assert arm(PR_GET_DUMPABLE) == ALLOW

    @pytest.mark.parametrize("table", [X86, ARM], ids=["x86_64", "aarch64"])
    @pytest.mark.parametrize(
        "scope", [None, SignalScope(pid=PID, pgid=PGID)], ids=["unscoped", "scoped"]
    )
    def test_the_nine_instruction_block_is_in_each_tables_filter(
        self, table, scope
    ) -> None:
        block = confinement._prctl_block()
        assert len(block) == 9
        packed = bytes(
            (confinement._Instruction * len(block))(
                *(confinement._Instruction(*op) for op in block)
            )
        )
        assert packed in build_seccomp_program(table, scope, PID)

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

    @pytest.mark.parametrize("name", REVIEWED_ALLOWED)
    def test_every_reviewed_call_passes(self, name: str) -> None:
        nr = KERNEL_X86_64[name]
        assert run_bpf(UNSCOPED, seccomp_data(nr)) == ALLOW
        assert run_bpf(SCOPED, seccomp_data(nr)) == ALLOW

    @pytest.mark.parametrize("program", [SCOPED, UNSCOPED])
    @pytest.mark.parametrize("nr", [462, 463, 466, 467, 469, 470, 1000, X32_BIT - 1])
    def test_a_number_above_the_reviewed_range_reports_enosys(
        self, program: bytes, nr: int
    ) -> None:
        assert run_bpf(program, seccomp_data(nr)) == ENOSYS

    @pytest.mark.parametrize("program", [SCOPED, UNSCOPED])
    def test_every_unassigned_number_reports_enosys(self, program: bytes) -> None:
        for low, high in X86.unassigned:
            for nr in range(low, high + 1):
                assert run_bpf(program, seccomp_data(nr)) == ENOSYS, nr
            assert run_bpf(program, seccomp_data(low - 1)) != ENOSYS
            assert run_bpf(program, seccomp_data(high + 1)) != ENOSYS

    def test_the_last_reviewed_number_is_still_classified(self) -> None:
        last = X86.reviewed_through
        assert run_bpf(SCOPED, seccomp_data(last)) == ALLOW
        assert run_bpf(SCOPED, seccomp_data(last + 1)) == ENOSYS

    def test_x32_numbers_still_kill_above_the_reviewed_range(self) -> None:
        assert run_bpf(SCOPED, seccomp_data(X32_BIT + 1)) == KILL_PROCESS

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
            if name not in X86_ONLY_REFUSED:
                assert arm(name) == EPERM, name
        for nr in (ARM.reviewed_through + 1, 244, 259, 295, 335, 423):
            assert run_bpf(ARM_SCOPED, seccomp_data(nr, AUDIT_ARCH_AARCH64)) == ENOSYS
        for nr in (243, 260, 294, 424):
            assert run_bpf(ARM_SCOPED, seccomp_data(nr, AUDIT_ARCH_AARCH64)) != ENOSYS

    def test_aarch64_has_no_x32_rule(self) -> None:
        verdict = run_bpf(ARM_SCOPED, seccomp_data(X32_BIT, AUDIT_ARCH_AARCH64))
        assert verdict == ENOSYS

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

    @pytest.mark.parametrize(
        ("name", "values", "image"),
        [
            (
                "LandlockRulesetAttr",
                (0x0102030405060708, 0x1112131415161718, 0x2122232425262728),
                "=QQQ",
            ),
            ("LandlockPathBeneathAttr", (0x0102030405060708, -2), "=Qi"),
            ("_Instruction", (0x0015, 3, 4, 0xC000003E), "=HBBI"),
            ("_SockFprog", (7, 0x00007F0102030405), "@HP"),
            (
                "_OpenHow",
                (0x0102030405060708, 0o644, 0x2122232425262728),
                "=QQQ",
            ),
        ],
    )
    def test_every_structure_has_the_kernel_byte_image(
        self, name: str, values: tuple[int, ...], image: str
    ) -> None:
        """Each structure handed to the kernel is byte for byte the C layout."""
        cls = getattr(confinement, name)
        assert bytes(cls(*values)) == struct.pack(image, *values)
        assert ctypes.sizeof(cls) == struct.calcsize(image)

    def test_a_packed_structure_names_its_layout(self) -> None:
        """A structure that sets a packing also names the layout it packs
        by, which Python 3.19 requires."""
        packed = [
            value
            for value in vars(confinement).values()
            if isinstance(value, type)
            and issubclass(value, ctypes.Structure)
            and "_pack_" in vars(value)
        ]
        assert packed == [LandlockPathBeneathAttr]
        for cls in packed:
            assert vars(cls).get("_layout_") == "ms", cls.__name__

    def test_loading_the_file_by_path_warns_nothing(self) -> None:
        """The child's own load of the file, with deprecation warnings as
        errors, defines every structure."""
        code = (
            "import importlib.util, sys\n"
            "spec = importlib.util.spec_from_file_location("
            "'confinement', sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "sys.modules['confinement'] = module\n"
            "spec.loader.exec_module(module)\n"
            "print(module.ctypes.sizeof(module.LandlockPathBeneathAttr))\n"
        )
        done = subprocess.run(
            [
                sys.executable,
                "-I",
                "-W",
                "error::DeprecationWarning",
                "-c",
                code,
                str(MODULE_PATH),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "12"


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
    return InterpreterLayout(**values)  # pyright: ignore[reportArgumentType]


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
            rules.read_dirs = ()  # pyright: ignore[reportAttributeAccessIssue]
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
worker_spec = importlib.util.spec_from_file_location(
    "_worker_for_the_walk", {sandbox_worker.__file__!r}
)
worker = importlib.util.module_from_spec(worker_spec)
sys.modules[worker_spec.name] = worker
worker_spec.loader.exec_module(worker)
module.build_rule_set(
    {str(tmp_path)!r}, module.InterpreterLayout.current(),
    walk=worker.link_walk, refuse=worker.rule_refusal
)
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
        if name == "openat2":
            return answers.get(name, (-1, errno.ENOSYS))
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

    @pytest.mark.parametrize(
        "raised, named",
        [
            (FileNotFoundError("no libc"), "OSError"),
            (AttributeError("no syscall symbol"), "AttributeError"),
        ],
    )
    def test_each_c_library_failure_is_named_by_its_kind(
        self, monkeypatch: pytest.MonkeyPatch, raised: Exception, named: str
    ) -> None:
        monkeypatch.setattr(os, "uname", lambda: _Uname("x86_64"))
        monkeypatch.setattr(sys, "platform", "linux")

        def unreachable(number: int, *arguments: object) -> tuple[int, int]:
            raise raised

        monkeypatch.setattr(confinement, "_syscall", unreachable)
        assert probe_support().reason == (
            f"The kernel could not be asked through the C library: {named}."
        )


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
        """The worker's own prctl and close_range are allowed, and nothing else.

        The worker runs at every level with no confinement module to lean on,
        so it makes those two calls itself, through one function; the launcher
        imports no ctypes, and its prctl is the confinement module's.
        """
        source = (MODULE_PATH.parent / "sandbox_launcher.py").read_text(
            encoding="utf-8"
        )
        roots = {root for _, root in _imported_roots(ast.parse(source))}
        assert "ctypes" not in roots
        assert "module.prctl(" in (
            MODULE_PATH.parent / "sandbox_launcher.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(Path(sandbox_worker.__file__).read_text(encoding="utf-8"))
        loading = [
            function.name
            for function in ast.walk(tree)
            if isinstance(function, ast.FunctionDef)
            and any(
                isinstance(node, ast.Attribute) and node.attr == "CDLL"
                for node in ast.walk(function)
            )
        ]
        assert loading == ["_libc_call"]
        assert (
            sum(
                isinstance(node, ast.Attribute) and node.attr == "CDLL"
                for node in ast.walk(tree)
            )
            == 1
        )
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_libc_call"
        ]
        made = [
            (ast.literal_eval(call.args[0]), ast.unparse(call.args[1]))
            for call in calls
        ]
        assert sorted(made) == [
            ("prctl", "_PR_GET_DUMPABLE"),
            ("prctl", "_PR_SET_DUMPABLE"),
            ("syscall", "number"),
        ]
        users = {
            function.name
            for function in ast.walk(tree)
            if isinstance(function, ast.FunctionDef)
            and any(node in calls for node in ast.walk(function))
        }
        assert users == {"_clear_dumpable", "_close_range_from_three"}

    def test_the_worker_s_close_range_number_is_the_table_s(self) -> None:
        """Each machine the table holds, and no other, so a third architecture is caught."""
        held = sandbox_worker._CLOSE_RANGE_SYSCALLS
        assert dict(held) == {
            table.machine: table.numbers["close_range"]
            for table in confinement.SYSCALL_TABLES.values()
        }


_LINUX_ONLY = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="O_PATH opens are Linux only"
)


TABLE = X86


def _no_openat2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the kernel answer openat2 as a kernel that lacks it would."""
    monkeypatch.setattr(confinement, "_openat2", lambda table, path: (-1, errno.ENOSYS))


@pytest.fixture
def linked_tree(tmp_path: Path) -> dict[str, Path]:
    base = tmp_path.resolve()
    real = base / "real"
    (real / "inner").mkdir(parents=True)
    (real / "file.txt").write_text("x")
    link = base / "link"
    link.symlink_to(real)
    file_link = base / "file-link"
    file_link.symlink_to(real / "file.txt")
    return {"real": real, "link": link, "file_link": file_link}


@_LINUX_ONLY
@pytest.mark.parametrize("kernel", ["openat2", "walk"])
class TestARulePathIsOpenedWithoutFollowingLinks:
    """A rule binds to the object at its path, never to what a link names."""

    @pytest.fixture(autouse=True)
    def _kernel(self, kernel: str, monkeypatch: pytest.MonkeyPatch) -> None:
        if kernel == "walk":
            _no_openat2(monkeypatch)

    def test_a_canonical_directory_opens_as_itself(
        self, linked_tree: dict[str, Path]
    ) -> None:
        opened = confinement.open_rule_path(TABLE, str(linked_tree["real"]))
        assert isinstance(opened, int), opened
        try:
            held = os.fstat(opened)
            named = os.stat(linked_tree["real"])
            assert (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino)
        finally:
            os.close(opened)

    def test_a_canonical_file_opens_as_itself(
        self, linked_tree: dict[str, Path]
    ) -> None:
        opened = confinement.open_rule_path(
            TABLE, str(linked_tree["real"] / "file.txt")
        )
        assert isinstance(opened, int), opened
        os.close(opened)

    @pytest.mark.parametrize(
        "which",
        ["last", "trailing slash", "middle", "file"],
    )
    def test_a_link_anywhere_on_the_path_is_refused(
        self, which: str, linked_tree: dict[str, Path]
    ) -> None:
        path = {
            "last": str(linked_tree["link"]),
            "trailing slash": str(linked_tree["link"]) + "/",
            "middle": str(linked_tree["link"] / "inner"),
            "file": str(linked_tree["file_link"]),
        }[which]
        refused = confinement.open_rule_path(TABLE, path)
        assert isinstance(refused, str), refused
        assert "link" in refused
        assert path.rstrip("/") in refused or str(linked_tree["link"]) in refused

    def test_a_path_that_does_not_exist_is_named(self, tmp_path: Path) -> None:
        missing = str(tmp_path.resolve() / "absent")
        refused = confinement.open_rule_path(TABLE, missing)
        assert isinstance(refused, str)
        assert missing in refused


@_LINUX_ONLY
class TestTheWalkNamesTheLinkItMet:
    def test_the_component_that_is_a_link_is_named(
        self, linked_tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _no_openat2(monkeypatch)
        refused = confinement.open_rule_path(TABLE, str(linked_tree["link"] / "inner"))
        assert isinstance(refused, str)
        assert str(linked_tree["link"]) in refused

    def test_a_relative_or_dotted_path_is_refused(self) -> None:
        for path in ("relative/dir", "/tmp/../tmp", "/tmp/./x"):
            refused = confinement.open_rule_path(TABLE, path)
            assert isinstance(refused, str), path


@_LINUX_ONLY
class TestALandlockRuleOnALinkIsNeverAdded:
    def _table(self) -> confinement.SyscallTable:
        table = confinement.table_for_machine("x86_64")
        assert table is not None
        return table

    @pytest.mark.parametrize("kind", ["read_dirs", "write_dirs", "read_files"])
    def test_the_rule_is_refused_before_the_restriction(
        self,
        kind: str,
        linked_tree: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ruleset = os.open(os.devnull, os.O_RDONLY)
        made = _fake_syscalls(monkeypatch, {"landlock_create_ruleset": (ruleset, 0)})
        path = str(
            linked_tree["file_link"] if kind == "read_files" else linked_tree["link"]
        )
        fields: dict[str, tuple[str, ...]] = {
            "read_dirs": (),
            "list_dirs": (),
            "write_dirs": (),
            "read_files": (),
            "write_files": (),
        }
        fields[kind] = (path,)
        failure = confinement.apply_landlock(self._table(), RuleSet(**fields), 4)
        assert failure is not None
        assert path in failure and "link" in failure
        assert "landlock_add_rule" not in made
        assert "landlock_restrict_self" not in made

    def test_build_rule_set_keeps_a_grant_path_as_sent(
        self, linked_tree: dict[str, Path], tmp_path: Path
    ) -> None:
        work = tmp_path.resolve() / "work"
        work.mkdir()
        rules = build_rule_set(
            str(work),
            _layout("/opt/py"),
            write_dirs=[str(linked_tree["link"])],
            read_files=[str(linked_tree["file_link"])],
        )
        assert isinstance(rules, RuleSet), rules
        assert str(linked_tree["link"]) in rules.write_dirs
        assert str(linked_tree["real"]) not in rules.write_dirs
        assert str(linked_tree["file_link"]) in rules.read_files


@_LINUX_ONLY
class TestTheWorkRootIsTheWorkingDirectory:
    def test_the_directory_the_child_runs_in_is_accepted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = tmp_path.resolve() / "work"
        work.mkdir()
        monkeypatch.chdir(work)
        assert confinement.work_root_refusal(TABLE, str(work)) is None

    def test_another_directory_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = tmp_path.resolve() / "work"
        other = tmp_path.resolve() / "other"
        work.mkdir()
        other.mkdir()
        monkeypatch.chdir(work)
        refused = confinement.work_root_refusal(TABLE, str(other))
        assert refused is not None
        assert str(other) in refused and "working directory" in refused

    def test_a_link_to_the_working_directory_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = tmp_path.resolve() / "work"
        work.mkdir()
        link = tmp_path.resolve() / "work-link"
        link.symlink_to(work)
        monkeypatch.chdir(work)
        refused = confinement.work_root_refusal(TABLE, str(link))
        assert refused is not None
        assert "link" in refused


@_LINUX_ONLY
class TestOpenat2GoesThroughTheTable:
    """openat2 is a call number of each table, made through the one syscall helper."""

    def test_both_tables_name_openat2(self) -> None:
        assert X86.numbers["openat2"] == 437
        assert ARM.numbers["openat2"] == 437

    def test_both_tables_name_close_range(self) -> None:
        """The worker marks its descriptors close-on-exec with close_range."""
        assert X86.numbers["close_range"] == 436
        assert ARM.numbers["close_range"] == 436

    def test_the_rule_open_asks_the_table_s_number(
        self, linked_tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        made = _fake_syscalls(monkeypatch, {})
        opened = confinement.open_rule_path(TABLE, str(linked_tree["real"]))
        assert isinstance(opened, int), opened
        os.close(opened)
        assert made == ["openat2"]

    def test_a_faked_apply_reaches_no_kernel(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ruleset = os.open(os.devnull, os.O_RDONLY)
        made = _fake_syscalls(monkeypatch, {"landlock_create_ruleset": (ruleset, 0)})

        def no_libc() -> object:
            raise AssertionError("the C library was reached")

        monkeypatch.setattr(confinement, "_libc", no_libc)
        failure = confinement.apply_landlock(TABLE, _one_rule(tmp_path), 4)
        assert failure is None, failure
        assert "openat2" in made and "landlock_restrict_self" in made

    def test_a_missing_c_library_is_the_walk(
        self, linked_tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_libc() -> object:
            raise OSError("no C library")

        monkeypatch.setattr(confinement, "_libc", no_libc)
        refused = confinement.open_rule_path(TABLE, str(linked_tree["link"] / "inner"))
        assert isinstance(refused, str)
        assert f"passes through the link {linked_tree['link']}" in refused


@_LINUX_ONLY
class TestALoopFromOpenat2NamesTheLink:
    def test_the_kernel_s_refusal_names_the_component(
        self, linked_tree: dict[str, Path]
    ) -> None:
        refused = confinement.open_rule_path(TABLE, str(linked_tree["link"] / "inner"))
        assert isinstance(refused, str)
        assert f"passes through the link {linked_tree['link']}" in refused

    def test_an_eloop_answer_is_the_walk_s_refusal(
        self, linked_tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake_syscalls(monkeypatch, {"openat2": (-1, errno.ELOOP)})
        refused = confinement.open_rule_path(TABLE, str(linked_tree["link"]))
        assert isinstance(refused, str)
        assert f"{linked_tree['link']} is a link" in refused


@pytest.fixture
def written_link(tmp_path: Path) -> dict[str, Path]:
    """A write root w holding the link w/src to a directory outside it."""
    base = tmp_path.resolve()
    root = base / "w"
    root.mkdir()
    secret = base / "secret"
    secret.mkdir()
    (secret / "key").write_text("k")
    (root / "src").symlink_to(secret)
    work = base / "work"
    work.mkdir()
    return {"base": base, "w": root, "secret": secret, "work": work}


class TestASysPathEntryThroughAWrittenLink:
    """A sys.path entry reached through a link a write root holds gets no rule."""

    def test_the_entry_gets_no_list_rule(self, written_link: dict[str, Path]) -> None:
        entry = str(written_link["w"] / "src")
        rules = build_rule_set(
            str(written_link["work"]),
            _layout("/opt/py", sys_path=(entry,)),
            write_dirs=(str(written_link["w"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(written_link["secret"]) not in _all_paths(rules)
        assert entry not in _all_paths(rules)

    def test_a_link_further_on_the_way_counts_too(
        self, written_link: dict[str, Path]
    ) -> None:
        alias = written_link["base"] / "alias"
        alias.symlink_to(written_link["w"])
        rules = build_rule_set(
            str(written_link["work"]),
            _layout("/opt/py", sys_path=(str(alias / "src"),)),
            write_dirs=(str(written_link["w"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(written_link["secret"]) not in _all_paths(rules)

    def test_a_link_in_the_work_directory_counts_too(
        self, written_link: dict[str, Path]
    ) -> None:
        work = written_link["work"]
        (work / "src").symlink_to(written_link["secret"])
        rules = build_rule_set(
            str(work), _layout("/opt/py", sys_path=(str(work / "src"),))
        )
        assert isinstance(rules, RuleSet), rules
        assert str(written_link["secret"]) not in rules.list_dirs

    def test_a_host_link_no_write_root_holds_keeps_its_list_rule(
        self, written_link: dict[str, Path]
    ) -> None:
        rules = build_rule_set(
            str(written_link["work"]),
            _layout("/opt/py", sys_path=(str(written_link["w"] / "src"),)),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(written_link["secret"]) in rules.list_dirs


class TestALayoutPathThroughAWrittenLinkIsRefused:
    """Any other path the child derives itself refuses the run when a written link is on it."""

    def test_a_library_root(self, written_link: dict[str, Path]) -> None:
        site = str(written_link["w"] / "src")
        refusal = build_rule_set(
            str(written_link["work"]),
            _layout("/opt/py", purelib=site, platlib=site),
            write_dirs=(str(written_link["w"]),),
        )
        assert isinstance(refusal, str), refusal
        assert site in refusal and str(written_link["w"]) in refusal

    def test_the_interpreter(self, written_link: dict[str, Path]) -> None:
        (written_link["secret"] / "python3").write_text("")
        executable = str(written_link["w"] / "src" / "python3")
        refusal = build_rule_set(
            str(written_link["work"]),
            _layout("/opt/py", executable=executable),
            write_dirs=(str(written_link["w"]),),
        )
        assert isinstance(refusal, str), refusal
        assert str(written_link["w"] / "src") in refusal

    def test_a_sibling_beside_the_package_gets_no_rule_instead(
        self, tmp_path: Path
    ) -> None:
        base = tmp_path.resolve()
        site = base / "site-packages"
        package = site / "fairlib"
        (package / "core").mkdir(parents=True)
        elsewhere = base / "elsewhere"
        elsewhere.mkdir()
        root = base / "w"
        root.mkdir()
        (root / "numpy").symlink_to(elsewhere)
        (site / "numpy").symlink_to(root / "numpy")
        (site / "scipy").mkdir()
        work = base / "work"
        work.mkdir()
        rules = build_rule_set(
            str(work),
            _layout("/opt/py", purelib=str(site), platlib=str(site), libdir=""),
            fairlib_root=str(package),
            write_dirs=(str(root),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(elsewhere) not in _all_paths(rules)
        assert str(site / "numpy") not in _all_paths(rules)
        assert str(site / "scipy") in rules.read_dirs

    def test_a_host_link_on_a_library_root_is_followed(
        self, written_link: dict[str, Path]
    ) -> None:
        site = str(written_link["w"] / "src")
        rules = build_rule_set(
            str(written_link["work"]), _layout("/opt/py", purelib=site, platlib=site)
        )
        assert isinstance(rules, RuleSet), rules
        assert str(written_link["secret"]) in rules.read_dirs


class TestALinkLoopBesideThePackageIsNoRefusal:
    def test_a_looping_link_gets_no_rule_and_refuses_nothing(
        self, tmp_path: Path
    ) -> None:
        base = tmp_path.resolve()
        site = base / "site-packages"
        package = site / "fairlib"
        (package / "core").mkdir(parents=True)
        (site / "loop").symlink_to(site / "loop")
        work = base / "work"
        work.mkdir()
        rules = build_rule_set(
            str(work),
            _layout("/opt/py", purelib=str(site), platlib=str(site), libdir=""),
            fairlib_root=str(package),
            write_dirs=(str(work),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(site / "loop") not in _all_paths(rules)


def _link_chain(directory: Path, count: int, end: Path) -> Path:
    """count links in directory, each to the next and the last to end; the first."""
    previous = end
    for index in range(count, 0, -1):
        link = directory / f"chain{index}"
        link.symlink_to(previous)
        previous = link
    return previous


@pytest.fixture
def beside_package(tmp_path: Path) -> dict[str, Path]:
    """A site directory holding fairlib's package, a write root w and a secret."""
    base = tmp_path.resolve()
    site = base / "site-packages"
    package = site / "fairlib"
    (package / "core").mkdir(parents=True)
    root = base / "w"
    root.mkdir()
    secret = base / "secret"
    secret.mkdir()
    (secret / "key").write_text("k")
    work = base / "work"
    work.mkdir()
    return {
        "base": base,
        "site": site,
        "package": package,
        "w": root,
        "secret": secret,
        "work": work,
    }


def _site_layout(site: Path, **overrides: object) -> InterpreterLayout:
    values: dict[str, object] = {
        "purelib": str(site),
        "platlib": str(site),
        "libdir": "",
    }
    values.update(overrides)
    return _layout("/opt/py", **values)


def _swapping_lookup(
    monkeypatch: pytest.MonkeyPatch,
    swapped: Path,
    target: Path,
    looked_up: Path | None = None,
) -> list[str]:
    """Replace the directory swapped with a link to target right after a lookup.

    The lookup is of looked_up, swapped itself when it is not given.
    """
    real_lookup = sandbox_worker.lookup_entries
    done: list[str] = []
    trigger = str(swapped if looked_up is None else looked_up)

    def lookup_then_swap(path: str) -> object:
        answer = real_lookup(path)
        if path == trigger and not done:
            swapped.rmdir()
            swapped.symlink_to(target)
            done.append(path)
        return answer

    monkeypatch.setattr(sandbox_worker, "lookup_entries", lookup_then_swap)
    return done


class TestTheLinkWalk:
    """One lookup answers where a path leads and whether a written link is on the way."""

    def test_a_link_free_path_reaches_itself(self, tmp_path: Path) -> None:
        base = tmp_path.resolve()
        (base / "d").mkdir()
        walk = sandbox_worker.link_walk(str(base / "d"), ())
        assert walk.rule_path == str(base / "d")
        assert walk.link is None and walk.unfinished is None
        assert walk.reason == ""

    def test_a_host_link_reaches_its_target(self, tmp_path: Path) -> None:
        base = tmp_path.resolve()
        (base / "d").mkdir()
        (base / "l").symlink_to(base / "d")
        walk = sandbox_worker.link_walk(str(base / "l"), (str(base / "other"),))
        assert walk.rule_path == str(base / "d")

    def test_a_link_beneath_a_root_is_named_with_the_root(self, tmp_path: Path) -> None:
        base = tmp_path.resolve()
        (base / "w").mkdir()
        (base / "d").mkdir()
        (base / "w" / "l").symlink_to(base / "d")
        walk = sandbox_worker.link_walk(str(base / "w" / "l" / "x"), (str(base / "w"),))
        assert walk.rule_path is None
        assert walk.link == str(base / "w" / "l")
        assert walk.root == str(base / "w")
        assert str(base / "w" / "l") in walk.reason
        assert str(base / "w") in walk.reason

    def test_a_link_that_is_the_root_is_not_beneath_it(self, tmp_path: Path) -> None:
        base = tmp_path.resolve()
        (base / "d").mkdir()
        (base / "w").symlink_to(base / "d")
        walk = sandbox_worker.link_walk(str(base / "w"), (str(base / "w"),))
        assert walk.rule_path == str(base / "d")

    def test_more_links_than_the_kernel_follows_is_unfinished(
        self, tmp_path: Path
    ) -> None:
        base = tmp_path.resolve()
        (base / "end").mkdir()
        start = _link_chain(base, 41, base / "end")
        assert os.path.realpath(start) == str(base / "end")
        walk = sandbox_worker.link_walk(str(start), ())
        assert walk.rule_path is None
        assert walk.unfinished is not None
        assert "more than 40 links" in walk.reason

    def test_a_link_that_cannot_be_read_is_unfinished(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = tmp_path.resolve()
        (base / "end").mkdir()
        (base / "l").symlink_to(base / "end")
        real_readlink = os.readlink

        def readlink(path: Any, *args: Any, **kwargs: Any) -> Any:
            if os.fspath(path) == str(base / "l"):
                raise PermissionError(errno.EACCES, "refused", str(path))
            return real_readlink(path, *args, **kwargs)

        monkeypatch.setattr(confinement.os, "readlink", readlink)
        walked = sandbox_worker.lookup_entries(str(base / "l" / "f"))
        assert walked == (
            f"the link {base / 'l'} could not be read: {os.strerror(errno.EACCES)}"
        )
        walk = sandbox_worker.link_walk(str(base / "l" / "f"), ())
        assert walk.rule_path is None
        assert walk.unfinished == walked

    def test_a_relative_path_is_unfinished(self) -> None:
        walk = sandbox_worker.link_walk("lib/python3", ())
        assert walk.rule_path is None and walk.unfinished is not None

    def test_the_entry_predicate_answers_the_link_and_the_root(
        self, tmp_path: Path
    ) -> None:
        base = tmp_path.resolve()
        (base / "w").mkdir()
        (base / "w" / "l").symlink_to(base)
        entries = (str(base / "w"), str(base / "w" / "l"))
        assert sandbox_worker.link_beneath(entries, (str(base / "w") + "/",)) == (
            str(base / "w" / "l"),
            str(base / "w") + "/",
        )
        assert sandbox_worker.link_beneath(entries, (str(base / "x"),)) is None


class TestARulePathIsTheEndOfTheWalkThatCheckedIt:
    """No rule path comes from a second lookup of a path a walk checked."""

    def test_a_sibling_through_more_links_than_the_kernel_follows_gets_no_rule(
        self, beside_package: dict[str, Path]
    ) -> None:
        paths = beside_package
        start = _link_chain(paths["w"], 41, paths["secret"])
        (paths["site"] / "latest").symlink_to(start)
        rules = build_rule_set(
            str(paths["work"]),
            _site_layout(paths["site"]),
            fairlib_root=str(paths["package"]),
            write_dirs=(str(paths["w"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) not in _all_paths(rules)
        assert str(paths["site"] / "latest") not in _all_paths(rules)

    def test_a_sys_path_entry_through_more_links_than_the_kernel_follows_gets_no_rule(
        self, beside_package: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The directory itself answers isdir; only its walk reports the reason."""
        paths = beside_package
        entry = paths["base"] / "src"
        entry.mkdir()
        real_lookup = sandbox_worker.lookup_entries
        asked: list[str] = []

        def unfinished_for_the_entry(path: str) -> object:
            if path == str(entry):
                asked.append(path)
                return f"{path} passes through more than 40 links"
            return real_lookup(path)

        monkeypatch.setattr(sandbox_worker, "lookup_entries", unfinished_for_the_entry)
        rules = build_rule_set(
            str(paths["work"]), _layout("/opt/py", sys_path=(str(entry),))
        )
        assert asked, "the entry was never walked"
        assert isinstance(rules, RuleSet), rules
        assert str(entry) not in _all_paths(rules)

    def test_a_sys_path_entry_swapped_after_its_check_keeps_its_rule_on_the_reached_path(
        self, beside_package: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = beside_package
        entry = paths["w"] / "src"
        entry.mkdir()
        done = _swapping_lookup(monkeypatch, entry, paths["secret"])
        rules = build_rule_set(
            str(paths["work"]),
            _layout("/opt/py", sys_path=(str(entry),)),
            write_dirs=(str(paths["w"]),),
        )
        assert done, "the swap never ran"
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) not in _all_paths(rules)
        assert str(entry) in rules.list_dirs

    def test_a_sibling_swapped_after_its_check_moves_no_rule(
        self, beside_package: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = beside_package
        written = paths["w"] / "numpy"
        written.mkdir()
        sibling = paths["site"] / "numpy"
        sibling.symlink_to(written)
        done = _swapping_lookup(monkeypatch, written, paths["secret"], sibling)
        rules = build_rule_set(
            str(paths["work"]),
            _site_layout(paths["site"]),
            fairlib_root=str(paths["package"]),
            write_dirs=(str(paths["w"]),),
        )
        assert done, "the swap never ran"
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) not in _all_paths(rules)

    def test_a_library_root_swapped_after_its_check_moves_no_rule(
        self, beside_package: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = beside_package
        site = paths["w"] / "lib"
        site.mkdir()
        done = _swapping_lookup(monkeypatch, site, paths["secret"])
        rules = build_rule_set(
            str(paths["work"]),
            _layout("/opt/py", purelib=str(site), libdir=""),
            write_dirs=(str(paths["w"]),),
        )
        assert done, "the swap never ran"
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) not in _all_paths(rules)

    def test_a_library_root_whose_walk_cannot_finish_is_refused(
        self, beside_package: dict[str, Path]
    ) -> None:
        paths = beside_package
        start = _link_chain(paths["base"], 41, paths["secret"])
        refusal = build_rule_set(
            str(paths["work"]),
            _layout("/opt/py", purelib=str(start), platlib=str(start), libdir=""),
        )
        assert isinstance(refusal, str), refusal
        assert str(start) in refusal and "more than 40 links" in refusal

    def test_an_interpreter_whose_walk_cannot_finish_is_refused(
        self, beside_package: dict[str, Path]
    ) -> None:
        paths = beside_package
        (paths["secret"] / "python3").write_text("")
        start = _link_chain(paths["base"], 41, paths["secret"] / "python3")
        refusal = build_rule_set(
            str(paths["work"]), _layout("/opt/py", executable=str(start))
        )
        assert isinstance(refusal, str), refusal
        assert "interpreter" in refusal and "more than 40 links" in refusal

    def test_a_sys_path_entry_swapped_before_a_second_resolution_moves_no_rule(
        self, beside_package: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = beside_package
        entry = paths["w"] / "src"
        entry.mkdir()
        real_resolve = confinement._real

        def swap_then_resolve(path: str) -> str:
            if path == str(entry) and not entry.is_symlink():
                entry.rmdir()
                entry.symlink_to(paths["secret"])
            return real_resolve(path)

        monkeypatch.setattr(confinement, "_real", swap_then_resolve)
        rules = build_rule_set(
            str(paths["work"]),
            _layout("/opt/py", sys_path=(str(entry),)),
            write_dirs=(str(paths["w"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) not in _all_paths(rules)

    def test_a_link_the_walk_followed_counts_though_it_is_gone_after(
        self, beside_package: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = beside_package
        link = paths["w"] / "src"
        link.symlink_to(paths["secret"])
        real_lookup = sandbox_worker.lookup_entries

        def lookup_then_replace(path: str) -> object:
            answer = real_lookup(path)
            if path == str(link) and link.is_symlink():
                link.unlink()
                link.mkdir()
            return answer

        monkeypatch.setattr(sandbox_worker, "lookup_entries", lookup_then_replace)
        walk = sandbox_worker.link_walk(str(link), (str(paths["w"]),))
        assert walk.rule_path is None
        assert walk.link == str(link)

    def test_the_walk_names_the_links_it_followed(
        self, beside_package: dict[str, Path]
    ) -> None:
        paths = beside_package
        (paths["w"] / "src").symlink_to(paths["secret"])
        walked = sandbox_worker.lookup_entries(str(paths["w"] / "src" / "key"))
        assert not isinstance(walked, str)
        entries, reached, links = walked
        assert links == (str(paths["w"] / "src"),)
        assert reached == str(paths["secret"] / "key")


class TestAnOptionalRuleThroughALinkUnderAnyGrantedPath:
    """A sibling or sys.path entry reached through a link beneath any sent path gets no rule."""

    def test_a_sibling_through_a_link_under_a_read_grant_gets_no_rule(
        self, beside_package: dict[str, Path]
    ) -> None:
        paths = beside_package
        (paths["w"] / "current").symlink_to(paths["secret"])
        (paths["site"] / "latest").symlink_to(paths["w"] / "current")
        rules = build_rule_set(
            str(paths["work"]),
            _site_layout(paths["site"]),
            fairlib_root=str(paths["package"]),
            read_dirs=(str(paths["w"]),),
            bag_paths=(str(paths["w"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) not in _all_paths(rules)

    def test_a_sys_path_entry_through_a_link_under_a_read_grant_gets_no_rule(
        self, beside_package: dict[str, Path]
    ) -> None:
        paths = beside_package
        (paths["w"] / "src").symlink_to(paths["secret"])
        rules = build_rule_set(
            str(paths["work"]),
            _layout("/opt/py", sys_path=(str(paths["w"] / "src"),)),
            read_dirs=(str(paths["w"]),),
            bag_paths=(str(paths["w"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) not in rules.list_dirs

    def test_a_link_under_an_origin_list_dir_alone_does_not_count(
        self, beside_package: dict[str, Path]
    ) -> None:
        paths = beside_package
        (paths["w"] / "current").symlink_to(paths["secret"])
        (paths["site"] / "latest").symlink_to(paths["w"] / "current")
        rules = build_rule_set(
            str(paths["work"]),
            _site_layout(paths["site"]),
            fairlib_root=str(paths["package"]),
            list_dirs=(str(paths["w"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) in rules.read_dirs

    def test_a_sibling_through_a_host_link_under_no_sent_path_keeps_its_rule(
        self, beside_package: dict[str, Path]
    ) -> None:
        paths = beside_package
        (paths["w"] / "current").symlink_to(paths["secret"])
        (paths["site"] / "latest").symlink_to(paths["w"] / "current")
        other = paths["base"] / "other"
        other.mkdir()
        rules = build_rule_set(
            str(paths["work"]),
            _site_layout(paths["site"]),
            fairlib_root=str(paths["package"]),
            read_dirs=(str(other),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) in rules.read_dirs


class TestTheOptionalRuleLinkTestReadsOnlyTheBagsPaths:
    """Origin rules are the child's own code, never a path another dispatch writes."""

    @pytest.fixture
    def linked_site(self, beside_package: dict[str, Path]) -> dict[str, Path]:
        paths = dict(beside_package)
        real = paths["base"] / "store" / "yaml"
        real.mkdir(parents=True)
        (real / "__init__.py").write_text("")
        (paths["site"] / "yaml").symlink_to(real)
        paths["yaml"] = real
        return paths

    def test_a_linked_entry_beside_the_package_in_an_origin_list_dir_keeps_its_rule(
        self, linked_site: dict[str, Path]
    ) -> None:
        paths = linked_site
        rules = build_rule_set(
            str(paths["work"]),
            _site_layout(paths["site"]),
            fairlib_root=str(paths["package"]),
            list_dirs=(str(paths["site"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["yaml"]) in rules.read_dirs

    def test_the_same_entry_under_a_bag_read_grant_gets_no_rule(
        self, linked_site: dict[str, Path]
    ) -> None:
        paths = linked_site
        rules = build_rule_set(
            str(paths["work"]),
            _site_layout(paths["site"]),
            fairlib_root=str(paths["package"]),
            list_dirs=(str(paths["site"]),),
            bag_paths=(str(paths["site"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["yaml"]) not in _all_paths(rules)

    def test_a_linked_sys_path_entry_under_an_origin_read_dir_keeps_its_rule(
        self, beside_package: dict[str, Path]
    ) -> None:
        paths = beside_package
        (paths["w"] / "src").symlink_to(paths["secret"])
        rules = build_rule_set(
            str(paths["work"]),
            _layout("/opt/py", sys_path=(str(paths["w"] / "src"),)),
            read_dirs=(str(paths["w"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) in rules.list_dirs

    def test_a_write_grant_counts_without_being_named_a_bag_path(
        self, linked_site: dict[str, Path]
    ) -> None:
        paths = linked_site
        (paths["w"] / "current").symlink_to(paths["secret"])
        (paths["site"] / "latest").symlink_to(paths["w"] / "current")
        rules = build_rule_set(
            str(paths["work"]),
            _site_layout(paths["site"]),
            fairlib_root=str(paths["package"]),
            write_dirs=(str(paths["w"]),),
        )
        assert isinstance(rules, RuleSet), rules
        assert str(paths["secret"]) not in _all_paths(rules)


class TestTheDirectoryGrantRefusalIsTheRuleSetsOwn:
    """The parent's pre-check on a loader directory is build_rule_set's rule."""

    def test_the_package_itself_is_refused_as_the_rule_set_refuses_it(
        self, tmp_path: Path
    ) -> None:
        layout = _layout("/opt/py")
        refusal = _read_root_refusal(str(FAIRLIB_ROOT), layout)
        assert refusal is not None
        assert str(CONFIG_DIR) in refusal
        assert refusal == build_rule_set(
            str(tmp_path), layout, read_dirs=(str(FAIRLIB_ROOT),)
        )

    def test_a_directory_holding_the_package_is_a_list_root_in_both(
        self, tmp_path: Path
    ) -> None:
        layout = _layout("/opt/py")
        holder = str(FAIRLIB_ROOT.parent)
        assert _read_root_refusal(holder, layout) is None
        rules = build_rule_set(str(tmp_path), layout, read_dirs=(holder,))
        assert isinstance(rules, RuleSet), rules
        assert holder in rules.list_dirs

    def test_a_directory_holding_a_never_granted_tree_is_refused_in_both(
        self, tmp_path: Path
    ) -> None:
        layout = _layout("/opt/py")
        refusal = _read_root_refusal("/dev", layout)
        assert refusal is not None
        assert "/dev/shm" in refusal
        assert refusal == build_rule_set(str(tmp_path), layout, read_dirs=("/dev",))


def _host_loader_directory() -> str:
    directory = os.path.dirname(os.path.realpath(host_loader()))
    if not any(_inside(directory, tree) for tree in confinement._SYSTEM_LIBRARY_TREES):
        pytest.skip("the interpreter's loader lies outside the system library trees")
    return directory


STANDALONE = "/opt/hostedtoolcache/Python/3.12.3/x64"


@pytest.fixture
def split_usr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A host root whose /lib and /usr/lib are separate directories.

    That is the layout of a host whose /usr is not merged. The system
    library trees are the root's, and the twin across /usr is taken inside
    the root.
    """
    root = tmp_path.resolve() / "host"
    for tree in ("lib", "usr/lib"):
        (root / tree / "x86_64-linux-gnu").mkdir(parents=True)
        (root / tree / "x86_64-linux-gnu" / "ld-linux.so.2").write_bytes(b"")
    monkeypatch.setattr(
        confinement,
        "_SYSTEM_LIBRARY_TREES",
        (str(root / "lib"), str(root / "usr" / "lib")),
    )
    twin = confinement._usr_twin
    monkeypatch.setattr(
        confinement,
        "_usr_twin",
        lambda directory: str(root) + twin(directory[len(str(root)) :]),
    )
    return root


class TestALoaderDirectoryOnAHostWhoseUsrIsNotMerged:
    """The loader's directory is granted with its twin across /usr."""

    def test_the_twin_is_the_same_directory_on_the_other_side_of_usr(self) -> None:
        assert confinement._usr_twin("/usr/lib/x") == "/lib/x"
        assert confinement._usr_twin("/lib/x") == "/usr/lib/x"

    @pytest.mark.parametrize("side", ["usr/lib", "lib"])
    def test_both_directories_are_granted(self, split_usr: Path, side: str) -> None:
        loader = split_usr / side / "x86_64-linux-gnu" / "ld-linux.so.2"
        found = loader_directories(str(loader), _layout("/opt/py"))
        both = {
            str(split_usr / "usr" / "lib" / "x86_64-linux-gnu"),
            str(split_usr / "lib" / "x86_64-linux-gnu"),
        }
        assert isinstance(found, tuple)
        assert found[0] == str(loader.parent)
        assert set(found) == both

    def test_a_twin_inside_a_never_granted_tree_is_refused(
        self, split_usr: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        twin = split_usr / "lib" / "x86_64-linux-gnu"
        monkeypatch.setattr(
            sandbox_worker,
            "_NEVER_GRANTED_TREES",
            (*sandbox_worker._NEVER_GRANTED_TREES, str(split_usr / "lib")),
        )
        loader = split_usr / "usr" / "lib" / "x86_64-linux-gnu" / "ld-linux.so.2"
        found = loader_directories(str(loader), _layout("/opt/py"))
        assert isinstance(found, str)
        assert str(twin) in found
        assert "never granted" in found

    def test_a_loader_that_names_a_directory_is_refused(self, split_usr: Path) -> None:
        loader = split_usr / "lib" / "x86_64-linux-gnu"
        found = loader_directories(str(loader), _layout("/opt/py"))
        assert isinstance(found, str)
        assert str(loader) in found
        assert "not a file" in found

    def test_a_loader_that_names_nothing_is_refused(self, split_usr: Path) -> None:
        loader = split_usr / "lib" / "x86_64-linux-gnu" / "missing" / "ld.so"
        found = loader_directories(str(loader), _layout("/opt/py"))
        assert isinstance(found, str)
        assert str(loader) in found
        assert "not a file" in found

    def test_a_relative_loader_is_refused(
        self, split_usr: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(split_usr / "lib" / "x86_64-linux-gnu")
        found = loader_directories("ld-linux.so.2", _layout("/opt/py"))
        assert isinstance(found, str)
        assert "'ld-linux.so.2'" in found
        assert "not an absolute path" in found

    def test_a_loader_that_is_not_a_file_is_refused_even_when_held(
        self, split_usr: Path
    ) -> None:
        loader = split_usr / "lib" / "x86_64-linux-gnu"
        found = loader_directories(
            str(loader), _layout("/opt/py"), held=(str(split_usr / "lib"),)
        )
        assert isinstance(found, str)
        assert "not a file" in found

    def test_a_loader_the_roots_hold_needs_no_directory(self, split_usr: Path) -> None:
        loader = split_usr / "lib" / "x86_64-linux-gnu" / "ld-linux.so.2"
        found = loader_directories(
            str(loader), _layout("/opt/py"), held=(str(split_usr / "lib"),)
        )
        assert found == ()


class TestTheInterpretersOwnLoaderDirectory:
    """An interpreter built apart from the system's reads its loader's directory.

    The system library directory the loader lies in holds the C runtime's
    companions an extension module loads, such as libgcc_s; an interpreter
    whose own library directory is its own tree, as setup-python and uv
    install, is granted it in the child.
    """

    def test_the_current_layout_names_the_interpreters_loader(self) -> None:
        loader = InterpreterLayout.current().loader
        assert loader
        assert os.path.realpath(loader) == host_loader()

    def test_a_standalone_interpreter_reads_its_loaders_directory(
        self, tmp_path: Path
    ) -> None:
        directory = _host_loader_directory()
        layout = _layout(STANDALONE, loader=host_loader())
        assert directory in library_roots(layout)
        rules = build_rule_set(str(tmp_path), layout)
        assert isinstance(rules, RuleSet), rules
        assert directory in rules.read_dirs
        for path in _all_paths(rules):
            assert path not in ("/", "/usr"), path

    @pytest.mark.parametrize("side", ["usr/lib", "lib"])
    def test_a_standalone_interpreter_reads_the_twin_across_usr(
        self, split_usr: Path, side: str
    ) -> None:
        loader = split_usr / side / "x86_64-linux-gnu" / "ld-linux.so.2"
        roots = library_roots(_layout(STANDALONE, loader=str(loader)))
        assert str(split_usr / "usr" / "lib" / "x86_64-linux-gnu") in roots
        assert str(split_usr / "lib" / "x86_64-linux-gnu") in roots

    def test_a_loader_outside_the_system_library_trees_adds_nothing(
        self, tmp_path: Path
    ) -> None:
        loader = tmp_path / "private" / "ld-private.so"
        loader.parent.mkdir()
        loader.write_bytes(b"")
        layout = _layout(STANDALONE, loader=str(loader))
        assert library_paths(layout) == library_paths(_layout(STANDALONE))

    @pytest.mark.parametrize("loader", ["/ld-linux.so.2", "/usr/ld-linux.so.2"])
    def test_a_whole_system_root_is_never_the_loaders_grant(self, loader: str) -> None:
        layout = _layout(STANDALONE, loader=loader)
        assert library_paths(layout) == library_paths(_layout(STANDALONE))

    def test_a_loader_that_is_not_a_file_adds_nothing(self) -> None:
        directory = _host_loader_directory()
        for loader in (directory, os.path.join(directory, "fairlib-no-such-ld.so")):
            layout = _layout(STANDALONE, loader=loader)
            assert library_paths(layout) == library_paths(_layout(STANDALONE))

    def test_a_loader_the_library_roots_hold_adds_nothing(self) -> None:
        directory = _host_loader_directory()
        layout = _layout(STANDALONE, libdir=directory, loader=host_loader())
        assert library_paths(layout) == library_paths(
            _layout(STANDALONE, libdir=directory)
        )

    def test_a_loader_directory_no_read_root_may_be_is_not_granted(self) -> None:
        _host_loader_directory()
        layout = _layout(STANDALONE, loader=host_loader())
        assert library_paths(layout, refuse=_no_read_root_may_be) == library_paths(
            _layout(STANDALONE)
        )


class TestWhyTheInterpretersLoaderDirectoryIsNotGranted:
    """interpreter_loader_refusal names what library_paths leaves out, or None."""

    def test_no_reason_when_the_library_roots_hold_the_loader(self) -> None:
        directory = _host_loader_directory()
        layout = _layout(STANDALONE, libdir=directory, loader=host_loader())
        assert interpreter_loader_refusal(layout) is None

    def test_no_reason_when_the_loaders_directory_is_granted(self) -> None:
        directory = _host_loader_directory()
        layout = _layout(STANDALONE, loader=host_loader())
        assert directory in library_paths(layout)
        assert interpreter_loader_refusal(layout) is None

    def test_no_reason_for_an_interpreter_that_names_no_loader(self) -> None:
        assert interpreter_loader_refusal(_layout(STANDALONE)) is None

    def test_no_reason_for_the_running_interpreter(self) -> None:
        layout = InterpreterLayout.current()
        assert interpreter_loader_refusal(layout) is None

    def test_a_loader_outside_the_system_library_trees_is_named(
        self, tmp_path: Path
    ) -> None:
        loader = tmp_path / "private" / "ld-private.so"
        loader.parent.mkdir()
        loader.write_bytes(b"")
        layout = _layout(STANDALONE, loader=str(loader))
        reason = interpreter_loader_refusal(layout)
        assert reason is not None
        assert str(loader) in reason
        assert "outside the system library directories" in reason
        assert library_paths(layout) == library_paths(_layout(STANDALONE))

    def test_a_loader_that_is_not_a_file_is_named(self) -> None:
        directory = _host_loader_directory()
        layout = _layout(STANDALONE, loader=directory)
        reason = interpreter_loader_refusal(layout)
        assert reason is not None and "not a file" in reason

    def test_a_directory_the_read_roots_refuse_is_named(self) -> None:
        directory = _host_loader_directory()
        layout = _layout(STANDALONE, loader=host_loader())
        reason = interpreter_loader_refusal(layout, refuse=_no_read_root_may_be)
        assert reason is not None
        assert directory in reason and "is never granted" in reason
        assert directory not in library_paths(layout, refuse=_no_read_root_may_be)

    def test_the_grant_and_the_reason_come_from_one_answer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        refusals: list[str] = []

        def refusing(
            loader: str, layout: object, held: object = (), *, refuse: object
        ) -> str:
            refusals.append(f"it is loaded by {loader}, refusal {len(refusals)}")
            return refusals[-1]

        monkeypatch.setattr(confinement, "loader_directories", refusing)
        layout = _layout(STANDALONE, loader=host_loader())
        assert library_paths(layout) == library_paths(_layout(STANDALONE))
        reason = interpreter_loader_refusal(layout)
        assert reason is not None and reason == refusals[-1]
        assert reason.startswith(f"it is loaded by {host_loader()}, refusal")

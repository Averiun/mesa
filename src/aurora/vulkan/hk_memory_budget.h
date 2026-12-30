/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

/* Reserve max(1 GiB, 2% of RAM) of system memory for the kernel and desktop.
 * Refuse allocations of 1 MiB or more that would dip below this reserve.
 * When swap or RAM-backed zram is active, full swap credit applies while
 * physical MemAvailable is at or above reserve / 64 (16 MiB at the 1 GiB
 * reserve floor). Between reserve / 256 (4 MiB) and reserve / 64 (16 MiB),
 * swap credit tapers smoothly to zero so a brief physical-RAM dip during an
 * allocation burst does not discontinuously drop gigabytes of swap credit
 * while still progressively tightening admission and VK_EXT_memory_budget.
 * At or below reserve / 256 (4 MiB at the 1 GiB reserve floor), all swap
 * credit is withheld to protect against unswappable pinned-RAM exhaustion.
 */
#define HK_MEMORY_RESERVE_MIN             (UINT64_C(1) << 30)
#define HK_MEMORY_CHECK_MIN               (UINT64_C(1) << 20)
#define HK_MEMORY_PHYSICAL_FLOOR_DIV      64u
#define HK_MEMORY_PHYSICAL_HARD_FLOOR_DIV 256u

/* Runtime status socket exposed while aurora-pagerd.service is active, and
 * Linux's Unix-domain socket table used as a fallback when a mount-namespaced
 * sandbox hides /run/aurora-pagerd. */
#define HK_DYNAMIC_SWAP_SOCKET_PATH "/run/aurora-pagerd/status.sock"
#define HK_PROC_NET_UNIX_PATH       "/proc/net/unix"

/* Cache resolved cgroup v2 hierarchy mounts for 1 s so frequent budget
 * queries skip re-parsing /proc/self/cgroup and /proc/self/mountinfo
 * (kernel show_mountinfo) while still reading live memory.max /
 * memory.current counters.
 */
#define HK_CGROUP_HIERARCHY_CACHE_TTL_NS (INT64_C(1000) * 1000 * 1000)
#define HK_CGROUP_CACHE_MAX_MOUNTS       4u

struct hk_cgroup_mount_entry {
   char mount[PATH_MAX];
   char relative[PATH_MAX];
};

struct hk_cgroup_memory_cache {
   bool valid;
   bool overflow;
   int64_t resolved_ns;
   unsigned count;
   struct hk_cgroup_mount_entry entries[HK_CGROUP_CACHE_MAX_MOUNTS];
};

/* Return the smallest remaining hard memory limit in the calling process's
 * cgroup v2 ancestry. The proc paths are arguments so host tests can use a
 * synthetic hierarchy without changing the host's cgroups. */
bool hk_get_cgroup_memory_available(const char *proc_cgroup,
                                  const char *proc_mountinfo,
                                  uint64_t *available);

/* Like hk_get_cgroup_memory_available(), using caller-owned hierarchy cache
 * state and an explicit monotonic timestamp now_ns (in nanoseconds). */
bool hk_get_cgroup_memory_available_cached(struct hk_cgroup_memory_cache *cache,
                                           const char *proc_cgroup,
                                           const char *proc_mountinfo,
                                           int64_t now_ns,
                                           uint64_t *available);

/* Query current total and free swap space in bytes (including RAM-backed zram). */
bool hk_get_total_swap_memory(uint64_t *swap_total);
bool hk_get_free_swap_memory(uint64_t *swap_free);

/* Return whether a dynamic on-demand swap daemon (such as aurora-pagerd) is
 * actively listening on socket_path, falling back to proc_net_unix when
 * socket_path is hidden or blocked inside a sandbox. The paths are arguments
 * so host unit tests can exercise live/stale sockets and synthetic socket
 * tables without touching /run. */
bool hk_dynamic_swap_daemon_active(const char *socket_path,
                                   const char *proc_net_unix);

/* Compute the free-memory reserve max(1 GiB, 2% of RAM) for total_ram bytes. */
uint64_t hk_memory_reserve_for_total(uint64_t total_ram);

/* Compute effective available memory for UMA GPU budgeting and admission.
 * Preserves raw avail_ram on swapless hosts (swap_free == 0) or when physical
 * MemAvailable has dropped to or below the hard physical RAM floor
 * (reserve / 256). Above reserve / 64, credits at most two-thirds of swap_free
 * (accounting for ~2.5-3:1 zram/wkdm compression overhead) and at most
 * two-thirds of currently occupied physical RAM, so swap credit never
 * over-promises physical RAM. Between reserve / 256 and reserve / 64, swap
 * credit tapers smoothly to zero to avoid a discontinuous budget cliff on
 * transient physical-RAM dips. */
uint64_t hk_effective_available_memory(uint64_t avail_ram, uint64_t swap_free,
                                       uint64_t total_ram);

/* Pure admission helper for hk_system_memory_fits(): returns whether a new
 * GPU allocation of alloc_size bytes fits while keeping the reserve margin. */
bool hk_system_memory_budget_allows(uint64_t alloc_size, uint64_t avail_ram,
                                    uint64_t swap_free, uint64_t total_ram);

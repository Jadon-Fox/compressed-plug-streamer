# Mojo 1.0 In-Layer Baked + WAYS=16 2-Bit SRRIP CacheArena + SpillArena,
# W=8 Recency Bitset, Continuous Interior Costate Validator, and Pointer Miss-Delta Reconciler.
# Zero runtime heavy-hitter sidecars: baked columns live directly inside the layer (bit 31 of col_map).

from .bitplane import CPS_TIER0_BASE_4B, CPS_TIER1_PROG_8B

comptime CPS_CACHE_WAYS = 16
comptime CPS_INTERIOR_S_FLOOR = Float32(0.01)
comptime CPS_INTERIOR_S_CAP = Float32(0.99)
comptime CPS_COL_BAKED_FLAG = UInt32(0x80000000)


@fieldwise_init
struct ChannelPlanEntry(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var col_k: Int32
    var tier: Int32
    var is_hot_w8: UInt8


@fieldwise_init
struct InteriorCalibEntry(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var layer_id: UInt16
    var linear_role: UInt16
    var costate_g: Float32
    var share_exact: Float32
    var share_prog8: Float32
    var baked_col_fraction: Float32


def validate_interior_calib(entry: InteriorCalibEntry) raises:
    if entry.costate_g <= Float32(0.0):
        raise Error("BANG_BANG_REJECTED_EXIT_3: costate_g must be strictly positive")
    if entry.share_exact < CPS_INTERIOR_S_FLOOR or entry.share_exact > CPS_INTERIOR_S_CAP:
        raise Error("BANG_BANG_REJECTED_EXIT_3: share_exact outside continuous interior [0.01, 0.99]")
    if entry.share_prog8 < Float32(0.0) or (entry.share_exact + entry.share_prog8) > CPS_INTERIOR_S_CAP:
        raise Error("BANG_BANG_REJECTED_EXIT_3: combined share reaches or exceeds 1.0 bang-bang cliff")
    if entry.baked_col_fraction < Float32(0.0) or entry.baked_col_fraction > Float32(1.0):
        raise Error("BANG_BANG_REJECTED_EXIT_3: invalid baked_col_fraction")


struct RecencyBitsetW8(Movable):
    var cols_k: Int
    var history: List[UInt8]

    def __init__(out self, cols_k: Int):
        self.cols_k = cols_k
        self.history = List[UInt8](length=cols_k, fill=UInt8(0))

    def step(mut self, plan: Span[ChannelPlanEntry, _]):
        for k in range(self.cols_k):
            self.history[k] = self.history[k] << UInt8(1)
        for i in range(len(plan)):
            var k = Int(plan[i].col_k)
            if k >= 0 and k < self.cols_k and Int(plan[i].tier) >= CPS_TIER1_PROG_8B:
                self.history[k] = self.history[k] | UInt8(1)

    def hot_channel_count(self, min_hits: Int) -> Int:
        var cnt = 0
        for k in range(self.cols_k):
            var v = self.history[k]
            var pop = 0
            while v != UInt8(0):
                pop += Int(v & UInt8(1))
                v >>= UInt8(1)
            if pop >= min_hits:
                cnt += 1
        return cnt


struct SrripArenaW16(Movable):
    var num_sets: Int
    var spill_cap: Int
    var tags: List[UInt64]
    var tiers: List[Int32]
    var rrpv: List[UInt8]
    var pinned: List[Bool]
    var hits: Int
    var misses: Int
    var spill_allocs: Int
    var pin_conflicts: Int

    def __init__(out self, num_sets: Int, spill_cap: Int):
        self.num_sets = num_sets
        self.spill_cap = spill_cap
        var total = num_sets * CPS_CACHE_WAYS
        self.tags = List[UInt64](length=total, fill=UInt64(0xFFFFFFFFFFFFFFFF))
        self.tiers = List[Int32](length=total, fill=Int32(0))
        self.rrpv = List[UInt8](length=total, fill=UInt8(3))
        self.pinned = List[Bool](length=total, fill=False)
        self.hits = 0
        self.misses = 0
        self.spill_allocs = 0
        self.pin_conflicts = 0

    def _select_srrip_victim(mut self, base: Int) -> Int:
        for w in range(CPS_CACHE_WAYS):
            if (not self.pinned[base + w]) and self.tags[base + w] == UInt64(0xFFFFFFFFFFFFFFFF):
                return w
        for _ in range(4):
            var has_unpinned = False
            for w in range(CPS_CACHE_WAYS):
                if not self.pinned[base + w]:
                    has_unpinned = True
                    if self.rrpv[base + w] >= UInt8(3):
                        return w
            if not has_unpinned:
                return -1
            for w in range(CPS_CACHE_WAYS):
                if (not self.pinned[base + w]) and self.rrpv[base + w] < UInt8(3):
                    self.rrpv[base + w] += UInt8(1)
        return -1

    def stage_plan_for_linear(
        mut self,
        linear_uid: UInt16,
        col_map: Span[UInt32, _],
        plan: Span[ChannelPlanEntry, _],
    ):
        var pinned_slots = List[Int]()
        var spill_used = 0

        for i in range(len(plan)):
            var k = Int(plan[i].col_k)
            var req_tier = plan[i].tier
            if Int(req_tier) <= CPS_TIER0_BASE_4B or k < 0 or k >= len(col_map):
                continue

            # Columns baked directly into the layer carry zero plugs and skip the arena completely
            if (col_map[k] & CPS_COL_BAKED_FLAG) != UInt32(0):
                continue

            var f = UInt64(col_map[k])
            var tag = (UInt64(linear_uid) << UInt64(32)) | f
            var set_idx = Int((tag * UInt64(0x9E3779B185EBCA87)) % UInt64(self.num_sets))
            var base = set_idx * CPS_CACHE_WAYS

            var hit_way = -1
            for w in range(CPS_CACHE_WAYS):
                if self.tags[base + w] == tag:
                    hit_way = w
                    break

            if hit_way >= 0:
                var slot = base + hit_way
                self.pinned[slot] = True
                self.rrpv[slot] = UInt8(0)
                pinned_slots.append(slot)
                if self.tiers[slot] >= req_tier:
                    self.hits += 1
                else:
                    self.misses += 1
                    self.tiers[slot] = req_tier
            else:
                var victim_way = self._select_srrip_victim(base)
                if victim_way >= 0:
                    self.misses += 1
                    var slot = base + victim_way
                    self.tags[slot] = tag
                    self.tiers[slot] = req_tier
                    self.pinned[slot] = True
                    self.rrpv[slot] = UInt8(1) if plan[i].is_hot_w8 != UInt8(0) else UInt8(2)
                    pinned_slots.append(slot)
                elif spill_used < self.spill_cap:
                    self.misses += 1
                    self.spill_allocs += 1
                    spill_used += 1
                else:
                    self.pin_conflicts += 1

        for idx in range(len(pinned_slots)):
            self.pinned[pinned_slots[idx]] = False


def reconcile_pointer_miss_delta(
    cols_k: Int,
    pred_plan: Span[ChannelPlanEntry, _],
    exact_plan: Span[ChannelPlanEntry, _],
) -> Tuple[List[ChannelPlanEntry], Int]:
    var staged = List[Int32](length=cols_k, fill=Int32(CPS_TIER0_BASE_4B))
    for i in range(len(pred_plan)):
        var k = Int(pred_plan[i].col_k)
        if k >= 0 and k < cols_k and pred_plan[i].tier > staged[k]:
            staged[k] = pred_plan[i].tier

    var delta = List[ChannelPlanEntry]()
    var hits = 0
    for i in range(len(exact_plan)):
        var k = Int(exact_plan[i].col_k)
        if k < 0 or k >= cols_k:
            continue
        if staged[k] >= exact_plan[i].tier:
            hits += 1
        else:
            delta.append(exact_plan[i])
    return (delta^, hits)

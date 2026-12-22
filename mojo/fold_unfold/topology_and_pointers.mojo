# Mojo 1.0 Two-Boundary WAYS=16 CacheArena + SpillArena, W=8 Recency Bitset,
# G-FOLD Continuous Interior Costate Validator, and Birddog Miss-Delta Reconciler.

from .bitplane import FU_TIER0_FOLD_4B, FU_TIER1_PROG_8B

comptime FU_CACHE_WAYS = 16
comptime FU_GFOLD_S_FLOOR = Float32(0.01)
comptime FU_GFOLD_S_CAP = Float32(0.99)


@fieldwise_init
struct ChannelPlanEntry(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var col_k: Int32
    var tier: Int32


@fieldwise_init
struct GFoldInteriorEntry(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var layer_id: UInt16
    var linear_class: UInt16
    var costate_g: Float32
    var share_exact: Float32
    var share_prog8: Float32


def validate_gfold_interior(entry: GFoldInteriorEntry) raises:
    if entry.costate_g <= Float32(0.0):
        raise Error("BANG_BANG_REJECTED: costate_g must be strictly positive")
    if entry.share_exact < FU_GFOLD_S_FLOOR or entry.share_exact > FU_GFOLD_S_CAP:
        raise Error("BANG_BANG_REJECTED: share_exact outside continuous interior [0.01, 0.99]")
    if entry.share_prog8 < Float32(0.0) or (entry.share_exact + entry.share_prog8) > FU_GFOLD_S_CAP:
        raise Error("BANG_BANG_REJECTED: combined share reaches or exceeds 1.0 bang-bang cliff")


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
            if k >= 0 and k < self.cols_k and Int(plan[i].tier) >= FU_TIER1_PROG_8B:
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


struct SetAssociativeArenaW16(Movable):
    var num_sets: Int
    var spill_cap: Int
    var tags: List[UInt64]
    var tiers: List[Int32]
    var pinned: List[Bool]
    var lru: List[UInt64]
    var clock: UInt64
    var hits: Int
    var misses: Int
    var spill_allocs: Int
    var pin_conflicts: Int

    def __init__(out self, num_sets: Int, spill_cap: Int):
        self.num_sets = num_sets
        self.spill_cap = spill_cap
        var total = num_sets * FU_CACHE_WAYS
        self.tags = List[UInt64](length=total, fill=UInt64(0xFFFFFFFFFFFFFFFF))
        self.tiers = List[Int32](length=total, fill=Int32(0))
        self.pinned = List[Bool](length=total, fill=False)
        self.lru = List[UInt64](length=total, fill=UInt64(0))
        self.clock = UInt64(1)
        self.hits = 0
        self.misses = 0
        self.spill_allocs = 0
        self.pin_conflicts = 0

    def stage_plan_for_layer(mut self, layer_id: UInt16, plan: Span[ChannelPlanEntry, _]):
        var pinned_slots = List[Int]()
        var spill_used = 0

        for i in range(len(plan)):
            var k = Int(plan[i].col_k)
            var req_tier = plan[i].tier
            if Int(req_tier) <= FU_TIER0_FOLD_4B:
                continue

            var tag = (UInt64(layer_id) << UInt64(32)) | UInt64(k)
            var set_idx = Int((tag * UInt64(0x9E3779B185EBCA87)) % UInt64(self.num_sets))
            var base = set_idx * FU_CACHE_WAYS

            var hit_way = -1
            var victim_way = -1
            var oldest = UInt64(0xFFFFFFFFFFFFFFFF)

            for w in range(FU_CACHE_WAYS):
                var slot = base + w
                if self.tags[slot] == tag:
                    hit_way = w
                    break
                if (not self.pinned[slot]) and self.lru[slot] < oldest:
                    oldest = self.lru[slot]
                    victim_way = w

            if hit_way >= 0:
                var slot = base + hit_way
                self.pinned[slot] = True
                self.lru[slot] = self.clock
                self.clock += UInt64(1)
                pinned_slots.append(slot)
                if self.tiers[slot] >= req_tier:
                    self.hits += 1
                else:
                    self.misses += 1
                    self.tiers[slot] = req_tier
            elif victim_way >= 0:
                self.misses += 1
                var slot = base + victim_way
                self.tags[slot] = tag
                self.tiers[slot] = req_tier
                self.pinned[slot] = True
                self.lru[slot] = self.clock
                self.clock += UInt64(1)
                pinned_slots.append(slot)
            elif spill_used < self.spill_cap:
                self.misses += 1
                self.spill_allocs += 1
                spill_used += 1
            else:
                self.pin_conflicts += 1

        # Release transient plug pins immediately before nonlinear deadline
        for idx in range(len(pinned_slots)):
            self.pinned[pinned_slots[idx]] = False


def reconcile_birddog_miss_delta(
    cols_k: Int,
    pred_plan: Span[ChannelPlanEntry, _],
    exact_plan: Span[ChannelPlanEntry, _],
) -> Tuple[List[ChannelPlanEntry], Int]:
    var staged = List[Int32](length=cols_k, fill=Int32(FU_TIER0_FOLD_4B))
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

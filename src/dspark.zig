const std = @import("std");
const specs = @import("specs.zig");
const Arch = specs.Arch;

/// Adaptive & fixed speculative draft-depth controller tuned for Inkling 2 DSpark on M5 Ultra.
/// Tracks conditional per-position acceptance probabilities p[0..6] and measured GPU cycle times
/// t_ms[0..7], picking argmax_d E[emitted_tokens(d)] / E[cycle_ms(d)].
pub const DepthController = struct {
    max_depth: u32 = Arch.dspark_max_drafts,
    fixed_depth: ?u32 = null,
    cur_depth: u32 = 5,
    /// Conditional acceptance probability at draft position j (0..6) given 0..j-1 accepted.
    cond_p: [Arch.dspark_max_drafts]f32 = .{ 0.82, 0.76, 0.72, 0.68, 0.62, 0.55, 0.50 },
    seen: [Arch.dspark_max_drafts]bool = .{ true, false, false, false, false, false, false },
    /// Measured baseline L=1 step time scale (ms), updated smoothly from any depth `d`
    /// via `relCost(d)` so unvisited depths never suffer from stale optimistic priors.
    base_ms_est: f32 = 11.0,
    cycles: u64 = 0,
    total_drafted: u64 = 0,
    total_accepted: u64 = 0,
    depth_hist: [Arch.dspark_max_drafts + 1]u64 = @splat(0),

    /// Calibrated M5 Ultra relative cycle latency: d=0 -> 1.00, d>=1 -> 1.15 + 0.092 * d
    /// (accounts for DSpark fixed 3-layer block forward + linear verify cost per draft token).
    inline fn relCost(d: u32) f32 {
        if (d == 0) return 1.0;
        return 1.15 + 0.092 * @as(f32, @floatFromInt(d));
    }

    pub fn init(fixed_depth: ?u32, max_depth: u32) DepthController {
        const clamped_max = @min(max_depth, @as(u32, Arch.dspark_max_drafts));
        return .{
            .max_depth = clamped_max,
            .fixed_depth = if (fixed_depth) |fd| @min(fd, clamped_max) else null,
            .cur_depth = if (fixed_depth) |fd| @min(fd, clamped_max) else @min(@as(u32, 4), clamped_max),
        };
    }

    pub fn nextDepth(self: *const DepthController) u32 {
        if (self.fixed_depth) |fd| return fd;
        return self.cur_depth;
    }

    pub fn recordCycle(self: *DepthController, depth_used: u32, accepted: u32, elapsed_ms: f32) void {
        self.cycles += 1;
        self.total_drafted += depth_used;
        self.total_accepted += accepted;
        if (depth_used <= Arch.dspark_max_drafts) {
            self.depth_hist[depth_used] += 1;
            const implied_base = elapsed_ms / relCost(depth_used);
            self.base_ms_est = 0.85 * self.base_ms_est + 0.15 * implied_base;
        }

        if (self.fixed_depth != null or depth_used == 0) return;

        const alpha: f32 = 0.14;
        // Positions 0 .. accepted-1 succeeded; position `accepted` (if < depth_used) failed.
        var j: u32 = 0;
        while (j < depth_used) : (j += 1) {
            if (j > accepted) break;
            const hit: f32 = if (j < accepted) 1.0 else 0.0;
            if (!self.seen[j]) {
                self.cond_p[j] = 0.5 * self.cond_p[if (j > 0) j - 1 else 0] + 0.5 * hit;
                self.seen[j] = true;
            } else {
                self.cond_p[j] = (1.0 - alpha) * self.cond_p[j] + alpha * hit;
            }
        }

        // Periodic exploration probe every 20 cycles when all drafted tokens were accepted.
        if ((self.cycles % 20 == 0) and self.cur_depth < self.max_depth and accepted == depth_used) {
            self.cur_depth = @min(self.cur_depth + 2, self.max_depth);
            return;
        }

        // Pick depth d in min_d..max_depth maximizing expected tok / relative cycle cost.
        const min_d: u32 = if (self.max_depth >= 2 and self.cond_p[0] >= 0.25) 2 else 0;
        var best_d: u32 = @max(self.cur_depth, min_d);
        var best_score: f32 = 0.0;
        var cur_score: f32 = 0.0;

        var expected_tokens: f32 = 1.0;
        var survival: f32 = 1.0;
        var d: u32 = 0;
        while (d <= self.max_depth) : (d += 1) {
            if (d > 0) {
                const p_d = if (self.seen[d - 1])
                    self.cond_p[d - 1]
                else
                    self.cond_p[if (d >= 2) d - 2 else 0] * 0.88;
                survival *= p_d;
                expected_tokens += survival;
            }
            if (d >= min_d) {
                const score = expected_tokens / relCost(d);
                if (d == self.cur_depth) cur_score = score;
                if (score > best_score) {
                    best_score = score;
                    best_d = d;
                }
            }
        }

        if (self.cur_depth < min_d or best_score > cur_score * 1.02) {
            self.cur_depth = best_d;
        }
    }

    pub fn meanTokensPerCycle(self: *const DepthController) f64 {
        if (self.cycles == 0) return 1.0;
        return @as(f64, @floatFromInt(self.cycles + self.total_accepted)) / @as(f64, @floatFromInt(self.cycles));
    }

    pub fn acceptRate(self: *const DepthController) f64 {
        if (self.total_drafted == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_accepted)) / @as(f64, @floatFromInt(self.total_drafted));
    }
};

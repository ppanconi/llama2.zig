const std = @import("std");

pub const Sampler = struct {
    allocator: std.mem.Allocator,
    probindex: []ProbIndex,
    vocab_size: usize,
    temperature: f32,
    topp: f32,
    rng_state: u64,

    pub const ProbIndex = struct {
        prob: f32,
        index: usize,

        /// Compare candidates by descending probability, matching run.c.
        pub fn compare(_: void, a: ProbIndex, b: ProbIndex) bool {
            return a.prob > b.prob;
        }
    };

    pub const InitError = std.mem.Allocator.Error || error{InvalidSampler};
    pub const SampleError = error{InvalidLogits};

    /// Allocate a reusable top-p workspace for vocab_size candidates.
    /// Reject zero vocab_size, negative/nonfinite temperature, topp outside
    /// [0, 1] or nonfinite, and a zero seed with InvalidSampler.
    /// The caller resolves a CLI seed of zero before calling init.
    /// Propagate OutOfMemory and release partial allocations on failure.
    pub fn init(
        allocator: std.mem.Allocator,
        vocab_size: usize,
        temperature: f32,
        topp: f32,
        seed: u64,
    ) InitError!Sampler {
        if (vocab_size == 0 or seed == 0 or
            !std.math.isFinite(temperature) or temperature < 0 or
            !std.math.isFinite(topp) or topp < 0 or topp > 1) return error.InvalidSampler;

        const p = try allocator.alloc(ProbIndex, vocab_size);
        return .{ .allocator = allocator, .vocab_size = vocab_size, .temperature = temperature, .topp = topp, .rng_state = seed, .probindex = p };
    }

    /// Return the next token ID without allocating memory.
    /// Reject a length different from vocab_size or any nonfinite logit with
    /// InvalidLogits, leaving both logits and RNG state unchanged on error.
    /// At temperature zero, return the first maximum without changing logits
    /// or advancing the RNG. Otherwise replace logits with softmax probabilities
    /// at the configured temperature and consume one random_f32 draw.
    /// Use the run.c xorshift64* generator, including wrapping multiplication.
    /// topp=0 or topp=1 samples the full distribution. For 0<topp<1, sample
    /// from the descending probability prefix whose sum first exceeds topp
    /// (or all candidates if none does), retaining the boundary token.
    pub fn sample(self: *Sampler, logits: []f32) SampleError!usize {
        if (logits.len != self.vocab_size) return error.InvalidLogits;
        // Validate every logit before modifying the input or advancing the RNG.
        for (logits) |logit| {
            if (!std.math.isFinite(logit)) return error.InvalidLogits;
        }

        if (self.temperature == 0) {
            return sample_argmax(logits);
        } else {
            for (logits) |*l| l.* /= self.temperature;
            try softmax(logits);
            const rand = random_f32(&self.rng_state);
            if (self.topp <= 0 or self.topp >= 1) {
                return sample_mult(logits, rand);
            } else {
                return sample_topp(logits, self.topp, self.probindex, rand);
            }
        }
    }

    /// Release the workspace owned by this instance. Do not copy an owning Sampler.
    pub fn deinit(self: *Sampler) void {
        self.allocator.free(self.probindex);
        self.* = undefined;
    }

    /// Return the high 32 bits of the xorshift64* output, matching run.c.
    pub fn random_u32(state: *u64) u32 {
        state.* ^= state.* >> 12;
        state.* ^= state.* << 25;
        state.* ^= state.* >> 27;
        return @intCast((state.* *% 0x2545F4914F6CDD1D) >> 32);
    }

    /// Return a random f32 in [0, 1), matching run.c.
    pub fn random_f32(state: *u64) f32 {
        return @as(f32, @floatFromInt(random_u32(state) >> 8)) / 16777216.0;
    }

    pub fn sample_mult(probabilities: []f32, random: f32) usize {
        // sample index from probabilities (they must sum to 1!)
        // coin is a random number in [0, 1), usually from random_f32()
        var sum: f32 = 0;
        for (probabilities, 0..) |p, i| {
            sum += p;
            if (sum > random) {
                return i;
            }
        }
        return probabilities.len - 1;
    }

    pub fn sample_topp(probabilities: []const f32, topp: f32, probindex: []ProbIndex, coin: f32) usize {
        // A single token is always selected; avoid dividing by n - 1.
        if (probabilities.len == 1) return 0;

        // Discard candidates too small to belong to the nucleus.
        const cutoff = (1.0 - topp) / @as(f32, @floatFromInt(probabilities.len - 1));
        var n0: usize = 0;
        for (probabilities, 0..) |prob, i| {
            if (prob >= cutoff) {
                probindex[n0] = .{ .prob = prob, .index = i };
                n0 += 1;
            }
        }
        const candidates = probindex[0..n0];
        std.mem.sort(ProbIndex, candidates, {}, ProbIndex.compare);

        // Retain the boundary token that first takes the cumulative mass above topp.
        var cumulative_prob: f32 = 0;
        var last_idx = n0 - 1;
        for (candidates, 0..) |candidate, i| {
            cumulative_prob += candidate.prob;
            if (cumulative_prob > topp) {
                last_idx = i;
                break;
            }
        }

        // Sample proportional to the retained probability mass.
        const r = coin * cumulative_prob;
        var cdf: f32 = 0;
        for (candidates[0 .. last_idx + 1]) |candidate| {
            cdf += candidate.prob;
            if (r < cdf) return candidate.index;
        }
        return candidates[last_idx].index; // rounding fallback
    }

    pub fn sample_argmax(logits: []f32) SampleError!usize {
        var max_id: usize = 0;
        var max_v = logits[0];
        for (logits, 0..) |logit, i| {
            if (!std.math.isFinite(logit)) return error.InvalidLogits;
            if (logit > max_v) {
                max_v = logit;
                max_id = i;
            }
        }
        return max_id;
    }

    pub fn softmax(logits: []f32) SampleError!void {
        const max_v = logits[try sample_argmax(logits)];
        var sum: f32 = 0;
        for (logits) |*l| {
            l.* = @exp(l.* - max_v);
            sum += l.*;
        }
        for (logits) |*l| {
            l.* /= sum;
        }
    }
};

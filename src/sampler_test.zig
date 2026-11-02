const std = @import("std");
const Sampler = @import("sampler.zig").Sampler;
const testing = std.testing;

fn checkInitialized(allocator: std.mem.Allocator) !void {
    var sampler = try Sampler.init(allocator, 4, 0.75, 0.9, 42);
    defer sampler.deinit();
    try testing.expectEqual(@as(usize, 4), sampler.vocab_size);
    try testing.expectEqual(@as(usize, 4), sampler.probindex.len);
    try testing.expectEqual(@as(f32, 0.75), sampler.temperature);
    try testing.expectEqual(@as(f32, 0.9), sampler.topp);
    try testing.expectEqual(@as(u64, 42), sampler.rng_state);
}

fn expectInvalidConfig(vocab_size: usize, temperature: f32, topp: f32, seed: u64) !void {
    // Validation must precede allocation, even when no memory is available.
    var allocator = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    if (Sampler.init(allocator.allocator(), vocab_size, temperature, topp, seed)) |value| {
        var sampler = value;
        defer sampler.deinit();
        return error.TestExpectedError;
    } else |err| {
        try testing.expectEqual(error.InvalidSampler, err);
    }
    try testing.expect(!allocator.has_induced_failure);
}

test "Sampler init stores configuration and releases memory at every allocation failure" {
    try testing.checkAllAllocationFailures(testing.allocator, checkInitialized, .{});
}

test "Sampler init rejects invalid configuration before allocating" {
    try expectInvalidConfig(0, 1, 0.9, 42);
    try expectInvalidConfig(4, 1, 0.9, 0);
    for ([_]f32{ -1, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |temperature| {
        try expectInvalidConfig(4, temperature, 0.9, 42);
    }
    for ([_]f32{ -0.1, 1.1, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |topp| {
        try expectInvalidConfig(4, 1, topp, 42);
    }
}

test "Sampler greedy selects the first maximum without changing logits or RNG" {
    var sampler = try Sampler.init(testing.allocator, 4, 0, 0.9, 42);
    defer sampler.deinit();
    const original = [_]f32{ -8, -2, -2, -5 };
    var logits = original;
    try testing.expectEqual(@as(usize, 1), try sampler.sample(&logits));
    try testing.expectEqualSlices(f32, &original, &logits);
    try testing.expectEqual(@as(u64, 42), sampler.rng_state);
}

test "Sampler handles a one-token vocabulary in every mode" {
    for ([_]f32{ 0, 1 }) |temperature| {
        for ([_]f32{ 0, 0.8, 1 }) |topp| {
            var sampler = try Sampler.init(testing.allocator, 1, temperature, topp, 42);
            defer sampler.deinit();
            var logits = [_]f32{-7};
            try testing.expectEqual(@as(usize, 0), try sampler.sample(&logits));
            if (temperature > 0) try testing.expectEqual(@as(f32, 1), logits[0]);
        }
    }
}

test "Sampler full distribution matches run.c seeded draws with top-p disabled" {
    // Independent golden sequence: xorshift64* seeded with 42, taking its
    // high 24 output bits as random_f32, then sampling four equal probabilities.
    const expected = [_]usize{ 1, 3, 3, 3, 3, 3, 0, 1, 1, 2, 1, 1 };
    for ([_]f32{ 0, 1 }) |topp| {
        var sampler = try Sampler.init(testing.allocator, 4, 1, topp, 42);
        defer sampler.deinit();
        for (expected) |token| {
            var logits = [_]f32{ 0, 0, 0, 0 };
            try testing.expectEqual(token, try sampler.sample(&logits));
            for (logits) |prob| try testing.expectApproxEqAbs(@as(f32, 0.25), prob, 1e-6);
        }
    }
}

test "Sampler temperature and stable softmax produce shift-invariant probabilities" {
    const expected = [_]f32{ 0.09003057, 0.24472847, 0.66524096 };
    var first = try Sampler.init(testing.allocator, 3, 2, 1, 42);
    defer first.deinit();
    var second = try Sampler.init(testing.allocator, 3, 2, 1, 42);
    defer second.deinit();
    var logits = [_]f32{ 0, 2, 4 };
    var shifted = [_]f32{ 1000, 1002, 1004 };
    try testing.expectEqual(try first.sample(&logits), try second.sample(&shifted));
    for (expected, logits, shifted) |prob, actual, shifted_actual| {
        try testing.expectApproxEqAbs(prob, actual, 1e-6);
        try testing.expectApproxEqAbs(prob, shifted_actual, 1e-6);
    }
}

test "Sampler top-p includes the boundary token and samples proportional to retained mass" {
    var sampler = try Sampler.init(testing.allocator, 4, 1, 0.8, 42);
    defer sampler.deinit();
    // Probabilities by token ID are .10, .60, .05, .25. The nucleus is
    // IDs {1, 3}, with mass .85: ordering candidates must preserve their IDs.
    // Expected IDs use the same independent run.c draws as the uniform test.
    const expected = [_]usize{ 1, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1 };
    for (expected) |token| {
        var logits = [_]f32{ @log(@as(f32, 0.1)), @log(@as(f32, 0.6)), @log(@as(f32, 0.05)), @log(@as(f32, 0.25)) };
        try testing.expectEqual(token, try sampler.sample(&logits));
    }
}

test "Sampler small top-p retains the most probable token" {
    var sampler = try Sampler.init(testing.allocator, 3, 1, 0.01, 42);
    defer sampler.deinit();
    for (0..16) |_| {
        var logits = [_]f32{ -2, 3, 0 };
        try testing.expectEqual(@as(usize, 1), try sampler.sample(&logits));
    }
}

test "Sampler rejects mismatched logit lengths without changing input or RNG" {
    var sampler = try Sampler.init(testing.allocator, 3, 1, 0.9, 42);
    defer sampler.deinit();
    var logits = [_]f32{ 1, 2, 3, 4 };
    const original = logits;
    for ([_]usize{ 0, 2, 4 }) |len| {
        try testing.expectError(error.InvalidLogits, sampler.sample(logits[0..len]));
        try testing.expectEqualSlices(f32, &original, &logits);
        try testing.expectEqual(@as(u64, 42), sampler.rng_state);
    }
}

test "Sampler rejects nonfinite logits in greedy and stochastic modes" {
    for ([_]f32{ 0, 1 }) |temperature| {
        var sampler = try Sampler.init(testing.allocator, 3, temperature, 0.9, 42);
        defer sampler.deinit();
        for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |invalid| {
            // Put the invalid value last to catch partial in-place conversion.
            var logits = [_]f32{ 1, 2, invalid };
            const original: [3]u32 = @bitCast(logits);
            try testing.expectError(error.InvalidLogits, sampler.sample(&logits));
            const after: [3]u32 = @bitCast(logits);
            try testing.expectEqualSlices(u32, &original, &after);
            try testing.expectEqual(@as(u64, 42), sampler.rng_state);
        }
    }
}

test "Sampler sample never allocates in greedy, full, or top-p mode" {
    for ([_]f32{ 0, 1 }) |temperature| {
        for ([_]f32{ 0, 0.8, 1 }) |topp| {
            var allocator = testing.FailingAllocator.init(testing.allocator, .{});
            var sampler = try Sampler.init(allocator.allocator(), 4, temperature, topp, 42);
            defer sampler.deinit();
            allocator.fail_index = allocator.alloc_index;
            for (0..16) |_| {
                var logits = [_]f32{ -2, 1, 3, 0 };
                const token = try sampler.sample(&logits);
                try testing.expect(token < logits.len);
            }
            try testing.expect(!allocator.has_induced_failure);
        }
    }
}

test "Sampler RNG matches the xorshift64* sequence" {
    const expected_u32 = [_]u32{ 1456360119, 3359763283, 3393612768, 4054632243, 3283045847 };
    const expected_high24 = [_]u32{ 5688906, 13124075, 13256299, 15838407, 12824397 };
    var integer_state: u64 = 42;
    var float_state: u64 = 42;
    for (expected_u32, expected_high24) |expected, high24| {
        try std.testing.expectEqual(expected, Sampler.random_u32(&integer_state));
        const value = Sampler.random_f32(&float_state);
        try std.testing.expectEqual(@as(f32, @floatFromInt(high24)) / 16777216.0, value);
        try std.testing.expect(value >= 0 and value < 1);
        try std.testing.expectEqual(integer_state, float_state);
    }
    try std.testing.expectEqual(@as(u64, 6045135835962859838), integer_state);
}

test "ProbIndex compare orders descending and treats equal probabilities as equivalent" {
    const high = Sampler.ProbIndex{ .prob = 0.75, .index = 2 };
    const low = Sampler.ProbIndex{ .prob = 0.25, .index = 0 };
    const equal = Sampler.ProbIndex{ .prob = 0.75, .index = 1 };
    try std.testing.expect(Sampler.ProbIndex.compare({}, high, low));
    try std.testing.expect(!Sampler.ProbIndex.compare({}, low, high));
    try std.testing.expect(!Sampler.ProbIndex.compare({}, high, equal));
    try std.testing.expect(!Sampler.ProbIndex.compare({}, equal, high));
}

test "sample_argmax handles negative logits and keeps the first tied maximum" {
    var logits = [_]f32{ -10, -2, -5, -2 };
    const original = logits;
    try std.testing.expectEqual(@as(usize, 1), try Sampler.sample_argmax(&logits));
    try std.testing.expectEqualSlices(f32, &original, &logits);
}

test "softmax handles zero maxima and large logit differences" {
    var equal = [_]f32{ 0, 0, 0, 0 };
    try Sampler.softmax(&equal);
    try std.testing.expectEqualSlices(f32, &.{ 0.25, 0.25, 0.25, 0.25 }, &equal);

    var separated = [_]f32{ -1000, 0, 1000 };
    try Sampler.softmax(&separated);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 1 }, &separated);
}

test "softmax rejects nonfinite logits before modifying any element" {
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |invalid| {
        var logits = [_]f32{ 1, 2, invalid };
        const before: [3]u32 = @bitCast(logits);
        try std.testing.expectError(error.InvalidLogits, Sampler.softmax(&logits));
        const after: [3]u32 = @bitCast(logits);
        try std.testing.expectEqualSlices(u32, &before, &after);
    }
}

test "sample_mult skips zero mass and uses strict cumulative boundaries" {
    var probabilities = [_]f32{ 0, 0.25, 0, 0.5, 0.25 };
    try std.testing.expectEqual(@as(usize, 1), Sampler.sample_mult(&probabilities, 0));
    try std.testing.expectEqual(@as(usize, 3), Sampler.sample_mult(&probabilities, 0.25));
    try std.testing.expectEqual(@as(usize, 4), Sampler.sample_mult(&probabilities, 0.75));

    // A sum just below one must still select the last token for the final draw.
    var rounded = [_]f32{ 0.5, 0.49999988 };
    try std.testing.expectEqual(@as(usize, 1), Sampler.sample_mult(&rounded, 0.99999994));
}

test "sample_topp exceeds the threshold strictly and preserves token IDs" {
    var workspace: [3]Sampler.ProbIndex = undefined;
    const probabilities = [_]f32{ 0.25, 0.5, 0.25 };
    // The first token in sorted order has mass exactly topp: retain another.
    const selected = Sampler.sample_topp(&probabilities, 0.5, &workspace, 0.9);
    try std.testing.expect(selected == 0 or selected == 2);
    try std.testing.expectEqual(@as(usize, 1), Sampler.sample_topp(&probabilities, 0.5, &workspace, 0));
}

test "sample_topp handles a single token and a threshold equal to the total mass" {
    var workspace: [4]Sampler.ProbIndex = undefined;
    try std.testing.expectEqual(@as(usize, 0), Sampler.sample_topp(&.{1}, 0.8, workspace[0..1], 0.99));

    // Use topp=1 to exercise the fallback when no prefix exceeds the threshold.
    const probabilities = [_]f32{ 0.125, 0.5, 0.125, 0.25 };
    try std.testing.expectEqual(@as(usize, 1), Sampler.sample_topp(&probabilities, 1, &workspace, 0));
    const selected = Sampler.sample_topp(&probabilities, 1, &workspace, 0.99);
    try std.testing.expect(selected == 0 or selected == 2);
}

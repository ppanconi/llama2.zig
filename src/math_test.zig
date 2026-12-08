const std = @import("std");
const math = @import("math.zig");
const testing = std.testing;

test "rmsnorm applies learned weights and supports in-place normalization" {
    const input = [_]f32{ 3, 4 };
    const weights = [_]f32{ 2, -1 };
    var output: [2]f32 = undefined;
    math.rmsnorm(&output, &input, &weights);
    // RMS = sqrt((9 + 16) / 2 + epsilon).
    try testing.expectApproxEqAbs(@as(f32, 1.6970556), output[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -1.1313704), output[1], 1e-6);

    var in_place = input;
    math.rmsnorm(&in_place, &in_place, &weights);
    try testing.expectEqualSlices(f32, &output, &in_place);
}

test "rmsnorm handles zero input with epsilon" {
    var values = [_]f32{ 0, 0, 0 };
    math.rmsnorm(&values, &values, &.{ 1, 2, 3 });
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0 }, &values);
}

test "softmax handles zero maxima and large logit differences" {
    var equal = [_]f32{ 0, 0, 0, 0 };
    math.softmax(&equal);
    try testing.expectEqualSlices(f32, &.{ 0.25, 0.25, 0.25, 0.25 }, &equal);

    var separated = [_]f32{ -1000, 0, 1000 };
    math.softmax(&separated);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 1 }, &separated);
}

test "softmax is shift invariant and normalizes a single value" {
    var values = [_]f32{ -2, -1, 0 };
    var shifted = [_]f32{ 998, 999, 1000 };
    math.softmax(&values);
    math.softmax(&shifted);
    const expected = [_]f32{ 0.09003057, 0.24472847, 0.66524096 };
    for (values, shifted, expected) |actual, shifted_actual, probability| {
        try testing.expectApproxEqAbs(probability, actual, 1e-6);
        try testing.expectApproxEqAbs(probability, shifted_actual, 1e-6);
    }
    var single = [_]f32{-7};
    math.softmax(&single);
    try testing.expectEqual(@as(f32, 1), single[0]);
}

test "matmul uses row-major weights for a rectangular matrix" {
    const input = [_]f32{ 1, -2, 3 };
    const weights = [_]f32{ 1, 2, 3, -1, 0, 4 };
    var output = [_]f32{ 99, 99 };
    math.matmul(&output, &input, &weights);
    try testing.expectEqualSlices(f32, &.{ 6, 11 }, &output);
    // Results overwrite rather than accumulate into the output buffer.
    math.matmul(&output, &input, &weights);
    try testing.expectEqualSlices(f32, &.{ 6, 11 }, &output);
}

test "SIMD matmul matches scalar rounding across vector boundaries and unaligned rows" {
    var input_storage: [130]f32 align(16) = undefined;
    var weight_storage: [3 * 129 + 1]f32 align(16) = undefined;
    for (&input_storage, 0..) |*value, i| {
        value.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) / 7.0;
    }
    for (&weight_storage, 0..) |*value, i| {
        value.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) / 11.0;
    }
    for ([_]usize{ 0, 1, 3, 4, 5, 7, 15, 16, 17, 31, 32, 33, 127, 128, 129 }) |len| {
        // Deliberately offset the slices by one float: 16-byte alignment is not required.
        const input = input_storage[1..][0..len];
        const weights = weight_storage[1..][0 .. 3 * len];
        var output: [3]f32 = undefined;
        math.matmul(&output, input, weights);
        for (output, 0..) |actual, row| {
            var expected: f32 = 0;
            for (0..len) |i| expected += weights[row * len + i] * input[i];
            try testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(actual)));
        }
    }
    var no_output: [0]f32 = .{};
    math.matmul(&no_output, input_storage[0..4], &.{});
}

test "SIMD matmul preserves sequential accumulation during cancellation" {
    var input: [19]f32 = undefined;
    @memset(&input, 1);
    const weights = [_]f32{
        1e20, 1,     -1e20, 1,
        1e20, 1,     -1e20, 1,
        1e20, 1,     -1e20, 1,
        1e20, 1,     -1e20, 1,
        1e20, -1e20, 2,
    };
    var output: [1]f32 = undefined;
    math.matmul(&output, &input, &weights);
    try testing.expectEqual(@as(f32, 2), output[0]);
}

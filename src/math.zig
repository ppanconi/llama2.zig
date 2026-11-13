const std = @import("std");

/// RMS normalization with learned per-element weights and run.c's epsilon.
/// All slices must have the same nonzero length. Output may alias input exactly.
pub fn rmsnorm(output: []f32, input: []const f32, weights: []const f32) void {
    std.debug.assert(input.len > 0);
    std.debug.assert(output.len == input.len and weights.len == input.len);

    var sum_squares: f32 = 0;
    for (input) |value| sum_squares += value * value;
    const scale = 1.0 / @sqrt(sum_squares / @as(f32, @floatFromInt(input.len)) + 1e-5);
    for (output, input, weights) |*result, value, weight| {
        result.* = weight * (scale * value);
    }
}

/// Stable in-place softmax. Input must be nonempty and contain finite values.
/// Callers validate external input before invoking this numerical kernel.
pub fn softmax(values: []f32) void {
    std.debug.assert(values.len > 0);
    var maximum = values[0];
    for (values[1..]) |value| maximum = @max(maximum, value);

    var sum: f32 = 0;
    for (values) |*value| {
        value.* = @exp(value.* - maximum);
        sum += value.*;
    }
    for (values) |*value| value.* /= sum;
}

/// Matrix-vector multiplication: weights (output.len, input.len) @ input.
/// Weights are row-major. Output must not overlap input or weights.
pub fn matmul(output: []f32, input: []const f32, weights: []const f32) void {
    std.debug.assert(weights.len == output.len * input.len);
    for (output, 0..) |*result, row| {
        var sum: f32 = 0;
        for (input, weights[row * input.len ..][0..input.len]) |value, weight| {
            sum += weight * value;
        }
        result.* = sum;
    }
}

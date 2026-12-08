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
/// SIMD multiplies four elements at a time; sums retain scalar left-to-right
/// order so vectorization does not change floating-point rounding.
pub fn matmul(output: []f32, input: []const f32, weights: []const f32) void {
    std.debug.assert(weights.len == output.len * input.len);
    const Vec = @Vector(4, f32);
    for (output, 0..) |*result, row| {
        const row_weights = weights[row * input.len ..][0..input.len];
        var sum: f32 = 0;
        var i: usize = 0;

        // Unroll four vectors to amortize loop overhead and overlap loads.
        const block_end = input.len - input.len % 16;
        while (i < block_end) : (i += 16) {
            inline for (0..4) |group| {
                const start = i + group * 4;
                const values: Vec = input[start..][0..4].*;
                const coefficients: Vec = row_weights[start..][0..4].*;
                const products = coefficients * values;
                inline for (0..4) |lane| sum += products[lane];
            }
        }

        const vector_end = input.len - input.len % 4;
        while (i < vector_end) : (i += 4) {
            const values: Vec = input[i..][0..4].*;
            const coefficients: Vec = row_weights[i..][0..4].*;
            const products = coefficients * values;
            inline for (0..4) |lane| sum += products[lane];
        }

        // Handle dimensions that are not multiples of the SIMD width.
        while (i < input.len) : (i += 1) {
            sum += row_weights[i] * input[i];
        }
        result.* = sum;
    }
}

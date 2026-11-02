const std = @import("std");
const transformer = @import("transformer.zig");
const Config = transformer.Config;
const RunState = transformer.RunState;

const test_config: Config = .{
    .dim = 8,
    .hidden_dim = 12,
    .n_layers = 2,
    .n_heads = 4,
    .n_kv_heads = 2,
    .vocab_size = 16,
    .seq_len = 3,
};

fn checkRunState(allocator: std.mem.Allocator) !void {
    var state = try RunState.init(allocator, test_config);
    defer state.deinit();

    const lengths = [_]usize{ 8, 8, 8, 12, 12, 8, 12, 16, 24, 24 };
    const buffers = [_][]f32{
        state.x, state.xb,  state.xb2,    state.hb,        state.hb2,
        state.q, state.att, state.logits, state.key_cache, state.value_cache,
    };
    for (buffers, lengths) |buffer, len| {
        try std.testing.expectEqual(len, buffer.len);
        for (buffer) |value| try std.testing.expectEqual(@as(f32, 0), value);
    }

    // Both arrays retain their data independently after init returns.
    state.key_cache[0] = 42;
    try std.testing.expectEqual(@as(f32, 0), state.value_cache[0]);
}

test "RunState dimensions, zero initialization, and allocation failure cleanup" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkRunState, .{});
}

test "RunState rejects invalid configuration and size overflow" {
    inline for (.{ "dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len" }) |field| {
        var config = test_config;
        @field(config, field) = -1;
        try std.testing.expectError(error.InvalidCheckpoint, RunState.init(std.testing.allocator, config));
        @field(config, field) = 0;
        try std.testing.expectError(error.InvalidCheckpoint, RunState.init(std.testing.allocator, config));
    }
    var config = test_config;
    config.dim = 9;
    try std.testing.expectError(error.InvalidCheckpoint, RunState.init(std.testing.allocator, config));
    config = test_config;
    config.n_kv_heads = 3;
    try std.testing.expectError(error.InvalidCheckpoint, RunState.init(std.testing.allocator, config));

    config = test_config;
    config.dim = 2147483644;
    config.n_layers = std.math.maxInt(i32);
    config.seq_len = std.math.maxInt(i32);
    try std.testing.expectError(error.Overflow, RunState.init(std.testing.allocator, config));
}

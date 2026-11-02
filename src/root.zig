//! By convention, root.zig is the root source file when making a package.
const std = @import("std");
const Io = std.Io;
const File = Io.File;

const Config = extern struct {
    dim: i32, // transformer dimension
    hidden_dim: i32, // for ffn layers
    n_layers: i32, // number of layers
    n_heads: i32, // number of query heads
    n_kv_heads: i32, // number of key/value heads (can be < query heads because of multiquery)
    vocab_size: i32, // vocabulary size, usually 256 (byte-level)
    seq_len: i32, // max sequence length

    // Expects vocab_size to have already been normalized to a positive value.
    fn validate(self: Config) !void {
        if (self.dim <= 0 or self.hidden_dim <= 0 or self.n_layers <= 0 or
            self.n_heads <= 0 or self.n_kv_heads <= 0 or
            self.vocab_size <= 0 or self.seq_len <= 0)
            return error.InvalidCheckpoint;

        if (@mod(self.dim, self.n_heads) != 0 or
            @mod(self.n_heads, self.n_kv_heads) != 0)
            return error.InvalidCheckpoint;
    }
};

const TransformerWeights = struct {
    // token embedding table
    token_embedding_table: []const f32, // (vocab_size, dim)
    // weights for rmsnorms
    rms_att_weight: []const f32, // (layer, dim) rmsnorm weights
    rms_ffn_weight: []const f32, // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    wq: []const f32, // (layer, dim, n_heads * head_size)
    wk: []const f32, // (layer, dim, n_kv_heads * head_size)
    wv: []const f32, // (layer, dim, n_kv_heads * head_size)
    wo: []const f32, // (layer, n_heads * head_size, dim)
    // weights for ffn
    w1: []const f32, // (layer, hidden_dim, dim)
    w2: []const f32, // (layer, dim, hidden_dim)
    w3: []const f32, // (layer, hidden_dim, dim)
    // final rmsnorm
    rms_final_weight: []const f32, // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    wcls: []const f32,
};

const WeightCursor = struct {
    data: []const f32,
    offset: usize = 0,

    fn take(self: *WeightCursor, count: usize) ![]const f32 {
        if (self.offset > self.data.len)
            return error.InvalidCheckpoint;

        if (count > self.data.len - self.offset)
            return error.InvalidCheckpoint;

        const start = self.offset;
        self.offset += count;

        return self.data[start..self.offset];
    }
};

const RunState = struct {
    arena: std.heap.ArenaAllocator,
    x: []f32, // (dim,)
    xb: []f32, // (dim,)
    xb2: []f32, // (dim,)
    hb: []f32, // (hidden_dim,)
    hb2: []f32, // (hidden_dim,)
    q: []f32, // (dim,)
    att: []f32, // (n_heads, seq_len)
    logits: []f32, // (vocab_size,)
    key_cache: []f32, // (n_layers, seq_len, kv_dim)
    value_cache: []f32, // (n_layers, seq_len, kv_dim)

    fn init(allocator: std.mem.Allocator, config: Config) !RunState {
        try config.validate();
        const dim: usize = @intCast(config.dim);
        const hidden_dim: usize = @intCast(config.hidden_dim);
        const n_layers: usize = @intCast(config.n_layers);
        const n_heads: usize = @intCast(config.n_heads);
        const n_kv_heads: usize = @intCast(config.n_kv_heads);
        const seq_len: usize = @intCast(config.seq_len);
        const vocab_size: usize = @intCast(config.vocab_size);

        const kv_dim = try std.math.mul(usize, n_kv_heads, dim / n_heads);
        const layer_cache_len = try std.math.mul(usize, seq_len, kv_dim);
        const cache_len = try std.math.mul(usize, n_layers, layer_cache_len);
        const att_len = try std.math.mul(usize, n_heads, seq_len);

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        // Allocate through the local arena, but never store its allocator:
        // its context pointer would become invalid when the arena is moved.
        const x = try allocZeroed(a, dim);
        const xb = try allocZeroed(a, dim);
        const xb2 = try allocZeroed(a, dim);
        const hb = try allocZeroed(a, hidden_dim);
        const hb2 = try allocZeroed(a, hidden_dim);
        const q = try allocZeroed(a, dim);
        const att = try allocZeroed(a, att_len);
        const logits = try allocZeroed(a, vocab_size);
        const key_cache = try allocZeroed(a, cache_len);
        const value_cache = try allocZeroed(a, cache_len);

        return .{
            .arena = arena,
            .x = x,
            .xb = xb,
            .xb2 = xb2,
            .hb = hb,
            .hb2 = hb2,
            .q = q,
            .att = att,
            .logits = logits,
            .key_cache = key_cache,
            .value_cache = value_cache,
        };
    }

    fn allocZeroed(allocator: std.mem.Allocator, count: usize) ![]f32 {
        const buffer = try allocator.alloc(f32, count);
        @memset(buffer, 0);
        return buffer;
    }

    fn deinit(self: *RunState) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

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

pub const Transformer = struct {
    config: Config,
    weights: TransformerWeights,
    state: RunState,
    mapping: File.MemoryMap,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, checkpoint_path: []const u8) !Transformer {

        // file open
        const file = try Io.Dir.cwd().openFile(io, checkpoint_path, .{});
        defer file.close(io);

        // file dimension
        const file_size = try file.length(io);

        if (file_size < @sizeOf(Config)) {
            return error.InvalidCheckpoint;
        }

        // full file memory map
        var mapping = try file.createMemoryMap(io, .{
            .len = file_size,
            .protection = .{ .read = true },
        });
        errdefer mapping.destroy(io);

        const config_ptr: *const Config = @ptrCast(@alignCast(mapping.memory.ptr));
        var config = config_ptr.*;

        const shared_weights = config.vocab_size > 0;
        // minInt cannot be represented as a positive i32.
        if (config.vocab_size == std.math.minInt(i32))
            return error.InvalidCheckpoint;
        config.vocab_size = @intCast(@abs(config.vocab_size));
        try config.validate();

        // I pesi iniziano dopo l'header
        const weights_bytes = mapping.memory[@sizeOf(Config)..];

        if (weights_bytes.len % @sizeOf(f32) != 0)
            return error.InvalidCheckpoint;

        const aligned_bytes: []align(4) const u8 = @alignCast(weights_bytes);

        const floats: []const f32 = std.mem.bytesAsSlice(
            f32,
            aligned_bytes,
        );

        // Costruzione delle slice dei tensori
        const weights = try mapWeights(
            floats,
            config,
            shared_weights,
        );

        const state = try RunState.init(allocator, config);

        return .{
            .state = state,
            .config = config,
            .weights = weights,
            .mapping = mapping,
        };
    }

    pub fn deinit(self: *Transformer, io: std.Io) void {
        self.state.deinit();
        self.mapping.destroy(io);
    }

    fn mapWeights(
        data: []const f32,
        config: Config,
        shared_weights: bool,
    ) !TransformerWeights {
        try config.validate();
        const dim: usize = @intCast(config.dim);
        const hidden_dim: usize = @intCast(config.hidden_dim);
        const n_layers: usize = @intCast(config.n_layers);
        const n_heads: usize = @intCast(config.n_heads);
        const n_kv_heads: usize = @intCast(config.n_kv_heads);
        const vocab_size: usize = @intCast(config.vocab_size);
        const seq_len: usize = @intCast(config.seq_len);

        const head_size = dim / n_heads;
        const kv_dim = n_kv_heads * head_size;

        var cursor = WeightCursor{ .data = data };

        const token_embedding_table =
            try cursor.take(vocab_size * dim);

        const rms_att_weight =
            try cursor.take(n_layers * dim);

        const wq =
            try cursor.take(n_layers * dim * dim);

        const wk =
            try cursor.take(n_layers * dim * kv_dim);

        const wv =
            try cursor.take(n_layers * dim * kv_dim);

        const wo =
            try cursor.take(n_layers * dim * dim);

        const rms_ffn_weight =
            try cursor.take(n_layers * dim);

        const w1 =
            try cursor.take(n_layers * dim * hidden_dim);

        const w2 =
            try cursor.take(n_layers * hidden_dim * dim);

        const w3 =
            try cursor.take(n_layers * dim * hidden_dim);

        const rms_final_weight =
            try cursor.take(dim);

        // Skip obsolete RoPE frequency tables
        _ = try cursor.take(seq_len * head_size / 2);
        _ = try cursor.take(seq_len * head_size / 2);

        const wcls = if (shared_weights)
            token_embedding_table
        else
            try cursor.take(vocab_size * dim);

        return .{
            .token_embedding_table = token_embedding_table,
            .rms_att_weight = rms_att_weight,
            .wq = wq,
            .wk = wk,
            .wv = wv,
            .wo = wo,
            .rms_ffn_weight = rms_ffn_weight,
            .w1 = w1,
            .w2 = w2,
            .w3 = w3,
            .rms_final_weight = rms_final_weight,
            .wcls = wcls,
        };
    }
};

pub const Tokenizer = @import("tokenizer.zig").Tokenizer;
pub const Sampler = @import("sampler.zig").Sampler;

test {
    _ = @import("tokenizer_test.zig");
    _ = @import("sampler_test.zig");
}

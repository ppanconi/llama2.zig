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

// const RunState = struct {
//     // current wave of activations
//     x: *f32, // activation at current time stamp (dim,)
//     xb: *f32, // same, but inside a residual branch (dim,)
//     xb2: *f32, // an additional buffer just for convenience (dim,)
//     hb: *f32, // buffer for hidden dimension in the ffn (hidden_dim,)
//     hb2: *f32, // buffer for hidden dimension in the ffn (hidden_dim,)
//     q: *f32, // query (dim,)
//     k: *f32, // key (dim,)
//     v: *f32, // value (dim,)
//     att: *f32, // buffer for scores/attention values (n_heads, seq_len)
//     logits: *f32, // output logits
//     // kv cache
//     key_cache: *f32, // (layer, seq_len, dim)
//     value_cache: *f32, // (layer, seq_len, dim)
// };

pub const Transformer = struct {
    config: Config,
    weights: TransformerWeights,
    // state: RunState,
    mapping: File.MemoryMap,

    pub fn init(io: std.Io, checkpoint_path: []const u8) !Transformer {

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
        config.vocab_size = @intCast(@abs(config.vocab_size));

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

        return .{
            .config = config,
            .weights = weights,
            .mapping = mapping,
        };
    }

    pub fn deinit(self: *Transformer, io: std.Io) void {
        self.mapping.destroy(io);
    }

    fn mapWeights(
        data: []const f32,
        config: Config,
        shared_weights: bool,
    ) !TransformerWeights {
        const dim: usize = @intCast(config.dim);
        const hidden_dim: usize = @intCast(config.hidden_dim);
        const n_layers: usize = @intCast(config.n_layers);
        const n_heads: usize = @intCast(config.n_heads);
        const n_kv_heads: usize = @intCast(config.n_kv_heads);
        const vocab_size: usize = @intCast(config.vocab_size);
        const seq_len: usize = @intCast(config.seq_len);

        if (n_heads == 0 or n_kv_heads == 0 or dim % n_heads != 0)
            return error.InvalidCheckpoint;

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

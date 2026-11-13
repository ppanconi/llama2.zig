const std = @import("std");
const Io = std.Io;
const File = Io.File;
const math = @import("math.zig");

pub const Config = extern struct {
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

pub const RunState = struct {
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

    pub fn init(allocator: std.mem.Allocator, config: Config) !RunState {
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

    pub fn deinit(self: *RunState) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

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

    /// Compute logits for a token at the given position, updating the KV cache.
    /// The returned slice borrows state.logits and is overwritten by the next call.
    pub fn forward(self: *Transformer, token: usize, position: usize) error{ InvalidToken, InvalidPosition }![]f32 {
        if (token >= self.config.vocab_size) return error.InvalidToken;
        if (position >= self.config.seq_len) return error.InvalidPosition;
        const dim: usize = @intCast(self.config.dim);
        const hidden_dim: usize = @intCast(self.config.hidden_dim);
        const n_heads: usize = @intCast(self.config.n_heads);
        const n_kv_heads: usize = @intCast(self.config.n_kv_heads);
        const n_layers: usize = @intCast(self.config.n_layers);
        const seq_len: usize = @intCast(self.config.seq_len);
        const x = self.state.x;
        const embeddings_table = self.weights.token_embedding_table;
        const head_size = dim / n_heads;
        const kv_dim = n_kv_heads * head_size;

        const token_vector = embeddings_table[token * dim ..][0..dim];
        @memcpy(x, token_vector);

        for (0..n_layers) |l| {
            math.rmsnorm(self.state.xb, x, self.weights.rms_att_weight[dim * l ..][0..dim]);
            const loff = l * seq_len * kv_dim;
            const start_i = loff + position * kv_dim;
            const k = self.state.key_cache[start_i..][0..kv_dim];
            const v = self.state.value_cache[start_i..][0..kv_dim];

            // Compute attention queries and keys using this layer's matrices.
            math.matmul(self.state.q, self.state.xb, self.weights.wq[l * dim * dim ..][0 .. dim * dim]);
            math.matmul(k, self.state.xb, self.weights.wk[l * kv_dim * dim ..][0 .. kv_dim * dim]);
            math.matmul(v, self.state.xb, self.weights.wv[l * kv_dim * dim ..][0 .. kv_dim * dim]);

            var i: usize = 0;
            while (i < dim) : (i += 2) {
                const head_dim = i % head_size;
                const freq = 1.0 / std.math.pow(
                    f32,
                    10000.0,
                    @as(f32, @floatFromInt(head_dim)) /
                        @as(f32, @floatFromInt(head_size)),
                );
                const angle = @as(f32, @floatFromInt(position)) * freq;
                const fcr = @cos(angle); // f32
                const fci = @sin(angle); // f32
                const rotn: usize = if (i < kv_dim) 2 else 1; // how many vectors? 2 = q & k, 1 = q only
                for (0..rotn) |r| {
                    const vec = if (r == 0) self.state.q else k; // the vector to rotate (query or key)
                    const v0 = vec[i];
                    const v1 = vec[i + 1];
                    vec[i] = v0 * fcr - v1 * fci;
                    vec[i + 1] = v0 * fci + v1 * fcr;
                }
            }

            // multihead attention. iterate over all heads
            const kv_mul = n_heads / n_kv_heads;
            for (0..n_heads) |h| {
                // Query and attention scores for this head.
                const q_head = self.state.q[h * head_size ..][0..head_size];
                const att = self.state.att[h * seq_len ..][0 .. position + 1];
                const kv_head_offset = (h / kv_mul) * head_size;

                // Compare the current query with all keys up to the current position.
                for (0..position + 1) |t| {
                    const start = loff + t * kv_dim + kv_head_offset;
                    const k_head = self.state.key_cache[start..][0..head_size];

                    var score: f32 = 0;
                    for (q_head, k_head) |query, key| {
                        score += query * key;
                    }
                    att[t] = score / @sqrt(@as(f32, @floatFromInt(head_size)));
                }

                math.softmax(att);

                // Combine the cached values using the attention weights.
                const xb_head = self.state.xb[h * head_size ..][0..head_size];
                @memset(xb_head, 0);

                for (att, 0..) |weight, t| {
                    const start = loff + t * kv_dim + kv_head_offset;
                    const v_head = self.state.value_cache[start..][0..head_size];

                    for (xb_head, v_head) |*output, value| {
                        output.* += weight * value;
                    }
                }
            }

            // Project the attention output back to the model dimension.
            math.matmul(
                self.state.xb2,
                self.state.xb,
                self.weights.wo[l * dim * dim ..][0 .. dim * dim],
            );

            // Attention residual connection.
            for (x, self.state.xb2) |*value, attention| {
                value.* += attention;
            }

            // Normalize the input to the feed-forward network.
            math.rmsnorm(
                self.state.xb,
                x,
                self.weights.rms_ffn_weight[l * dim ..][0..dim],
            );

            // Compute the two feed-forward branches.
            const ffn_offset = l * dim * hidden_dim;
            const ffn_size = dim * hidden_dim;

            math.matmul(
                self.state.hb,
                self.state.xb,
                self.weights.w1[ffn_offset..][0..ffn_size],
            );
            math.matmul(
                self.state.hb2,
                self.state.xb,
                self.weights.w3[ffn_offset..][0..ffn_size],
            );

            // SwiGLU: silu(w1(x)) * w3(x).
            for (self.state.hb, self.state.hb2) |*value, gate| {
                value.* *= 1.0 / (1.0 + @exp(-value.*));
                value.* *= gate;
            }

            // Project from hidden_dim back to dim.
            math.matmul(
                self.state.xb,
                self.state.hb,
                self.weights.w2[ffn_offset..][0..ffn_size],
            );

            // Feed-forward residual connection.
            for (x, self.state.xb) |*value, feed_forward| {
                value.* += feed_forward;
            }
        }

        // Final normalization, in place.
        math.rmsnorm(x, x, self.weights.rms_final_weight);

        // Project to one logit per vocabulary token.
        math.matmul(self.state.logits, x, self.weights.wcls);

        return self.state.logits;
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

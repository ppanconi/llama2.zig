const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const transformer = @import("transformer.zig");

pub const pieces = [_][]const u8{ " ", "a", "b", "c", "ab", "bc", " abc", " ab", "abc", "é" };
pub const vocab_size = 259 + pieces.len;

/// Full byte vocabulary plus a few merge candidates, independent of disk files.
pub fn tokenizer(allocator: std.mem.Allocator) !Tokenizer {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    const vocab = try a.alloc([]u8, vocab_size);
    const scores = try a.alloc(f32, vocab_size);
    @memset(scores, 0);
    for ([_][]const u8{ "<unk>", "<s>", "</s>" }, 0..) |piece, id| vocab[id] = try a.dupe(u8, piece);
    for (0..256) |byte| vocab[byte + 3] = try std.fmt.allocPrint(a, "<0x{X:0>2}>", .{byte});
    for (pieces, 259..) |piece, id| {
        vocab[id] = try a.dupe(u8, piece);
        scores[id] = @floatFromInt(piece.len);
    }
    var bytes: [256][2]u8 = undefined;
    for (&bytes, 0..) |*piece, byte| piece.* = .{ @intCast(byte), 0 };
    return .{
        .arena = arena,
        .vocab = vocab,
        .vocab_scores = scores,
        .sorted_vocab = null,
        .vocab_size = vocab_size,
        .max_token_length = 6,
        .byte_pieces = bytes,
    };
}

fn filled(allocator: std.mem.Allocator, len: usize, value: f32) ![]f32 {
    const buffer = try allocator.alloc(f32, len);
    @memset(buffer, value);
    return buffer;
}

/// Always predicts the requested token. No file is mapped: free state only.
pub fn model(allocator: std.mem.Allocator, next: usize) !transformer.Transformer {
    const config: transformer.Config = .{
        .dim = 4,
        .hidden_dim = 4,
        .n_layers = 1,
        .n_heads = 2,
        .n_kv_heads = 1,
        .vocab_size = vocab_size,
        .seq_len = 256,
    };
    var state = try transformer.RunState.init(allocator, config);
    errdefer state.deinit();
    const a = state.arena.allocator();
    const classifier = try filled(a, vocab_size * 4, 0);
    @memset(classifier[next * 4 ..][0..4], 1);
    return .{
        .config = config,
        .state = state,
        .mapping = undefined,
        .weights = .{
            .token_embedding_table = try filled(a, vocab_size * 4, 1),
            .rms_att_weight = try filled(a, 4, 1),
            .rms_ffn_weight = try filled(a, 4, 1),
            .wq = try filled(a, 16, 0),
            .wk = try filled(a, 8, 0),
            .wv = try filled(a, 8, 0),
            .wo = try filled(a, 16, 0),
            .w1 = try filled(a, 16, 0),
            .w2 = try filled(a, 16, 0),
            .w3 = try filled(a, 16, 0),
            .rms_final_weight = try filled(a, 4, 1),
            .wcls = classifier,
        },
    };
}

const std = @import("std");
const Io = std.Io;

pub const TokenIndex = struct {
    str: []const u8,
    id: usize,
};

const byte_count = 256;

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator,

    vocab: [][]u8,
    vocab_scores: []f32,
    sorted_vocab: ?[]TokenIndex,
    vocab_size: usize,
    max_token_length: u32,
    byte_pieces: [byte_count][2]u8,

    /// Load the run.c tokenizer format (little-endian):
    /// positive i32 max_token_length, then vocab_size records of
    /// f32 score, i32 byte_length, and byte_length raw token bytes.
    /// vocab_size comes from the model, not the tokenizer file.
    /// Reject zero vocab_size and malformed/truncated data with InvalidTokenizer.
    /// Propagate file errors and OutOfMemory; release partial allocations on error.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        vocab_size: usize,
    ) !Tokenizer {
        if (vocab_size == 0) return error.InvalidTokenizer;

        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);

        var buf: [4096]u8 = undefined;
        var file_reader = file.reader(io, &buf);
        const reader = &file_reader.interface;

        const max_token_length = reader.takeInt(i32, .little) catch |err|
            return mapReadError(&file_reader, err);
        if (max_token_length <= 0) return error.InvalidTokenizer;

        // All vocabulary allocations share this instance's lifetime.
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        const vocab_scores = try a.alloc(f32, vocab_size);
        const vocab = try a.alloc([]u8, vocab_size);

        for (vocab, vocab_scores) |*token, *score| {
            score.* = @bitCast(reader.takeInt(u32, .little) catch |err|
                return mapReadError(&file_reader, err));
            const token_len = reader.takeInt(i32, .little) catch |err|
                return mapReadError(&file_reader, err);
            if (token_len < 0 or token_len > max_token_length) return error.InvalidTokenizer;
            token.* = reader.readAllocAll(a, @intCast(token_len)) catch |err|
                return mapReadError(&file_reader, err);
        }

        var byte_pieces: [byte_count][2]u8 = undefined;
        for (&byte_pieces, 0..) |*piece, byte| {
            piece.* = .{ @intCast(byte), 0 };
        }

        return .{
            .arena = arena,
            .vocab = vocab,
            .vocab_scores = vocab_scores,
            .sorted_vocab = null,
            .vocab_size = vocab_size,
            .max_token_length = @intCast(max_token_length),
            .byte_pieces = byte_pieces,
        };
    }

    /// Release all resources owned by this instance.
    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Encode using run.c's byte fallback and score-based BPE merges.
    /// The caller owns the returned token IDs and frees them with allocator.
    pub fn encode(self: *Tokenizer, allocator: std.mem.Allocator, text: []const u8, bos: bool, eos: bool) ![]usize {
        if (self.vocab_size < 3) return error.InvalidTokenizer;
        try self.ensureSorted();
        var tokens: std.ArrayList(usize) = .empty;
        defer tokens.deinit(allocator);
        if (bos) try tokens.append(allocator, 1);
        if (text.len > 0) {
            try tokens.append(allocator, self.lookup(" ") orelse return error.InvalidTokenizer);
        }

        // Group UTF-8 bytes as in run.c; unknown codepoints fall back to bytes.
        var offset: usize = 0;
        while (offset < text.len) {
            var end = offset + 1;
            while (end < text.len and end - offset < 4 and text[end] & 0xc0 == 0x80) : (end += 1) {}
            const piece = text[offset..end];
            if (self.lookup(piece)) |id| {
                try tokens.append(allocator, id);
            } else {
                for (piece) |byte| {
                    const id = @as(usize, byte) + 3;
                    if (id >= self.vocab_size) return error.InvalidTokenizer;
                    try tokens.append(allocator, id);
                }
            }
            offset = end;
        }

        const scratch = try allocator.alloc(u8, try std.math.mul(usize, self.max_token_length, 2));
        defer allocator.free(scratch);
        while (tokens.items.len > 1) {
            var best_score: f32 = -1e10;
            var best_index: ?usize = null;
            var best_id: usize = 0;
            for (0..tokens.items.len - 1) |i| {
                const left = self.vocab[tokens.items[i]];
                const right = self.vocab[tokens.items[i + 1]];
                const len = left.len + right.len;
                if (len > self.max_token_length) continue;
                @memcpy(scratch[0..left.len], left);
                @memcpy(scratch[left.len..][0..right.len], right);
                if (self.lookup(scratch[0..len])) |id| {
                    if (self.vocab_scores[id] > best_score) {
                        best_score = self.vocab_scores[id];
                        best_index = i;
                        best_id = id;
                    }
                }
            }
            const i = best_index orelse break;
            tokens.items[i] = best_id;
            _ = tokens.orderedRemove(i + 1);
        }
        if (eos) try tokens.append(allocator, 2);
        return tokens.toOwnedSlice(allocator);
    }

    /// Decode one token. The returned bytes borrow this tokenizer's storage.
    pub fn decode(self: *const Tokenizer, previous: usize, token: usize) ![]const u8 {
        if (token >= self.vocab_size) return error.InvalidToken;
        var piece: []const u8 = self.vocab[token];
        if (previous == 1 and std.mem.startsWith(u8, piece, " ")) piece = piece[1..];
        if (piece.len == 6 and std.mem.startsWith(u8, piece, "<0x") and piece[5] == '>') {
            const byte = std.fmt.parseInt(u8, piece[3..5], 16) catch return piece;
            return self.byte_pieces[byte][0..1];
        }
        return piece;
    }

    fn ensureSorted(self: *Tokenizer) !void {
        if (self.sorted_vocab != null) return;
        const sorted = try self.arena.allocator().alloc(TokenIndex, self.vocab_size);
        for (sorted, self.vocab, 0..) |*entry, piece, id| entry.* = .{ .str = piece, .id = id };
        std.mem.sort(TokenIndex, sorted, {}, struct {
            fn lessThan(_: void, a: TokenIndex, b: TokenIndex) bool {
                return std.mem.order(u8, a.str, b.str) == .lt;
            }
        }.lessThan);
        self.sorted_vocab = sorted;
    }

    fn lookup(self: *const Tokenizer, piece: []const u8) ?usize {
        const sorted = self.sorted_vocab.?;
        var low: usize = 0;
        var high = sorted.len;
        while (low < high) {
            const mid = low + (high - low) / 2;
            switch (std.mem.order(u8, piece, sorted[mid].str)) {
                .lt => high = mid,
                .gt => low = mid + 1,
                .eq => return sorted[mid].id,
            }
        }
        return null;
    }

    const ReadError = Io.File.Reader.Error || error{ InvalidTokenizer, OutOfMemory, ReadFailed };

    fn mapReadError(reader: *const Io.File.Reader, err: Io.Reader.ReadAllocError) ReadError {
        return switch (err) {
            error.EndOfStream => error.InvalidTokenizer,
            error.ReadFailed => reader.err orelse error.ReadFailed,
            error.OutOfMemory => error.OutOfMemory,
        };
    }
};

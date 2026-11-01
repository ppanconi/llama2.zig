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

    const ReadError = Io.File.Reader.Error || error{ InvalidTokenizer, OutOfMemory, ReadFailed };

    fn mapReadError(reader: *const Io.File.Reader, err: Io.Reader.ReadAllocError) ReadError {
        return switch (err) {
            error.EndOfStream => error.InvalidTokenizer,
            error.ReadFailed => reader.err orelse error.ReadFailed,
            error.OutOfMemory => error.OutOfMemory,
        };
    }
};

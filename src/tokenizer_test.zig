const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const testing = std.testing;
const io = testing.io;
const fixtures = @import("test_fixtures.zig");

fn checkEncoding(allocator: std.mem.Allocator) !void {
    var tokenizer = try fixtures.tokenizer(allocator);
    defer tokenizer.deinit();
    const tokens = try tokenizer.encode(allocator, "abc", true, true);
    defer allocator.free(tokens);
    try testing.expectEqualSlices(usize, &.{ 1, 265, 2 }, tokens);
}

test "Tokenizer BPE merges preserve BOS and EOS and clean up every allocation failure" {
    try testing.checkAllAllocationFailures(testing.allocator, checkEncoding, .{});
}

test "Tokenizer chooses the highest scoring pair before lower scoring overlapping pairs" {
    var tokenizer = try fixtures.tokenizer(testing.allocator);
    defer tokenizer.deinit();
    tokenizer.vocab_scores[264] = 100; // Prefer bc over ab; no " bc" token exists.
    tokenizer.vocab_scores[267] = -1e11; // Disable abc so the first merge remains visible.
    const tokens = try tokenizer.encode(testing.allocator, "abc", false, false);
    defer testing.allocator.free(tokens);
    try testing.expectEqualSlices(usize, &.{ 259, 260, 264 }, tokens);
}

test "Tokenizer round trips known UTF-8 and byte fallback with BOS prefix stripping" {
    var tokenizer = try fixtures.tokenizer(testing.allocator);
    defer tokenizer.deinit();
    const text = "abcé€";
    const tokens = try tokenizer.encode(testing.allocator, text, true, false);
    defer testing.allocator.free(tokens);
    var decoded: std.Io.Writer.Allocating = .init(testing.allocator);
    defer decoded.deinit();
    var previous: usize = 1;
    for (tokens[1..]) |token| {
        try decoded.writer.writeAll(try tokenizer.decode(previous, token));
        previous = token;
    }
    try testing.expectEqualStrings(text, decoded.written());
    try testing.expectEqualStrings("\x00", try tokenizer.decode(0, 3));
    try testing.expectError(error.InvalidToken, tokenizer.decode(0, tokenizer.vocab_size));
    const empty = try tokenizer.encode(testing.allocator, "", true, false);
    defer testing.allocator.free(empty);
    try testing.expectEqualSlices(usize, &.{1}, empty);
}

// Handwritten binary fixture, independent of the implementation's reader.
// Format (little-endian, 4-byte integers and floats):
//   Header: positive i32 max_token_length.
//   Each record: f32 score, i32 token byte length, then that many raw bytes.
// Header max_token_length=8; the vocabulary size (4) is NOT stored in the file.
// Records (score, byte length, token):
//   (1.5, 3, "<s>"), (-2, 3, " hi"), (0.25, 2, "è"), (0, 1, raw byte 0xff).
// For example, the first record is:
//   \x00\x00\xc0\x3f | \x03\x00\x00\x00 | <s>
//   score = 1.5      | byte length = 3    | token bytes
// Lengths count bytes, so UTF-8 "è" occupies 2 bytes. No trailing NUL is stored;
// the C reader adds it in memory after reading the token bytes.
const fixture = "\x08\x00\x00\x00" ++
    "\x00\x00\xc0\x3f\x03\x00\x00\x00<s>" ++
    "\x00\x00\x00\xc0\x03\x00\x00\x00 hi" ++
    "\x00\x00\x80\x3e\x02\x00\x00\x00\xc3\xa8" ++
    "\x00\x00\x00\x00\x01\x00\x00\x00\xff";

fn writeFixture(tmp: testing.TmpDir, bytes: []const u8) ![:0]u8 {
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.bin", .data = bytes });
    return tmp.dir.realPathFileAlloc(io, "tokenizer.bin", testing.allocator);
}

fn checkLoaded(allocator: std.mem.Allocator, path: []const u8) !void {
    var tokenizer = try Tokenizer.init(allocator, io, path, 4);
    defer tokenizer.deinit();

    try testing.expectEqual(@as(usize, 4), tokenizer.vocab_size);
    try testing.expectEqual(@as(u32, 8), tokenizer.max_token_length);
    try testing.expectEqual(@as(usize, 4), tokenizer.vocab.len);
    try testing.expectEqual(@as(usize, 4), tokenizer.vocab_scores.len);

    const tokens = [_][]const u8{ "<s>", " hi", "è", "\xff" };
    const scores = [_]f32{ 1.5, -2, 0.25, 0 };
    for (tokens, scores, 0..) |token, score, id| {
        try testing.expectEqualStrings(token, tokenizer.vocab[id]);
        try testing.expectEqual(score, tokenizer.vocab_scores[id]);
    }
}

fn expectInvalid(allocator: std.mem.Allocator, path: []const u8, count: usize) !void {
    if (Tokenizer.init(allocator, io, path, count)) |value| {
        var tokenizer = value;
        defer tokenizer.deinit();
        return error.TestExpectedError;
    } else |err| {
        // Allow the allocation-failure harness to observe injected OOMs.
        if (err == error.OutOfMemory) return err;
        try testing.expectEqual(error.InvalidTokenizer, err);
    }
}

test "Tokenizer constructor loads binary tokens and scores in token ID order" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeFixture(tmp, fixture);
    defer testing.allocator.free(path);
    try checkLoaded(testing.allocator, path);
}

test "Tokenizer constructor initializes all byte pieces and defers sorted vocabulary" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeFixture(tmp, fixture);
    defer testing.allocator.free(path);
    var tokenizer = try Tokenizer.init(testing.allocator, io, path, 4);
    defer tokenizer.deinit();

    try testing.expect(tokenizer.sorted_vocab == null);
    for (tokenizer.byte_pieces, 0..) |piece, byte| {
        try testing.expectEqual(@as(u8, @intCast(byte)), piece[0]);
        try testing.expectEqual(@as(u8, 0), piece[1]);
    }
}

test "Tokenizer constructor propagates FileNotFound" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // Resolve the existing directory, then append a filename that does not exist.
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);
    const path = try std.fs.path.join(testing.allocator, &.{ dir_path, "missing.bin" });
    defer testing.allocator.free(path);
    if (Tokenizer.init(testing.allocator, io, path, 4)) |value| {
        var tokenizer = value;
        defer tokenizer.deinit();
        return error.TestExpectedError;
    } else |err| {
        try testing.expectEqual(error.FileNotFound, err);
    }
}

test "Tokenizer constructor rejects every truncated prefix including partial records" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (0..fixture.len) |len| {
        const path = try writeFixture(tmp, fixture[0..len]);
        defer testing.allocator.free(path);
        try expectInvalid(testing.allocator, path, 4);
    }
}

test "Tokenizer constructor rejects invalid lengths and header" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // First record's length is at offset 8. Avoid accepting a signed negative
    // length as a huge allocation request, or a token exceeding the header limit.
    for ([_][4]u8{
        .{ 0xff, 0xff, 0xff, 0xff }, // -1
        .{ 9, 0, 0, 0 }, // larger than max_token_length=8
    }) |length| {
        var bytes = fixture.*;
        @memcpy(bytes[8..12], &length);
        const path = try writeFixture(tmp, &bytes);
        defer testing.allocator.free(path);
        try expectInvalid(testing.allocator, path, 4);
    }
    var bytes = fixture.*;
    @memset(bytes[0..4], 0);
    const path = try writeFixture(tmp, &bytes);
    defer testing.allocator.free(path);
    try expectInvalid(testing.allocator, path, 4);
}

test "Tokenizer constructor rejects nonpositive headers before allocating" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][4]u8{
        .{ 0, 0, 0, 0 }, // zero
        .{ 0xff, 0xff, 0xff, 0xff }, // -1
        .{ 0, 0, 0, 0x80 }, // minInt(i32)
    }) |header| {
        // An empty token would otherwise allow a zero header to pass.
        var bytes: [12]u8 = @splat(0);
        @memcpy(bytes[0..4], &header);
        const path = try writeFixture(tmp, &bytes);
        defer testing.allocator.free(path);
        var failing_allocator = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
        try expectInvalid(failing_allocator.allocator(), path, 1);
        try testing.expect(!failing_allocator.has_induced_failure);
    }
}

test "Tokenizer constructor rejects negative lengths with the largest valid header" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeFixture(
        tmp,
        "\xff\xff\xff\x7f" ++ // maxInt(i32) header
            "\x00\x00\x00\x00" ++ // score = 0
            "\xff\xff\xff\xff", // length = -1
    );
    defer testing.allocator.free(path);
    // Bound memory usage if a regression interprets -1 as a huge allocation.
    var buffer: [4096]u8 = undefined;
    var allocator = std.heap.FixedBufferAllocator.init(&buffer);
    try expectInvalid(allocator.allocator(), path, 1);
}

test "Tokenizer constructor accepts an empty token with a positive header" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeFixture(
        tmp,
        "\x01\x00\x00\x00" ++ // max_token_length = 1
            "\x00\x00\x00\x00" ++ // score = 0
            "\x00\x00\x00\x00", // byte length = 0
    );
    defer testing.allocator.free(path);
    var tokenizer = try Tokenizer.init(testing.allocator, io, path, 1);
    defer tokenizer.deinit();
    try testing.expectEqualStrings("", tokenizer.vocab[0]);
    try testing.expectEqual(@as(f32, 0), tokenizer.vocab_scores[0]);
}

test "Tokenizer constructor propagates read errors and cancellation throughout records" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeFixture(tmp, fixture);
    defer testing.allocator.free(path);

    inline for (.{ error.InputOutput, error.Canceled }) |failure| {
        // Fail at the header, score, length, token, and last token respectively.
        inline for (.{ 0, 4, 8, 12, fixture.len - 1 }) |fail_after| {
            const FailingRead = struct {
                fn read(_: ?*anyopaque, _: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
                    if (offset >= fail_after) return failure;
                    const start: usize = @intCast(offset);
                    var copied: usize = 0;
                    for (data) |buffer| {
                        const n = @min(buffer.len, fail_after - start - copied);
                        @memcpy(buffer[0..n], fixture[start + copied ..][0..n]);
                        copied += n;
                        if (start + copied == fail_after) break;
                    }
                    return copied;
                }
            };

            // Preserve the real I/O backend for opening and closing the file.
            var vtable = io.vtable.*;
            vtable.fileReadPositional = FailingRead.read;
            var failing_io = io;
            failing_io.vtable = &vtable;
            if (Tokenizer.init(testing.allocator, failing_io, path, 4)) |value| {
                var tokenizer = value;
                defer tokenizer.deinit();
                return error.TestExpectedError;
            } else |err| {
                try testing.expectEqual(failure, err);
            }
        }
    }
}

test "Tokenizer constructor rejects zero vocabulary and missing vocabulary records" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeFixture(tmp, fixture);
    defer testing.allocator.free(path);
    try expectInvalid(testing.allocator, path, 0);
    try expectInvalid(testing.allocator, path, 5);
}

test "Tokenizer constructor and deinit release all memory at every allocation failure" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeFixture(tmp, fixture);
    defer testing.allocator.free(path);
    try testing.checkAllAllocationFailures(testing.allocator, checkLoaded, .{path});
}

test "Tokenizer constructor releases partial vocabulary on malformed input and OOM" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // Fail late, after three complete tokens have been read and possibly allocated.
    const path = try writeFixture(tmp, fixture[0 .. fixture.len - 1]);
    defer testing.allocator.free(path);
    try testing.checkAllAllocationFailures(testing.allocator, expectInvalid, .{ path, @as(usize, 4) });
}

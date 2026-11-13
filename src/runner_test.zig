const std = @import("std");
const Runner = @import("runner.zig").Runner;
const Sampler = @import("sampler.zig").Sampler;
const fixtures = @import("test_fixtures.zig");
const testing = std.testing;

test "generate echoes the prompt then samples within the step budget" {
    var model = try fixtures.model(testing.allocator, 'x' + 3);
    defer model.state.deinit();
    var tokenizer = try fixtures.tokenizer(testing.allocator);
    defer tokenizer.deinit();
    var sampler = try Sampler.init(testing.allocator, fixtures.vocab_size, 0, 0.9, 42);
    defer sampler.deinit();
    var runner = Runner{ .allocator = testing.allocator, .io = testing.io, .transformer = &model, .tokenizer = &tokenizer, .sampler = &sampler };
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    // "abc" merges into one token (including its dummy space), following BOS.
    try runner.generate("abc", 4, &output.writer);
    try testing.expectEqualStrings("abcxxx\n", output.written());
    try testing.expectEqual(@as(u64, 42), sampler.rng_state);
    try testing.expectEqual(@as(usize, 2), runner.stats.prompt_tokens);
    try testing.expectEqual(@as(usize, 2), runner.stats.decode_steps);
    try testing.expectEqual(@as(usize, 3), runner.stats.generated_tokens);
    try testing.expectEqual(@as(usize, 3), runner.stats.sampling_calls);
    try testing.expectEqual(@as(usize, 3), runner.stats.loop_steps);
}

test "generate stops on EOS without displaying special tokens and rejects oversized prompts" {
    var model = try fixtures.model(testing.allocator, 2);
    defer model.state.deinit();
    var tokenizer = try fixtures.tokenizer(testing.allocator);
    defer tokenizer.deinit();
    var sampler = try Sampler.init(testing.allocator, fixtures.vocab_size, 0, 1, 42);
    defer sampler.deinit();
    var runner = Runner{ .allocator = testing.allocator, .io = testing.io, .transformer = &model, .tokenizer = &tokenizer, .sampler = &sampler };
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try runner.generate("", 1000, &output.writer);
    try testing.expectEqualStrings("\n", output.written());
    try testing.expectEqual(@as(usize, 0), runner.stats.generated_tokens);
    try testing.expectEqual(@as(usize, 1), runner.stats.prompt_tokens);
    try testing.expectError(error.PromptTooLong, runner.generate("abc", 1, &output.writer));
}

test "chat supports multiple turns, CLI system prompt, CRLF, and EOF" {
    var model = try fixtures.model(testing.allocator, 2);
    defer model.state.deinit();
    var tokenizer = try fixtures.tokenizer(testing.allocator);
    defer tokenizer.deinit();
    var sampler = try Sampler.init(testing.allocator, fixtures.vocab_size, 1, 1, 42);
    defer sampler.deinit();
    // Make EOS overwhelmingly likely while still exercising RNG consumption.
    const classifier = @constCast(model.weights.wcls);
    @memset(classifier[8..12], 1000);
    var runner = Runner{ .allocator = testing.allocator, .io = testing.io, .transformer = &model, .tokenizer = &tokenizer, .sampler = &sampler };
    var input = std.Io.Reader.fixed("second\r\n");
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try runner.run(.{ .mode = "chat", .prompt = "first", .system_prompt = "be brief" }, &input, &output.writer);
    try testing.expectEqualStrings("Assistant: \nUser: Assistant: \nUser: ", output.written());
    var expected_state: u64 = 42;
    _ = Sampler.random_f32(&expected_state);
    _ = Sampler.random_f32(&expected_state);
    try testing.expectEqual(expected_state, sampler.rng_state);
    try testing.expectEqual(@as(usize, 2), runner.stats.sampling_calls);
    try testing.expectEqual(@as(usize, 0), runner.stats.generated_tokens);
    try testing.expectEqual(@as(usize, 2), runner.stats.decode_steps);
}

test "performance report converts nanoseconds to throughput and handles empty runs" {
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    const empty: Runner.Stats = .{};
    try empty.report(&output.writer);
    try testing.expect(std.mem.indexOf(u8, output.written(), "0 tokens, 0.00 ms, 0.00 tok/s") != null);
    const stats: Runner.Stats = .{
        .prompt_tokens = 4,
        .prompt_ns = 2 * std.time.ns_per_s,
        .generated_tokens = 6,
        .decode_ns = std.time.ns_per_s,
        .sampling_ns = std.time.ns_per_s,
        .loop_steps = 8,
        .loop_ns = 4 * std.time.ns_per_s,
    };
    try stats.report(&output.writer);
    try testing.expect(std.mem.indexOf(u8, output.written(), "4 tokens, 2000.00 ms, 2.00 tok/s") != null);
    try testing.expect(std.mem.indexOf(u8, output.written(), "6 tokens, 2000.00 ms, 3.00 tok/s") != null);
    try testing.expect(std.mem.indexOf(u8, output.written(), "8 steps, 4000.00 ms, 2.00 tok/s") != null);
}

test "chat reads system and user prompts interactively and accepts EOF without newline" {
    var model = try fixtures.model(testing.allocator, 2);
    defer model.state.deinit();
    var tokenizer = try fixtures.tokenizer(testing.allocator);
    defer tokenizer.deinit();
    var sampler = try Sampler.init(testing.allocator, fixtures.vocab_size, 0, 1, 42);
    defer sampler.deinit();
    var runner = Runner{ .allocator = testing.allocator, .io = testing.io, .transformer = &model, .tokenizer = &tokenizer, .sampler = &sampler };
    var input = std.Io.Reader.fixed("\nhello");
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try runner.chat("", null, 0, &input, &output.writer);
    try testing.expectEqualStrings("Enter system prompt (optional): User: Assistant: \nUser: ", output.written());
    try testing.expectError(error.InvalidMode, runner.run(.{ .mode = "typo" }, &input, &output.writer));
}

const std = @import("std");
const Args = @import("args.zig");
const ArgsValues = Args.ArgsValues;
const ArgsParser = Args.ArgsParser;

test "float options distinguish missing, valid, and invalid values" {
    var result = ArgsValues{ .values = std.StringHashMap([]const u8).init(std.testing.allocator) };
    defer result.deinit();

    try std.testing.expectEqual(@as(?f64, null), try result.getFloatOption("temperature"));

    const valid_values = .{
        .{ "0", @as(f64, 0) },
        .{ "0.75", @as(f64, 0.75) },
        .{ "-2.5", @as(f64, -2.5) },
        .{ "1e3", @as(f64, 1000) },
        .{ "2.5e-2", @as(f64, 0.025) },
    };
    inline for (valid_values) |case| {
        try result.values.put("temperature", case[0]);
        try std.testing.expectEqual(@as(?f64, case[1]), try result.getFloatOption("temperature"));
    }

    for ([_][]const u8{ "", "abc", "1.2.3", "1e", "0.5abc" }) |value| {
        try result.values.put("temperature", value);
        try std.testing.expectError(error.InvalidCharacter, result.getFloatOption("temperature"));
    }
}

// Run with: zig test src/args_test.zig --test-filter "allocator lifecycle"
test "allocator lifecycle: parser configuration and returned values" {
    // Default settings do not induce allocation failures. The wrapper counts
    // bytes requested from and returned to the underlying testing allocator.
    var tracking = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const Diagnostics = struct {
        fn print(stage: []const u8, tracker: *const std.testing.FailingAllocator) void {
            std.debug.print("{s}: allocated={d}, freed={d}, active={d} bytes\n", .{
                stage,
                tracker.allocated_bytes,
                tracker.freed_bytes,
                tracker.allocated_bytes - tracker.freed_bytes,
            });
        }
    };

    {
        // The tracker outlives both the parser and the returned values.
        var result = parse: {
            var parser = ArgsParser.init(tracking.allocator());
            defer parser.deinit();

            Diagnostics.print("After parser.init", &tracking);
            try std.testing.expectEqual(@as(usize, 0), tracking.allocated_bytes);

            try parser.addOption(.{
                .name = "temperature",
                .default_value = "1.0",
                .is_required = false,
            });
            try parser.addPositional(.{ .name = "checkpoint" });
            Diagnostics.print("After parser configuration", &tracking);

            // String literals need no allocation and outlive both objects.
            const values = try parser.parseArgs(&.{"model.bin"});
            Diagnostics.print("After parseArgs (parser + result)", &tracking);
            break :parse values;
        };
        defer result.deinit();

        // Leaving the labeled block ran parser.deinit, but result is alive.
        Diagnostics.print("After parser.deinit (result remains)", &tracking);
        try std.testing.expect(tracking.freed_bytes > 0);
        try std.testing.expect(tracking.allocated_bytes > tracking.freed_bytes);
        try std.testing.expectEqualStrings("model.bin", result.getStrOption("checkpoint").?);
    }

    Diagnostics.print("After result.deinit", &tracking);
    try std.testing.expectEqual(tracking.allocated_bytes, tracking.freed_bytes);
}

test "integer options distinguish missing, valid, and invalid values" {
    var result = ArgsValues{ .values = std.StringHashMap([]const u8).init(std.testing.allocator) };
    defer result.deinit();

    try std.testing.expectEqual(@as(?i64, null), try result.getIntOption("count"));

    const valid_values = .{
        .{ "0", @as(i64, 0) },
        .{ "42", @as(i64, 42) },
        .{ "-42", @as(i64, -42) },
        .{ "9223372036854775807", std.math.maxInt(i64) },
        .{ "-9223372036854775808", std.math.minInt(i64) },
    };
    inline for (valid_values) |case| {
        try result.values.put("count", case[0]);
        try std.testing.expectEqual(@as(?i64, case[1]), try result.getIntOption("count"));
    }

    for ([_][]const u8{ "", "abc", "1.5" }) |value| {
        try result.values.put("count", value);
        try std.testing.expectError(error.InvalidCharacter, result.getIntOption("count"));
    }
    for ([_][]const u8{ "9223372036854775808", "-9223372036854775809" }) |value| {
        try result.values.put("count", value);
        try std.testing.expectError(error.Overflow, result.getIntOption("count"));
    }
}

test "parse named options, flags, and positionals" {
    var parser = ArgsParser.init(std.testing.allocator);
    defer parser.deinit();
    try parser.addOption(.{ .name = "verbose", .short_name = "v", .description = null, .is_flag = true, .is_required = false });
    try parser.addOption(.{ .name = "output", .short_name = "o", .description = null });
    try parser.addPositional(.{ .name = "input", .description = null });

    var result = try parser.parseArgs(&.{ "-v", "--output=first", "-o", "second", "input.bin" });
    defer result.deinit();
    try std.testing.expectEqualStrings("true", result.getStrOption("verbose").?);
    try std.testing.expectEqualStrings("second", result.getStrOption("output").?);
    try std.testing.expectEqualStrings("input.bin", result.getStrOption("input").?);

    var long_result = try parser.parseArgs(&.{ "--verbose", "--output", "file.bin", "--", "-input.bin" });
    defer long_result.deinit();
    try std.testing.expectEqualStrings("true", long_result.getStrOption("verbose").?);
    try std.testing.expectEqualStrings("file.bin", long_result.getStrOption("output").?);
    try std.testing.expectEqualStrings("-input.bin", long_result.getStrOption("input").?);
}

test "parse defaults and omitted options" {
    var parser = ArgsParser.init(std.testing.allocator);
    defer parser.deinit();
    try parser.addOption(.{ .name = "verbose", .description = null, .is_flag = true, .is_required = false });
    try parser.addOption(.{ .name = "output", .description = null, .default_value = "out.bin" });
    try parser.addOption(.{ .name = "optional", .description = null, .is_required = false });
    try parser.addPositional(.{ .name = "input", .description = null, .default_value = "in.bin" });

    var result = try parser.parseArgs(&.{});
    defer result.deinit();
    try std.testing.expectEqualStrings("false", result.getStrOption("verbose").?);
    try std.testing.expectEqualStrings("out.bin", result.getStrOption("output").?);
    try std.testing.expectEqualStrings("in.bin", result.getStrOption("input").?);
    try std.testing.expect(result.getStrOption("optional") == null);
}

test "parse rejects invalid and missing arguments" {
    var parser = ArgsParser.init(std.testing.allocator);
    defer parser.deinit();
    try parser.addOption(.{ .name = "verbose", .short_name = "v", .description = null, .is_flag = true, .is_required = false });
    try parser.addOption(.{ .name = "output", .short_name = "o", .description = null });
    try parser.addPositional(.{ .name = "input", .description = null });

    try std.testing.expectError(error.UnknownOption, parser.parseArgs(&.{"--unknown"}));
    try std.testing.expectError(error.UnknownOption, parser.parseArgs(&.{"-x"}));
    try std.testing.expectError(error.MissingOptionValue, parser.parseArgs(&.{"-o"}));
    try std.testing.expectError(error.UnexpectedOptionValue, parser.parseArgs(&.{"--verbose=true"}));
    try std.testing.expectError(error.MissingRequiredArgument, parser.parseArgs(&.{}));
    try std.testing.expectError(error.MissingRequiredArgument, parser.parseArgs(&.{"--output=x"}));
    try std.testing.expectError(error.UnexpectedPositional, parser.parseArgs(&.{ "--output=x", "one", "two" }));
}

test "parse boolean options" {
    var parser = ArgsParser.init(std.testing.allocator);
    defer parser.deinit();
    try parser.addOption(.{ .name = "boolean1", .short_name = "b1", .is_flag = true, .is_required = false });
    try parser.addOption(.{ .name = "boolean2", .short_name = "b2", .is_flag = true, .is_required = false });

    var result = try parser.parseArgs(&.{"--boolean1"});
    defer result.deinit();
    try std.testing.expect((try result.getBoolOption("boolean1")));
    try std.testing.expect(!(try result.getBoolOption("boolean2")));

    var result2 = try parser.parseArgs(&.{"-b1"});
    defer result2.deinit();
    try std.testing.expect((try result2.getBoolOption("boolean1")));
    try std.testing.expect(!(try result2.getBoolOption("boolean2")));
}

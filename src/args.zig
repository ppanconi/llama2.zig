const std = @import("std");

pub const ArgOption = struct {
    name: []const u8,
    short_name: ?[]const u8 = null,
    description: ?[]const u8 = null,
    is_flag: bool = false,
    is_required: bool = true,
    default_value: ?[]const u8 = null,
};

pub const ArgsParser = struct {
    allocator: std.mem.Allocator,
    options: std.StringHashMap(ArgOption),
    positionals: std.ArrayList(ArgOption),

    pub fn init(allocator: std.mem.Allocator) ArgsParser {
        return ArgsParser{
            .allocator = allocator,
            .options = std.StringHashMap(ArgOption).init(allocator),
            .positionals = .empty,
        };
    }

    pub fn deinit(self: *ArgsParser) void {
        self.options.deinit();
        self.positionals.deinit(self.allocator);
    }

    pub fn addOption(self: *ArgsParser, comptime option: ArgOption) !void {
        try self.options.put(option.name, option);
    }

    pub fn addPositional(self: *ArgsParser, comptime option: ArgOption) !void {
        try self.positionals.append(self.allocator, option);
    }

    pub fn parseProcess(self: *ArgsParser, proc_init: std.process.Init) !ArgsValues {
        const args = try proc_init.minimal.args.toSlice(proc_init.arena.allocator());
        // Skip the executable name. Argument strings live in the process arena.
        return self.parseArgs(args[1..]);
    }

    // Values borrow argument strings and option defaults; keep those alive until
    // the result is no longer needed. Repeated options use the last value.
    pub fn parseArgs(self: *ArgsParser, args: []const [:0]const u8) !ArgsValues {
        var result = ArgsValues{ .values = std.StringHashMap([]const u8).init(self.allocator) };
        errdefer result.deinit();

        var positional_index: usize = 0;
        var options_enabled = true;
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            std.debug.print("evaluating {s} arg\n", .{arg});
            if (options_enabled and std.mem.eql(u8, arg, "--")) {
                options_enabled = false;
                continue;
            }

            if (options_enabled and arg.len > 1 and arg[0] == '-') {
                const is_long = std.mem.startsWith(u8, arg, "--");
                const prefix_len: usize = if (is_long) 2 else 1;
                const equals = std.mem.indexOfScalar(u8, arg, '=');
                const name = arg[prefix_len .. equals orelse arg.len];
                const option = if (is_long)
                    self.options.get(name) orelse return error.UnknownOption
                else
                    self.findShortOption(name) orelse return error.UnknownOption;

                const value: []const u8 = if (option.is_flag) blk: {
                    if (equals != null) return error.UnexpectedOptionValue;
                    break :blk "true";
                } else if (equals) |index|
                    arg[index + 1 ..]
                else blk: {
                    i += 1;
                    if (i >= args.len) return error.MissingOptionValue;
                    break :blk args[i];
                };
                try result.values.put(option.name, value);
            } else {
                if (positional_index >= self.positionals.items.len)
                    return error.UnexpectedPositional;
                const option = self.positionals.items[positional_index];
                try result.values.put(option.name, arg);
                positional_index += 1;
            }
        }

        var options = self.options.valueIterator();
        while (options.next()) |option| {
            try applyDefault(&result, option.*);
        }
        for (self.positionals.items) |option| {
            try applyDefault(&result, option);
        }
        return result;
    }

    fn findShortOption(self: *ArgsParser, name: []const u8) ?ArgOption {
        var options = self.options.valueIterator();
        while (options.next()) |option| {
            if (option.short_name) |short_name| {
                if (std.mem.eql(u8, short_name, name)) return option.*;
            }
        }
        return null;
    }

    fn applyDefault(result: *ArgsValues, option: ArgOption) !void {
        if (result.values.contains(option.name)) return;
        if (option.default_value) |value| {
            try result.values.put(option.name, value);
        } else if (option.is_required) {
            return error.MissingRequiredArgument;
        } else if (option.is_flag) {
            try result.values.put(option.name, "false");
        }
    }
};

pub const ArgsValues = struct {
    values: std.StringHashMap([]const u8),

    pub fn deinit(self: *ArgsValues) void {
        self.values.deinit();
    }

    pub fn getStrOption(self: *ArgsValues, option: []const u8) ?[]const u8 {
        return self.values.get(option);
    }

    pub fn getIntOption(self: *const ArgsValues, option: []const u8) !?i64 {
        const value = self.values.get(option) orelse return null;
        return try std.fmt.parseInt(i64, value, 10);
    }

    pub fn getFloatOption(self: *const ArgsValues, option: []const u8) !?f64 {
        const value = self.values.get(option) orelse return null;
        return try std.fmt.parseFloat(f64, value);
    }

    pub fn getBoolOption(self: *const ArgsValues, option: []const u8) !bool {
        const value = self.values.get(option) orelse return false;
        if (std.mem.eql(u8, value, "true")) return true;
        if (std.mem.eql(u8, value, "false")) return false;
        return error.InvalidCharacter;
    }

    pub fn format(self: *const ArgsValues, writer: anytype) !void {
        var options = self.values.iterator();
        while (options.next()) |option| {
            try writer.print("{s}={s}\n", .{ option.key_ptr.*, option.value_ptr.* });
        }
    }
};

test {
    _ = @import("args_test.zig");
}

// Run with: zig test src/args.zig --test-filter "allocator lifecycle"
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

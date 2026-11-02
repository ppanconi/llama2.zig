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

    /// The comptime configuration keeps names and default strings in static
    /// storage, so they remain valid after the parser and its results are freed.
    pub fn addOption(self: *ArgsParser, comptime option: ArgOption) !void {
        try self.options.put(option.name, option);
    }

    /// Like addOption, requires comptime configuration with static string storage.
    pub fn addPositional(self: *ArgsParser, comptime option: ArgOption) !void {
        try self.positionals.append(self.allocator, option);
    }

    /// Parse process arguments using the process arena for any required allocations.
    /// Depending on the platform, argument strings are stored in that arena or
    /// borrowed directly from the original process arguments.
    /// ArgsValues owns only its map, not the strings referenced by its values.
    /// String slices retrieved before ArgsValues.deinit() remain valid afterwards,
    /// while their process argument storage and the process arena remain alive.
    /// Default strings come from the comptime ArgOption configurations passed to
    /// addOption/addPositional and remain available for the entire process lifetime.
    /// Boolean flags use the static string literals "true" and "false".
    pub fn parseProcess(self: *ArgsParser, proc_init: std.process.Init) !ArgsValues {
        const args = try proc_init.minimal.args.toSlice(proc_init.arena.allocator());
        // Skip the executable name; parseArgs borrows the argument strings.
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

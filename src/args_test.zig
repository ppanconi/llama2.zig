const std = @import("std");
const ArgsValues = @import("args.zig").ArgsValues;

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

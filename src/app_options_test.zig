const std = @import("std");
const ArgsValues = @import("args.zig").ArgsValues;
const AppOptions = @import("app_options.zig").AppOptions;
const testing = std.testing;

fn defaultValues() !ArgsValues {
    var values = ArgsValues{ .values = std.StringHashMap([]const u8).init(testing.allocator) };
    errdefer values.deinit();
    try values.values.put("checkpoint", "model.bin");
    try values.values.put("tokenizer", "tokenizer.bin");
    try values.values.put("temperature", "1.0");
    try values.values.put("topp", "0.9");
    try values.values.put("seed", "0");
    try values.values.put("steps", "0");
    try values.values.put("prompt", "");
    try values.values.put("mode", "generate");
    return values;
}

test "AppOptions resolves defaults and limits steps after loading the model" {
    var values = try defaultValues();
    defer values.deinit();
    const options = try AppOptions.fromValues(&values, 1234);
    try testing.expectEqual(@as(u64, 1234), options.seed);
    try testing.expectEqual(@as(f32, 1), options.temperature);
    try testing.expectEqual(@as(f32, 0.9), options.topp);
    try testing.expectEqualStrings("model.bin", options.checkpoint);
    try testing.expectEqualStrings("tokenizer.bin", options.tokenizer);
    try testing.expectEqualStrings("generate", options.mode);
    try testing.expect(!options.help);
    try testing.expectEqual(@as(i32, 512), options.stepsForModel(512));

    for ([_][]const u8{ "0", "3000000000", "9223372036854775807" }) |steps| {
        try values.values.put("steps", steps);
        const normalized = try AppOptions.fromValues(&values, 1234);
        try testing.expectEqual(@as(i32, 512), normalized.stepsForModel(512));
    }
    try values.values.put("steps", "20");
    const limited = try AppOptions.fromValues(&values, 1234);
    try testing.expectEqual(@as(i32, 20), limited.stepsForModel(512));
}

test "AppOptions preserves explicit sampler parameters and seeds" {
    var values = try defaultValues();
    defer values.deinit();
    try values.values.put("temperature", "0.75");
    try values.values.put("topp", "0.8");
    try values.values.put("seed", "42");
    const options = try AppOptions.fromValues(&values, 0);
    try testing.expectEqual(@as(f32, 0.75), options.temperature);
    try testing.expectEqual(@as(f32, 0.8), options.topp);
    try testing.expectEqual(@as(u64, 42), options.seed);
}

test "AppOptions rejects invalid numeric arguments before loading the model" {
    var values = try defaultValues();
    defer values.deinit();
    for ([_][]const u8{ "abc", "-1", "nan", "inf", "-inf", "1e100" }) |temperature| {
        try values.values.put("temperature", temperature);
        try testing.expectError(error.InvalidTemperature, AppOptions.fromValues(&values, 1234));
    }
    try values.values.put("temperature", "1");
    for ([_][]const u8{ "abc", "-0.1", "1.5", "nan", "inf" }) |topp| {
        try values.values.put("topp", topp);
        try testing.expectError(error.InvalidTopp, AppOptions.fromValues(&values, 1234));
    }
    try values.values.put("topp", "0.9");
    for ([_][]const u8{ "abc", "-1", "9223372036854775808" }) |steps| {
        try values.values.put("steps", steps);
        try testing.expectError(error.InvalidSteps, AppOptions.fromValues(&values, 1234));
    }
    try values.values.put("steps", "0");
    try testing.expectError(error.InvalidSeed, AppOptions.fromValues(&values, 0));
}

test "AppOptions rejects unknown run modes" {
    var values = try defaultValues();
    defer values.deinit();
    try values.values.put("mode", "typo");
    try testing.expectError(error.InvalidMode, AppOptions.fromValues(&values, 1234));
}

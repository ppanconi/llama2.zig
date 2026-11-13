const std = @import("std");
const Io = std.Io;
const Args = @import("args.zig");
const AppOptions = @import("app_options.zig").AppOptions;

const llama2_zig = @import("llama2_zig");
const Transformer = llama2_zig.Transformer;
const Tokenizer = llama2_zig.Tokenizer;
const Sampler = llama2_zig.Sampler;
const Runner = llama2_zig.Runner;

pub fn main(init: std.process.Init) !void {
    // This is appropriate for anything that lives as long as the process.
    // const arena: std.mem.Allocator = init.arena.allocator();

    // In order to do I/O operations need an `Io` instance.
    const io = init.io;

    const options = try provideAppOptions(init);

    // Stdout is for the actual output of your application, for example if you
    // are implementing gzip, then only the compressed bytes should be sent to
    // stdout, not any debugging messages.
    var stdout_buffer: [1024]u8 = undefined;
    var stdout_file_writer: Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout_writer = &stdout_file_writer.interface;

    const model_start = Io.Clock.awake.now(io);
    var transformer = try Transformer.init(
        init.gpa,
        init.io,
        options.checkpoint,
    );
    defer transformer.deinit(init.io);
    const model_ns = model_start.durationTo(Io.Clock.awake.now(io)).toNanoseconds();

    const tokenizer_start = Io.Clock.awake.now(io);
    var tokenizer = try Tokenizer.init(
        init.gpa,
        io,
        options.tokenizer,
        @intCast(transformer.config.vocab_size),
    );
    defer tokenizer.deinit();
    const tokenizer_ns = tokenizer_start.durationTo(Io.Clock.awake.now(io)).toNanoseconds();

    var sampler = try Sampler.init(
        init.gpa,
        @intCast(transformer.config.vocab_size),
        options.temperature,
        options.topp,
        options.seed,
    );
    defer sampler.deinit();

    var stdin_buffer: [4096]u8 = undefined;
    var stdin_reader = Io.File.stdin().reader(io, &stdin_buffer);
    var runner = Runner{
        .allocator = init.gpa,
        .io = io,
        .transformer = &transformer,
        .tokenizer = &tokenizer,
        .sampler = &sampler,
    };
    try runner.run(.{
        .mode = options.mode,
        .prompt = options.prompt,
        .system_prompt = options.system_prompt,
        .steps = @intCast(options.stepsForModel(transformer.config.seq_len)),
    }, &stdin_reader.interface, stdout_writer);

    var stderr_buffer: [2048]u8 = undefined;
    var stderr_writer = Io.File.Writer.init(.stderr(), io, &stderr_buffer);
    try stderr_writer.interface.print("[perf] load: model={d:.2} ms, tokenizer={d:.2} ms\n", .{
        @as(f64, @floatFromInt(model_ns)) / std.time.ns_per_ms,
        @as(f64, @floatFromInt(tokenizer_ns)) / std.time.ns_per_ms,
    });
    try runner.stats.report(&stderr_writer.interface);
    try stderr_writer.interface.flush();
}

fn provideAppOptions(init: std.process.Init) !AppOptions {
    var parser = Args.ArgsParser.init(init.gpa);
    defer parser.deinit();

    try parser.addOption(.{
        .name = "help",
        .short_name = "h",
        .description = "Show this help message",
        .is_flag = true,
        .is_required = false,
    });

    try parser.addPositional(.{
        .name = "checkpoint",
        .description = "Path to the model checkpoint",
    });

    try parser.addOption(.{
        .name = "temperature",
        .short_name = "t",
        .description = "Sampling temperature in [0, inf]; 0 = greedy deterministic",
        .is_required = false,
        .default_value = "1.0",
    });

    try parser.addOption(.{
        .name = "topp",
        .short_name = "p",
        .description = "Top-p (nucleus) sampling probability in [0, 1]",
        .is_required = false,
        .default_value = "0.9",
    });

    try parser.addOption(.{
        .name = "seed",
        .short_name = "s",
        .description = "Random seed; 0 = seed with the current time",
        .is_required = false,
        .default_value = "0",
    });

    try parser.addOption(.{
        .name = "steps",
        .short_name = "n",
        .description = "Number of steps to run; 0 = max_seq_len",
        .is_required = false,
        .default_value = "0",
    });

    try parser.addOption(.{
        .name = "prompt",
        .short_name = "i",
        .description = "Input prompt",
        .is_required = false,
        .default_value = "",
    });

    try parser.addOption(.{
        .name = "tokenizer",
        .short_name = "z",
        .description = "Path to the tokenizer",
        .is_required = false,
        .default_value = "tokenizer.bin",
    });

    try parser.addOption(.{
        .name = "mode",
        .short_name = "m",
        .description = "Run mode: generate or chat",
        .is_required = false,
        .default_value = "generate",
    });

    try parser.addOption(.{
        .name = "system-prompt",
        .short_name = "y",
        .description = "Optional system prompt in chat mode",
        .is_required = false,
    });

    var values = try parser.parseProcess(init);
    defer values.deinit();
    return AppOptions.fromValues(&values, std.Io.Timestamp.now(init.io, .real).toSeconds()) catch |err| {
        switch (err) {
            error.InvalidMode => std.log.err("Invalid --mode: expected generate or chat", .{}),
            error.InvalidTemperature => std.log.err("Invalid --temperature: expected a finite number in [0, {d}]", .{std.math.floatMax(f32)}),
            error.InvalidTopp => std.log.err("Invalid --topp: expected a finite number in [0, 1]", .{}),
            error.InvalidSeed => std.log.err("Invalid --seed: expected an integer in [0, 9223372036854775807]; 0 uses the current time", .{}),
            error.InvalidSteps => std.log.err("Invalid --steps: expected an integer in [0, 9223372036854775807]; 0 uses the model's sequence length", .{}),
            else => std.log.err("Error parsing arguments: {any}", .{err}),
        }
        return err;
    };
}

test {
    _ = @import("args_test.zig");
    _ = @import("app_options_test.zig");
}

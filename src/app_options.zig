const std = @import("std");
const ArgsValues = @import("args.zig").ArgsValues;

/// Strings borrow process arguments or static defaults; no allocation is owned.
pub const AppOptions = struct {
    checkpoint: []const u8,
    tokenizer: []const u8,
    temperature: f32,
    topp: f32,
    seed: u64,
    /// Zero means the model's full sequence length.
    steps: i64,
    prompt: []const u8,
    mode: []const u8,
    system_prompt: ?[]const u8,
    help: bool,

    /// Requires values returned by the configured CLI parser, with defaults applied.
    pub fn fromValues(values: *ArgsValues, time_seed: i64) !AppOptions {
        const temperature = (values.getFloatOption("temperature") catch return error.InvalidTemperature).?;
        if (!std.math.isFinite(temperature) or temperature < 0 or temperature > std.math.floatMax(f32))
            return error.InvalidTemperature;

        const topp = (values.getFloatOption("topp") catch return error.InvalidTopp).?;
        if (!std.math.isFinite(topp) or topp < 0 or topp > 1) return error.InvalidTopp;

        const req_seed = (values.getIntOption("seed") catch return error.InvalidSeed).?;
        if (req_seed < 0) return error.InvalidSeed;
        const seed = if (req_seed == 0) time_seed else req_seed;
        if (seed <= 0) return error.InvalidSeed;

        const req_steps = (values.getIntOption("steps") catch return error.InvalidSteps).?;
        if (req_steps < 0) return error.InvalidSteps;
        const mode = values.getStrOption("mode").?;
        if (!std.mem.eql(u8, mode, "generate") and !std.mem.eql(u8, mode, "chat")) return error.InvalidMode;
        return .{
            .checkpoint = values.getStrOption("checkpoint").?,
            .tokenizer = values.getStrOption("tokenizer").?,
            .temperature = @floatCast(temperature),
            .topp = @floatCast(topp),
            .seed = @intCast(seed),
            .steps = req_steps,
            .prompt = values.getStrOption("prompt").?,
            .mode = mode,
            .system_prompt = values.getStrOption("system-prompt"),
            .help = try values.getBoolOption("help"),
        };
    }

    /// The sequence length is known only after loading the model.
    pub fn stepsForModel(self: AppOptions, seq_len: i32) i32 {
        return if (self.steps == 0) seq_len else @intCast(@min(self.steps, seq_len));
    }

    pub fn format(self: AppOptions, writer: anytype) !void {
        try writer.print(
            "checkpoint={s}\ntokenizer={s}\ntemperature={d}\ntopp={d}\nseed={d}\nsteps={d}\nprompt={s}\nmode={s}\nsystem-prompt={s}\nhelp={}\n",
            .{ self.checkpoint, self.tokenizer, self.temperature, self.topp, self.seed, self.steps, self.prompt, self.mode, self.system_prompt orelse "", self.help },
        );
    }
};

const std = @import("std");
const Transformer = @import("transformer.zig").Transformer;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Sampler = @import("sampler.zig").Sampler;

/// Coordinates inference and text I/O. Components are borrowed, not owned.
pub const Runner = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    transformer: *Transformer,
    tokenizer: *Tokenizer,
    sampler: *Sampler,
    stats: Stats = .{},

    pub const Stats = struct {
        prompt_tokens: usize = 0,
        decode_steps: usize = 0,
        generated_tokens: usize = 0,
        sampling_calls: usize = 0,
        prompt_ns: u64 = 0,
        decode_ns: u64 = 0,
        sampling_ns: u64 = 0,
        tokenization_ns: u64 = 0,
        active_ns: u64 = 0,
        /// Generate loop after its first iteration, matching run.c's timing scope.
        loop_steps: usize = 0,
        loop_ns: u64 = 0,

        pub fn report(self: Stats, writer: *std.Io.Writer) !void {
            try writer.print("[perf] core build: {s}\n", .{@tagName(@import("builtin").mode)});
            try writer.print("[perf] prompt forward: {d} tokens, {d:.2} ms, {d:.2} tok/s\n", .{ self.prompt_tokens, milliseconds(self.prompt_ns), rate(self.prompt_tokens, self.prompt_ns) });
            const generation_ns = self.decode_ns + self.sampling_ns;
            try writer.print("[perf] generation: {d} tokens, {d:.2} ms, {d:.2} tok/s (forward + sampling)\n", .{ self.generated_tokens, milliseconds(generation_ns), rate(self.generated_tokens, generation_ns) });
            try writer.print("[perf] decode forward: {d} steps, {d:.2} ms; sampling: {d} calls, {d:.2} ms\n", .{ self.decode_steps, milliseconds(self.decode_ns), self.sampling_calls, milliseconds(self.sampling_ns) });
            try writer.print("[perf] tokenization: {d:.2} ms; active total: {d:.2} ms (excludes loading and user input)\n", .{ milliseconds(self.tokenization_ns), milliseconds(self.active_ns) });
            if (self.loop_steps > 0) {
                try writer.print("[perf] loop excluding first step: {d} steps, {d:.2} ms, {d:.2} tok/s (run.c comparison)\n", .{ self.loop_steps, milliseconds(self.loop_ns), rate(self.loop_steps, self.loop_ns) });
            }
        }

        fn milliseconds(ns: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
        }

        fn rate(tokens: usize, ns: u64) f64 {
            if (ns == 0) return 0;
            return @as(f64, @floatFromInt(tokens)) * std.time.ns_per_s / @as(f64, @floatFromInt(ns));
        }
    };

    pub const Options = struct {
        mode: []const u8 = "generate",
        prompt: []const u8 = "",
        system_prompt: ?[]const u8 = null,
        /// Zero uses the full model context. Chat shares this budget across turns.
        steps: usize = 0,
    };

    pub fn run(self: *Runner, options: Options, input: *std.Io.Reader, output: *std.Io.Writer) !void {
        if (std.mem.eql(u8, options.mode, "generate")) {
            try self.generate(options.prompt, options.steps, output);
        } else if (std.mem.eql(u8, options.mode, "chat")) {
            try self.chat(options.prompt, options.system_prompt, options.steps, input, output);
        } else return error.InvalidMode;
    }

    /// Echo the prompt and generate its continuation, stopping on BOS or EOS.
    pub fn generate(self: *Runner, prompt: []const u8, steps: usize, output: *std.Io.Writer) !void {
        self.stats = .{};
        try self.validate();
        const active_start = self.now();
        const limit = self.stepLimit(steps);
        const tokens = try self.encode(prompt);
        defer self.allocator.free(tokens);
        if (tokens.len > limit) return error.PromptTooLong;

        var token = tokens[0];
        var loop_start: ?std.Io.Timestamp = null;
        for (0..limit) |position| {
            const logits = try self.forward(token, position, position < tokens.len);
            const next = if (position + 1 < tokens.len)
                tokens[position + 1]
            else
                try self.sample(logits);
            if (position >= tokens.len - 1 and next != 1 and next != 2) self.stats.generated_tokens += 1;
            if (next == 1 or next == 2) break;
            try self.writeToken(output, token, next);
            token = next;
            if (position == 0) loop_start = self.now();
        }
        if (loop_start) |start| {
            self.stats.loop_ns = elapsed(start, self.now());
            self.stats.loop_steps = self.stats.prompt_tokens + self.stats.decode_steps - 1;
        }
        try output.writeAll("\n");
        try output.flush();
        self.stats.active_ns = elapsed(active_start, self.now());
    }

    /// Llama 2 Chat format, retaining the KV cache between user/assistant turns.
    /// EOF ends the conversation; the context budget includes prompt tokens.
    pub fn chat(self: *Runner, prompt: []const u8, system_prompt: ?[]const u8, steps: usize, input: *std.Io.Reader, output: *std.Io.Writer) !void {
        self.stats = .{};
        try self.validate();
        const limit = self.stepLimit(steps);
        const system = if (system_prompt) |text|
            try self.allocator.dupe(u8, text)
        else
            (try self.readLine(input, output, "Enter system prompt (optional): ")) orelse return;
        defer self.allocator.free(system);

        var position: usize = 0;
        while (position < limit) {
            const user = if (position == 0 and prompt.len > 0)
                try self.allocator.dupe(u8, prompt)
            else
                (try self.readLine(input, output, "User: ")) orelse return;
            defer self.allocator.free(user);
            const active_start = self.now();
            defer self.stats.active_ns += elapsed(active_start, self.now());
            const rendered = if (position == 0 and system.len > 0)
                try std.fmt.allocPrint(self.allocator, "[INST] <<SYS>>\n{s}\n<</SYS>>\n\n{s} [/INST]", .{ system, user })
            else
                try std.fmt.allocPrint(self.allocator, "[INST] {s} [/INST]", .{user});
            defer self.allocator.free(rendered);
            const tokens = try self.encode(rendered);
            defer self.allocator.free(tokens);
            if (tokens.len > limit - position) return error.PromptTooLong;

            // Feed the prompt without sampling or displaying instruction tokens.
            var logits: []f32 = undefined;
            for (tokens) |token| {
                logits = try self.forward(token, position, true);
                position += 1;
            }
            var previous = tokens[tokens.len - 1];
            try output.writeAll("Assistant: ");
            try output.flush();
            while (true) {
                const next = try self.sample(logits);
                if (next == 1 or next == 2) {
                    // Include the delimiter in the cache before the next turn's BOS.
                    if (position < limit) {
                        _ = try self.forward(next, position, false);
                        position += 1;
                    }
                    break;
                }
                self.stats.generated_tokens += 1;
                try self.writeToken(output, previous, next);
                if (position >= limit) break;
                logits = try self.forward(next, position, false);
                position += 1;
                previous = next;
            }
            try output.writeAll("\n");
            try output.flush();
        }
    }

    fn now(self: *const Runner) std.Io.Timestamp {
        return std.Io.Clock.awake.now(self.io);
    }

    fn elapsed(start: std.Io.Timestamp, end: std.Io.Timestamp) u64 {
        return @intCast(start.durationTo(end).toNanoseconds());
    }

    fn encode(self: *Runner, prompt: []const u8) ![]usize {
        const start = self.now();
        defer self.stats.tokenization_ns += elapsed(start, self.now());
        return self.tokenizer.encode(self.allocator, prompt, true, false);
    }

    fn forward(self: *Runner, token: usize, position: usize, is_prompt: bool) ![]f32 {
        const start = self.now();
        const logits = try self.transformer.forward(token, position);
        const ns = elapsed(start, self.now());
        if (is_prompt) {
            self.stats.prompt_tokens += 1;
            self.stats.prompt_ns += ns;
        } else {
            self.stats.decode_steps += 1;
            self.stats.decode_ns += ns;
        }
        return logits;
    }

    fn sample(self: *Runner, logits: []f32) !usize {
        const start = self.now();
        const token = try self.sampler.sample(logits);
        self.stats.sampling_ns += elapsed(start, self.now());
        self.stats.sampling_calls += 1;
        return token;
    }

    fn stepLimit(self: *const Runner, steps: usize) usize {
        const context: usize = @intCast(self.transformer.config.seq_len);
        return if (steps == 0) context else @min(steps, context);
    }

    fn validate(self: *const Runner) !void {
        const vocab_size: usize = @intCast(self.transformer.config.vocab_size);
        if (vocab_size < 3 or self.tokenizer.vocab_size != vocab_size or self.sampler.vocab_size != vocab_size)
            return error.InvalidConfiguration;
    }

    fn writeToken(self: *Runner, output: *std.Io.Writer, previous: usize, token: usize) !void {
        const piece = try self.tokenizer.decode(previous, token);
        // Suppress single-byte control codes while preserving UTF-8 byte pieces.
        if (piece.len == 1 and (piece[0] < 0x20 or piece[0] == 0x7f) and !std.ascii.isWhitespace(piece[0])) return;
        try output.writeAll(piece);
        try output.flush();
    }

    fn readLine(self: *Runner, input: *std.Io.Reader, output: *std.Io.Writer, guide: []const u8) !?[]u8 {
        try output.writeAll(guide);
        try output.flush();
        var line: std.ArrayList(u8) = .empty;
        defer line.deinit(self.allocator);
        while (true) {
            const byte = input.takeByte() catch |err| switch (err) {
                error.EndOfStream => {
                    if (line.items.len == 0) return null;
                    break;
                },
                else => return err,
            };
            if (byte == '\n') break;
            try line.append(self.allocator, byte);
        }
        if (std.mem.endsWith(u8, line.items, "\r")) _ = line.pop();
        return try line.toOwnedSlice(self.allocator);
    }
};

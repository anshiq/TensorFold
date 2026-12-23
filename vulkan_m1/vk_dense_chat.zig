//! One chat turn on the dense engine (vk_dense.zig): tokenize the rendered prompt, reuse the previous turn's tokens
//! when the new prompt starts with them, read the rest of the prompt in chunks, then write greedily until an end
//! token, the reply limit or the context end. The callback gets the whole reply so far each time, as on the Qwen4
//! path. Prints the same VK_CHAT_PROFILE and VK_CHAT_DONE lines.
const std = @import("std");
const tok = @import("tokenizer");
const dense = @import("vk_dense.zig");
const reply_splice = @import("reply_splice.zig");

pub const Callback = *const fn (?*anyopaque, [*]const u8, usize) callconv(.c) void;
pub const Span = @import("template").Span;

pub var cached: ?*dense.DenseEngine = null;
/// The last finished run's exact tokens: a tool call the model wrote does not encode back to the same ones.
var last_run: reply_splice.Keeper = .{};

pub fn isDenseModel(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    return dense.isDenseModel(a, io, dir);
}

pub fn drop() void {
    if (cached) |e| {
        e.deinit();
        cached = null;
    }
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn envFlag(name: [*:0]const u8) bool {
    if (std.c.getenv(name)) |v| {
        const s = std.mem.span(v);
        return s.len > 0 and s[0] == '1';
    }
    return false;
}

pub fn maxCtxFromEnv() u32 {
    if (std.c.getenv("TF_VK_MAX_CTX")) |v| {
        const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 2048;
        return @max(@as(u32, 256), @min(dense.MAX_CTX_LIMIT, parsed));
    }
    return 2048;
}

/// The engine for `model`, opened once and kept while the folder and the context size stay the same.
pub fn engineFor(a: std.mem.Allocator, io: std.Io, model: []const u8, max_ctx: u32, stopped: ?*std.atomic.Value(bool)) !*dense.DenseEngine {
    if (cached) |e| {
        if (std.mem.eql(u8, e.model_dir, model) and e.max_ctx == max_ctx) return e;
        drop();
    }
    const e = try dense.DenseEngine.open(a, io, model, max_ctx, stopped);
    cached = e;
    return e;
}

pub fn run(
    a: std.mem.Allocator,
    io: std.Io,
    model: []const u8,
    prompt: []const u8,
    spans: []const Span,
    callback: Callback,
    ctx: ?*anyopaque,
    stopped: *std.atomic.Value(bool),
) !void {
    var tokenizer = try tok.loadTokenizer(io, a, model);
    defer tokenizer.deinit();
    const ids = try last_run.promptIds(a, &tokenizer, model, prompt, spans);
    defer a.free(ids);

    const max_ctx = maxCtxFromEnv();
    const prompt_cap: usize = @as(usize, max_ctx) -| 256;
    if (ids.len == 0 or ids.len > prompt_cap) return error.PromptTooLong;
    const max_tokens_req: usize = if (std.c.getenv("TF_VK_CHAT_MAX_TOKENS")) |v|
        try std.fmt.parseInt(usize, std.mem.span(v), 10)
    else
        256;
    if (max_tokens_req == 0 or max_tokens_req > max_ctx) return error.InvalidSteps;
    const ctx_room: usize = if (@as(usize, max_ctx) > ids.len + 2) @as(usize, max_ctx) - ids.len - 2 else 1;
    const max_tokens: usize = @min(max_tokens_req, ctx_room);

    const t_load0 = nowNs();
    const eng = engineFor(a, io, model, max_ctx, stopped) catch |err| if (err == error.Stopped) return else return err;
    const t_loaded = nowNs();

    // Reuse the previous turn when the new prompt starts with every token already run.
    var start: usize = 0;
    const prev: usize = eng.pos;
    if (!envFlag("TF_VK_DISABLE_PREFIX_REUSE") and prev > 0 and ids.len > prev and std.mem.eql(u32, ids[0..prev], eng.stepped[0..prev])) {
        start = prev;
    } else {
        eng.reset();
    }

    const im_end = tokenizer.specialTokenId("<|im_end|>");
    const eot = tokenizer.specialTokenId("<|endoftext|>");
    const isEos = struct {
        fn f(e: *const dense.DenseEngine, t: u32, x: ?u32, y: ?u32) bool {
            if (x) |v| if (t == v) return true;
            if (y) |v| if (t == v) return true;
            return e.cfg.isEos(t);
        }
    }.f;

    // The prompt in chunks; stop is checked between chunks.
    var next: u32 = 0;
    var i: usize = start;
    while (i < ids.len) {
        if (stopped.load(.acquire)) return;
        const n = @min(@as(usize, dense.CHUNK), ids.len - i);
        const last = i + n == ids.len;
        next = try eng.forward(ids[i .. i + n], last);
        i += n;
    }
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    const do_sha = envFlag("TF_VK_LOGITS_SHA");
    if (do_sha) sha.update(std.mem.sliceAsBytes(eng.logitsBf16()));
    const t_prefilled = nowNs();
    const prefill_ms = (t_prefilled - t_loaded) / 1_000_000;
    const new_tokens = ids.len - start;
    const prefill_tps: f64 = if (prefill_ms > 0) @as(f64, @floatFromInt(new_tokens)) * 1000.0 / @as(f64, @floatFromInt(prefill_ms)) else 0.0;
    std.debug.print("VK_CHAT_PROFILE engine=dense-{s} load_ms={d} prefill_tokens={d} prefix_reused={d} prefill_ms={d} prefill_tps={d:.2} chunk={d}\n", .{
        @tagName(eng.cfg.arch), (t_loaded - t_load0) / 1_000_000, new_tokens, start, prefill_ms, prefill_tps, dense.CHUNK,
    });

    var generated: std.ArrayList(u32) = .empty;
    defer generated.deinit(a);
    var t_first: u64 = 0;
    var t_last: u64 = 0;
    for (0..max_tokens) |step| {
        if (stopped.load(.acquire)) break;
        if (isEos(eng, next, im_end, eot)) break;
        try generated.append(a, next);
        const text = try tokenizer.decode(a, generated.items, true);
        defer a.free(text);
        callback(ctx, text.ptr, text.len);
        t_last = nowNs();
        if (t_first == 0) t_first = t_last;
        if (step + 1 == max_tokens) break;
        if (eng.pos + 1 >= eng.max_ctx) break;
        next = try eng.forward(&.{next}, true);
        if (do_sha) sha.update(std.mem.sliceAsBytes(eng.logitsBf16()));
    }
    last_run.keep(a, &tokenizer, model, prompt, spans, ids, generated.items);
    var digest: [32]u8 = undefined;
    sha.final(&digest);
    if (envFlag("TF_VK_PRINT_IDS")) std.debug.print("VK_CHAT_IDS prompt={any} reply={any}\n", .{ ids, generated.items });
    const gen_n = generated.items.len;
    const dec_ms = if (t_last > t_first) (t_last - t_first) / 1_000_000 else 0;
    const dec_tps: f64 = if (gen_n > 1 and dec_ms > 0) @as(f64, @floatFromInt(gen_n - 1)) * 1000.0 / @as(f64, @floatFromInt(dec_ms)) else 0.0;
    std.debug.print("VK_CHAT_DONE engine=dense-{s} generated={d} decode_ms={d} ({d:.2} tok/s) logits_sha={x}\n", .{
        @tagName(eng.cfg.arch), gen_n, dec_ms, dec_tps, digest[0..8],
    });
}

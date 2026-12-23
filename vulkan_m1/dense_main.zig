//! Command-line checks of the dense engine (vk_dense.zig), on a Mac through MoltenVK or on a phone over adb:
//!   dense-vk ids    <model_dir> <messages_json>                 the rendered prompt and its token ids (no GPU)
//!   dense-vk chat   <model_dir> <messages_json> [messages_json]  one turn per argument, as the app's library runs them
//!   dense-vk logits <model_dir> <ids,...> <prefill_n> <out.bin>  reads ids[0..prefill_n] as one prompt, then the rest
//!                                                                one at a time; writes the bf16 logits after token
//!                                                                prefill_n - 1 and after every later token
threadlocal var bionic_tls_anchor: u8 align(64) = 0;

const std = @import("std");
const tok = @import("tokenizer");
const dense = @import("vk_dense.zig");
const dense_chat = @import("vk_dense_chat.zig");
const chat_prompt = @import("chat_prompt.zig");

var prev_len: usize = 0;
fn onTok(_: ?*anyopaque, bytes: [*]const u8, n: usize) callconv(.c) void {
    if (n > prev_len) {
        _ = std.c.write(1, bytes + prev_len, n - prev_len);
    }
    prev_len = n;
}

fn usage() u8 {
    std.debug.print("usage: dense-vk ids|chat|logits <model_dir> ...\n", .{});
    return 2;
}

pub fn main(init: std.process.Init) !u8 {
    const tls: *volatile u8 = &bionic_tls_anchor;
    tls.* = 1;
    const a = std.heap.c_allocator;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 4) return usage();
    const mode = args[1];
    const model = args[2];

    if (std.mem.eql(u8, mode, "ids")) {
        var p = try chat_prompt.renderMessages(a, io, model, args[3]);
        defer p.deinit(a);
        var tokenizer = try tok.loadTokenizer(io, a, model);
        defer tokenizer.deinit();
        const ids = if (p.spans.len == 0) try tokenizer.encode(a, p.s) else try tokenizer.encodeMasked(a, p.s, p.spans);
        defer a.free(ids);
        std.debug.print("PROMPT_SPANS {any}\n", .{p.spans});
        std.debug.print("PROMPT_TEXT {s}\n", .{p.s});
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try out.appendSlice(a, "[");
        for (ids, 0..) |id, i| {
            if (i > 0) try out.appendSlice(a, ",");
            try out.print(a, "{d}", .{id});
        }
        try out.appendSlice(a, "]\n");
        _ = std.c.write(1, out.items.ptr, out.items.len);
        return 0;
    }

    if (std.mem.eql(u8, mode, "chat")) {
        var stopped = std.atomic.Value(bool).init(false);
        for (args[3..], 1..) |msgs, turn| {
            prev_len = 0;
            std.debug.print("\n=== TURN {d} ===\n", .{turn});
            var p = try chat_prompt.renderMessages(a, io, model, msgs);
            defer p.deinit(a);
            try dense_chat.run(a, io, model, p.s, p.spans, onTok, null, &stopped);
            _ = std.c.write(1, "\n", 1);
        }
        dense_chat.drop();
        return 0;
    }

    if (std.mem.eql(u8, mode, "logits")) {
        if (args.len < 6) return usage();
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(a);
        var it = std.mem.splitScalar(u8, args[3], ',');
        while (it.next()) |s| {
            const tr = std.mem.trim(u8, s, " \t\r\n[]");
            if (tr.len > 0) try ids.append(a, try std.fmt.parseInt(u32, tr, 10));
        }
        const pre = try std.fmt.parseInt(usize, args[4], 10);
        if (pre == 0 or pre > ids.items.len) return usage();
        const eng = try dense.DenseEngine.open(a, io, model, dense_chat.maxCtxFromEnv(), null);
        defer eng.deinit();
        const path = args[5];
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        var picks: std.ArrayList(u32) = .empty;
        defer picks.deinit(a);
        var t0 = std.c.timespec{ .sec = 0, .nsec = 0 };
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t0);
        try picks.append(a, try eng.forward(ids.items[0..pre], true));
        try writeAll(fd, std.mem.sliceAsBytes(eng.logitsBf16()));
        for (ids.items[pre..]) |id| {
            try picks.append(a, try eng.forward(&.{id}, true));
            try writeAll(fd, std.mem.sliceAsBytes(eng.logitsBf16()));
        }
        std.debug.print("DENSE_LOGITS rows={d} greedy={any}\n", .{ picks.items.len, picks.items });
        return 0;
    }
    return usage();
}

fn writeAll(fd: c_int, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = std.c.write(fd, bytes[off..].ptr, bytes.len - off);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

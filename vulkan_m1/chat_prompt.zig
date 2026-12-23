//! The chat prompt from a JSON array of {"role", "content"} messages: the model folder's chat_template.jinja (or
//! tokenizer-compat/chat_template.jinja, or the chat_template in tokenizer_config.json, as Nanbeige 4.3 ships it) rendered
//! with tokenizer_config.json's special tokens, thinking off.
const std = @import("std");
const template = @import("template");

pub const Span = template.Span;

pub const RenderedPrompt = struct {
    s: []u8,
    spans: []template.Span,
    pub fn deinit(p: *RenderedPrompt, a: std.mem.Allocator) void {
        a.free(p.s);
        a.free(p.spans);
    }
};

pub fn renderMessages(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8) !RenderedPrompt {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();
    const messages = try std.json.parseFromSlice(std.json.Value, temp, json, .{ .allocate = .alloc_always });
    if (messages.value != .array) return error.InvalidChatMessages;
    const config_path = try std.fs.path.join(temp, &.{ dir, "tokenizer_config.json" });
    const config = try std.Io.Dir.cwd().readFileAlloc(io, config_path, temp, .limited(16 << 20));
    const specials = try std.json.parseFromSlice(std.json.Value, temp, config, .{ .allocate = .alloc_always });
    const text = blk: {
        for ([_][]const u8{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" }) |name| {
            const path = try std.fs.path.join(temp, &.{ dir, name });
            if (std.Io.Dir.cwd().readFileAlloc(io, path, temp, .limited(16 << 20))) |v| break :blk v else |_| {}
        }
        if (specials.value == .object) if (specials.value.object.get("chat_template")) |v| if (v == .string) break :blk v.string;
        return error.NoChatTemplate;
    };
    var compiled = try template.compile(temp, text, null);
    defer compiled.deinit();
    var context: std.json.ObjectMap = .empty;
    defer context.deinit(temp);
    try context.put(temp, "enable_thinking", .{ .bool = false });
    // Inkling 2 turns thinking off with reasoning_effort "none". Qwen4's template refuses that value (xhigh, high, low
    // or off only) and every message failed with TemplateFailed, so only Inkling's template gets it.
    if (std.mem.indexOf(u8, text, "Thinking effort level") != null)
        try context.put(temp, "reasoning_effort", .{ .string = "none" });
    const result = try template.renderMarked(temp, &compiled, messages.value, .null, .{ .object = context }, specials.value, true, null, null);
    const own = try a.dupe(u8, result.s);
    errdefer a.free(own);
    return .{ .s = own, .spans = try a.dupe(template.Span, result.spans) };
}

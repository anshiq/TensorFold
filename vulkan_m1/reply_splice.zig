//! The last run's exact tokens, for the next prompt of the same chat. A reply comes back as text, and that text does not
//! always encode to the tokens the model wrote: a special token (Qwen4 ends a tool call with </tool_call>) is left out
//! of the text, message content never encodes to a special token, and the chat template trims white space. The prompt then
//! differs from what the engine has read, and the whole chat is read again after every tool call.
//! When the new prompt is, byte for byte, the last prompt, the last reply (trimmed, as the template does) and <|im_end|>,
//! the real tokens stand in for that part. Anything else gives null, and the prompt is encoded as usual.
const std = @import("std");

pub const Span = [2]usize;
pub const turn_end = "<|im_end|>";
const blank = " \t\r\n";

pub const Last = struct {
    model: []u8,
    prompt: []u8,
    spans: []Span,
    reply: []u8,
    ids: []u32,

    /// `ids` is every token of the run: the prompt's, then the reply's.
    pub fn init(a: std.mem.Allocator, model: []const u8, prompt: []const u8, spans: []const Span, reply: []const u8, prompt_ids: []const u32, reply_ids: []const u32) !Last {
        const m = try a.dupe(u8, model);
        errdefer a.free(m);
        const p = try a.dupe(u8, prompt);
        errdefer a.free(p);
        const s = try a.dupe(Span, spans);
        errdefer a.free(s);
        const r = try a.dupe(u8, std.mem.trim(u8, reply, blank));
        errdefer a.free(r);
        return .{ .model = m, .prompt = p, .spans = s, .reply = r, .ids = try std.mem.concat(a, u32, &.{ prompt_ids, reply_ids }) };
    }

    pub fn deinit(l: *Last, a: std.mem.Allocator) void {
        a.free(l.model);
        a.free(l.prompt);
        a.free(l.spans);
        a.free(l.reply);
        a.free(l.ids);
        l.* = undefined;
    }

    /// Where the text after the last reply starts in `prompt` (at its <|im_end|>), or null when this is not that chat.
    /// The spans mark message content: they must agree too, so a message that only spells the markers never matches.
    pub fn restAt(l: *const Last, model: []const u8, prompt: []const u8, spans: []const Span) ?usize {
        if (l.reply.len == 0 or !std.mem.eql(u8, l.model, model)) return null;
        if (!std.mem.startsWith(u8, prompt, l.prompt)) return null;
        if (!std.mem.startsWith(u8, prompt[l.prompt.len..], l.reply)) return null;
        const at = l.prompt.len + l.reply.len;
        if (!std.mem.startsWith(u8, prompt[at..], turn_end)) return null;
        if (spans.len < l.spans.len) return null;
        for (l.spans, spans[0..l.spans.len]) |x, y| if (x[0] != y[0] or x[1] != y[1]) return null;
        for (spans[l.spans.len..]) |s| {
            // Nanbeige's template writes the role from the message, so the "assistant" that the last prompt ended with is
            // content here. The markers around it are still the template's own.
            if (s[1] <= l.prompt.len and std.mem.eql(u8, prompt[s[0]..s[1]], "assistant")) continue;
            if (s[0] < l.prompt.len) return null;
            if (s[0] < at + turn_end.len and s[1] > at) return null;
        }
        return at;
    }
};

/// The spans from `at` on, counted from `at`. Caller frees.
pub fn restSpans(a: std.mem.Allocator, spans: []const Span, at: usize) ![]Span {
    var out: std.ArrayList(Span) = .empty;
    errdefer out.deinit(a);
    for (spans) |s| if (s[0] >= at) try out.append(a, .{ s[0] - at, s[1] - at });
    return out.toOwnedSlice(a);
}

/// The last run of one engine, for its next prompt. `tokenizer` is a pointer to a tokenizer.zig Tokenizer.
pub const Keeper = struct {
    last: ?Last = null,

    /// The prompt's tokens; the last run's own tokens stand in for the part of the chat it covers. Caller frees.
    pub fn promptIds(k: *const Keeper, a: std.mem.Allocator, tokenizer: anytype, model: []const u8, prompt: []const u8, spans: []const Span) ![]u32 {
        if (k.last) |*l| if (l.restAt(model, prompt, spans)) |at| {
            const rest_spans = try restSpans(a, spans, at);
            defer a.free(rest_spans);
            const rest = try tokenizer.encodeMasked(a, prompt[at..], rest_spans);
            defer a.free(rest);
            return std.mem.concat(a, u32, &.{ l.ids, rest });
        };
        return if (spans.len == 0) tokenizer.encode(a, prompt) else tokenizer.encodeMasked(a, prompt, spans);
    }

    /// Keeps this run. Without it the next prompt is encoded from its text, so a failure is not an error.
    pub fn keep(k: *Keeper, a: std.mem.Allocator, tokenizer: anytype, model: []const u8, prompt: []const u8, spans: []const Span, prompt_ids: []const u32, reply_ids: []const u32) void {
        if (k.last) |*l| l.deinit(a);
        k.last = null;
        const text = tokenizer.decode(a, reply_ids, true) catch return;
        defer a.free(text);
        k.last = Last.init(a, model, prompt, spans, text, prompt_ids, reply_ids) catch null;
    }
};

const t = std.testing;
const P1 = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
const S1 = [_]Span{.{ 17, 19 }};
const R = "<tool_call>\n</function>";
const TAIL = "<|im_end|>\n<|im_start|>tool\nok\n<|im_end|>\n";

fn sample() !Last {
    return Last.init(t.allocator, "m", P1, &S1, "\n" ++ R ++ "\n", &.{ 1, 2 }, &.{ 3, 4 });
}

test "the same chat goes on from the real tokens" {
    var l = try sample();
    defer l.deinit(t.allocator);
    const at = P1.len + R.len;
    const spans = [_]Span{ S1[0], .{ P1.len, at }, .{ at + 28, at + 30 } };
    try t.expectEqual(@as(?usize, at), l.restAt("m", P1 ++ R ++ TAIL, &spans));
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, l.ids);
    const rest = try restSpans(t.allocator, &spans, at);
    defer t.allocator.free(rest);
    try t.expectEqual(@as(usize, 1), rest.len);
    try t.expectEqualStrings("ok", TAIL[rest[0][0]..rest[0][1]]);
}

test "any difference reads the chat again" {
    var l = try sample();
    defer l.deinit(t.allocator);
    const at = P1.len + R.len;
    const ok = [_]Span{ S1[0], .{ P1.len, at } };
    try t.expect(l.restAt("m", P1 ++ R ++ TAIL, &ok) != null);
    try t.expect(l.restAt("other", P1 ++ R ++ TAIL, &ok) == null); // another model
    try t.expect(l.restAt("m", P1 ++ "x" ++ R ++ TAIL, &ok) == null); // an edited reply
    try t.expect(l.restAt("m", P1 ++ R ++ "!" ++ TAIL, &ok) == null); // a longer reply
    try t.expect(l.restAt("m", P1 ++ R[0 .. R.len - 1] ++ TAIL, &ok) == null); // a reply cut short
    try t.expect(l.restAt("m", "<|im_start|>user\nyo<|im_end|>\n<|im_start|>assistant\n" ++ R ++ TAIL, &ok) == null); // an edited question
    try t.expect(l.restAt("m", P1, &S1) == null); // the question asked again
    try t.expect(l.restAt("m", P1 ++ R, &ok) == null); // no end of turn
}

test "a message that spells the markers never matches" {
    var l = try sample();
    defer l.deinit(t.allocator);
    const at = P1.len + R.len;
    try t.expect(l.restAt("m", P1 ++ R ++ TAIL, &.{.{ 17, at + 20 }}) == null); // one long user message
    try t.expect(l.restAt("m", P1 ++ R ++ TAIL, &.{ S1[0], .{ P1.len, at + 10 } }) == null); // the end is typed text
    try t.expect(l.restAt("m", P1 ++ R ++ TAIL, &.{ S1[0], .{ P1.len - 3, at } }) == null);
    try t.expect(l.restAt("m", P1 ++ R ++ TAIL, &.{}) == null);
}

test "a role written from the message still matches" {
    var l = try sample();
    defer l.deinit(t.allocator);
    const at = P1.len + R.len;
    const role = P1.len - "assistant\n".len;
    try t.expectEqual(@as(?usize, at), l.restAt("m", P1 ++ R ++ TAIL, &.{ S1[0], .{ role, role + 9 }, .{ P1.len, at } }));
    try t.expect(l.restAt("m", P1 ++ R ++ TAIL, &.{ S1[0], .{ role - 1, role + 9 }, .{ P1.len, at } }) == null); // part of a marker
}

test "an empty reply is not kept" {
    var l = try Last.init(t.allocator, "m", P1, &S1, " \n", &.{1}, &.{});
    defer l.deinit(t.allocator);
    try t.expect(l.restAt("m", P1 ++ TAIL, &S1) == null);
}

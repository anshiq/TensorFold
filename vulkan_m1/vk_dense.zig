//! Small dense models on Vulkan, every weight resident on the GPU: Llama-architecture checkpoints (MiniCPM5-2B ships as
//! LlamaForCausalLM), Nanbeige 4.2 and 4.3 (NanbeigeForCausalLM: Llama layers run more than once, see Config.loops) and
//! LFM3 (Lfm3ForCausalLM: short-conv, full- and sliding-attention layers with sandwich norms).
//!
//! The checkpoint's BF16 matrices are quantized while loading to 8 bits (dn_q8.comp), or 4 (q4_gemv_sn.comp) on request: 64
//! weights a group, a bf16 scale and a bf16 bias per group, w = q * scale + bias, round to nearest; 4 bits in the packing
//! vk_engine.zig uses for Qwen4's dense weights. Norm weights stay f32, the embedding stays in the file and its rows are
//! read per token. The residual stream is f32; the projections read bf16 activations.
//!
//! One forward call runs n tokens at positions pos..pos+n-1 (n <= CHUNK): one token through the one-row 4-bit matvec,
//! more through the batched one (q4_gemv_sn_mb.comp), so the prompt is read in chunks.
const std = @import("std");

const c = struct {
    pub const TfVkSpv = extern struct {
        words: [*]const u32,
        byte_len: usize,
        binding_count: u32,
        pc_bytes: u32,
        array_mask: u32 = 0,
        array_count: u32 = 0,
    };
    pub extern "c" fn tf_vk_l0_open(pipes: [*]const TfVkSpv, pipe_count: u32) ?*anyopaque;
    pub extern "c" fn tf_vk_l0_close(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_alloc(ctx: *anyopaque, bytes: usize, out_mapped: *?*anyopaque) i32;
    pub extern "c" fn tf_vk_l0_make_set(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, count: u32) i32;
    pub extern "c" fn tf_vk_l0_make_set_ranged(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, offsets: ?[*]const u64, ranges: ?[*]const u64, count: u32) i32;
    pub extern "c" fn tf_vk_l0_max_storage_range(ctx: *anyopaque) u64;
    pub extern "c" fn tf_vk_l0_storage_offset_align(ctx: *anyopaque) u64;
    pub extern "c" fn tf_vk_l0_begin(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
};

const spv_q4 align(4) = @embedFile("shaders/spv/q4_gemv_sn.spv").*;
const spv_q4_mb align(4) = @embedFile("shaders/spv/q4_gemv_sn_mb.spv").*;
const spv_q8 align(4) = @embedFile("shaders/spv/dn_q8.spv").*;
const spv_q8_mb align(4) = @embedFile("shaders/spv/dn_q8_mb.spv").*;
const spv_norm align(4) = @embedFile("shaders/spv/dn_norm.spv").*;
const spv_norm_r align(4) = @embedFile("shaders/spv/dn_norm_r.spv").*;
const spv_resid align(4) = @embedFile("shaders/spv/dn_resid.spv").*;
const spv_prep align(4) = @embedFile("shaders/spv/dn_prep.spv").*;
const spv_attn align(4) = @embedFile("shaders/spv/dn_attn.spv").*;
const spv_swiglu align(4) = @embedFile("shaders/spv/dn_swiglu.spv").*;
const spv_conv align(4) = @embedFile("shaders/spv/dn_conv.spv").*;

const P_Q4: u32 = 0;
const P_Q4_MB: u32 = 1;
const P_NORM: u32 = 2;
const P_RESID: u32 = 3;
const P_PREP: u32 = 4;
const P_ATTN: u32 = 5;
const P_SWIGLU: u32 = 6;
const P_CONV: u32 = 7;
const P_NORM_R: u32 = 8;

/// Layers a submit holds while a prompt chunk is read. All of them in one submit kept an Adreno 750 busy for about two
/// seconds, and the driver then often ended it (VkSubmitFailed). One-token steps are short and stay in one submit.
const PROMPT_SUBMIT_LAYERS: usize = 6;
/// The same for Nanbeige 4.3, whose layers hold about twice the weights of MiniCPM5-2B's.
const PROMPT_SUBMIT_LAYERS_WIDE: usize = 3;

const PcQ4 = extern struct { n: u32, k: u32, out_offset: u32 = 0, act_mode: u32 = 0, streams: u32 = 1 };
const PcQ4Mb = extern struct { n: u32, k: u32, out_offset: u32 = 0, act_mode: u32 = 0, streams: u32 = 1, y_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcNorm = extern struct { n: u32, eps: f32, in_tok: u32 };
const PcResid = extern struct { n: u32, eps: f32, mode: u32 };
const PcPrep = extern struct { nh: u32, nkv: u32, qkv_stride: u32, pos0: u32, qk_norm: u32, eps: f32 };
const PcAttn = extern struct { nh: u32, nkv: u32, pos0: u32, window: u32, scale: f32, qkv_stride: u32, gate_off: u32 };
const PcSwiglu = extern struct { inter: u32 };
const PcConv = extern struct { h: u32, n_tok: u32, l: u32 };

fn spv(bytes: []const u8, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes.ptr)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
}

/// Tokens one forward call takes; a longer prompt is read in chunks of this many.
pub const CHUNK: u32 = 64;
/// The attention kernel keeps every key's score in shared memory.
pub const MAX_CTX_LIMIT: u32 = 4096;
const D: u32 = 128;
pub const MAX_LAYERS = 64;
/// Runs through the layers a looped model may ask for.
pub const MAX_LOOPS = 4;

pub const Arch = enum { llama, nanbeige, lfm3 };
pub const Kind = enum(u8) { full, sliding, conv };

pub const Config = struct {
    arch: Arch,
    hidden: u32,
    layers: u32,
    /// Times a forward runs through all the layers. The weights are shared; every run has KV caches of its own, and the
    /// final norm is applied after each run (loop_norm) or only after the last.
    loops: u32 = 1,
    loop_norm: bool = false,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    inter: u32,
    vocab: u32,
    eps: f32,
    tie: bool,
    sandwich: bool = false,
    kinds: [MAX_LAYERS]Kind = @splat(.full),
    theta_full: f64,
    freqs_full: u32,
    theta_sliding: f64 = 10000.0,
    freqs_sliding: u32 = 0,
    window: u32 = 0,
    conv_l: u32 = 0,
    eos: [8]u32 = undefined,
    n_eos: u32 = 0,

    pub fn isEos(cfg: *const Config, id: u32) bool {
        for (cfg.eos[0..cfg.n_eos]) |e| if (e == id) return true;
        return false;
    }

    fn addEos(cfg: *Config, v: ?std.json.Value) void {
        const val = v orelse return;
        switch (val) {
            .integer => |i| cfg.addEosId(i),
            .array => |arr| for (arr.items) |item| if (item == .integer) cfg.addEosId(item.integer),
            else => {},
        }
    }

    fn addEosId(cfg: *Config, i: i64) void {
        if (i < 0 or i >= cfg.vocab or cfg.n_eos >= cfg.eos.len) return;
        const id: u32 = @intCast(i);
        if (cfg.isEos(id)) return;
        cfg.eos[cfg.n_eos] = id;
        cfg.n_eos += 1;
    }

    pub fn qkvRows(cfg: *const Config) u32 {
        return (cfg.heads + 2 * cfg.kv_heads) * cfg.head_dim + (if (cfg.arch == .lfm3) cfg.heads else 0);
    }
};

fn field(obj: std.json.ObjectMap, key: []const u8) !std.json.Value {
    return obj.get(key) orelse error.ConfigMissingField;
}

fn num(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.ConfigBadNumber,
    };
}

fn uint(obj: std.json.ObjectMap, key: []const u8) !u32 {
    const v = try field(obj, key);
    if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return error.ConfigBadNumber;
    return @intCast(v.integer);
}

fn uintOr(obj: std.json.ObjectMap, key: []const u8, default: u32) !u32 {
    if (obj.get(key) == null or obj.get(key).? == .null) return default;
    return uint(obj, key);
}

/// The architecture a config.json names, or null for a checkpoint this engine does not run.
pub fn archOf(root: std.json.Value) ?Arch {
    if (root != .object) return null;
    const arr = root.object.get("architectures") orelse return null;
    if (arr != .array or arr.array.items.len == 0 or arr.array.items[0] != .string) return null;
    const name = arr.array.items[0].string;
    if (std.mem.eql(u8, name, "LlamaForCausalLM")) return .llama;
    if (std.mem.eql(u8, name, "NanbeigeForCausalLM")) return .nanbeige;
    if (std.mem.eql(u8, name, "Lfm3ForCausalLM")) return .lfm3;
    return null;
}

/// Whether the model folder holds a checkpoint for this engine (config.json names Llama, Nanbeige or LFM3).
pub fn isDenseModel(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const t = arena.allocator();
    const path = std.fs.path.join(t, &.{ dir, "config.json" }) catch return false;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, t, .limited(1 << 20)) catch return false;
    const root = std.json.parseFromSliceLeaky(std.json.Value, t, bytes, .{}) catch return false;
    return archOf(root) != null;
}

/// Reads config.json (and generation_config.json for more end ids) into a Config; refuses shapes the kernels do not
/// run (head_dim other than 128, widths not a multiple of 128, RoPE scaling, conv bias).
pub fn parseConfig(a: std.mem.Allocator, config_json: []const u8, generation_json: ?[]const u8) !Config {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const t = arena.allocator();
    const root = try std.json.parseFromSliceLeaky(std.json.Value, t, config_json, .{});
    const arch = archOf(root) orelse return error.NotADenseModel;
    const o = root.object;
    const hidden = try uint(o, "hidden_size");
    const heads = try uint(o, "num_attention_heads");
    var cfg = Config{
        .arch = arch,
        .hidden = hidden,
        .layers = try uint(o, "num_hidden_layers"),
        .heads = heads,
        .kv_heads = try uintOr(o, "num_key_value_heads", heads),
        .head_dim = try uintOr(o, "head_dim", hidden / heads),
        .inter = try uint(o, "intermediate_size"),
        .vocab = try uint(o, "vocab_size"),
        .eps = 1e-6,
        .tie = false,
        .theta_full = 10000.0,
        .freqs_full = 0,
    };
    if (cfg.layers > MAX_LAYERS) return error.TooManyLayers;
    if (cfg.head_dim != D) return error.UnsupportedHeadDim;
    if (cfg.heads % cfg.kv_heads != 0) return error.BadGqa;
    if (cfg.hidden % 128 != 0 or cfg.inter % 128 != 0) return error.UnsupportedWidth;
    if (o.get("tie_word_embeddings")) |v| if (v == .bool) {
        cfg.tie = v.bool;
    };
    switch (arch) {
        .llama, .nanbeige => {
            cfg.eps = @floatCast(try num(o.get("rms_norm_eps") orelse .{ .float = 1e-6 }));
            cfg.theta_full = try num(o.get("rope_theta") orelse .{ .float = 10000.0 });
            cfg.freqs_full = D / 2;
            if (o.get("rope_scaling")) |v| if (v != .null) return error.UnsupportedRopeScaling;
            if (o.get("attention_bias")) |v| if (v == .bool and v.bool) return error.UnsupportedBias;
            if (o.get("mlp_bias")) |v| if (v == .bool and v.bool) return error.UnsupportedBias;
            if (o.get("hidden_act")) |v| if (v != .string or !std.mem.eql(u8, v.string, "silu")) return error.UnsupportedActivation;
            for (0..cfg.layers) |i| cfg.kinds[i] = .full;
            if (arch == .nanbeige) {
                // As modeling_nanbeige.py counts them: one more than the loss weights of the earlier runs, or num_loops.
                cfg.loops = try uintOr(o, "num_loops", 1);
                if (o.get("loop_loss_weights")) |v| if (v == .array and v.array.items.len > 0) {
                    cfg.loops = std.math.cast(u32, v.array.items.len + 1) orelse return error.UnsupportedLoops;
                };
                if (cfg.loops > MAX_LOOPS) return error.UnsupportedLoops;
                cfg.loop_norm = true;
                if (o.get("skip_loop_final_norm")) |v| if (v == .bool) {
                    cfg.loop_norm = !v.bool;
                };
            }
        },
        .lfm3 => {
            cfg.eps = @floatCast(try num(o.get("norm_eps") orelse .{ .float = 1e-5 }));
            if (o.get("tie_word_embeddings") == null) cfg.tie = true;
            if (o.get("use_sandwich_norm")) |v| if (v == .bool) {
                cfg.sandwich = v.bool;
            };
            if (o.get("conv_bias")) |v| if (v == .bool and v.bool) return error.UnsupportedBias;
            cfg.conv_l = try uint(o, "conv_L_cache");
            if (cfg.conv_l < 2 or cfg.conv_l > 8) return error.UnsupportedConvWidth;
            cfg.window = try uintOr(o, "sliding_window", 0);
            const types = try field(o, "layer_types");
            if (types != .array or types.array.items.len != cfg.layers) return error.BadLayerTypes;
            for (types.array.items, 0..) |v, i| {
                if (v != .string) return error.BadLayerTypes;
                cfg.kinds[i] = if (std.mem.eql(u8, v.string, "conv")) .conv else if (std.mem.eql(u8, v.string, "full_attention")) .full else if (std.mem.eql(u8, v.string, "sliding_attention")) .sliding else return error.BadLayerTypes;
            }
            const rp = try field(o, "rope_parameters");
            if (rp != .object) return error.BadRope;
            for ([_][]const u8{ "full_attention", "sliding_attention" }, 0..) |key, which| {
                const p = rp.object.get(key) orelse continue;
                if (p != .object) return error.BadRope;
                if (p.object.get("rope_type")) |rt| if (rt != .string or !std.mem.eql(u8, rt.string, "default")) return error.UnsupportedRopeScaling;
                const theta = try num(try field(p.object, "rope_theta"));
                const partial = try num(p.object.get("partial_rotary_factor") orelse .{ .float = 1.0 });
                // LFM3's zero-tail partial RoPE: int(partial * D) // 2 frequencies of the full-D progression, rest 0.
                const freqs: u32 = @intFromFloat(@floor(partial * @as(f64, D)) / 2.0);
                if (which == 0) {
                    cfg.theta_full = theta;
                    cfg.freqs_full = @min(freqs, D / 2);
                } else {
                    cfg.theta_sliding = theta;
                    cfg.freqs_sliding = @min(freqs, D / 2);
                }
            }
        },
    }
    cfg.addEos(o.get("eos_token_id"));
    if (generation_json) |g| {
        if (std.json.parseFromSliceLeaky(std.json.Value, t, g, .{})) |groot| {
            if (groot == .object) cfg.addEos(groot.object.get("eos_token_id"));
        } else |_| {}
    }
    return cfg;
}

// ---------------------------------------------------------------- safetensors

const Dtype = enum { bf16, f16, f32 };

const TensorInfo = struct {
    file: u32,
    off: u64,
    nbytes: u64,
    dtype: Dtype,
    shape: [4]u64 = .{ 0, 0, 0, 0 },
    ndim: u8 = 0,

    fn elems(t: TensorInfo) u64 {
        var n: u64 = 1;
        for (t.shape[0..t.ndim]) |s| n *= s;
        return n;
    }
};

const Ckpt = struct {
    arena: std.heap.ArenaAllocator,
    fds: [32]c_int = @splat(-1),
    nfiles: u32 = 0,
    map: std.StringHashMapUnmanaged(TensorInfo) = .empty,

    fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8) !*Ckpt {
        const ck = try a.create(Ckpt);
        ck.* = .{ .arena = std.heap.ArenaAllocator.init(a) };
        errdefer ck.close(a);
        const t = ck.arena.allocator();
        var shards: std.ArrayList([]const u8) = .empty;
        const index_path = try std.fs.path.join(t, &.{ dir, "model.safetensors.index.json" });
        if (std.Io.Dir.cwd().readFileAlloc(io, index_path, t, .limited(64 << 20))) |bytes| {
            const root = try std.json.parseFromSliceLeaky(std.json.Value, t, bytes, .{});
            if (root != .object) return error.BadIndex;
            const wm = root.object.get("weight_map") orelse return error.BadIndex;
            if (wm != .object) return error.BadIndex;
            var it = wm.object.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.* != .string) return error.BadIndex;
                const name = e.value_ptr.string;
                var seen = false;
                for (shards.items) |s| if (std.mem.eql(u8, s, name)) {
                    seen = true;
                };
                if (!seen) try shards.append(t, name);
            }
        } else |_| {
            try shards.append(t, "model.safetensors");
        }
        if (shards.items.len > ck.fds.len) return error.TooManyShards;
        for (shards.items) |shard| {
            if (std.mem.indexOfScalar(u8, shard, '/') != null) return error.BadIndex;
            const path = try std.fs.path.joinZ(t, &.{ dir, shard });
            const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.ShardOpenFailed;
            const fi = ck.nfiles;
            ck.fds[fi] = fd;
            ck.nfiles += 1;
            var len_bytes: [8]u8 = undefined;
            try preadAll(fd, &len_bytes, 0);
            const hlen = std.mem.readInt(u64, &len_bytes, .little);
            if (hlen == 0 or hlen > 256 << 20) return error.BadSafetensors;
            const hdr = try t.alloc(u8, @intCast(hlen));
            try preadAll(fd, hdr, 8);
            const root = try std.json.parseFromSliceLeaky(std.json.Value, t, hdr, .{});
            if (root != .object) return error.BadSafetensors;
            var it = root.object.iterator();
            while (it.next()) |e| {
                if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
                const v = e.value_ptr.*;
                if (v != .object) return error.BadSafetensors;
                const dt = (v.object.get("dtype") orelse return error.BadSafetensors);
                const dtype: Dtype = if (dt == .string and std.mem.eql(u8, dt.string, "BF16")) .bf16 else if (dt == .string and std.mem.eql(u8, dt.string, "F16")) .f16 else if (dt == .string and std.mem.eql(u8, dt.string, "F32")) .f32 else continue;
                const shape = v.object.get("shape") orelse return error.BadSafetensors;
                const offs = v.object.get("data_offsets") orelse return error.BadSafetensors;
                if (shape != .array or offs != .array or offs.array.items.len != 2 or shape.array.items.len > 4) return error.BadSafetensors;
                var info = TensorInfo{ .file = fi, .off = 0, .nbytes = 0, .dtype = dtype };
                for (shape.array.items, 0..) |s, i| {
                    if (s != .integer or s.integer < 0) return error.BadSafetensors;
                    info.shape[i] = @intCast(s.integer);
                }
                info.ndim = @intCast(shape.array.items.len);
                if (offs.array.items[0] != .integer or offs.array.items[1] != .integer) return error.BadSafetensors;
                const b: u64 = @intCast(offs.array.items[0].integer);
                const e2: u64 = @intCast(offs.array.items[1].integer);
                if (e2 < b) return error.BadSafetensors;
                info.off = 8 + hlen + b;
                info.nbytes = e2 - b;
                const esz: u64 = if (dtype == .f32) 4 else 2;
                if (info.elems() * esz != info.nbytes) return error.BadSafetensors;
                try ck.map.put(t, try t.dupe(u8, e.key_ptr.*), info);
            }
        }
        return ck;
    }

    fn close(ck: *Ckpt, a: std.mem.Allocator) void {
        for (ck.fds[0..ck.nfiles]) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        ck.arena.deinit();
        a.destroy(ck);
    }

    fn get(ck: *const Ckpt, name: []const u8) !TensorInfo {
        return ck.map.get(name) orelse {
            std.debug.print("VK_DENSE missing tensor {s}\n", .{name});
            return error.MissingTensor;
        };
    }

    fn has(ck: *const Ckpt, name: []const u8) bool {
        return ck.map.contains(name);
    }

    fn read(ck: *const Ckpt, info: TensorInfo, from: u64, buf: []u8) !void {
        if (from + buf.len > info.nbytes) return error.ShortRead;
        try preadAll(ck.fds[info.file], buf, info.off + from);
    }
};

fn preadAll(fd: c_int, buf: []u8, off: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(off + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

// ---------------------------------------------------------------- buffers and 4-bit weights

const VkBuf = struct {
    id: i32,
    ptr: [*]u8,
    len: usize,

    fn alloc(vk: *anyopaque, bytes: usize) !VkBuf {
        var mapped: ?*anyopaque = null;
        const id = c.tf_vk_l0_alloc(vk, @max(bytes, 16), &mapped);
        if (id < 0 or mapped == null) return error.VkAllocFailed;
        return .{ .id = id, .ptr = @ptrCast(mapped.?), .len = bytes };
    }
    fn u16s(b: VkBuf) []u16 {
        return std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn f32s(b: VkBuf) []f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
};

/// Bits a weight: 8 unless TF_VK_DENSE_BITS=4. At 4 bits MiniCPM5-2B picks another next word than its BF16 checkpoint
/// on 15% of tokens and forgets facts from the chat; at 8 bits on 1.4%. 4 bits read less memory, so they run faster.
fn weightBits() u32 {
    if (std.c.getenv("TF_VK_DENSE_BITS")) |v| if (std.mem.eql(u8, std.mem.span(v), "4")) return 4;
    return 8;
}

/// A [n][k] matrix in the format of q4_gemv_sn.comp or dn_q8.comp: k/2 or k bytes a row, k/64 bf16 scales and biases.
const QMat = struct { n: u32, k: u32, bits: u32, w: VkBuf, s: VkBuf, b: VkBuf };

/// Output head as row chunks whose weight, scale and bias bindings each fit maxStorageBufferRange (128 MB on
/// Adreno 750, where the 8-bit heads of these models take 250 MB and more). One chunk where the whole head fits.
const LmChunks = struct {
    const MAX = 16;
    count: u32 = 0,
    set: [MAX]i32 = @splat(-1),
    row0: [MAX]u32 = @splat(0),
    rows: [MAX]u32 = @splat(0),

    fn make(vk: *anyopaque, x_id: i32, m: QMat, y_id: i32) !LmChunks {
        var out: LmChunks = .{};
        const ids = [_]i32{ x_id, m.w.id, m.s.id, m.b.id, y_id };
        const limit: usize = @intCast(c.tf_vk_l0_max_storage_range(vk));
        const w_row: usize = m.w.len / m.n;
        const s_row: usize = m.s.len / m.n;
        var per: usize = m.n;
        if (m.w.len > limit or m.s.len > limit) {
            // Offsets on the device's alignment: rows in multiples of 256.
            const align_bytes: usize = @max(@as(usize, 1), @as(usize, @intCast(c.tf_vk_l0_storage_offset_align(vk))));
            per = (limit / @max(w_row, s_row)) / 256 * 256;
            while (per > 0 and ((per * w_row) % align_bytes != 0 or (per * s_row) % align_bytes != 0)) per -= 256;
            if (per == 0) return error.VkBindingLimit;
        }
        var row0: usize = 0;
        while (row0 < m.n) {
            if (out.count == MAX) return error.VkBindingLimit;
            const rows = @min(per, m.n - row0);
            const offs = [_]u64{ 0, row0 * w_row, row0 * s_row, row0 * s_row, 0 };
            const rngs = [_]u64{ 0, rows * w_row, rows * s_row, rows * s_row, 0 };
            const sid = c.tf_vk_l0_make_set_ranged(vk, P_Q4, &ids, &offs, &rngs, ids.len);
            if (sid < 0) return error.VkSetFailed;
            out.set[out.count] = sid;
            out.row0[out.count] = @intCast(row0);
            out.rows[out.count] = @intCast(rows);
            out.count += 1;
            row0 += rows;
        }
        if (out.count > 1) std.debug.print("VK_LM_HEAD chunks={d} rows_per_chunk={d} (binding limit {d} MB)\n", .{ out.count, per, limit >> 20 });
        return out;
    }
};

fn allocQ(vk: *anyopaque, bits: u32, n: u32, k: u32) !QMat {
    const elems: usize = @as(usize, n) * k;
    return .{ .n = n, .k = k, .bits = bits, .w = try VkBuf.alloc(vk, elems * bits / 8), .s = try VkBuf.alloc(vk, elems / 64 * 2), .b = try VkBuf.alloc(vk, elems / 64 * 2) };
}

pub fn bf(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn roundBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// Quantizes rows of a bf16 [rows][k] matrix to 4 or 8 bits, the same rounding as vk_engine.zig's loadQ4Chunked.
pub fn quantRows(bits: u32, raw: []const u8, w_out: []u8, sc_out: []u16, bi_out: []u16, rows: usize, k: usize) void {
    const ng = rows * (k / 64);
    const top: f32 = if (bits == 8) 255.0 else 15.0;
    for (0..ng) |g| {
        const base = g * 64;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        var vals: [64]f32 = undefined;
        for (0..64) |i| {
            const v = bf(std.mem.readInt(u16, raw[(base + i) * 2 ..][0..2], .little));
            vals[i] = v;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const span = hi - lo;
        const scale = if (span > 0) span / top else 0.0;
        const sc_bf = roundBf16(scale);
        const bi_bf = roundBf16(lo);
        sc_out[g] = sc_bf;
        bi_out[g] = bi_bf;
        const sc_f = bf(sc_bf);
        const bi_f = bf(bi_bf);
        const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
        var i: usize = 0;
        while (i < 64) : (i += 2) {
            const q0: u8 = @intFromFloat(@min(@max(@round((vals[i] - bi_f) * inv), 0.0), top));
            const q1: u8 = @intFromFloat(@min(@max(@round((vals[i + 1] - bi_f) * inv), 0.0), top));
            if (bits == 8) {
                w_out[base + i] = q0;
                w_out[base + i + 1] = q1;
            } else w_out[base / 2 + i / 2] = q0 | (q1 << 4);
        }
    }
}

/// One piece of quantization work: rows [src_row, src_row + rows) of a bf16 tensor into rows from dst_row of a QMat.
const QJob = struct { src: TensorInfo, src_row: u32, rows: u32, dst: QMat, dst_row: u32 };

const QPool = struct {
    ck: *const Ckpt,
    jobs: []const QJob,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    stopped: ?*std.atomic.Value(bool) = null,

    fn cancelled(p: *const QPool) bool {
        return if (p.stopped) |s| s.load(.acquire) else false;
    }

    fn run(p: *QPool, scratch: []u8) void {
        while (true) {
            const i = p.next.fetchAdd(1, .monotonic);
            if (i >= p.jobs.len or p.failed.load(.monotonic) or p.cancelled()) return;
            const j = p.jobs[i];
            const k: usize = j.dst.k;
            const bytes = @as(usize, j.rows) * k * 2;
            p.ck.read(j.src, @as(u64, j.src_row) * k * 2, scratch[0..bytes]) catch {
                p.failed.store(true, .monotonic);
                return;
            };
            const gpr = k / 64;
            const r0: usize = j.dst_row;
            const rb = k * j.dst.bits / 8;
            quantRows(j.dst.bits, scratch[0..bytes], j.dst.w.ptr[r0 * rb ..][0 .. j.rows * rb], j.dst.s.u16s()[r0 * gpr ..][0 .. j.rows * gpr], j.dst.b.u16s()[r0 * gpr ..][0 .. j.rows * gpr], j.rows, k);
        }
    }
};

/// Rows a quantization job reads at once; the jobs are spread over the CPU cores.
const JOB_BYTES: usize = 4 << 20;

fn runJobs(a: std.mem.Allocator, ck: *const Ckpt, jobs: []const QJob, stopped: ?*std.atomic.Value(bool)) !void {
    var pool = QPool{ .ck = ck, .jobs = jobs, .stopped = stopped };
    const ncpu = std.Thread.getCpuCount() catch 4;
    const nthreads: usize = @max(1, @min(ncpu, 8));
    const scratch = try a.alloc(u8, JOB_BYTES * nthreads);
    defer a.free(scratch);
    var threads: [8]?std.Thread = @splat(null);
    for (1..nthreads) |i| {
        threads[i] = std.Thread.spawn(.{}, QPool.run, .{ &pool, scratch[i * JOB_BYTES ..][0..JOB_BYTES] }) catch null;
    }
    pool.run(scratch[0..JOB_BYTES]);
    for (threads[1..nthreads]) |th| if (th) |t| t.join();
    if (pool.cancelled()) return error.Stopped;
    if (pool.failed.load(.monotonic)) return error.ShortRead;
}

fn addJobs(a: std.mem.Allocator, jobs: *std.ArrayList(QJob), src: TensorInfo, dst: QMat, dst_row: u32) !void {
    if (src.dtype != .bf16 or src.ndim != 2 or src.shape[1] != dst.k or dst_row + src.shape[0] > dst.n) {
        std.debug.print("VK_DENSE bad matrix shape {any} dtype {s} for [{d}][{d}] at row {d}\n", .{ src.shape[0..src.ndim], @tagName(src.dtype), dst.n, dst.k, dst_row });
        return error.BadTensorShape;
    }
    const rows: u32 = @intCast(src.shape[0]);
    const per: u32 = @intCast(@max(1, JOB_BYTES / (@as(usize, dst.k) * 2)));
    var r: u32 = 0;
    while (r < rows) : (r += per) {
        try jobs.append(a, .{ .src = src, .src_row = r, .rows = @min(per, rows - r), .dst = dst, .dst_row = dst_row + r });
    }
}

// ---------------------------------------------------------------- the engine

const Layer = struct {
    kind: Kind,
    op_norm: VkBuf,
    ffn_norm: VkBuf,
    post_op: ?VkBuf = null,
    post_ffn: ?VkBuf = null,
    mix_in: QMat, // attention: fused q|k|v(|gate); conv: in_proj
    mix_out: QMat, // o_proj / out_proj
    gu: QMat, // fused gate|up
    down: QMat,
    // KV caches, one pair a run through the layers (Config.loops)
    kc: [MAX_LOOPS]?VkBuf = @splat(null),
    vc: [MAX_LOOPS]?VkBuf = @splat(null),
    qk_norm: ?VkBuf = null,
    conv_w: ?VkBuf = null,
    conv_state: ?VkBuf = null,
    // descriptor sets
    s_norm1: i32 = -1,
    s_in: i32 = -1,
    s_in_mb: i32 = -1,
    s_prep: [MAX_LOOPS]i32 = @splat(-1),
    s_attn: [MAX_LOOPS]i32 = @splat(-1),
    s_conv: i32 = -1,
    s_out: i32 = -1,
    s_out_mb: i32 = -1,
    s_res1: i32 = -1,
    s_norm2: i32 = -1,
    s_gu: i32 = -1,
    s_gu_mb: i32 = -1,
    s_swiglu: i32 = -1,
    s_down: i32 = -1,
    s_down_mb: i32 = -1,
    s_res2: i32 = -1,
};

/// Bytes the GPU buffers of this model take, refused before anything is allocated when the phone has clearly too little
/// free memory. The system can still close cached apps to make room, so the limit leaves 1 GB for that.
fn checkMemory(cfg: Config, bits: u32, max_ctx: u32) !void {
    if (cfg.hidden > 4096) return error.UnsupportedModel;
    const H: u64 = cfg.hidden;
    const I: u64 = cfg.inter;
    var w: u64 = @as(u64, cfg.vocab) * H;
    var state: u64 = 0;
    for (cfg.kinds[0..cfg.layers]) |kind| {
        w += 3 * I * H;
        if (kind == .conv) {
            w += 4 * H * H;
        } else {
            w += cfg.qkvRows() * H + H * cfg.heads * D;
            state += @as(u64, max_ctx) * cfg.kv_heads * D * 4 * cfg.loops;
        }
    }
    const need = w * bits / 8 + w / 16 + state + (64 << 20);
    const free = availableBytes() orelse return;
    if (need > free + (1 << 30)) {
        std.debug.print("VK_DENSE not enough memory: needs {d} MB, {d} MB available\n", .{ need >> 20, free >> 20 });
        return error.NotEnoughMemory;
    }
}

/// MemAvailable of /proc/meminfo, or null where there is none (macOS).
fn availableBytes() ?u64 {
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY });
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: [2048]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    const key = "MemAvailable:";
    const at = std.mem.indexOf(u8, buf[0..@intCast(n)], key) orelse return null;
    var it = std.mem.tokenizeAny(u8, buf[at + key.len .. @intCast(n)], " \n");
    const kb = std.fmt.parseInt(u64, it.next() orelse return null, 10) catch return null;
    return kb * 1024;
}

pub const DenseEngine = struct {
    a: std.mem.Allocator,
    cfg: Config,
    model_dir: []u8,
    max_ctx: u32,
    vk: *anyopaque,
    ck: *Ckpt,
    embed: TensorInfo,
    layers: []Layer,
    final_norm: VkBuf,
    lm: QMat,
    r: VkBuf,
    xn: VkBuf,
    mixbuf: VkBuf, // qkv rows or conv BCx rows
    q: VkBuf,
    o: VkBuf, // attention output or gated conv output
    y: VkBuf,
    gu: VkBuf,
    act: VkBuf,
    logits: VkBuf,
    rope_full: VkBuf,
    rope_sliding: VkBuf,
    dummy: VkBuf,
    s_final: i32 = -1,
    s_loop: i32 = -1,
    lm_sets: LmChunks = .{},
    pos: u32 = 0,
    /// Token ids already run through the model, in order (the KV cache and conv state hold them).
    stepped: []u32,
    load_ms: u64 = 0,
    weight_bytes: usize = 0,
    /// Layers a forward runs: all of them, unless TF_VK_DENSE_LAYERS (a debugging switch) asks for fewer.
    run_layers: usize = 0,
    /// TF_VK_DENSE_SYNC=1: one submit a dispatch (debugging the barriers between dispatches).
    sync_each: bool = false,

    /// Loads the model. A stop request through `stopped` ends the load with error.Stopped.
    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, max_ctx_req: u32, stopped: ?*std.atomic.Value(bool)) !*DenseEngine {
        const t0 = nowNs();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const t = arena.allocator();
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(t, &.{ dir, "config.json" }), t, .limited(1 << 20));
        const gen_bytes: ?[]const u8 = std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(t, &.{ dir, "generation_config.json" }), t, .limited(1 << 20)) catch null;
        const cfg = try parseConfig(a, cfg_bytes, gen_bytes);
        const max_ctx = @min(max_ctx_req, MAX_CTX_LIMIT);
        const bits = weightBits();
        try checkMemory(cfg, bits, max_ctx);

        const pipes = [_]c.TfVkSpv{
            if (bits == 8) spv(&spv_q8, 5, @sizeOf(PcQ4)) else spv(&spv_q4, 5, @sizeOf(PcQ4)),
            if (bits == 8) spv(&spv_q8_mb, 5, @sizeOf(PcQ4Mb)) else spv(&spv_q4_mb, 5, @sizeOf(PcQ4Mb)),
            spv(&spv_norm, 3, @sizeOf(PcNorm)),
            spv(&spv_resid, 3, @sizeOf(PcResid)),
            spv(&spv_prep, 6, @sizeOf(PcPrep)),
            spv(&spv_attn, 5, @sizeOf(PcAttn)),
            spv(&spv_swiglu, 2, @sizeOf(PcSwiglu)),
            spv(&spv_conv, 4, @sizeOf(PcConv)),
            spv(&spv_norm_r, 2, @sizeOf(PcNorm)),
        };
        const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
        errdefer c.tf_vk_l0_close(vk);

        const ck = try Ckpt.open(a, io, dir);
        errdefer ck.close(a);

        const e = try a.create(DenseEngine);
        errdefer a.destroy(e);
        const H = cfg.hidden;
        const I = cfg.inter;
        const CH = CHUNK;
        const qkv_rows = cfg.qkvRows();
        const mix_rows = @max(qkv_rows, 3 * H);
        const model_dir = try a.dupe(u8, dir);
        errdefer a.free(model_dir);
        const layers = try a.alloc(Layer, cfg.layers);
        errdefer a.free(layers);
        const stepped = try a.alloc(u32, max_ctx);
        errdefer a.free(stepped);
        e.* = .{
            .a = a,
            .cfg = cfg,
            .model_dir = model_dir,
            .max_ctx = max_ctx,
            .vk = vk,
            .ck = ck,
            .embed = undefined,
            .layers = layers,
            .final_norm = undefined,
            .lm = undefined,
            .r = try VkBuf.alloc(vk, @as(usize, CH) * H * 4),
            .xn = try VkBuf.alloc(vk, @as(usize, CH) * @max(H, I) * 2),
            .mixbuf = try VkBuf.alloc(vk, @as(usize, CH) * mix_rows * 2),
            .q = try VkBuf.alloc(vk, @as(usize, CH) * cfg.heads * D * 4),
            .o = try VkBuf.alloc(vk, @as(usize, CH) * @max(cfg.heads * D, H) * 2),
            .y = try VkBuf.alloc(vk, @as(usize, CH) * H * 2),
            .gu = try VkBuf.alloc(vk, @as(usize, CH) * 2 * I * 2),
            .act = try VkBuf.alloc(vk, @as(usize, CH) * I * 2),
            .logits = try VkBuf.alloc(vk, @as(usize, cfg.vocab) * 2),
            .rope_full = try VkBuf.alloc(vk, @as(usize, max_ctx) * (D / 2) * 2 * 4),
            .rope_sliding = try VkBuf.alloc(vk, @as(usize, max_ctx) * (D / 2) * 2 * 4),
            .dummy = try VkBuf.alloc(vk, 2 * D * 4),
            .stepped = stepped,
        };
        fillRope(e.rope_full.f32s(), max_ctx, cfg.theta_full, cfg.freqs_full);
        fillRope(e.rope_sliding.f32s(), max_ctx, cfg.theta_sliding, cfg.freqs_sliding);
        @memset(e.dummy.f32s(), 1.0);

        var name_buf: [256]u8 = undefined;
        var jobs: std.ArrayList(QJob) = .empty;
        defer jobs.deinit(a);
        const pre = "model.";
        e.embed = try ck.get("model.embed_tokens.weight");
        if (e.embed.dtype != .bf16 or e.embed.ndim != 2 or e.embed.shape[0] != cfg.vocab or e.embed.shape[1] != H) return error.BadTensorShape;

        for (e.layers, 0..) |*L, li| {
            const kind = cfg.kinds[li];
            const lp = try std.fmt.allocPrint(t, "{s}layers.{d}.", .{ pre, li });
            const nm = struct {
                fn f(buf: []u8, p: []const u8, s: []const u8) []const u8 {
                    return std.fmt.bufPrint(buf, "{s}{s}", .{ p, s }) catch unreachable;
                }
            }.f;
            const llama = cfg.arch != .lfm3;
            L.* = .{
                .kind = kind,
                .op_norm = try loadVecF32(vk, ck, nm(&name_buf, lp, if (llama) "input_layernorm.weight" else "operator_norm.weight"), H, t),
                .ffn_norm = try loadVecF32(vk, ck, nm(&name_buf, lp, if (llama) "post_attention_layernorm.weight" else "ffn_norm.weight"), H, t),
                .mix_in = undefined,
                .mix_out = undefined,
                .gu = try allocQ(vk, bits, 2 * I, H),
                .down = try allocQ(vk, bits, H, I),
            };
            if (cfg.sandwich) {
                L.post_op = try loadVecF32(vk, ck, nm(&name_buf, lp, "post_operator_norm.weight"), H, t);
                L.post_ffn = try loadVecF32(vk, ck, nm(&name_buf, lp, "post_ffn_norm.weight"), H, t);
            }
            try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, if (llama) "mlp.gate_proj.weight" else "feed_forward.w1.weight")), L.gu, 0);
            try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, if (llama) "mlp.up_proj.weight" else "feed_forward.w3.weight")), L.gu, I);
            try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, if (llama) "mlp.down_proj.weight" else "feed_forward.w2.weight")), L.down, 0);
            if (kind == .conv) {
                L.mix_in = try allocQ(vk, bits, 3 * H, H);
                L.mix_out = try allocQ(vk, bits, H, H);
                try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, "conv.in_proj.weight")), L.mix_in, 0);
                try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, "conv.out_proj.weight")), L.mix_out, 0);
                const cw = try ck.get(nm(&name_buf, lp, "conv.conv.weight"));
                if (cw.elems() != @as(u64, H) * cfg.conv_l) return error.BadTensorShape;
                L.conv_w = try loadVecF32(vk, ck, nm(&name_buf, lp, "conv.conv.weight"), H * cfg.conv_l, t);
                L.conv_state = try VkBuf.alloc(vk, @as(usize, H) * (cfg.conv_l - 1) * 4);
                @memset(L.conv_state.?.f32s(), 0);
            } else {
                const nq = cfg.heads * D;
                const nkv = cfg.kv_heads * D;
                L.mix_in = try allocQ(vk, bits, qkv_rows, H);
                L.mix_out = try allocQ(vk, bits, H, nq);
                try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, "self_attn.q_proj.weight")), L.mix_in, 0);
                try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, "self_attn.k_proj.weight")), L.mix_in, nq);
                try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, "self_attn.v_proj.weight")), L.mix_in, nq + nkv);
                if (cfg.arch == .lfm3) {
                    try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, "self_attn.gate_proj.weight")), L.mix_in, nq + 2 * nkv);
                    L.qk_norm = try VkBuf.alloc(vk, 2 * D * 4);
                    try readVecF32(ck, nm(&name_buf, lp, "self_attn.q_norm.weight"), L.qk_norm.?.f32s()[0..D], t);
                    try readVecF32(ck, nm(&name_buf, lp, "self_attn.k_norm.weight"), L.qk_norm.?.f32s()[D .. 2 * D], t);
                }
                try addJobs(a, &jobs, try ck.get(nm(&name_buf, lp, "self_attn.o_proj.weight")), L.mix_out, 0);
                for (0..cfg.loops) |loop| {
                    L.kc[loop] = try VkBuf.alloc(vk, @as(usize, max_ctx) * nkv * 2);
                    L.vc[loop] = try VkBuf.alloc(vk, @as(usize, max_ctx) * nkv * 2);
                }
            }
        }
        e.final_norm = try loadVecF32(vk, ck, if (cfg.arch != .lfm3) "model.norm.weight" else "model.embedding_norm.weight", H, t);
        e.lm = try allocQ(vk, bits, cfg.vocab, H);
        const lm_name = if (!cfg.tie and ck.has("lm_head.weight")) "lm_head.weight" else "model.embed_tokens.weight";
        try addJobs(a, &jobs, try ck.get(lm_name), e.lm, 0);

        try runJobs(a, ck, jobs.items, stopped);
        try e.makeSets();
        e.run_layers = e.layers.len;
        if (std.c.getenv("TF_VK_DENSE_SYNC")) |v| e.sync_each = std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1';
        if (std.c.getenv("TF_VK_DENSE_LAYERS")) |v| e.run_layers = @min(e.layers.len, std.fmt.parseInt(usize, std.mem.span(v), 10) catch e.layers.len);
        e.weight_bytes = e.countWeightBytes();
        e.load_ms = (nowNs() - t0) / 1_000_000;
        std.debug.print("VK_DENSE_LOAD arch={s} layers={d} loops={d} hidden={d} vocab={d} bits={d} weight_mb={d} max_ctx={d} load_ms={d}\n", .{ @tagName(cfg.arch), cfg.layers, cfg.loops, H, cfg.vocab, bits, e.weight_bytes >> 20, max_ctx, e.load_ms });
        return e;
    }

    fn countWeightBytes(e: *const DenseEngine) usize {
        var n: usize = e.lm.w.len + e.lm.s.len + e.lm.b.len;
        for (e.layers) |L| {
            for ([_]QMat{ L.mix_in, L.mix_out, L.gu, L.down }) |m| n += m.w.len + m.s.len + m.b.len;
        }
        return n;
    }

    pub fn deinit(e: *DenseEngine) void {
        const a = e.a;
        c.tf_vk_l0_close(e.vk);
        e.ck.close(a);
        a.free(e.layers);
        a.free(e.stepped);
        a.free(e.model_dir);
        a.destroy(e);
    }

    /// Forgets every token: the next forward starts at position 0 with empty KV caches and conv states.
    pub fn reset(e: *DenseEngine) void {
        e.pos = 0;
        for (e.layers) |L| if (L.conv_state) |s| @memset(s.f32s(), 0);
    }

    fn set(e: *DenseEngine, pipe: u32, ids: []const i32) !i32 {
        const s = c.tf_vk_l0_make_set(e.vk, pipe, ids.ptr, @intCast(ids.len));
        if (s < 0) return error.VkSetFailed;
        return s;
    }

    fn gemvSets(e: *DenseEngine, x: VkBuf, m: QMat, y: VkBuf) ![2]i32 {
        const ids = [_]i32{ x.id, m.w.id, m.s.id, m.b.id, y.id };
        return .{ try e.set(P_Q4, &ids), try e.set(P_Q4_MB, &ids) };
    }

    fn makeSets(e: *DenseEngine) !void {
        for (e.layers) |*L| {
            L.s_norm1 = try e.set(P_NORM, &.{ e.r.id, L.op_norm.id, e.xn.id });
            const si = try e.gemvSets(e.xn, L.mix_in, e.mixbuf);
            L.s_in = si[0];
            L.s_in_mb = si[1];
            if (L.kind == .conv) {
                L.s_conv = try e.set(P_CONV, &.{ e.mixbuf.id, L.conv_w.?.id, L.conv_state.?.id, e.o.id });
            } else {
                const rope = if (L.kind == .sliding) e.rope_sliding else e.rope_full;
                const qkn = if (L.qk_norm) |b| b else e.dummy;
                for (0..e.cfg.loops) |loop| {
                    const kc = L.kc[loop].?.id;
                    const vc = L.vc[loop].?.id;
                    L.s_prep[loop] = try e.set(P_PREP, &.{ e.mixbuf.id, e.q.id, kc, vc, rope.id, qkn.id });
                    L.s_attn[loop] = try e.set(P_ATTN, &.{ e.q.id, kc, vc, e.mixbuf.id, e.o.id });
                }
            }
            const so = try e.gemvSets(e.o, L.mix_out, e.y);
            L.s_out = so[0];
            L.s_out_mb = so[1];
            L.s_res1 = try e.set(P_RESID, &.{ e.y.id, (L.post_op orelse e.dummy).id, e.r.id });
            L.s_norm2 = try e.set(P_NORM, &.{ e.r.id, L.ffn_norm.id, e.xn.id });
            const sg = try e.gemvSets(e.xn, L.gu, e.gu);
            L.s_gu = sg[0];
            L.s_gu_mb = sg[1];
            L.s_swiglu = try e.set(P_SWIGLU, &.{ e.gu.id, e.act.id });
            const sd = try e.gemvSets(e.act, L.down, e.y);
            L.s_down = sd[0];
            L.s_down_mb = sd[1];
            L.s_res2 = try e.set(P_RESID, &.{ e.y.id, (L.post_ffn orelse e.dummy).id, e.r.id });
        }
        if (e.cfg.loop_norm) e.s_loop = try e.set(P_NORM_R, &.{ e.r.id, e.final_norm.id });
        e.s_final = try e.set(P_NORM, &.{ e.r.id, e.final_norm.id, e.xn.id });
        e.lm_sets = try LmChunks.make(e.vk, e.xn.id, e.lm, e.logits.id);
    }

    fn dispatch(e: *DenseEngine, pipe: u32, s: i32, pc: anytype, gx: u32, gy: u32) void {
        c.tf_vk_l0_dispatch(e.vk, pipe, s, @ptrCast(&pc), @sizeOf(@TypeOf(pc)), gx, gy, 1);
        if (e.sync_each) {
            _ = c.tf_vk_l0_submit_wait(e.vk);
            _ = c.tf_vk_l0_begin(e.vk);
        }
    }

    fn gemv(e: *DenseEngine, sets: [2]i32, m: QMat, n_tok: u32) void {
        if (n_tok == 1) {
            e.dispatch(P_Q4, sets[0], PcQ4{ .n = m.n, .k = m.k }, (m.n + 3) / 4, 1);
        } else {
            e.dispatch(P_Q4_MB, sets[1], PcQ4Mb{ .n = m.n, .k = m.k, .y_stride = m.n, .n_tok = n_tok }, (m.n + 15) / 16, (n_tok + 3) / 4);
        }
    }

    /// Runs `ids` (at most CHUNK) at positions pos.. and, with want_logits, the output head on the last one.
    fn forwardChunk(e: *DenseEngine, ids: []const u32, want_logits: bool) !void {
        const cfg = &e.cfg;
        const n: u32 = @intCast(ids.len);
        const H = cfg.hidden;
        if (n == 0 or n > CHUNK) return error.BadChunk;
        if (e.pos + n > e.max_ctx) return error.ContextFull;
        // Embedding rows, read from the checkpoint, into the f32 residual.
        var row: [8192]u8 = undefined;
        if (H * 2 > row.len) return error.UnsupportedWidth;
        const rf = e.r.f32s();
        for (ids, 0..) |id, ti| {
            if (id >= cfg.vocab) return error.TokenOutOfRange;
            try e.ck.read(e.embed, @as(u64, id) * H * 2, row[0 .. H * 2]);
            for (0..H) |i| rf[ti * H + i] = bf(std.mem.readInt(u16, row[i * 2 ..][0..2], .little));
        }
        if (c.tf_vk_l0_begin(e.vk) != 0) return error.VkBeginFailed;
        const nh = cfg.heads;
        const nkv = cfg.kv_heads;
        const qkv_stride = cfg.qkvRows();
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const per_submit = if (cfg.arch == .nanbeige) PROMPT_SUBMIT_LAYERS_WIDE else PROMPT_SUBMIT_LAYERS;
        for (0..cfg.loops) |loop| for (e.layers[0..e.run_layers], 0..) |*L, li| {
            const done = loop * e.run_layers + li;
            if (n > 1 and done > 0 and done % per_submit == 0) {
                if (c.tf_vk_l0_submit_wait(e.vk) != 0) return error.VkSubmitFailed;
                if (c.tf_vk_l0_begin(e.vk) != 0) return error.VkBeginFailed;
            }
            // The run before this one ends in the final norm; the last run's is part of the output head below.
            if (loop > 0 and li == 0 and cfg.loop_norm) e.dispatch(P_NORM_R, e.s_loop, PcNorm{ .n = H, .eps = cfg.eps, .in_tok = 0 }, n, 1);
            e.dispatch(P_NORM, L.s_norm1, PcNorm{ .n = H, .eps = cfg.eps, .in_tok = 0 }, n, 1);
            e.gemv(.{ L.s_in, L.s_in_mb }, L.mix_in, n);
            if (L.kind == .conv) {
                e.dispatch(P_CONV, L.s_conv, PcConv{ .h = H, .n_tok = n, .l = cfg.conv_l }, (H + 63) / 64, 1);
            } else {
                e.dispatch(P_PREP, L.s_prep[loop], PcPrep{ .nh = nh, .nkv = nkv, .qkv_stride = qkv_stride, .pos0 = e.pos, .qk_norm = @intFromBool(L.qk_norm != null), .eps = cfg.eps }, nh + nkv, n);
                e.dispatch(P_ATTN, L.s_attn[loop], PcAttn{
                    .nh = nh,
                    .nkv = nkv,
                    .pos0 = e.pos,
                    .window = if (L.kind == .sliding) cfg.window else 0,
                    .scale = scale,
                    .qkv_stride = qkv_stride,
                    .gate_off = if (cfg.arch == .lfm3) (nh + 2 * nkv) * D else 0xffffffff,
                }, nh, n);
            }
            e.gemv(.{ L.s_out, L.s_out_mb }, L.mix_out, n);
            e.dispatch(P_RESID, L.s_res1, PcResid{ .n = H, .eps = cfg.eps, .mode = @intFromBool(L.post_op != null) }, n, 1);
            e.dispatch(P_NORM, L.s_norm2, PcNorm{ .n = H, .eps = cfg.eps, .in_tok = 0 }, n, 1);
            e.gemv(.{ L.s_gu, L.s_gu_mb }, L.gu, n);
            e.dispatch(P_SWIGLU, L.s_swiglu, PcSwiglu{ .inter = cfg.inter }, (cfg.inter + 255) / 256, n);
            e.gemv(.{ L.s_down, L.s_down_mb }, L.down, n);
            e.dispatch(P_RESID, L.s_res2, PcResid{ .n = H, .eps = cfg.eps, .mode = @intFromBool(L.post_ffn != null) }, n, 1);
        };
        if (want_logits) {
            e.dispatch(P_NORM, e.s_final, PcNorm{ .n = H, .eps = cfg.eps, .in_tok = n - 1 }, 1, 1);
            const lm = &e.lm_sets;
            for (lm.set[0..lm.count], lm.row0[0..lm.count], lm.rows[0..lm.count]) |s, row0, rows| {
                e.dispatch(P_Q4, s, PcQ4{ .n = rows, .k = H, .out_offset = row0 }, (rows + 3) / 4, 1);
            }
        }
        if (c.tf_vk_l0_submit_wait(e.vk) != 0) return error.VkSubmitFailed;
        if (std.c.getenv("TF_VK_DENSE_DUMP")) |dir| e.dumpScratch(std.mem.span(dir), n);
        @memcpy(e.stepped[e.pos..][0..n], ids);
        e.pos += n;
    }

    /// Debugging: writes the scratch buffers of the last forward (one file each) into an existing folder.
    fn dumpScratch(e: *DenseEngine, dir: []const u8, n: u32) void {
        const cfg = &e.cfg;
        const items = [_]struct { name: []const u8, buf: VkBuf, bytes: usize }{
            .{ .name = "r.f32", .buf = e.r, .bytes = @as(usize, n) * cfg.hidden * 4 },
            .{ .name = "xn.bf16", .buf = e.xn, .bytes = @as(usize, n) * cfg.hidden * 2 },
            .{ .name = "mix.bf16", .buf = e.mixbuf, .bytes = @as(usize, n) * @max(cfg.qkvRows(), 3 * cfg.hidden) * 2 },
            .{ .name = "q.f32", .buf = e.q, .bytes = @as(usize, n) * cfg.heads * D * 4 },
            .{ .name = "o.bf16", .buf = e.o, .bytes = @as(usize, n) * @max(cfg.heads * D, cfg.hidden) * 2 },
            .{ .name = "y.bf16", .buf = e.y, .bytes = @as(usize, n) * cfg.hidden * 2 },
            .{ .name = "gu.bf16", .buf = e.gu, .bytes = @as(usize, n) * 2 * cfg.inter * 2 },
            .{ .name = "act.bf16", .buf = e.act, .bytes = @as(usize, n) * cfg.inter * 2 },
            .{ .name = "kc0.bf16", .buf = e.layers[0].kc[0] orelse e.dummy, .bytes = if (e.layers[0].kc[0] != null) @as(usize, e.pos + n) * cfg.kv_heads * D * 2 else 0 },
            .{ .name = "vc0.bf16", .buf = e.layers[0].vc[0] orelse e.dummy, .bytes = if (e.layers[0].vc[0] != null) @as(usize, e.pos + n) * cfg.kv_heads * D * 2 else 0 },
        };
        for (items) |it| {
            var pb: [512]u8 = undefined;
            const path = std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ dir, it.name }, 0) catch return;
            const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) continue;
            _ = std.c.write(fd, it.buf.ptr, it.bytes);
            _ = std.c.close(fd);
        }
    }

    /// Runs every id in chunks; returns the greedy next token after the last one when want_logits.
    pub fn forward(e: *DenseEngine, ids: []const u32, want_logits: bool) !u32 {
        var i: usize = 0;
        while (i < ids.len) {
            const n = @min(@as(usize, CHUNK), ids.len - i);
            const last = i + n == ids.len;
            try e.forwardChunk(ids[i .. i + n], want_logits and last);
            i += n;
        }
        return if (want_logits) e.argmax() else 0;
    }

    /// Greedy pick over the bf16 logits; ties go to the lower id.
    pub fn argmax(e: *const DenseEngine) u32 {
        const l = e.logits.u16s()[0..e.cfg.vocab];
        var best: f32 = -std.math.inf(f32);
        var bi: u32 = 0;
        for (l, 0..) |v, i| {
            const f = bf(v);
            if (f > best) {
                best = f;
                bi = @intCast(i);
            }
        }
        return bi;
    }

    pub fn logitsBf16(e: *const DenseEngine) []const u16 {
        return e.logits.u16s()[0..e.cfg.vocab];
    }
};

/// cos and sin per position and frequency pair, as Hugging Face builds them: inv_freq in f32, angle = f32(pos) *
/// inv_freq in f32, cos and sin rounded to the model's bf16. Frequencies from `freqs` on are zero (LFM3's zero tail).
fn fillRope(out: []f32, max_ctx: u32, theta: f64, freqs: u32) void {
    for (0..max_ctx) |p| {
        for (0..D / 2) |i| {
            const inv: f32 = if (i < freqs) @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / @as(f64, D))) else 0.0;
            const ang: f32 = @as(f32, @floatFromInt(p)) * inv;
            const a64: f64 = ang;
            out[(p * (D / 2) + i) * 2] = bf(roundBf16(@floatCast(@cos(a64))));
            out[(p * (D / 2) + i) * 2 + 1] = bf(roundBf16(@floatCast(@sin(a64))));
        }
    }
}

fn readVecF32(ck: *const Ckpt, name: []const u8, out: []f32, t: std.mem.Allocator) !void {
    const info = try ck.get(name);
    if (info.elems() != out.len) return error.BadTensorShape;
    const raw = try t.alloc(u8, @intCast(info.nbytes));
    defer t.free(raw);
    try ck.read(info, 0, raw);
    for (out, 0..) |*o, i| o.* = switch (info.dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little)),
        .bf16 => bf(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)))),
    };
}

fn loadVecF32(vk: *anyopaque, ck: *const Ckpt, name: []const u8, n: usize, t: std.mem.Allocator) !VkBuf {
    const b = try VkBuf.alloc(vk, n * 4);
    try readVecF32(ck, name, b.f32s()[0..n], t);
    return b;
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

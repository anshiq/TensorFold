//! MiniCPM5-15B-A2.5B-NVFP4 engine on Vulkan (Android Adreno 840 & macOS MoltenVK).
//! - Dense weights (attn, shared experts, layer-0 dense MLP, lm_head): 8-bit group-64 affine by default
//!   (or exact BF16 when TF_VK_MINICPM5_DENSE_BF16=1 for bit-exact parity verification against reference_nvfp4.json).
//! - Embeddings stay in the safetensors file (pread per token).
//! - Routed experts (27 MoE layers x 160 NVFP4 experts, 16 active/layer): bounded LRU expert pool split across
//!   two Vulkan buffers (W8_0 / W8_1) so every buffer stays well under 4 GB.
const std = @import("std");
const dio = @import("vk_direct_io.zig");

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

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
    pub extern "c" fn tf_vk_l0_set_array(ctx: *anyopaque, pipe_id: u32, set_id: i32, binding: u32, buf_ids: [*]const i32, offsets: ?[*]const u64, ranges: ?[*]const u64, n: u32) i32;
    pub extern "c" fn tf_vk_l0_max_storage_range(ctx: *anyopaque) u64;
    pub extern "c" fn tf_vk_l0_storage_offset_align(ctx: *anyopaque) u64;
    pub extern "c" fn tf_vk_l0_begin(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_submit_async(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_wait(ctx: *anyopaque) c_int;
};

const spv_q8 align(4) = @embedFile("shaders/spv/dn_q8_r2.spv").*;
const spv_q8_mb align(4) = @embedFile("shaders/spv/dn_q8_mb.spv").*;
const spv_bf16 align(4) = @embedFile("shaders/spv/bf16_gemv.spv").*;
const spv_bf16_mb align(4) = @embedFile("shaders/spv/bf16_gemv_mb.spv").*;
const spv_norm align(4) = @embedFile("shaders/spv/dn_norm.spv").*;
const spv_resid align(4) = @embedFile("shaders/spv/dn_resid.spv").*;
const spv_swiglu align(4) = @embedFile("shaders/spv/dn_swiglu.spv").*;
const spv_prep align(4) = @embedFile("shaders/spv/minicpm5_attn_prep.spv").*;
const spv_prep_mb align(4) = @embedFile("shaders/spv/minicpm5_attn_prep_mb.spv").*;
const spv_attn align(4) = @embedFile("shaders/spv/minicpm5_attn.spv").*;
const spv_attn_mb align(4) = @embedFile("shaders/spv/minicpm5_attn_mb.spv").*;
const spv_router align(4) = @embedFile("shaders/spv/minicpm5_router_gemv.spv").*;
const spv_topk align(4) = @embedFile("shaders/spv/minicpm5_route_topk.spv").*;
const spv_topk_mb align(4) = @embedFile("shaders/spv/minicpm5_route_topk_mb.spv").*;
const spv_moe_gu align(4) = @embedFile("shaders/spv/moe_gate_up_silu.spv").*;
const spv_moe_gu_mb align(4) = @embedFile("shaders/spv/minicpm5_moe_gu_mb.spv").*;
const spv_moe_dn align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32.spv").*;
const spv_moe_dn_mb align(4) = @embedFile("shaders/spv/minicpm5_moe_dn_mb.spv").*;
const spv_combine align(4) = @embedFile("shaders/spv/moe_combine_shared.spv").*;
const spv_combine_mb align(4) = @embedFile("shaders/spv/minicpm5_moe_combine_mb.spv").*;

pub const CHUNK: u32 = 16;

const P_Q8: u32 = 0;
const P_BF16: u32 = 1;
const P_NORM: u32 = 2;
const P_RESID: u32 = 3;
const P_SWIGLU: u32 = 4;
const P_PREP: u32 = 5;
const P_ATTN: u32 = 6;
const P_ROUTER: u32 = 7;
const P_TOPK: u32 = 8;
const P_MOE_GU: u32 = 9;
const P_MOE_DN: u32 = 10;
const P_COMBINE: u32 = 11;
const P_Q8_MB: u32 = 12;
const P_BF16_MB: u32 = 13;
const P_PREP_MB: u32 = 14;
const P_ATTN_MB: u32 = 15;
const P_TOPK_MB: u32 = 16;
const P_MOE_GU_MB: u32 = 17;
const P_MOE_DN_MB: u32 = 18;
const P_COMBINE_MB: u32 = 19;

const PcQ8 = extern struct { n: u32, k: u32, out_offset: u32 = 0, act_mode: u32 = 0, streams: u32 = 1 };
const PcQ8Mb = extern struct { n: u32, k: u32, out_offset: u32 = 0, act_mode: u32 = 0, streams: u32 = 1, y_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcBf16 = extern struct { n: u32, k: u32, act_mode: u32 = 0, streams: u32 = 1 };
const PcBf16Mb = extern struct { n: u32, k: u32, act_mode: u32 = 0, streams: u32 = 1, y_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcNorm = extern struct { n: u32, eps: f32, in_tok: u32 = 0 };
const PcResid = extern struct { n: u32, eps: f32, mode: u32 = 0 };
const PcSwiglu = extern struct { inter: u32 };
const PcPrep = extern struct { nq: u32, nkv: u32, hd: u32, pos: u32 };
const PcPrepMb = extern struct { nq: u32, nkv: u32, hd: u32, pos0: u32, n_tok: u32, pw: u32, tok_off: u32 = 0 };
const PcAttn = extern struct { nq: u32, nkv: u32, hd: u32, ntok: u32, scale: f32 };
const PcAttnMb = extern struct { nq: u32, nkv: u32, hd: u32, pos0: u32, n_tok: u32, pw: u32, scale: f32, tok_off: u32 = 0 };
const PcRouter = extern struct { experts: u32, hidden: u32 };
const PcTopk = extern struct { experts: u32, topk: u32, routed_scaling: f32, eps: f32, round_bf16: u32 };
const PcTopkMb = extern struct { experts: u32, topk: u32, log_stride: u32, pick_stride: u32, n_tok: u32, tok_off: u32 = 0, routed_scaling: f32, eps: f32, round_bf16: u32 };
const PcMoeGu = extern struct { slots: u32, n: u32, k: u32, w_stride_bytes: u32, s_stride_bytes: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcMoeGuMb = extern struct { total_slots: u32, topk: u32, pick_stride: u32, n: u32, k: u32, w_stride_bytes: u32, s_stride_bytes: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcMoeDn = extern struct { slots: u32, n: u32, k: u32, repeat: u32, w_stride_bytes: u32, s_stride_bytes: u32, w_proj_off: u32, s_proj_off: u32, half_slots: u32 };
const PcMoeDnMb = extern struct { total_slots: u32, topk: u32, pick_stride: u32, n: u32, k: u32, w_stride_bytes: u32, s_stride_bytes: u32, w_proj_off: u32, s_proj_off: u32, half_slots: u32 };
const PcCombine = extern struct { hidden: u32, topk: u32 };
const PcCombineMb = extern struct { hidden: u32, topk: u32, pick_stride: u32 };

fn spv(bytes: []const u8, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes.ptr)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
}

/// Expert-cache parts a MoE shader binds (TF_CACHE_PARTS in shaders/common.glsl).
const CACHE_PARTS: u32 = 32;

/// A MoE pipeline: binding 1 (weights) and binding 2 (scales) are arrays of CACHE_PARTS cache parts.
fn spvMoe(bytes: []const u8, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    var s = spv(bytes, bindings, pc_bytes);
    s.array_mask = (1 << 1) | (1 << 2);
    s.array_count = CACHE_PARTS;
    return s;
}

pub const Config = struct {
    hidden: u32 = 2048,
    layers: u32 = 28,
    nq: u32 = 32,
    nkv: u32 = 2,
    hd: u32 = 128,
    inter: u32 = 8192,
    moe_inter: u32 = 512,
    experts: u32 = 160,
    topk: u32 = 16,
    first_k_dense: u32 = 1,
    routed_scaling: f32 = 3.66,
    eps: f32 = 1e-6,
    rope_theta: f64 = 5_000_000.0,
    vocab: u32 = 130560,

    pub fn qkvRows(self: Config) u32 {
        return self.nq * 2 * self.hd + 2 * self.nkv * self.hd;
    }

    pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Config {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer parsed.deinit();
        const o = parsed.value.object;
        var cfg: Config = .{};
        if (o.get("hidden_size")) |v| cfg.hidden = @intCast(v.integer);
        if (o.get("num_hidden_layers")) |v| cfg.layers = @intCast(v.integer);
        if (o.get("num_attention_heads")) |v| cfg.nq = @intCast(v.integer);
        if (o.get("num_key_value_heads")) |v| cfg.nkv = @intCast(v.integer);
        if (o.get("head_dim")) |v| cfg.hd = @intCast(v.integer);
        if (o.get("intermediate_size")) |v| cfg.inter = @intCast(v.integer);
        if (o.get("moe_intermediate_size")) |v| cfg.moe_inter = @intCast(v.integer);
        if (o.get("n_routed_experts")) |v| cfg.experts = @intCast(v.integer);
        if (o.get("num_experts_per_tok")) |v| cfg.topk = @intCast(v.integer);
        if (o.get("first_k_dense_replace")) |v| cfg.first_k_dense = @intCast(v.integer);
        if (o.get("routed_scaling_factor")) |v| cfg.routed_scaling = if (v == .float) @floatCast(v.float) else @floatFromInt(v.integer);
        if (o.get("rms_norm_eps")) |v| cfg.eps = if (v == .float) @floatCast(v.float) else @floatFromInt(v.integer);
        if (o.get("rope_theta")) |v| cfg.rope_theta = if (v == .float) v.float else @floatFromInt(v.integer);
        if (o.get("vocab_size")) |v| cfg.vocab = @intCast(v.integer);
        return cfg;
    }
};

pub fn isMiniCpm5Model(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const t = arena.allocator();
    const path = std.fs.path.join(t, &.{ dir, "config.json" }) catch return false;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, t, .limited(1 << 20)) catch return false;
    const root = std.json.parseFromSliceLeaky(std.json.Value, t, bytes, .{}) catch return false;
    if (root != .object) return false;
    const arr = root.object.get("architectures") orelse return false;
    if (arr != .array or arr.array.items.len == 0 or arr.array.items[0] != .string) return false;
    return std.mem.eql(u8, arr.array.items[0].string, "MiniCPM5MoEForCausalLM");
}

fn availableBytes() ?u64 {
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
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

fn checkMemory(cfg: Config, dense_bf16: bool, max_ctx: u32, cache_mb_req: usize) !usize {
    const H: u64 = cfg.hidden;
    const dense_bpe: u64 = if (dense_bf16) 2 else 1;
    const attn_elems: u64 = @as(u64, cfg.layers) * (@as(u64, cfg.qkvRows()) * H + H * cfg.nq * cfg.hd);
    const mlp0_elems: u64 = @as(u64, cfg.first_k_dense) * 3 * cfg.inter * H;
    const moe_layers: u64 = cfg.layers -| cfg.first_k_dense;
    const sh_elems: u64 = moe_layers * 3 * cfg.moe_inter * H;
    const lm_elems: u64 = @as(u64, cfg.vocab) * H;
    const dense_bytes: u64 = (attn_elems + mlp0_elems + sh_elems + lm_elems) * dense_bpe + ((attn_elems + mlp0_elems + sh_elems + lm_elems) / 16);
    const kv_bytes: u64 = @as(u64, cfg.layers) * max_ctx * cfg.nkv * cfg.hd * 4;
    const base_need: u64 = dense_bytes + kv_bytes + (96 << 20);
    const min_cache_bytes: u64 = 512 << 20;

    const free = availableBytes() orelse {
        return if (cache_mb_req == 0) 4096 else cache_mb_req;
    };
    const budget = free + (1 << 30);
    if (base_need + min_cache_bytes > budget) {
        std.debug.print("VK_MINICPM5 not enough memory: base {d} MB + 512 MB cache, {d} MB available\n", .{ base_need >> 20, free >> 20 });
        return error.NotEnoughMemory;
    }
    const max_cache_mb: usize = @intCast((budget - base_need) >> 20);
    if (cache_mb_req == 0) {
        return @min(@as(usize, 4096), @max(@as(usize, 512), max_cache_mb));
    }
    if (base_need + (@as(u64, cache_mb_req) << 20) > budget) {
        return @max(@as(usize, 512), max_cache_mb);
    }
    return cache_mb_req;
}

// ---------------------------------------------------------------- safetensors

const TensorInfo = struct {
    file: u32,
    off: u64,
    nbytes: u64,
    dtype_bf16: bool,
    dtype_f32: bool,
};

const Ckpt = struct {
    arena: std.heap.ArenaAllocator,
    fds: [32]c_int = @splat(-1),
    direct_fds: [32]c_int = @splat(-1),
    nfiles: u32 = 0,
    map: std.StringHashMapUnmanaged(TensorInfo) = .empty,

    fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8) !*Ckpt {
        const ck = try a.create(Ckpt);
        ck.* = .{ .arena = std.heap.ArenaAllocator.init(a) };
        errdefer ck.close(a);
        const t = ck.arena.allocator();
        var shards: std.ArrayList([]const u8) = .empty;
        const index_path = try std.fs.path.join(t, &.{ dir, "model.safetensors.index.json" });
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, index_path, t, .limited(64 << 20));
        const root = try std.json.parseFromSliceLeaky(std.json.Value, t, bytes, .{});
        const wm = root.object.get("weight_map").?.object;
        var it = wm.iterator();
        while (it.next()) |e| {
            const name = e.value_ptr.string;
            var seen = false;
            for (shards.items) |s| if (std.mem.eql(u8, s, name)) {
                seen = true;
            };
            if (!seen) try shards.append(t, name);
        }
        for (shards.items) |shard| {
            const path = try std.fs.path.joinZ(t, &.{ dir, shard });
            const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.ShardOpenFailed;
            const fi = ck.nfiles;
            ck.fds[fi] = fd;
            ck.direct_fds[fi] = dio.openDirect(path.ptr);
            ck.nfiles += 1;
            var len_bytes: [8]u8 = undefined;
            try preadAll(fd, &len_bytes, 0);
            const hlen = std.mem.readInt(u64, &len_bytes, .little);
            const hdr = try t.alloc(u8, @intCast(hlen));
            try preadAll(fd, hdr, 8);
            const hroot = try std.json.parseFromSliceLeaky(std.json.Value, t, hdr, .{});
            var hit = hroot.object.iterator();
            while (hit.next()) |he| {
                if (std.mem.eql(u8, he.key_ptr.*, "__metadata__")) continue;
                const v = he.value_ptr.object;
                const dt = v.get("dtype").?.string;
                const offs = v.get("data_offsets").?.array.items;
                const b: u64 = @intCast(offs[0].integer);
                const e2: u64 = @intCast(offs[1].integer);
                try ck.map.put(t, try t.dupe(u8, he.key_ptr.*), .{
                    .file = fi,
                    .off = 8 + hlen + b,
                    .nbytes = e2 - b,
                    .dtype_bf16 = std.mem.eql(u8, dt, "BF16"),
                    .dtype_f32 = std.mem.eql(u8, dt, "F32"),
                });
            }
        }
        return ck;
    }

    fn close(ck: *Ckpt, a: std.mem.Allocator) void {
        for (ck.fds[0..ck.nfiles]) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        for (ck.direct_fds[0..ck.nfiles]) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        ck.arena.deinit();
        a.destroy(ck);
    }

    fn get(ck: *const Ckpt, name: []const u8) !TensorInfo {
        return ck.map.get(name) orelse {
            std.debug.print("VK_MINICPM5 missing tensor {s}\n", .{name});
            return error.MissingTensor;
        };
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

// ---------------------------------------------------------------- buffers & dense matrices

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
    fn u32s(b: VkBuf) []u32 {
        return std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn f32s(b: VkBuf) []f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
};

fn bf(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn roundBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn quantQ8Rows(raw: []const u8, w_out: []u8, sc_out: []u16, bi_out: []u16, rows: usize, k: usize) void {
    const ng = rows * (k / 64);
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
        const scale = if (span > 0) span / 255.0 else 0.0;
        const sc_bf = roundBf16(scale);
        const bi_bf = roundBf16(lo);
        sc_out[g] = sc_bf;
        bi_out[g] = bi_bf;
        const sc_f = bf(sc_bf);
        const bi_f = bf(bi_bf);
        const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
        for (0..64) |i| {
            w_out[base + i] = @intFromFloat(@min(@max(@round((vals[i] - bi_f) * inv), 0.0), 255.0));
        }
    }
}

const DenseMat = struct {
    n: u32,
    k: u32,
    bf16: bool,
    w: VkBuf,
    s: VkBuf = undefined,
    b: VkBuf = undefined,
    set: i32 = -1,
    set_mb: i32 = -1,

    fn alloc(vk: *anyopaque, n: u32, k: u32, is_bf16: bool) !DenseMat {
        const elems: usize = @as(usize, n) * k;
        if (is_bf16) {
            return .{ .n = n, .k = k, .bf16 = true, .w = try VkBuf.alloc(vk, elems * 2) };
        }
        return .{
            .n = n,
            .k = k,
            .bf16 = false,
            .w = try VkBuf.alloc(vk, elems),
            .s = try VkBuf.alloc(vk, (elems / 64) * 2),
            .b = try VkBuf.alloc(vk, (elems / 64) * 2),
        };
    }

    fn loadRows(m: *const DenseMat, a: std.mem.Allocator, ck: *const Ckpt, info: TensorInfo, dst_row: u32, rows: u32) !void {
        const bytes: usize = @as(usize, rows) * m.k * 2;
        if (m.bf16) {
            try ck.read(info, 0, m.w.ptr[@as(usize, dst_row) * m.k * 2 ..][0..bytes]);
            return;
        }
        const raw = try a.alloc(u8, bytes);
        defer a.free(raw);
        try ck.read(info, 0, raw);
        const gpr = m.k / 64;
        quantQ8Rows(
            raw,
            m.w.ptr[@as(usize, dst_row) * m.k ..][0 .. @as(usize, rows) * m.k],
            m.s.u16s()[@as(usize, dst_row) * gpr ..][0 .. @as(usize, rows) * gpr],
            m.b.u16s()[@as(usize, dst_row) * gpr ..][0 .. @as(usize, rows) * gpr],
            rows,
            m.k,
        );
    }

    fn bind(m: *DenseMat, vk: *anyopaque, x_id: i32, y_id: i32) !void {
        if (m.bf16) {
            const ids = [_]i32{ x_id, m.w.id, y_id };
            m.set = c.tf_vk_l0_make_set(vk, P_BF16, &ids, ids.len);
            m.set_mb = c.tf_vk_l0_make_set(vk, P_BF16_MB, &ids, ids.len);
        } else {
            const ids = [_]i32{ x_id, m.w.id, m.s.id, m.b.id, y_id };
            m.set = c.tf_vk_l0_make_set(vk, P_Q8, &ids, ids.len);
            m.set_mb = c.tf_vk_l0_make_set(vk, P_Q8_MB, &ids, ids.len);
        }
        if (m.set < 0 or m.set_mb < 0) return error.VkSetFailed;
    }

    fn dispatch(m: *const DenseMat, vk: *anyopaque) void {
        if (m.bf16) {
            const pc = PcBf16{ .n = m.n, .k = m.k };
            c.tf_vk_l0_dispatch(vk, P_BF16, m.set, &pc, @sizeOf(PcBf16), m.n, 1, 1);
        } else {
            const pc = PcQ8{ .n = m.n, .k = m.k };
            c.tf_vk_l0_dispatch(vk, P_Q8, m.set, &pc, @sizeOf(PcQ8), (m.n + 7) / 8, 1, 1);
        }
    }

    fn dispatchMb(m: *const DenseMat, vk: *anyopaque, n_tok: u32, y_stride: u32) void {
        if (m.bf16) {
            const pc = PcBf16Mb{ .n = m.n, .k = m.k, .y_stride = y_stride, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(vk, P_BF16_MB, m.set_mb, &pc, @sizeOf(PcBf16Mb), m.n, (n_tok + 3) / 4, 1);
        } else {
            const pc = PcQ8Mb{ .n = m.n, .k = m.k, .y_stride = y_stride, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(vk, P_Q8_MB, m.set_mb, &pc, @sizeOf(PcQ8Mb), (m.n + 15) / 16, (n_tok + 3) / 4, 1);
        }
    }
};

/// Output head as row chunks whose weight, scale and bias bindings each fit maxStorageBufferRange (128 MB on
/// Adreno 750, where the 8-bit heads of these models take 250 MB and more). One chunk where the whole head fits.
const LmChunks = struct {
    const MAX = 16;
    count: u32 = 0,
    set: [MAX]i32 = @splat(-1),
    row0: [MAX]u32 = @splat(0),
    rows: [MAX]u32 = @splat(0),

    fn make(vk: *anyopaque, x_id: i32, m: DenseMat, y_id: i32) !LmChunks {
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
            const sid = c.tf_vk_l0_make_set_ranged(vk, P_Q8, &ids, &offs, &rngs, ids.len);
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

    fn dispatch(l: *const LmChunks, vk: *anyopaque, k: u32) void {
        for (l.set[0..l.count], l.row0[0..l.count], l.rows[0..l.count]) |s, row0, rows| {
            const pc = PcQ8{ .n = rows, .k = k, .out_offset = row0 };
            c.tf_vk_l0_dispatch(vk, P_Q8, s, &pc, @sizeOf(PcQ8), (rows + 7) / 8, 1, 1);
        }
    }
};

/// The expert cache: weights in parts of part_slots slots, each within maxStorageBufferRange; scales in one buffer that
/// the shaders see through one window a part. A device with a large limit keeps two halves.
const ExpertPool = struct {
    slots: u32,
    part_slots: u32,
    n_parts: u32,
    w: [CACHE_PARTS]VkBuf,
    s: VkBuf,

    fn alloc(vk: *anyopaque, want: u32) !ExpertPool {
        const limit: usize = @min(@as(usize, 2040) << 20, @as(usize, @intCast(c.tf_vk_l0_max_storage_range(vk))));
        const fit: u32 = @intCast(@min(limit / W_SLOT_BYTES, limit / S_SLOT_BYTES));
        if (fit == 0) return error.VkBindingLimit;
        const s_align: usize = @max(@as(usize, 1), @as(usize, @intCast(c.tf_vk_l0_storage_offset_align(vk))));
        const slots = @min(want, fit * CACHE_PARTS);
        const needed = (slots + fit - 1) / fit;
        const n_parts = @max(@as(u32, 2), needed);
        const part_slots = if (needed <= 2) (slots + 1) / 2 else fit;
        if ((@as(usize, part_slots) * S_SLOT_BYTES) % s_align != 0) return error.VkBindingLimit;
        var p: ExpertPool = .{ .slots = slots, .part_slots = part_slots, .n_parts = n_parts, .w = undefined, .s = undefined };
        for (0..n_parts) |i| p.w[i] = try VkBuf.alloc(vk, @as(usize, p.partLen(i)) * W_SLOT_BYTES);
        p.s = try VkBuf.alloc(vk, @as(usize, slots) * S_SLOT_BYTES);
        if (n_parts > 2) std.debug.print("VK_EXPERT_CACHE parts={d} slots_per_part={d} (binding limit {d} MB)\n", .{ n_parts, part_slots, limit >> 20 });
        return p;
    }

    fn partLen(p: *const ExpertPool, i: usize) u32 {
        return @min(p.part_slots, p.slots - @as(u32, @intCast(i)) * p.part_slots);
    }

    fn weights(p: *const ExpertPool, slot: u32) []u8 {
        return p.w[slot / p.part_slots].ptr[@as(usize, slot % p.part_slots) * W_SLOT_BYTES ..][0..W_SLOT_BYTES];
    }

    /// A MoE descriptor set whose weight and scale arrays point at the cache parts.
    fn makeSet(p: *const ExpertPool, vk: *anyopaque, pipe: u32, ids: []const i32) !i32 {
        const set = c.tf_vk_l0_make_set(vk, pipe, ids.ptr, @intCast(ids.len));
        if (set < 0) return error.VkSetFailed;
        var w_ids: [CACHE_PARTS]i32 = undefined;
        var s_ids: [CACHE_PARTS]i32 = undefined;
        var s_off: [CACHE_PARTS]u64 = undefined;
        var s_rng: [CACHE_PARTS]u64 = undefined;
        for (0..p.n_parts) |i| {
            w_ids[i] = p.w[i].id;
            s_ids[i] = p.s.id;
            s_off[i] = @as(u64, i) * p.part_slots * S_SLOT_BYTES;
            s_rng[i] = @as(u64, p.partLen(i)) * S_SLOT_BYTES;
        }
        if (c.tf_vk_l0_set_array(vk, pipe, set, 1, &w_ids, null, null, p.n_parts) != 0) return error.VkSetFailed;
        if (c.tf_vk_l0_set_array(vk, pipe, set, 2, &s_ids, &s_off, &s_rng, p.n_parts) != 0) return error.VkSetFailed;
        return set;
    }
};

fn loadF32Buf(a: std.mem.Allocator, vk: *anyopaque, ck: *const Ckpt, name: []const u8, expect: usize) !VkBuf {
    const info = try ck.get(name);
    const raw = try a.alloc(u8, @intCast(info.nbytes));
    defer a.free(raw);
    try ck.read(info, 0, raw);
    const buf = try VkBuf.alloc(vk, expect * 4);
    const dst = buf.f32s();
    if (info.dtype_f32) {
        for (0..expect) |i| dst[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    } else {
        for (0..expect) |i| dst[i] = bf(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
    }
    return buf;
}

// ---------------------------------------------------------------- NVFP4 LRU Expert Cache

const ExpertLoc = struct {
    gw: TensorInfo,
    gs: TensorInfo,
    gs2: TensorInfo,
    uw: TensorInfo,
    us: TensorInfo,
    us2: TensorInfo,
    dw: TensorInfo,
    ds: TensorInfo,
    ds2: TensorInfo,
};

const W_PROJ_BYTES: usize = 512 * 1024; // 524,288 B per projection (512x2048/2 or 2048x512/2)
const S_PROJ_BYTES: usize = 64 * 1024; // 65,536 B per projection
const W_SLOT_BYTES: usize = 3 * W_PROJ_BYTES; // 1.5 MiB
const S_SLOT_BYTES: usize = 3 * S_PROJ_BYTES; // 192 KiB

const SlotOwner = struct { layer: u16 = 0xffff, eid: u16 = 0xffff, tick: u64 = 0 };

const Layer = struct {
    is_moe: bool,
    n1: VkBuf,
    n2: VkBuf,
    set_n1: i32,
    set_n2: i32,
    qkv: DenseMat,
    o_proj: DenseMat,
    k_cache: VkBuf,
    v_cache: VkBuf,
    set_prep: i32,
    set_prep_mb: i32,
    set_attn: i32,
    set_attn_mb: i32,
    // Layer 0 dense MLP OR MoE shared expert
    mlp_gu: DenseMat,
    mlp_dn: DenseMat,
    // MoE only
    router_w: VkBuf = undefined,
    router_bias: VkBuf = undefined,
    set_router: i32 = -1,
    set_topk: i32 = -1,
    set_topk_mb: i32 = -1,
    slot_map: VkBuf = undefined, // [160] u32
    set_moe_gu: i32 = -1,
    set_moe_gu_mb: i32 = -1,
    set_moe_dn: i32 = -1,
    set_moe_dn_mb: i32 = -1,
    experts: []ExpertLoc = &.{},
};

pub const MiniCpm5Vk = struct {
    a: std.mem.Allocator,
    model_dir: []u8,
    vk: *anyopaque,
    ck: *Ckpt,
    cfg: Config,
    max_ctx: u32,
    num_layers_run: u32,
    embed: TensorInfo,
    layers: []Layer,
    inv_freq: VkBuf,
    final_norm: VkBuf,
    set_final_norm: i32,
    lm_head: DenseMat,
    /// The 8-bit head in chunks; empty for a BF16 head, which is bound whole.
    lm_sets: LmChunks,

    // Scratch buffers
    r_buf: VkBuf,
    x_buf: VkBuf,
    qkv_buf: VkBuf,
    q_buf: VkBuf,
    o_buf: VkBuf,
    gu_buf: VkBuf,
    a_buf: VkBuf,
    rlog_buf: VkBuf,
    picks_buf: VkBuf,
    wts_buf: VkBuf,
    moe_a_buf: VkBuf, // [16 * 512] bf16
    moe_y_buf: VkBuf, // [16 * 2048] bf16
    sh_out_buf: VkBuf, // [2048] bf16 (shared expert out, then combined out)
    logits_buf: VkBuf,
    set_resid_x: i32,
    set_resid_sh: i32,
    set_swiglu: i32,
    set_combine: i32,
    set_combine_mb: i32,
    row_tmp: []u8,

    // NVFP4 expert pool
    pool_slots: u32,
    half_slots: u32,
    pool: ExpertPool,
    s_pool: VkBuf,
    gs_g: VkBuf,
    gs_u: VkBuf,
    gs_d: VkBuf,
    owners: []SlotOwner,
    lru_tick: u64 = 1,
    cache_hits: u64 = 0,
    cache_misses: u64 = 0,
    io_ns: u64 = 0,
    gpu_ns: u64 = 0,
    io_pool: *dio.DirectIoPool,
    pos: u32 = 0,
    stepped: []u32,

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, max_ctx: u32, layers_override: ?u32, stopped: ?*std.atomic.Value(bool)) !*MiniCpm5Vk {
        if (stopped) |st| if (st.load(.acquire)) return error.Stopped;
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(4 << 20));
        defer a.free(cfg_bytes);
        const cfg = try Config.parse(a, cfg_bytes);
        const n_run = @min(cfg.layers, layers_override orelse cfg.layers);
        const dense_bf16 = if (std.c.getenv("TF_VK_MINICPM5_DENSE_BF16")) |v| std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1' else false;
        const cache_mb_req: usize = if (std.c.getenv("TF_VK_EXPERT_CACHE_MB")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0 else 0;
        const cache_mb = try checkMemory(cfg, dense_bf16, max_ctx, cache_mb_req);

        const model_dir = try a.dupe(u8, dir);
        errdefer a.free(model_dir);
        const stepped = try a.alloc(u32, max_ctx);
        errdefer a.free(stepped);
        const row_tmp = try a.alloc(u8, @as(usize, cfg.hidden) * 2);
        errdefer a.free(row_tmp);

        const pipes = [_]c.TfVkSpv{
            spv(&spv_q8, 5, @sizeOf(PcQ8)),
            spv(&spv_bf16, 3, @sizeOf(PcBf16)),
            spv(&spv_norm, 3, @sizeOf(PcNorm)),
            spv(&spv_resid, 3, @sizeOf(PcResid)),
            spv(&spv_swiglu, 2, @sizeOf(PcSwiglu)),
            spv(&spv_prep, 5, @sizeOf(PcPrep)),
            spv(&spv_attn, 5, @sizeOf(PcAttn)),
            spv(&spv_router, 3, @sizeOf(PcRouter)),
            spv(&spv_topk, 4, @sizeOf(PcTopk)),
            spvMoe(&spv_moe_gu, 8, @sizeOf(PcMoeGu)),
            spvMoe(&spv_moe_dn, 7, @sizeOf(PcMoeDn)),
            spv(&spv_combine, 3, @sizeOf(PcCombine)),
            spv(&spv_q8_mb, 5, @sizeOf(PcQ8Mb)),
            spv(&spv_bf16_mb, 3, @sizeOf(PcBf16Mb)),
            spv(&spv_prep_mb, 5, @sizeOf(PcPrepMb)),
            spv(&spv_attn_mb, 5, @sizeOf(PcAttnMb)),
            spv(&spv_topk_mb, 4, @sizeOf(PcTopkMb)),
            spvMoe(&spv_moe_gu_mb, 8, @sizeOf(PcMoeGuMb)),
            spvMoe(&spv_moe_dn_mb, 7, @sizeOf(PcMoeDnMb)),
            spv(&spv_combine_mb, 3, @sizeOf(PcCombineMb)),
        };
        const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
        errdefer c.tf_vk_l0_close(vk);

        const ck = try Ckpt.open(a, io, dir);
        errdefer ck.close(a);
        const embed = try ck.get("model.embed_tokens.weight");

        const H = cfg.hidden;
        const qkv_rows = cfg.qkvRows();
        const r_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * H * 4);
        const x_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * H * 2);
        const qkv_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * qkv_rows * 2);
        const q_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * cfg.nq * cfg.hd * 2);
        const o_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * cfg.nq * cfg.hd * 2);
        const gu_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * 2 * cfg.inter * 2);
        const a_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * cfg.inter * 2);
        const rlog_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * cfg.experts * 4);
        const picks_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * (cfg.topk + 1) * 4);
        const wts_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * (cfg.topk + 1) * 4);
        const moe_a_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * cfg.topk * cfg.moe_inter * 2);
        const moe_y_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * cfg.topk * H * 2);
        const sh_out_buf = try VkBuf.alloc(vk, @as(usize, CHUNK) * H * 2);
        const logits_buf = try VkBuf.alloc(vk, cfg.vocab * 2);

        const inv_freq = try VkBuf.alloc(vk, (cfg.hd / 2) * 4);
        const inv_sl = inv_freq.f32s();
        for (0..cfg.hd / 2) |i| {
            const ex = 2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(cfg.hd));
            inv_sl[i] = @floatCast(1.0 / std.math.pow(f64, cfg.rope_theta, ex));
        }

        // Expert pool sizing
        const moe_layers: usize = if (n_run > cfg.first_k_dense) n_run - cfg.first_k_dense else 0;
        const max_experts: usize = moe_layers * cfg.experts;
        const slot_bytes_tot = W_SLOT_BYTES + S_SLOT_BYTES + 12;
        const want_slots = @max(@as(usize, cfg.topk * 2), @min(max_experts, (cache_mb << 20) / slot_bytes_tot));
        const pool = try ExpertPool.alloc(vk, @intCast(@max(want_slots, 32)));
        const pool_slots = pool.slots;
        const half_slots = pool.part_slots;
        const s_pool = pool.s;
        const gs_g = try VkBuf.alloc(vk, @as(usize, pool_slots) * 4);
        const gs_u = try VkBuf.alloc(vk, @as(usize, pool_slots) * 4);
        const gs_d = try VkBuf.alloc(vk, @as(usize, pool_slots) * 4);
        const owners = try a.alloc(SlotOwner, pool_slots);
        errdefer a.free(owners);
        @memset(owners, .{});

        const layers = try a.alloc(Layer, n_run);
        var built_layers: usize = 0;
        errdefer {
            for (layers[0..built_layers]) |l| if (l.experts.len > 0) a.free(l.experts);
            a.free(layers);
        }
        var nb: [128]u8 = undefined;
        for (0..n_run) |li| {
            if (stopped) |st| if (st.load(.acquire)) return error.Stopped;
            const is_moe = li >= cfg.first_k_dense;
            const n1 = try loadF32Buf(a, vk, ck, try std.fmt.bufPrint(&nb, "model.layers.{d}.input_layernorm.weight", .{li}), H);
            const n2 = try loadF32Buf(a, vk, ck, try std.fmt.bufPrint(&nb, "model.layers.{d}.post_attention_layernorm.weight", .{li}), H);
            const set_n1 = c.tf_vk_l0_make_set(vk, P_NORM, &[_]i32{ r_buf.id, n1.id, x_buf.id }, 3);
            const set_n2 = c.tf_vk_l0_make_set(vk, P_NORM, &[_]i32{ r_buf.id, n2.id, x_buf.id }, 3);

            var qkv = try DenseMat.alloc(vk, qkv_rows, H, dense_bf16);
            try qkv.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_proj.weight", .{li})), 0, cfg.nq * 2 * cfg.hd);
            try qkv.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.k_proj.weight", .{li})), cfg.nq * 2 * cfg.hd, cfg.nkv * cfg.hd);
            try qkv.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.v_proj.weight", .{li})), cfg.nq * 2 * cfg.hd + cfg.nkv * cfg.hd, cfg.nkv * cfg.hd);
            try qkv.bind(vk, x_buf.id, qkv_buf.id);

            var o_proj = try DenseMat.alloc(vk, H, cfg.nq * cfg.hd, dense_bf16);
            try o_proj.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.o_proj.weight", .{li})), 0, H);
            try o_proj.bind(vk, o_buf.id, x_buf.id);

            const kv_bytes: usize = @as(usize, max_ctx) * cfg.nkv * cfg.hd * 2;
            const k_cache = try VkBuf.alloc(vk, kv_bytes);
            const v_cache = try VkBuf.alloc(vk, kv_bytes);
            const set_prep = c.tf_vk_l0_make_set(vk, P_PREP, &[_]i32{ qkv_buf.id, inv_freq.id, q_buf.id, k_cache.id, v_cache.id }, 5);
            const set_prep_mb = c.tf_vk_l0_make_set(vk, P_PREP_MB, &[_]i32{ qkv_buf.id, inv_freq.id, q_buf.id, k_cache.id, v_cache.id }, 5);
            const set_attn = c.tf_vk_l0_make_set(vk, P_ATTN, &[_]i32{ q_buf.id, qkv_buf.id, k_cache.id, v_cache.id, o_buf.id }, 5);
            const set_attn_mb = c.tf_vk_l0_make_set(vk, P_ATTN_MB, &[_]i32{ q_buf.id, qkv_buf.id, k_cache.id, v_cache.id, o_buf.id }, 5);

            var lay = Layer{
                .is_moe = is_moe,
                .n1 = n1,
                .n2 = n2,
                .set_n1 = set_n1,
                .set_n2 = set_n2,
                .qkv = qkv,
                .o_proj = o_proj,
                .k_cache = k_cache,
                .v_cache = v_cache,
                .set_prep = set_prep,
                .set_prep_mb = set_prep_mb,
                .set_attn = set_attn,
                .set_attn_mb = set_attn_mb,
                .mlp_gu = undefined,
                .mlp_dn = undefined,
            };

            if (!is_moe) {
                lay.mlp_gu = try DenseMat.alloc(vk, 2 * cfg.inter, H, dense_bf16);
                try lay.mlp_gu.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate_proj.weight", .{li})), 0, cfg.inter);
                try lay.mlp_gu.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.up_proj.weight", .{li})), cfg.inter, cfg.inter);
                try lay.mlp_gu.bind(vk, x_buf.id, gu_buf.id);
                lay.mlp_dn = try DenseMat.alloc(vk, H, cfg.inter, dense_bf16);
                try lay.mlp_dn.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.down_proj.weight", .{li})), 0, H);
                try lay.mlp_dn.bind(vk, a_buf.id, x_buf.id);
            } else {
                lay.mlp_gu = try DenseMat.alloc(vk, 2 * cfg.moe_inter, H, dense_bf16);
                try lay.mlp_gu.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.shared_experts.gate_proj.weight", .{li})), 0, cfg.moe_inter);
                try lay.mlp_gu.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.shared_experts.up_proj.weight", .{li})), cfg.moe_inter, cfg.moe_inter);
                try lay.mlp_gu.bind(vk, x_buf.id, gu_buf.id);
                lay.mlp_dn = try DenseMat.alloc(vk, H, cfg.moe_inter, dense_bf16);
                try lay.mlp_dn.loadRows(a, ck, try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.shared_experts.down_proj.weight", .{li})), 0, H);
                try lay.mlp_dn.bind(vk, a_buf.id, sh_out_buf.id);

                lay.router_w = try loadF32Buf(a, vk, ck, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate.weight", .{li}), @as(usize, cfg.experts) * H);
                lay.router_bias = try loadF32Buf(a, vk, ck, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate.e_score_correction_bias", .{li}), cfg.experts);
                lay.set_router = c.tf_vk_l0_make_set(vk, P_ROUTER, &[_]i32{ x_buf.id, lay.router_w.id, rlog_buf.id }, 3);
                lay.set_topk = c.tf_vk_l0_make_set(vk, P_TOPK, &[_]i32{ rlog_buf.id, lay.router_bias.id, picks_buf.id, wts_buf.id }, 4);
                lay.set_topk_mb = c.tf_vk_l0_make_set(vk, P_TOPK_MB, &[_]i32{ rlog_buf.id, lay.router_bias.id, picks_buf.id, wts_buf.id }, 4);

                lay.slot_map = try VkBuf.alloc(vk, cfg.experts * 4);
                @memset(lay.slot_map.u32s(), 0xffffffff);
                lay.set_moe_gu = try pool.makeSet(vk, P_MOE_GU, &[_]i32{ x_buf.id, pool.w[0].id, s_pool.id, gs_g.id, gs_u.id, picks_buf.id, lay.slot_map.id, moe_a_buf.id });
                lay.set_moe_gu_mb = try pool.makeSet(vk, P_MOE_GU_MB, &[_]i32{ x_buf.id, pool.w[0].id, s_pool.id, gs_g.id, gs_u.id, picks_buf.id, lay.slot_map.id, moe_a_buf.id });
                lay.set_moe_dn = try pool.makeSet(vk, P_MOE_DN, &[_]i32{ moe_a_buf.id, pool.w[0].id, s_pool.id, gs_d.id, picks_buf.id, lay.slot_map.id, moe_y_buf.id });
                lay.set_moe_dn_mb = try pool.makeSet(vk, P_MOE_DN_MB, &[_]i32{ moe_a_buf.id, pool.w[0].id, s_pool.id, gs_d.id, picks_buf.id, lay.slot_map.id, moe_y_buf.id });

                lay.experts = try a.alloc(ExpertLoc, cfg.experts);
                for (0..cfg.experts) |ei| {
                    lay.experts[ei] = .{
                        .gw = try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ li, ei })),
                        .gs = try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight_scale", .{ li, ei })),
                        .gs2 = try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight_scale_2", .{ li, ei })),
                        .uw = try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight", .{ li, ei })),
                        .us = try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight_scale", .{ li, ei })),
                        .us2 = try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight_scale_2", .{ li, ei })),
                        .dw = try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight", .{ li, ei })),
                        .ds = try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight_scale", .{ li, ei })),
                        .ds2 = try ck.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight_scale_2", .{ li, ei })),
                    };
                }
            }
            layers[li] = lay;
            built_layers += 1;
        }
        if (stopped) |st| if (st.load(.acquire)) return error.Stopped;

        const final_norm = try loadF32Buf(a, vk, ck, "model.norm.weight", H);
        const set_final_norm = c.tf_vk_l0_make_set(vk, P_NORM, &[_]i32{ r_buf.id, final_norm.id, x_buf.id }, 3);
        var lm_head = try DenseMat.alloc(vk, cfg.vocab, H, dense_bf16);
        try lm_head.loadRows(a, ck, try ck.get("lm_head.weight"), 0, cfg.vocab);
        var lm_sets: LmChunks = .{};
        if (dense_bf16) try lm_head.bind(vk, x_buf.id, logits_buf.id) else lm_sets = try LmChunks.make(vk, x_buf.id, lm_head, logits_buf.id);

        const set_resid_x = c.tf_vk_l0_make_set(vk, P_RESID, &[_]i32{ x_buf.id, final_norm.id, r_buf.id }, 3);
        const set_resid_sh = c.tf_vk_l0_make_set(vk, P_RESID, &[_]i32{ sh_out_buf.id, final_norm.id, r_buf.id }, 3);
        const set_swiglu = c.tf_vk_l0_make_set(vk, P_SWIGLU, &[_]i32{ gu_buf.id, a_buf.id }, 2);
        const set_combine = c.tf_vk_l0_make_set(vk, P_COMBINE, &[_]i32{ moe_y_buf.id, wts_buf.id, sh_out_buf.id }, 3);
        const set_combine_mb = c.tf_vk_l0_make_set(vk, P_COMBINE_MB, &[_]i32{ moe_y_buf.id, wts_buf.id, sh_out_buf.id }, 3);

        const io_pool = try dio.DirectIoPool.init(a);
        errdefer io_pool.deinit();

        const self = try a.create(MiniCpm5Vk);
        self.* = .{
            .a = a,
            .model_dir = model_dir,
            .vk = vk,
            .ck = ck,
            .io_pool = io_pool,
            .cfg = cfg,
            .max_ctx = max_ctx,
            .num_layers_run = n_run,
            .embed = embed,
            .layers = layers,
            .inv_freq = inv_freq,
            .final_norm = final_norm,
            .set_final_norm = set_final_norm,
            .lm_head = lm_head,
            .lm_sets = lm_sets,
            .r_buf = r_buf,
            .x_buf = x_buf,
            .qkv_buf = qkv_buf,
            .q_buf = q_buf,
            .o_buf = o_buf,
            .gu_buf = gu_buf,
            .a_buf = a_buf,
            .rlog_buf = rlog_buf,
            .picks_buf = picks_buf,
            .wts_buf = wts_buf,
            .moe_a_buf = moe_a_buf,
            .moe_y_buf = moe_y_buf,
            .sh_out_buf = sh_out_buf,
            .logits_buf = logits_buf,
            .set_resid_x = set_resid_x,
            .set_resid_sh = set_resid_sh,
            .set_swiglu = set_swiglu,
            .set_combine = set_combine,
            .set_combine_mb = set_combine_mb,
            .row_tmp = row_tmp,
            .pool_slots = pool_slots,
            .half_slots = half_slots,
            .pool = pool,
            .s_pool = s_pool,
            .gs_g = gs_g,
            .gs_u = gs_u,
            .gs_d = gs_d,
            .owners = owners,
            .stepped = stepped,
        };
        std.debug.print("VK_MINICPM5 opened layers={d}/{d} dense={s} pool_slots={d} ({d:.0} MiB) ctx={d}\n", .{
            n_run,                                                                                cfg.layers, if (dense_bf16) "bf16" else "q8", pool_slots,
            @as(f64, @floatFromInt(@as(usize, pool_slots) * slot_bytes_tot)) / (1024.0 * 1024.0), max_ctx,
        });
        return self;
    }

    pub fn deinit(self: *MiniCpm5Vk) void {
        for (self.layers) |l| if (l.experts.len > 0) self.a.free(l.experts);
        self.a.free(self.layers);
        self.a.free(self.owners);
        self.a.free(self.row_tmp);
        self.a.free(self.stepped);
        self.a.free(self.model_dir);
        self.io_pool.deinit();
        self.ck.close(self.a);
        c.tf_vk_l0_close(self.vk);
        self.a.destroy(self);
    }

    pub fn reset(self: *MiniCpm5Vk) void {
        self.pos = 0;
    }

    fn submitWait(self: *MiniCpm5Vk) !void {
        const t0 = nowNs();
        if (c.tf_vk_l0_submit_wait(self.vk) != 0) return error.VkSubmitFailed;
        self.gpu_ns += nowNs() - t0;
    }

    fn ensureExperts(self: *MiniCpm5Vk, li: usize, picks: []const u32) !void {
        const t_io0 = nowNs();
        defer self.io_ns += nowNs() - t_io0;
        const lay = &self.layers[li];
        const smap = lay.slot_map.u32s();
        var tasks_buf: [160 * 6]dio.SpanTask = undefined;
        var n_tasks: usize = 0;

        for (picks) |eid| {
            const cur = smap[eid];
            if (cur != 0xffffffff) {
                self.owners[cur].tick = self.lru_tick;
                self.lru_tick += 1;
                self.cache_hits += 1;
                continue;
            }
            self.cache_misses += 1;
            var best: u32 = 0;
            var best_tick: u64 = std.math.maxInt(u64);
            for (self.owners, 0..) |own, si| {
                if (own.layer == li) {
                    var pinned = false;
                    for (picks) |p| if (p == own.eid) {
                        pinned = true;
                        break;
                    };
                    if (pinned) continue;
                }
                if (own.tick < best_tick) {
                    best_tick = own.tick;
                    best = @intCast(si);
                    if (best_tick == 0) break;
                }
            }
            const prev = self.owners[best];
            if (prev.layer != 0xffff) {
                self.layers[prev.layer].slot_map.u32s()[prev.eid] = 0xffffffff;
            }
            const loc = lay.experts[eid];
            const w_dst = self.pool.weights(best);
            const s_dst = self.s_pool.ptr[@as(usize, best) * S_SLOT_BYTES ..][0..S_SLOT_BYTES];

            // Collect 6 NVFP4 weight/scale reads and coalesce adjacent spans (gate+up weights & scales merge!)
            var items = [6]dio.ReadItem{
                .{ .fd_direct = self.ck.direct_fds[loc.gw.file], .fd_cached = self.ck.fds[loc.gw.file], .file_off = loc.gw.off, .dst = w_dst[0..W_PROJ_BYTES] },
                .{ .fd_direct = self.ck.direct_fds[loc.uw.file], .fd_cached = self.ck.fds[loc.uw.file], .file_off = loc.uw.off, .dst = w_dst[W_PROJ_BYTES .. 2 * W_PROJ_BYTES] },
                .{ .fd_direct = self.ck.direct_fds[loc.dw.file], .fd_cached = self.ck.fds[loc.dw.file], .file_off = loc.dw.off, .dst = w_dst[2 * W_PROJ_BYTES .. 3 * W_PROJ_BYTES] },
                .{ .fd_direct = self.ck.direct_fds[loc.gs.file], .fd_cached = self.ck.fds[loc.gs.file], .file_off = loc.gs.off, .dst = s_dst[0..S_PROJ_BYTES] },
                .{ .fd_direct = self.ck.direct_fds[loc.us.file], .fd_cached = self.ck.fds[loc.us.file], .file_off = loc.us.off, .dst = s_dst[S_PROJ_BYTES .. 2 * S_PROJ_BYTES] },
                .{ .fd_direct = self.ck.direct_fds[loc.ds.file], .fd_cached = self.ck.fds[loc.ds.file], .file_off = loc.ds.off, .dst = s_dst[2 * S_PROJ_BYTES .. 3 * S_PROJ_BYTES] },
            };
            n_tasks += dio.coalesceItems(&items, tasks_buf[n_tasks..]);

            // 4-byte global scales stay tiny (51 KiB total, hot in page cache)
            var f4: [4]u8 = undefined;
            try self.ck.read(loc.gs2, 0, &f4);
            self.gs_g.f32s()[best] = @bitCast(std.mem.readInt(u32, &f4, .little));
            try self.ck.read(loc.us2, 0, &f4);
            self.gs_u.f32s()[best] = @bitCast(std.mem.readInt(u32, &f4, .little));
            try self.ck.read(loc.ds2, 0, &f4);
            self.gs_d.f32s()[best] = @bitCast(std.mem.readInt(u32, &f4, .little));

            self.owners[best] = .{ .layer = @intCast(li), .eid = @intCast(eid), .tick = self.lru_tick };
            self.lru_tick += 1;
            smap[eid] = best;
        }

        if (n_tasks > 0) {
            try self.io_pool.run(tasks_buf[0..n_tasks]);
        }
    }

    pub fn step(self: *MiniCpm5Vk, tok: u32, want_logits: bool) ![]const u16 {
        if (self.pos >= self.max_ctx) return error.ContextFull;
        const H = self.cfg.hidden;
        try self.ck.read(self.embed, @as(u64, tok) * H * 2, self.row_tmp);
        const r_dst = self.r_buf.f32s();
        for (0..H) |i| r_dst[i] = bf(std.mem.readInt(u16, self.row_tmp[i * 2 ..][0..2], .little));

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.hd)));
        const pc_norm = PcNorm{ .n = H, .eps = self.cfg.eps };
        const pc_res = PcResid{ .n = H, .eps = self.cfg.eps, .mode = 0 };
        const pc_prep = PcPrep{ .nq = self.cfg.nq, .nkv = self.cfg.nkv, .hd = self.cfg.hd, .pos = self.pos };
        const pc_attn = PcAttn{ .nq = self.cfg.nq, .nkv = self.cfg.nkv, .hd = self.cfg.hd, .ntok = self.pos + 1, .scale = attn_scale };
        const pc_router = PcRouter{ .experts = self.cfg.experts, .hidden = H };
        const pc_topk = PcTopk{ .experts = self.cfg.experts, .topk = self.cfg.topk, .routed_scaling = self.cfg.routed_scaling, .eps = 1e-20, .round_bf16 = 0 };
        const pc_moe_gu = PcMoeGu{
            .slots = self.cfg.topk,
            .n = self.cfg.moe_inter,
            .k = H,
            .w_stride_bytes = W_SLOT_BYTES,
            .s_stride_bytes = S_SLOT_BYTES,
            .up_w_off = W_PROJ_BYTES,
            .up_s_off = S_PROJ_BYTES,
            .half_slots = self.half_slots,
        };
        const pc_moe_dn = PcMoeDn{
            .slots = self.cfg.topk,
            .n = H,
            .k = self.cfg.moe_inter,
            .repeat = 1,
            .w_stride_bytes = W_SLOT_BYTES,
            .s_stride_bytes = S_SLOT_BYTES,
            .w_proj_off = 2 * W_PROJ_BYTES,
            .s_proj_off = 2 * S_PROJ_BYTES,
            .half_slots = self.half_slots,
        };
        const pc_comb = PcCombine{ .hidden = H, .topk = self.cfg.topk };

        if (c.tf_vk_l0_begin(self.vk) != 0) return error.VkBeginFailed;
        for (self.layers, 0..) |*lay, li| {
            // Attention
            c.tf_vk_l0_dispatch(self.vk, P_NORM, lay.set_n1, &pc_norm, @sizeOf(PcNorm), 1, 1, 1);
            lay.qkv.dispatch(self.vk);
            c.tf_vk_l0_dispatch(self.vk, P_PREP, lay.set_prep, &pc_prep, @sizeOf(PcPrep), self.cfg.nq + self.cfg.nkv, 1, 1);
            c.tf_vk_l0_dispatch(self.vk, P_ATTN, lay.set_attn, &pc_attn, @sizeOf(PcAttn), self.cfg.nq, 1, 1);
            lay.o_proj.dispatch(self.vk);
            c.tf_vk_l0_dispatch(self.vk, P_RESID, self.set_resid_x, &pc_res, @sizeOf(PcResid), 1, 1, 1);

            // Pre-FFN norm
            c.tf_vk_l0_dispatch(self.vk, P_NORM, lay.set_n2, &pc_norm, @sizeOf(PcNorm), 1, 1, 1);

            if (!lay.is_moe) {
                lay.mlp_gu.dispatch(self.vk);
                const pc_sw = PcSwiglu{ .inter = self.cfg.inter };
                c.tf_vk_l0_dispatch(self.vk, P_SWIGLU, self.set_swiglu, &pc_sw, @sizeOf(PcSwiglu), (self.cfg.inter + 255) / 256, 1, 1);
                lay.mlp_dn.dispatch(self.vk);
                c.tf_vk_l0_dispatch(self.vk, P_RESID, self.set_resid_x, &pc_res, @sizeOf(PcResid), 1, 1, 1);
            } else {
                // Shared expert + router in the same command buffer (no extra vkQueueSubmit!)
                lay.mlp_gu.dispatch(self.vk);
                const pc_sw = PcSwiglu{ .inter = self.cfg.moe_inter };
                c.tf_vk_l0_dispatch(self.vk, P_SWIGLU, self.set_swiglu, &pc_sw, @sizeOf(PcSwiglu), (self.cfg.moe_inter + 255) / 256, 1, 1);
                lay.mlp_dn.dispatch(self.vk);
                c.tf_vk_l0_dispatch(self.vk, P_ROUTER, lay.set_router, &pc_router, @sizeOf(PcRouter), self.cfg.experts, 1, 1);
                c.tf_vk_l0_dispatch(self.vk, P_TOPK, lay.set_topk, &pc_topk, @sizeOf(PcTopk), 1, 1, 1);
                try self.submitWait();

                // Ensure all 16 picked experts are resident in the NVFP4 pool
                const picks = self.picks_buf.u32s()[0..self.cfg.topk];
                try self.ensureExperts(li, picks);

                // Routed experts + combine with shared expert + residual add
                if (c.tf_vk_l0_begin(self.vk) != 0) return error.VkBeginFailed;
                c.tf_vk_l0_dispatch(self.vk, P_MOE_GU, lay.set_moe_gu, &pc_moe_gu, @sizeOf(PcMoeGu), (self.cfg.moe_inter + 1) / 2, self.cfg.topk, 1);
                c.tf_vk_l0_dispatch(self.vk, P_MOE_DN, lay.set_moe_dn, &pc_moe_dn, @sizeOf(PcMoeDn), (H + 3) / 4, self.cfg.topk, 1);
                c.tf_vk_l0_dispatch(self.vk, P_COMBINE, self.set_combine, &pc_comb, @sizeOf(PcCombine), (H + 127) / 128, 1, 1);
                c.tf_vk_l0_dispatch(self.vk, P_RESID, self.set_resid_sh, &pc_res, @sizeOf(PcResid), 1, 1, 1);
            }
        }
        if (want_logits) {
            c.tf_vk_l0_dispatch(self.vk, P_NORM, self.set_final_norm, &pc_norm, @sizeOf(PcNorm), 1, 1, 1);
            if (self.lm_head.bf16) self.lm_head.dispatch(self.vk) else self.lm_sets.dispatch(self.vk, H);
        }
        try self.submitWait();
        self.stepped[self.pos] = tok;
        self.pos += 1;
        return self.logits_buf.u16s()[0..self.cfg.vocab];
    }

    /// Runs 1..CHUNK tokens in a single batched forward pass (bit-exact with calling step() per token).
    pub fn forwardChunk(self: *MiniCpm5Vk, tokens: []const u32, want_logits: bool) ![]const u16 {
        if (tokens.len == 0 or tokens.len > CHUNK) return error.BadChunkSize;
        if (tokens.len == 1) return self.step(tokens[0], want_logits);
        const n_tok: u32 = @intCast(tokens.len);
        if (self.pos + n_tok > self.max_ctx) return error.ContextFull;

        const H = self.cfg.hidden;
        const r_dst = self.r_buf.f32s();
        for (tokens, 0..) |tok, ti| {
            try self.ck.read(self.embed, @as(u64, tok) * H * 2, self.row_tmp);
            const base = ti * H;
            for (0..H) |i| r_dst[base + i] = bf(std.mem.readInt(u16, self.row_tmp[i * 2 ..][0..2], .little));
        }

        const pos0 = self.pos;
        const pw = self.cfg.qkvRows();
        const pick_stride: u32 = self.cfg.topk + 1;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.hd)));
        const pc_norm = PcNorm{ .n = H, .eps = self.cfg.eps, .in_tok = 0 };
        const pc_res = PcResid{ .n = H, .eps = self.cfg.eps, .mode = 0 };
        const pc_prep = PcPrepMb{ .nq = self.cfg.nq, .nkv = self.cfg.nkv, .hd = self.cfg.hd, .pos0 = pos0, .n_tok = n_tok, .pw = pw };
        const pc_attn = PcAttnMb{ .nq = self.cfg.nq, .nkv = self.cfg.nkv, .hd = self.cfg.hd, .pos0 = pos0, .n_tok = n_tok, .pw = pw, .scale = attn_scale };
        const pc_router = PcRouter{ .experts = self.cfg.experts, .hidden = H };
        const pc_topk = PcTopkMb{ .experts = self.cfg.experts, .topk = self.cfg.topk, .log_stride = self.cfg.experts, .pick_stride = pick_stride, .n_tok = n_tok, .routed_scaling = self.cfg.routed_scaling, .eps = 1e-20, .round_bf16 = 0 };
        const total_slots = n_tok * self.cfg.topk;
        const pc_moe_gu = PcMoeGuMb{
            .total_slots = total_slots,
            .topk = self.cfg.topk,
            .pick_stride = pick_stride,
            .n = self.cfg.moe_inter,
            .k = H,
            .w_stride_bytes = W_SLOT_BYTES,
            .s_stride_bytes = S_SLOT_BYTES,
            .up_w_off = W_PROJ_BYTES,
            .up_s_off = S_PROJ_BYTES,
            .half_slots = self.half_slots,
        };
        const pc_moe_dn = PcMoeDnMb{
            .total_slots = total_slots,
            .topk = self.cfg.topk,
            .pick_stride = pick_stride,
            .n = H,
            .k = self.cfg.moe_inter,
            .w_stride_bytes = W_SLOT_BYTES,
            .s_stride_bytes = S_SLOT_BYTES,
            .w_proj_off = 2 * W_PROJ_BYTES,
            .s_proj_off = 2 * S_PROJ_BYTES,
            .half_slots = self.half_slots,
        };
        const pc_comb = PcCombineMb{ .hidden = H, .topk = self.cfg.topk, .pick_stride = pick_stride };

        if (c.tf_vk_l0_begin(self.vk) != 0) return error.VkBeginFailed;
        for (self.layers, 0..) |*lay, li| {
            // Attention
            c.tf_vk_l0_dispatch(self.vk, P_NORM, lay.set_n1, &pc_norm, @sizeOf(PcNorm), n_tok, 1, 1);
            lay.qkv.dispatchMb(self.vk, n_tok, pw);
            c.tf_vk_l0_dispatch(self.vk, P_PREP_MB, lay.set_prep_mb, &pc_prep, @sizeOf(PcPrepMb), self.cfg.nq + self.cfg.nkv, n_tok, 1);
            c.tf_vk_l0_dispatch(self.vk, P_ATTN_MB, lay.set_attn_mb, &pc_attn, @sizeOf(PcAttnMb), self.cfg.nq, (n_tok + 3) / 4, 1);
            lay.o_proj.dispatchMb(self.vk, n_tok, H);
            c.tf_vk_l0_dispatch(self.vk, P_RESID, self.set_resid_x, &pc_res, @sizeOf(PcResid), n_tok, 1, 1);

            // Pre-FFN norm
            c.tf_vk_l0_dispatch(self.vk, P_NORM, lay.set_n2, &pc_norm, @sizeOf(PcNorm), n_tok, 1, 1);

            if (!lay.is_moe) {
                lay.mlp_gu.dispatchMb(self.vk, n_tok, 2 * self.cfg.inter);
                const pc_sw = PcSwiglu{ .inter = self.cfg.inter };
                c.tf_vk_l0_dispatch(self.vk, P_SWIGLU, self.set_swiglu, &pc_sw, @sizeOf(PcSwiglu), (self.cfg.inter + 255) / 256, n_tok, 1);
                lay.mlp_dn.dispatchMb(self.vk, n_tok, H);
                c.tf_vk_l0_dispatch(self.vk, P_RESID, self.set_resid_x, &pc_res, @sizeOf(PcResid), n_tok, 1, 1);
            } else {
                // Shared expert + router for all n_tok tokens
                lay.mlp_gu.dispatchMb(self.vk, n_tok, 2 * self.cfg.moe_inter);
                const pc_sw = PcSwiglu{ .inter = self.cfg.moe_inter };
                c.tf_vk_l0_dispatch(self.vk, P_SWIGLU, self.set_swiglu, &pc_sw, @sizeOf(PcSwiglu), (self.cfg.moe_inter + 255) / 256, n_tok, 1);
                lay.mlp_dn.dispatchMb(self.vk, n_tok, H);
                c.tf_vk_l0_dispatch(self.vk, P_ROUTER, lay.set_router, &pc_router, @sizeOf(PcRouter), self.cfg.experts, n_tok, 1);
                c.tf_vk_l0_dispatch(self.vk, P_TOPK_MB, lay.set_topk_mb, &pc_topk, @sizeOf(PcTopkMb), n_tok, 1, 1);
                try self.submitWait();

                // Deduplicate picked experts across the chunk and ensure all are resident
                var uniq: [160]u32 = undefined;
                var n_uniq: usize = 0;
                var seen: [160]bool = @splat(false);
                const p_all = self.picks_buf.u32s();
                for (0..n_tok) |ti| {
                    const row = p_all[ti * pick_stride ..][0..self.cfg.topk];
                    for (row) |eid| {
                        if (eid < self.cfg.experts and !seen[eid]) {
                            seen[eid] = true;
                            uniq[n_uniq] = eid;
                            n_uniq += 1;
                        }
                    }
                }
                try self.ensureExperts(li, uniq[0..n_uniq]);

                if (c.tf_vk_l0_begin(self.vk) != 0) return error.VkBeginFailed;
                c.tf_vk_l0_dispatch(self.vk, P_MOE_GU_MB, lay.set_moe_gu_mb, &pc_moe_gu, @sizeOf(PcMoeGuMb), (self.cfg.moe_inter + 1) / 2, total_slots, 1);
                c.tf_vk_l0_dispatch(self.vk, P_MOE_DN_MB, lay.set_moe_dn_mb, &pc_moe_dn, @sizeOf(PcMoeDnMb), (H + 3) / 4, total_slots, 1);
                c.tf_vk_l0_dispatch(self.vk, P_COMBINE_MB, self.set_combine_mb, &pc_comb, @sizeOf(PcCombineMb), (H + 127) / 128, n_tok, 1);
                c.tf_vk_l0_dispatch(self.vk, P_RESID, self.set_resid_sh, &pc_res, @sizeOf(PcResid), n_tok, 1, 1);
            }
        }
        if (want_logits) {
            const pc_fn = PcNorm{ .n = H, .eps = self.cfg.eps, .in_tok = n_tok - 1 };
            c.tf_vk_l0_dispatch(self.vk, P_NORM, self.set_final_norm, &pc_fn, @sizeOf(PcNorm), 1, 1, 1);
            if (self.lm_head.bf16) self.lm_head.dispatch(self.vk) else self.lm_sets.dispatch(self.vk, H);
        }
        try self.submitWait();
        for (tokens, 0..) |tok, ti| self.stepped[self.pos + ti] = tok;
        self.pos += n_tok;
        return self.logits_buf.u16s()[0..self.cfg.vocab];
    }

    pub fn argmax(logits: []const u16) u32 {
        var best: usize = 0;
        var bv: f32 = -std.math.inf(f32);
        for (logits, 0..) |h, i| {
            const v = bf(h);
            if (v > bv) {
                bv = v;
                best = i;
            }
        }
        return @intCast(best);
    }
};

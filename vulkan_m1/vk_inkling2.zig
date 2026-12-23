//! Inkling-2-Mini EXL3 (3.1 bpw) engine on Vulkan (Android Adreno & macOS MoltenVK).
//! - 48-visit looped MoE architecture (24 physical layers, core 6..17 looped 3x, 128 experts, top-8).
//! - Ring-trellis embedding (`model.llm.embed.trellis` + `signs`) stays mmapped on CPU (1746 B/tok read, saves 351 MB GPU RAM).
//! - Resident GPU weights (~890 MiB): all 24 layers' EXL3 K=7 attention, EXL3 K=5 unembed, norms, convs, controllers, routers, AttnRes queries.
//! - Routed EXL3 K=3 experts (3072 experts x 2.87 MiB = 8.60 GiB): bounded LRU expert pool split across <=1.5 GiB Vulkan buffers.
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
    pub extern "c" fn tf_vk_l0_begin(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_nb(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_barrier(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
};

const spv_rot_in align(4) = @embedFile("shaders/spv/ink2_exl3_rotate_in_off.spv").*;
const spv_matmul align(4) = @embedFile("shaders/spv/ink2_exl3_matmul_off.spv").*;
const spv_matmul_mb align(4) = @embedFile("shaders/spv/ink2_exl3_matmul_mb.spv").*;
const spv_rot_out align(4) = @embedFile("shaders/spv/ink2_exl3_rotate_out_off.spv").*;
const spv_logits align(4) = @embedFile("shaders/spv/ink2_exl3_rotate_out_logits.spv").*;
const spv_exp_copy align(4) = @embedFile("shaders/spv/ink2_exp_copy.spv").*;
const spv_norm align(4) = @embedFile("shaders/spv/ink2_rms_norm.spv").*;
const spv_ar align(4) = @embedFile("shaders/spv/ink2_attn_res.spv").*;
const spv_bank align(4) = @embedFile("shaders/spv/ink2_bank_reset.spv").*;
const spv_gate align(4) = @embedFile("shaders/spv/ink2_loop_gate.spv").*;
const spv_partial align(4) = @embedFile("shaders/spv/ink2_partial_update.spv").*;
const spv_conv_s align(4) = @embedFile("shaders/spv/ink2_conv_static.spv").*;
const spv_conv_d align(4) = @embedFile("shaders/spv/ink2_conv_dynamic.spv").*;
const spv_prep align(4) = @embedFile("shaders/spv/ink2_attn_prep.spv").*;
const spv_attn align(4) = @embedFile("shaders/spv/ink2_attn.spv").*;
const spv_route align(4) = @embedFile("shaders/spv/ink2_route_top8.spv").*;
const spv_swiglu align(4) = @embedFile("shaders/spv/ink2_swiglu_cap.spv").*;
const spv_combine align(4) = @embedFile("shaders/spv/ink2_moe_combine.spv").*;
const spv_bf16 align(4) = @embedFile("shaders/spv/ink2_bf16_gemv.spv").*;

pub const CHUNK: u32 = 16;

const P_ROT_IN: u32 = 0;
const P_MATMUL: u32 = 1;
const P_ROT_OUT: u32 = 2;
const P_LOGITS: u32 = 3;
const P_NORM: u32 = 4;
const P_AR: u32 = 5;
const P_BANK: u32 = 6;
const P_GATE: u32 = 7;
const P_PARTIAL: u32 = 8;
const P_CONV_S: u32 = 9;
const P_CONV_D: u32 = 10;
const P_PREP: u32 = 11;
const P_ATTN: u32 = 12;
const P_ROUTE: u32 = 13;
const P_SWIGLU: u32 = 14;
const P_COMBINE: u32 = 15;
const P_BF16: u32 = 16;
const P_MATMUL_MB: u32 = 17;
const P_EXP_COPY: u32 = 18;

const PcRotIn = extern struct { k: u32, su_off: u32 = 0, x_off: u32 = 0, rot_off: u32 = 0 };
const PcMatmul = extern struct { k: u32, n: u32, halves: u32, tile_k_words: u32, tile_n_words: u32, base_word: u32 = 0, x_off: u32 = 0, sum_off: u32 = 0 };
const PcMatmulMb = extern struct { k: u32, n: u32, halves: u32, tile_k_words: u32, tile_n_words: u32, base_word: u32 = 0, n_tok: u32 = 1 };
const PcRotOut = extern struct { n: u32, sv_off: u32 = 0, out_off: u32 = 0, sum_off: u32 = 0 };
const PcLogits = extern struct { unpadded_vocab: u32, sv_signs: u32, logit_cap: f32 };
const PcExpCopy = extern struct { mode: u32, p0: u32, p1: u32, p2: u32, p3: u32 };
const PcNorm = extern struct { mode: u32, in_off: u32 = 0, f32_stride: u32 = H, in_tok_off: u32 = 0 };
const PcAr = extern struct { sources: u32, q_base_off: u32, out_stride: u32 = H, in_tok_off: u32 = 0 };
const PcGate = extern struct { h_off: u32, msg_off: u32, out_off: u32, h_stride: u32 = 3 * H, out_stride: u32 = 3 * H };
const PcPartial = extern struct { mode: u32, slot: u32 = 0, save_prelude: u32 = 0 };
const PcConvS = extern struct { ch: u32, hist_off: u32, n_tok: u32 = 1 };
const PcConvD = extern struct { hist_off: u32, n_tok: u32 = 1 };
const PcPrep = extern struct { pos0: u32, ring: u32, is_global: u32, kv_visit_off: u32 };
const PcAttn = extern struct { pos0: u32, ring: u32, window: u32, kv_visit_off: u32 };
const PcSwiglu = extern struct { n: u32 };
const PcBf16 = extern struct { n: u32, k: u32 };

fn spv(bytes: []const u8, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes.ptr)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
}

pub const H: u32 = 2304;
pub const Q_WIDTH: u32 = 3072;
pub const KV_WIDTH: u32 = 1024;
pub const REL_WIDTH: u32 = 384;
pub const HEADS: u32 = 24;
pub const KV_HEADS: u32 = 8;
pub const HEAD_DIM: u32 = 128;
pub const INTER: u32 = 1152;
pub const LAYERS: u32 = 24;
pub const VISITS: u32 = 48;
pub const EXPERTS: u32 = 128;
pub const TOPK: u32 = 8;
pub const TOTAL_EXPERTS: u32 = LAYERS * EXPERTS; // 3072
pub const UNPADDED_VOCAB: u32 = 200058;
pub const PADDED_VOCAB: u32 = 201088;
pub const WINDOW: u32 = 1024;

// Per-expert packed sizes (K=3 -> halves=6 -> 48 i16/tile -> 24 u32/tile):
// gate: [144, 72, 48] i16 = 995328 B = 248832 u32
// up:   [144, 72, 48] i16 = 995328 B = 248832 u32
// down: [72, 144, 48] i16 = 995328 B = 248832 u32
const EXP_PROJ_BYTES: usize = 144 * 72 * 48 * 2; // 995,328 B
const EXP_PROJ_WORDS: u32 = @intCast(EXP_PROJ_BYTES / 4); // 248,832 u32
const EXP_TR_WORDS: u32 = 3 * EXP_PROJ_WORDS; // 746,496 u32
const EXP_TR_BYTES: usize = 3 * EXP_PROJ_BYTES; // 2,985,984 B
// Scales per expert (all F16 = u16):
// [0..2304): gate.suh, [2304..3456): gate.svh, [3456..5760): up.suh,
// [5760..6912): up.svh, [6912..8064): down.suh, [8064..10368): down.svh
const EXP_SC_U16: u32 = 10368;
const EXP_SC_BYTES: usize = EXP_SC_U16 * 2;
const EXP_SLOT_BYTES: usize = EXP_TR_BYTES + EXP_SC_BYTES; // 3,006,720 B (~2.87 MiB)
const SLOTS_PER_POOL: u32 = 512; // 512 * 2.986 MB = 1.424 GiB per Vulkan buffer
const MAX_POOLS: usize = 6; // 6 * 512 = 3072 = all experts!

fn isGlobalLayer(l: u32) bool {
    return l == 5 or l == 11 or l == 17 or l == 23;
}

const VisitInfo = struct {
    layer: u32,
    pass: u32, // 0 outside core, 1..3 in core 6..17
    cache_slot: u32,
    has_messages: bool,
};

fn buildVisits() [VISITS]VisitInfo {
    var out: [VISITS]VisitInfo = undefined;
    var idx: u32 = 0;
    for (0..6) |l| {
        out[idx] = .{ .layer = @intCast(l), .pass = 0, .cache_slot = idx, .has_messages = false };
        idx += 1;
    }
    for (1..4) |pass| {
        for (6..18) |l| {
            out[idx] = .{ .layer = @intCast(l), .pass = @intCast(pass), .cache_slot = idx, .has_messages = pass >= 2 };
            idx += 1;
        }
    }
    for (18..24) |l| {
        out[idx] = .{ .layer = @intCast(l), .pass = 0, .cache_slot = idx, .has_messages = false };
        idx += 1;
    }
    return out;
}

const VISIT_PLAN = buildVisits();

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn exl3Mul1Val(state16: u16) f32 {
    const x: u32 = @as(u32, state16) *% 0x83DCD12D;
    const h: u32 = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const S: f32 = f16ToF32(0x1EEE);
    const B: f32 = f16ToF32(0xC931);
    const f: f16 = @floatCast(@mulAdd(f32, @floatFromInt(h), S, B));
    return @floatCast(f);
}

fn hadamard256(v: *[256]f32) void {
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
}

const TensorLoc = struct {
    shard: u16,
    file_off: u64,
    bytes: usize,
    dtype: enum(u8) { bf16, f16, f32, i16, i32, other },
};

const Safetensors = struct {
    fds: []std.c.fd_t,
    direct_fds: []std.c.fd_t,
    map: std.StringHashMap(TensorLoc),
    a: std.mem.Allocator,

    fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Safetensors {
        const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        defer a.free(idx_path);
        const idx_bytes = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(64 << 20));
        defer a.free(idx_bytes);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, idx_bytes, .{});
        defer parsed.deinit();
        const wmap = parsed.value.object.get("weight_map").?.object;

        var shard_names = std.ArrayList([]const u8).empty;
        defer shard_names.deinit(a);
        var shard_id = std.StringHashMap(u16).init(a);
        defer shard_id.deinit();

        var it = wmap.iterator();
        while (it.next()) |e| {
            const sn = e.value_ptr.*.string;
            if (!shard_id.contains(sn)) {
                try shard_id.put(sn, @intCast(shard_names.items.len));
                try shard_names.append(a, sn);
            }
        }

        const fds = try a.alloc(std.c.fd_t, shard_names.items.len);
        @memset(fds, -1);
        errdefer {
            for (fds) |fd| if (fd >= 0) {
                _ = std.c.close(fd);
            };
            a.free(fds);
        }
        const direct_fds = try a.alloc(std.c.fd_t, shard_names.items.len);
        @memset(direct_fds, -1);
        errdefer {
            for (direct_fds) |fd| if (fd >= 0) {
                _ = std.c.close(fd);
            };
            a.free(direct_fds);
        }
        var map = std.StringHashMap(TensorLoc).init(a);
        errdefer {
            var mit = map.keyIterator();
            while (mit.next()) |kp| a.free(kp.*);
            map.deinit();
        }

        for (shard_names.items, 0..) |sn, si| {
            const p = try std.fs.path.joinZ(a, &.{ dir, sn });
            defer a.free(p);
            const fd = std.c.open(p.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.OpenShardFailed;
            fds[si] = fd;
            direct_fds[si] = dio.openDirect(p.ptr);

            var lb: [8]u8 = undefined;
            if (std.c.pread(fd, &lb, 8, 0) != 8) return error.ReadHeaderLenFailed;
            const hlen: usize = @intCast(std.mem.readInt(u64, &lb, .little));
            const hbuf = try a.alloc(u8, hlen);
            defer a.free(hbuf);
            try preadAll(fd, hbuf, 8);
            var hp = try std.json.parseFromSlice(std.json.Value, a, hbuf, .{});
            defer hp.deinit();
            const data_base: u64 = 8 + @as(u64, @intCast(hlen));
            var hit = hp.value.object.iterator();
            while (hit.next()) |he| {
                const key = he.key_ptr.*;
                if (std.mem.eql(u8, key, "__metadata__")) continue;
                if (!std.mem.startsWith(u8, key, "model.llm.")) continue;
                const obj = he.value_ptr.*.object;
                const offs = obj.get("data_offsets").?.array.items;
                const o0: u64 = @intCast(offs[0].integer);
                const o1: u64 = @intCast(offs[1].integer);
                const dt_s = obj.get("dtype").?.string;
                const dt: @FieldType(TensorLoc, "dtype") = if (std.mem.eql(u8, dt_s, "BF16"))
                    .bf16
                else if (std.mem.eql(u8, dt_s, "F16"))
                    .f16
                else if (std.mem.eql(u8, dt_s, "F32"))
                    .f32
                else if (std.mem.eql(u8, dt_s, "I16"))
                    .i16
                else if (std.mem.eql(u8, dt_s, "I32"))
                    .i32
                else
                    .other;
                const kdup = try a.dupe(u8, key);
                try map.put(kdup, .{
                    .shard = @intCast(si),
                    .file_off = data_base + o0,
                    .bytes = @intCast(o1 - o0),
                    .dtype = dt,
                });
            }
        }
        return .{ .fds = fds, .direct_fds = direct_fds, .map = map, .a = a };
    }

    fn deinit(self: *Safetensors) void {
        var it = self.map.keyIterator();
        while (it.next()) |kp| self.a.free(kp.*);
        self.map.deinit();
        for (self.fds) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        for (self.direct_fds) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        self.a.free(self.direct_fds);
        self.a.free(self.fds);
    }

    fn get(self: *const Safetensors, name: []const u8) !TensorLoc {
        return self.map.get(name) orelse {
            std.debug.print("MISSING TENSOR: {s}\n", .{name});
            return error.MissingTensor;
        };
    }

    fn readInto(self: *const Safetensors, loc: TensorLoc, dst: []u8) !void {
        if (dst.len != loc.bytes) return error.TensorSizeMismatch;
        try preadAll(self.fds[loc.shard], dst, loc.file_off);
    }
};

fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(off + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

const Buf = struct { id: i32, ptr: [*]u8, bytes: usize };

fn allocBuf(vk: *anyopaque, bytes: usize) !Buf {
    var p: ?*anyopaque = null;
    const id = c.tf_vk_l0_alloc(vk, bytes, &p);
    if (id < 0 or p == null) return error.VkAllocFailed;
    return .{ .id = id, .ptr = @ptrCast(p.?), .bytes = bytes };
}

fn makeSet(vk: *anyopaque, pipe: u32, bufs: []const i32) !i32 {
    const id = c.tf_vk_l0_make_set(vk, pipe, bufs.ptr, @intCast(bufs.len));
    if (id < 0) return error.VkMakeSetFailed;
    return id;
}

fn loadBf16OrF16Buf(vk: *anyopaque, st: *const Safetensors, name: []const u8, a: std.mem.Allocator) !Buf {
    const loc = try st.get(name);
    const b = try allocBuf(vk, loc.bytes);
    if (loc.dtype == .bf16) {
        try st.readInto(loc, b.ptr[0..loc.bytes]);
    } else if (loc.dtype == .f16) {
        const tmp = try a.alloc(u8, loc.bytes);
        defer a.free(tmp);
        try st.readInto(loc, tmp);
        const src: [*]const u16 = @ptrCast(@alignCast(tmp.ptr));
        const dst: [*]u16 = @ptrCast(@alignCast(b.ptr));
        for (0..loc.bytes / 2) |i| dst[i] = f32ToBf16(f16ToF32(src[i]));
    } else return error.UnexpectedDType;
    return b;
}

fn loadF32OrF16Buf(vk: *anyopaque, st: *const Safetensors, name: []const u8, a: std.mem.Allocator) !Buf {
    const loc = try st.get(name);
    if (loc.dtype == .f32) {
        const b = try allocBuf(vk, loc.bytes);
        try st.readInto(loc, b.ptr[0..loc.bytes]);
        return b;
    } else if (loc.dtype == .f16) {
        const n = loc.bytes / 2;
        const b = try allocBuf(vk, n * 4);
        const tmp = try a.alloc(u8, loc.bytes);
        defer a.free(tmp);
        try st.readInto(loc, tmp);
        const src: [*]const u16 = @ptrCast(@alignCast(tmp.ptr));
        const dst: [*]f32 = @ptrCast(@alignCast(b.ptr));
        for (0..n) |i| dst[i] = f16ToF32(src[i]);
        return b;
    } else return error.UnexpectedDType;
}

fn loadRawBuf(vk: *anyopaque, st: *const Safetensors, name: []const u8) !Buf {
    const loc = try st.get(name);
    const b = try allocBuf(vk, loc.bytes);
    try st.readInto(loc, b.ptr[0..loc.bytes]);
    return b;
}

const Exl3MatSets = struct {
    k: u32,
    n: u32,
    halves: u32,
    set_rot_in: i32,
    set_rot_in_alt: i32 = -1,
    set_matmul: i32,
    set_matmul_mb: i32,
    set_rot_out: i32,
};

const LayerSets = struct {
    is_global: bool,
    boundary: bool,
    blocks_in: u32,
    attn_queries: u32,
    attn_sources: u32,
    mlp_sources: u32,
    attn_q_off: u32, // f32 element offset in all_attn_queries

    // RMS norms
    set_q_norm_ar: i32,
    set_q_norm_gated: i32,
    set_k_norm_ar: i32,
    set_k_norm_gated: i32,
    set_v_norm_ar: i32,
    set_v_norm_gated: i32,
    set_mlp_norm_ar: i32,
    set_mlp_norm_gated: i32,

    // Attention EXL3 projections
    wq: Exl3MatSets,
    wk: Exl3MatSets,
    wv: Exl3MatSets,
    wr: Exl3MatSets,
    gate: Exl3MatSets,
    wo: Exl3MatSets,
    set_sink: i32,

    // Convs
    set_k_conv_q: i32, // static or dynamic using q_norm
    set_k_conv_k: i32, // dynamic using k_norm (global)
    set_v_conv_q: i32, // static or dynamic using q_norm
    set_v_conv_v: i32, // dynamic using v_norm (global)
    set_attn_conv: i32,
    set_mlp_conv: i32,

    // Attn prep + attn
    set_attn_prep: i32,
    set_attn: i32,

    // Router
    set_route: i32,

    // Controllers (core layers 6..17 only)
    set_ctrl: [4]i32 = @splat(-1),
};

const ExpLoc = struct {
    gate_tr: TensorLoc,
    gate_su: TensorLoc,
    gate_sv: TensorLoc,
    up_tr: TensorLoc,
    up_su: TensorLoc,
    up_sv: TensorLoc,
    dn_tr: TensorLoc,
    dn_su: TensorLoc,
    dn_sv: TensorLoc,
};

pub const LoadCancelFn = *const fn (ctx: ?*anyopaque) callconv(.c) c_int;

pub fn isInkling2Model(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return false;
    defer a.free(bytes);
    return std.mem.indexOf(u8, bytes, "Inkling2LoopForConditionalGeneration") != null or
        std.mem.indexOf(u8, bytes, "\"inkling2_loop\"") != null;
}

pub fn checkMemAvailableMb() ?usize {
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: [2048]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    var it = std.mem.splitScalar(u8, buf[0..@intCast(n)], '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var toks = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
            if (toks.next()) |num| {
                const kb = std.fmt.parseInt(usize, num, 10) catch return null;
                return kb / 1024;
            }
        }
    }
    return null;
}

pub const Engine = struct {
    a: std.mem.Allocator,
    model_dir: []u8,
    vk: *anyopaque,
    st: Safetensors,
    max_context: u32,
    pos: u32 = 0,
    stepped: []u32,

    // CPU-side ring-trellis embedding (saves 351 MB GPU RAM!)
    embed_loc: TensorLoc,
    embed_k_bits: u32,
    embed_gwords: u32,
    embed_signs: [9 * 256]f32,
    embed_norm: [H]f32,
    embed_row_tmp: []u16,

    // Scratch GPU buffers
    b_p: Buf,
    b_prelude: Buf,
    b_partial: Buf,
    b_blocks: Buf,
    b_block_inv: Buf,
    b_messages: Buf,
    b_ar: Buf,
    b_gated: Buf,
    b_q_norm_bf: Buf,
    b_q_norm_f32: Buf,
    b_k_norm_bf: Buf,
    b_k_norm_f32: Buf,
    b_v_norm_bf: Buf,
    b_v_norm_f32: Buf,
    b_mlp_ar: Buf,
    b_mlp_gated: Buf,
    b_mlp_norm_bf: Buf,
    b_mlp_norm_f32: Buf,
    b_rot: Buf, // fp16[max(H, Q_WIDTH)]
    b_sums: Buf, // f32[PADDED_VOCAB]
    b_q_raw: Buf,
    b_k_raw: Buf,
    b_v_raw: Buf,
    b_rel_raw: Buf,
    b_sink: Buf,
    b_gate: Buf,
    b_k_conv: Buf,
    b_v_conv: Buf,
    b_q_prep: Buf,
    b_rel_prep: Buf,
    b_att: Buf,
    b_attn_dense: Buf,
    b_attn_conv: Buf,
    b_exp_x: Buf, // bf16[CHUNK * H] gathered input for batched expert
    b_exp_dn_tmp: Buf, // bf16[CHUNK * H] batched expert down output before scatter
    b_exp_gate: Buf,
    b_exp_up: Buf,
    b_exp_mid: Buf,
    b_exp_outs: Buf, // bf16[CHUNK * 8 * H]
    b_mlp_out: Buf,
    b_mlp_conv: Buf,
    b_route_ids: Buf, // u32[8]
    b_route_w: Buf, // f32[8]
    b_logits: Buf, // f32[UNPADDED_VOCAB]

    // History & KV cache buffers (all 48 visits packed)
    b_k_hist: Buf,
    b_v_hist: Buf,
    b_attn_hist: Buf,
    b_mlp_hist: Buf,
    b_kv_k: Buf,
    b_kv_v: Buf,
    visit_kv_off: [VISITS]u32,
    visit_ring: [VISITS]u32,
    visit_window: [VISITS]u32,

    // Global sets
    set_ar_attn: i32,
    set_ar_mlp: i32,
    set_ar_out: i32,
    set_bank: i32,
    set_part_attn: i32,
    set_part_mlp: i32,
    set_final_norm: i32,
    set_unembed_rot_in: i32,
    set_unembed_matmul: i32,
    set_unembed_logits: i32,
    set_swiglu: i32,
    set_combine: i32,

    layers: [LAYERS]LayerSets,

    // Bounded LRU EXL3 expert pool
    pool_slots: u32,
    n_pools: usize,
    b_pool_tr: [MAX_POOLS]Buf,
    b_pool_sc: Buf,
    set_exp_rot_in_mlp: i32, // mlp_norm_bf -> rot (single token)
    set_exp_rot_in_gathered: i32, // b_exp_x -> rot (batched)
    set_exp_rot_in_mid: i32, // exp_mid -> rot
    set_exp_mm_pool: [MAX_POOLS]i32, // rot @ pool_tr[p] -> sums (single token)
    set_exp_mm_pool_mb: [MAX_POOLS]i32, // rot @ pool_tr[p] -> sums (batched)
    set_exp_rot_out_gate: i32, // sums -> exp_gate
    set_exp_rot_out_up: i32, // sums -> exp_up
    set_exp_rot_out_dn: i32, // sums -> exp_outs (single token)
    set_exp_rot_out_dn_tmp: i32, // sums -> exp_dn_tmp (batched)
    set_exp_gather: i32, // mlp_norm_bf -> exp_x
    set_exp_scatter: i32, // exp_dn_tmp -> exp_outs
    exp_locs: [TOTAL_EXPERTS]ExpLoc,
    exp_to_slot: [TOTAL_EXPERTS]i32, // -1 if not cached
    slot_to_exp: []i32, // -1 if free
    slot_lru: []u64,
    lru_clock: u64 = 0,
    cache_hits: u64 = 0,
    cache_misses: u64 = 0,
    io_ns: u64 = 0,
    gpu_ns: u64 = 0,
    io_pool: *dio.DirectIoPool,

    pub fn init(a: std.mem.Allocator, io: std.Io, model_dir: []const u8, max_context: u32, pool_mb_arg: usize, cancel_fn: ?LoadCancelFn, cancel_ctx: ?*anyopaque) !*Engine {
        // Pre-load memory admission on Linux/Android: resident weights (~890 MiB) + KV (~288 MiB) + min 512 MiB pool = ~1.7 GiB
        if (checkMemAvailableMb()) |avail_mb| {
            if (avail_mb + 1024 < 1800) return error.NotEnoughMemory;
        }
        const self = try a.create(Engine);
        errdefer a.destroy(self);
        self.a = a;
        self.model_dir = try a.dupe(u8, model_dir);
        errdefer a.free(self.model_dir);
        self.max_context = max_context;
        self.pos = 0;
        self.stepped = try a.alloc(u32, max_context);
        errdefer a.free(self.stepped);
        self.lru_clock = 0;
        self.cache_hits = 0;
        self.cache_misses = 0;
        self.io_ns = 0;
        self.gpu_ns = 0;

        self.st = try Safetensors.open(a, io, model_dir);
        errdefer self.st.deinit();
        self.io_pool = try dio.DirectIoPool.init(a);
        errdefer self.io_pool.deinit();

        const pipes = [_]c.TfVkSpv{
            spv(&spv_rot_in, 3, @sizeOf(PcRotIn)),
            spv(&spv_matmul, 3, @sizeOf(PcMatmul)),
            spv(&spv_rot_out, 3, @sizeOf(PcRotOut)),
            spv(&spv_logits, 3, @sizeOf(PcLogits)),
            spv(&spv_norm, 5, @sizeOf(PcNorm)),
            spv(&spv_ar, 5, @sizeOf(PcAr)),
            spv(&spv_bank, 6, 0),
            spv(&spv_gate, 6, @sizeOf(PcGate)),
            spv(&spv_partial, 6, @sizeOf(PcPartial)),
            spv(&spv_conv_s, 4, @sizeOf(PcConvS)),
            spv(&spv_conv_d, 6, @sizeOf(PcConvD)),
            spv(&spv_prep, 10, @sizeOf(PcPrep)),
            spv(&spv_attn, 8, @sizeOf(PcAttn)),
            spv(&spv_route, 5, 0),
            spv(&spv_swiglu, 3, @sizeOf(PcSwiglu)),
            spv(&spv_combine, 3, 0),
            spv(&spv_bf16, 3, @sizeOf(PcBf16)),
            spv(&spv_matmul_mb, 3, @sizeOf(PcMatmulMb)),
            spv(&spv_exp_copy, 2, @sizeOf(PcExpCopy)),
        };
        self.vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
        errdefer c.tf_vk_l0_close(self.vk);

        // Load CPU-side ring-trellis embed metadata
        self.embed_loc = try self.st.get("model.llm.embed.trellis");
        const row_u16s: usize = (self.embed_loc.bytes / 2) / 201024;
        self.embed_gwords = @intCast(row_u16s / 9);
        self.embed_k_bits = (self.embed_gwords - 1) / 16;
        self.embed_row_tmp = try a.alloc(u16, row_u16s);
        errdefer a.free(self.embed_row_tmp);

        {
            const sloc = try self.st.get("model.llm.embed.signs");
            const sraw = try a.alloc(u8, sloc.bytes);
            defer a.free(sraw);
            try self.st.readInto(sloc, sraw);
            const sp: [*]const u16 = @ptrCast(@alignCast(sraw.ptr));
            for (0..9 * 256) |i| self.embed_signs[i] = f16ToF32(sp[i]);
        }
        {
            const nloc = try self.st.get("model.llm.embed_norm.weight");
            const nraw = try a.alloc(u8, nloc.bytes);
            defer a.free(nraw);
            try self.st.readInto(nloc, nraw);
            const np: [*]const u16 = @ptrCast(@alignCast(nraw.ptr));
            for (0..H) |i| self.embed_norm[i] = bf16ToF32(np[i]);
        }

        // Allocate scratch buffers (sized for CHUNK=16 batched prefill)
        self.b_p = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_prelude = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_partial = try allocBuf(self.vk, CHUNK * H * 4);
        self.b_blocks = try allocBuf(self.vk, CHUNK * 4 * H * 2);
        self.b_block_inv = try allocBuf(self.vk, CHUNK * 4 * 4);
        self.b_messages = try allocBuf(self.vk, CHUNK * 48 * H * 4);
        self.b_ar = try allocBuf(self.vk, CHUNK * 3 * H * 4);
        self.b_gated = try allocBuf(self.vk, CHUNK * 3 * H * 4);
        self.b_q_norm_bf = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_q_norm_f32 = try allocBuf(self.vk, CHUNK * H * 4);
        self.b_k_norm_bf = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_k_norm_f32 = try allocBuf(self.vk, CHUNK * H * 4);
        self.b_v_norm_bf = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_v_norm_f32 = try allocBuf(self.vk, CHUNK * H * 4);
        self.b_mlp_ar = try allocBuf(self.vk, CHUNK * H * 4);
        self.b_mlp_gated = try allocBuf(self.vk, CHUNK * H * 4);
        self.b_mlp_norm_bf = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_mlp_norm_f32 = try allocBuf(self.vk, CHUNK * H * 4);
        self.b_rot = try allocBuf(self.vk, CHUNK * Q_WIDTH * 2); // fp16
        const sums_elems: usize = @max(@as(usize, PADDED_VOCAB), @as(usize, CHUNK) * @as(usize, Q_WIDTH));
        self.b_sums = try allocBuf(self.vk, sums_elems * 4);
        self.b_q_raw = try allocBuf(self.vk, CHUNK * Q_WIDTH * 2);
        self.b_k_raw = try allocBuf(self.vk, CHUNK * KV_WIDTH * 2);
        self.b_v_raw = try allocBuf(self.vk, CHUNK * KV_WIDTH * 2);
        self.b_rel_raw = try allocBuf(self.vk, CHUNK * REL_WIDTH * 2);
        self.b_sink = try allocBuf(self.vk, CHUNK * HEADS * 2);
        self.b_gate = try allocBuf(self.vk, CHUNK * Q_WIDTH * 2);
        self.b_k_conv = try allocBuf(self.vk, CHUNK * KV_WIDTH * 2);
        self.b_v_conv = try allocBuf(self.vk, CHUNK * KV_WIDTH * 2);
        self.b_q_prep = try allocBuf(self.vk, CHUNK * Q_WIDTH * 2);
        self.b_rel_prep = try allocBuf(self.vk, CHUNK * REL_WIDTH * 2);
        self.b_att = try allocBuf(self.vk, CHUNK * Q_WIDTH * 2);
        self.b_attn_dense = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_attn_conv = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_exp_x = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_exp_dn_tmp = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_exp_gate = try allocBuf(self.vk, CHUNK * INTER * 2);
        self.b_exp_up = try allocBuf(self.vk, CHUNK * INTER * 2);
        self.b_exp_mid = try allocBuf(self.vk, CHUNK * INTER * 2);
        self.b_exp_outs = try allocBuf(self.vk, CHUNK * TOPK * H * 2);
        self.b_mlp_out = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_mlp_conv = try allocBuf(self.vk, CHUNK * H * 2);
        self.b_route_ids = try allocBuf(self.vk, CHUNK * TOPK * 4);
        self.b_route_w = try allocBuf(self.vk, CHUNK * TOPK * 4);
        self.b_logits = try allocBuf(self.vk, UNPADDED_VOCAB * 4);

        // Allocate packed conv histories & KV cache across all 48 visits
        self.b_k_hist = try allocBuf(self.vk, VISITS * 3 * KV_WIDTH * 2);
        self.b_v_hist = try allocBuf(self.vk, VISITS * 3 * KV_WIDTH * 2);
        self.b_attn_hist = try allocBuf(self.vk, VISITS * 3 * H * 2);
        self.b_mlp_hist = try allocBuf(self.vk, VISITS * 3 * H * 2);

        var kv_total_u16: u64 = 0;
        for (0..VISITS) |vi| {
            const g = isGlobalLayer(VISIT_PLAN[vi].layer);
            const ring: u32 = if (g) max_context else WINDOW;
            self.visit_kv_off[vi] = @intCast(kv_total_u16);
            self.visit_ring[vi] = ring;
            self.visit_window[vi] = if (g) 0 else WINDOW;
            kv_total_u16 += @as(u64, KV_HEADS) * ring * HEAD_DIM;
        }
        self.b_kv_k = try allocBuf(self.vk, @intCast(kv_total_u16 * 2));
        self.b_kv_v = try allocBuf(self.vk, @intCast(kv_total_u16 * 2));
        self.reset();

        if (cancel_fn) |cf| if (cf(cancel_ctx) != 0) return error.Stopped;

        // Pack all attn_queries (layers 1..23: 19 local x 1 + 4 global x 3 = 31 vectors) and mlp_queries (24 vectors)
        const b_all_attn_q = try allocBuf(self.vk, 31 * H * 4);
        const b_all_mlp_q = try allocBuf(self.vk, 24 * H * 4);
        var aq_cursor: u32 = 0;
        for (0..23) |i| {
            var nb: [128]u8 = undefined;
            const nm = try std.fmt.bufPrint(&nb, "model.llm.attn_res.attn_queries.{d}", .{i});
            const loc = try self.st.get(nm);
            const off_b: usize = @as(usize, aq_cursor) * 4;
            try self.st.readInto(loc, b_all_attn_q.ptr[off_b .. off_b + loc.bytes]);
            self.layers[i + 1].attn_q_off = aq_cursor;
            aq_cursor += @intCast(loc.bytes / 4);
        }
        self.layers[0].attn_q_off = 0;
        for (0..24) |i| {
            var nb: [128]u8 = undefined;
            const nm = try std.fmt.bufPrint(&nb, "model.llm.attn_res.mlp_queries.{d}", .{i});
            const loc = try self.st.get(nm);
            const off_b: usize = i * H * 4;
            try self.st.readInto(loc, b_all_mlp_q.ptr[off_b .. off_b + loc.bytes]);
        }
        const b_out_q = try loadRawBuf(self.vk, &self.st, "model.llm.attn_res.output_query");
        const b_cross_q = try loadRawBuf(self.vk, &self.st, "model.llm.middle_cycle_cross_pass_queries");
        const b_cross_kvq = try loadRawBuf(self.vk, &self.st, "model.llm.middle_cycle_cross_pass_kv_queries");
        const b_final_norm = try loadRawBuf(self.vk, &self.st, "model.llm.norm.weight");

        // Unembed (EXL3 K=5)
        const b_un_tr = try loadRawBuf(self.vk, &self.st, "model.llm.unembed.trellis");
        const b_un_su = try loadRawBuf(self.vk, &self.st, "model.llm.unembed.suh");
        const b_un_sv = try loadRawBuf(self.vk, &self.st, "model.llm.unembed.svh");

        self.set_ar_attn = try makeSet(self.vk, P_AR, &.{ self.b_blocks.id, self.b_block_inv.id, self.b_partial.id, b_all_attn_q.id, self.b_ar.id });
        self.set_ar_mlp = try makeSet(self.vk, P_AR, &.{ self.b_blocks.id, self.b_block_inv.id, self.b_partial.id, b_all_mlp_q.id, self.b_mlp_ar.id });
        self.set_ar_out = try makeSet(self.vk, P_AR, &.{ self.b_blocks.id, self.b_block_inv.id, self.b_partial.id, b_out_q.id, self.b_mlp_ar.id });
        self.set_bank = try makeSet(self.vk, P_BANK, &.{ self.b_blocks.id, self.b_p.id, self.b_prelude.id, b_cross_q.id, b_cross_kvq.id, self.b_messages.id });
        self.set_part_attn = try makeSet(self.vk, P_PARTIAL, &.{ self.b_p.id, self.b_prelude.id, self.b_partial.id, self.b_blocks.id, self.b_block_inv.id, self.b_attn_conv.id });
        self.set_part_mlp = try makeSet(self.vk, P_PARTIAL, &.{ self.b_p.id, self.b_prelude.id, self.b_partial.id, self.b_blocks.id, self.b_block_inv.id, self.b_mlp_conv.id });
        self.set_final_norm = try makeSet(self.vk, P_NORM, &.{ self.b_mlp_ar.id, self.b_p.id, b_final_norm.id, self.b_mlp_norm_bf.id, self.b_mlp_norm_f32.id });
        self.set_unembed_rot_in = try makeSet(self.vk, P_ROT_IN, &.{ self.b_mlp_norm_bf.id, b_un_su.id, self.b_rot.id });
        self.set_unembed_matmul = try makeSet(self.vk, P_MATMUL, &.{ self.b_rot.id, b_un_tr.id, self.b_sums.id });
        self.set_unembed_logits = try makeSet(self.vk, P_LOGITS, &.{ self.b_sums.id, b_un_sv.id, self.b_logits.id });
        self.set_swiglu = try makeSet(self.vk, P_SWIGLU, &.{ self.b_exp_gate.id, self.b_exp_up.id, self.b_exp_mid.id });
        self.set_combine = try makeSet(self.vk, P_COMBINE, &.{ self.b_exp_outs.id, self.b_route_w.id, self.b_mlp_out.id });

        // Load all 24 physical layers' resident weights
        for (0..LAYERS) |li| {
            if (cancel_fn) |cf| if (cf(cancel_ctx) != 0) return error.Stopped;
            const l: u32 = @intCast(li);
            const g = isGlobalLayer(l);
            const boundary = (l % 6) == 0;
            const blocks_in = (l + 5) / 6;
            var ls = &self.layers[li];
            ls.is_global = g;
            ls.boundary = boundary;
            ls.blocks_in = blocks_in;
            ls.attn_queries = if (l == 0) 0 else if (g) 3 else 1;
            ls.attn_sources = blocks_in + 1;
            ls.mlp_sources = blocks_in + 1 + @intFromBool(boundary);
            ls.set_ctrl = @splat(-1);

            var nb: [160]u8 = undefined;
            const b_qn = if (g)
                try loadRawBuf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.q_input_norm.weight", .{l}))
            else
                try loadRawBuf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn_norm.weight", .{l}));
            const b_kn = if (g)
                try loadRawBuf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.k_input_norm.weight", .{l}))
            else
                b_qn;
            const b_vn = if (g)
                try loadRawBuf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.v_input_norm.weight", .{l}))
            else
                b_qn;
            const b_mn = try loadRawBuf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp_norm.weight", .{l}));

            ls.set_q_norm_ar = try makeSet(self.vk, P_NORM, &.{ self.b_ar.id, self.b_p.id, b_qn.id, self.b_q_norm_bf.id, self.b_q_norm_f32.id });
            ls.set_q_norm_gated = try makeSet(self.vk, P_NORM, &.{ self.b_gated.id, self.b_p.id, b_qn.id, self.b_q_norm_bf.id, self.b_q_norm_f32.id });
            ls.set_k_norm_ar = try makeSet(self.vk, P_NORM, &.{ self.b_ar.id, self.b_p.id, b_kn.id, self.b_k_norm_bf.id, self.b_k_norm_f32.id });
            ls.set_k_norm_gated = try makeSet(self.vk, P_NORM, &.{ self.b_gated.id, self.b_p.id, b_kn.id, self.b_k_norm_bf.id, self.b_k_norm_f32.id });
            ls.set_v_norm_ar = try makeSet(self.vk, P_NORM, &.{ self.b_ar.id, self.b_p.id, b_vn.id, self.b_v_norm_bf.id, self.b_v_norm_f32.id });
            ls.set_v_norm_gated = try makeSet(self.vk, P_NORM, &.{ self.b_gated.id, self.b_p.id, b_vn.id, self.b_v_norm_bf.id, self.b_v_norm_f32.id });
            ls.set_mlp_norm_ar = try makeSet(self.vk, P_NORM, &.{ self.b_mlp_ar.id, self.b_p.id, b_mn.id, self.b_mlp_norm_bf.id, self.b_mlp_norm_f32.id });
            ls.set_mlp_norm_gated = try makeSet(self.vk, P_NORM, &.{ self.b_mlp_gated.id, self.b_p.id, b_mn.id, self.b_mlp_norm_bf.id, self.b_mlp_norm_f32.id });

            ls.wq = try self.loadExl3Mat(l, "wq_du", H, Q_WIDTH, self.b_q_norm_bf.id, -1, self.b_q_raw.id);
            ls.wk = try self.loadExl3Mat(l, "wk_dv", H, KV_WIDTH, self.b_q_norm_bf.id, self.b_k_norm_bf.id, self.b_k_raw.id);
            ls.wv = try self.loadExl3Mat(l, "wv_dv", H, KV_WIDTH, self.b_q_norm_bf.id, self.b_v_norm_bf.id, self.b_v_raw.id);
            ls.wr = try self.loadExl3Mat(l, "wr_du", H, REL_WIDTH, self.b_q_norm_bf.id, -1, self.b_rel_raw.id);
            ls.gate = try self.loadExl3Mat(l, "gate_attn", H, Q_WIDTH, self.b_q_norm_bf.id, -1, self.b_gate.id);
            ls.wo = try self.loadExl3Mat(l, "wo_ud", Q_WIDTH, H, self.b_att.id, -1, self.b_attn_dense.id);

            const b_sink_w = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{l}), a);
            ls.set_sink = try makeSet(self.vk, P_BF16, &.{ self.b_q_norm_f32.id, b_sink_w.id, self.b_sink.id });

            if (!g) {
                const b_kcw = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.k_sconv.weight", .{l}), a);
                const b_vcw = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.v_sconv.weight", .{l}), a);
                ls.set_k_conv_q = try makeSet(self.vk, P_CONV_S, &.{ self.b_k_hist.id, self.b_k_raw.id, b_kcw.id, self.b_k_conv.id });
                ls.set_k_conv_k = ls.set_k_conv_q;
                ls.set_v_conv_q = try makeSet(self.vk, P_CONV_S, &.{ self.b_v_hist.id, self.b_v_raw.id, b_vcw.id, self.b_v_conv.id });
                ls.set_v_conv_v = ls.set_v_conv_q;
            } else {
                const b_ksw = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.k_sconv.static_w", .{l}), a);
                const b_kpj = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{l}), a);
                const b_vsw = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.v_sconv.static_w", .{l}), a);
                const b_vpj = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{l}), a);
                ls.set_k_conv_k = try makeSet(self.vk, P_CONV_D, &.{ self.b_k_hist.id, self.b_k_raw.id, self.b_k_norm_f32.id, b_kpj.id, b_ksw.id, self.b_k_conv.id });
                ls.set_k_conv_q = ls.set_k_conv_k;
                ls.set_v_conv_v = try makeSet(self.vk, P_CONV_D, &.{ self.b_v_hist.id, self.b_v_raw.id, self.b_v_norm_f32.id, b_vpj.id, b_vsw.id, self.b_v_conv.id });
                ls.set_v_conv_q = ls.set_v_conv_v;
            }

            const b_acw = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn_sconv.weight", .{l}), a);
            const b_mcw = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp_sconv.weight", .{l}), a);
            ls.set_attn_conv = try makeSet(self.vk, P_CONV_S, &.{ self.b_attn_hist.id, self.b_attn_dense.id, b_acw.id, self.b_attn_conv.id });
            ls.set_mlp_conv = try makeSet(self.vk, P_CONV_S, &.{ self.b_mlp_hist.id, self.b_mlp_out.id, b_mcw.id, self.b_mlp_conv.id });

            const b_qsc = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{l}), a);
            const b_rsc = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{l}), a);
            const b_rprj = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{l}), a);
            ls.set_attn_prep = try makeSet(self.vk, P_PREP, &.{ self.b_q_raw.id, b_qsc.id, self.b_rel_raw.id, b_rsc.id, self.b_k_conv.id, self.b_v_conv.id, self.b_q_prep.id, self.b_rel_prep.id, self.b_kv_k.id, self.b_kv_v.id });
            ls.set_attn = try makeSet(self.vk, P_ATTN, &.{ self.b_q_prep.id, self.b_rel_prep.id, b_rprj.id, self.b_kv_k.id, self.b_kv_v.id, self.b_sink.id, self.b_gate.id, self.b_att.id });

            const b_rw = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.gate.weight", .{l}), a);
            const b_rb = try loadF32OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.gate.bias", .{l}), a);
            ls.set_route = try makeSet(self.vk, P_ROUTE, &.{ self.b_mlp_norm_f32.id, b_rw.id, b_rb.id, self.b_route_ids.id, self.b_route_w.id });

            if (l >= 6 and l < 18) {
                const roles = [_][]const u8{ "attn", "k", "v", "mlp" };
                for (roles, 0..) |rname, ri| {
                    const b_dn = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ l, rname }), a);
                    const b_fg = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ l, rname }), a);
                    const b_gn = try loadBf16OrF16Buf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ l, rname }), a);
                    const h_buf = if (ri == 3) self.b_mlp_ar.id else self.b_ar.id;
                    const o_buf = if (ri == 3) self.b_mlp_gated.id else self.b_gated.id;
                    ls.set_ctrl[ri] = try makeSet(self.vk, P_GATE, &.{ h_buf, self.b_messages.id, b_dn.id, b_fg.id, b_gn.id, o_buf });
                }
            }
        }

        // Index all 3072 routed experts (instant: pure hash lookups)
        for (0..LAYERS) |l| {
            for (0..EXPERTS) |e| {
                const idx = l * EXPERTS + e;
                var nb: [160]u8 = undefined;
                self.exp_locs[idx] = .{
                    .gate_tr = try self.st.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.{d}.gate_proj.trellis", .{ l, e })),
                    .gate_su = try self.st.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.{d}.gate_proj.suh", .{ l, e })),
                    .gate_sv = try self.st.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.{d}.gate_proj.svh", .{ l, e })),
                    .up_tr = try self.st.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.{d}.up_proj.trellis", .{ l, e })),
                    .up_su = try self.st.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.{d}.up_proj.suh", .{ l, e })),
                    .up_sv = try self.st.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.{d}.up_proj.svh", .{ l, e })),
                    .dn_tr = try self.st.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.{d}.down_proj.trellis", .{ l, e })),
                    .dn_su = try self.st.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.{d}.down_proj.suh", .{ l, e })),
                    .dn_sv = try self.st.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.{d}.down_proj.svh", .{ l, e })),
                };
            }
        }

        // Allocate bounded LRU EXL3 expert pool
        const target_mb = if (pool_mb_arg == 0) autoPoolMb() else pool_mb_arg;
        const max_slots: u32 = @min(TOTAL_EXPERTS, @max(@as(u32, 128), @as(u32, @intCast((target_mb * 1024 * 1024) / EXP_SLOT_BYTES))));
        self.pool_slots = max_slots;
        self.n_pools = (max_slots + SLOTS_PER_POOL - 1) / SLOTS_PER_POOL;
        for (0..self.n_pools) |pi| {
            const rem = max_slots - @as(u32, @intCast(pi)) * SLOTS_PER_POOL;
            const n_here = @min(SLOTS_PER_POOL, rem);
            self.b_pool_tr[pi] = try allocBuf(self.vk, @as(usize, n_here) * EXP_TR_BYTES);
            self.set_exp_mm_pool[pi] = try makeSet(self.vk, P_MATMUL, &.{ self.b_rot.id, self.b_pool_tr[pi].id, self.b_sums.id });
            self.set_exp_mm_pool_mb[pi] = try makeSet(self.vk, P_MATMUL_MB, &.{ self.b_rot.id, self.b_pool_tr[pi].id, self.b_sums.id });
        }
        self.b_pool_sc = try allocBuf(self.vk, @as(usize, max_slots) * EXP_SC_BYTES);
        self.set_exp_rot_in_mlp = try makeSet(self.vk, P_ROT_IN, &.{ self.b_mlp_norm_bf.id, self.b_pool_sc.id, self.b_rot.id });
        self.set_exp_rot_in_gathered = try makeSet(self.vk, P_ROT_IN, &.{ self.b_exp_x.id, self.b_pool_sc.id, self.b_rot.id });
        self.set_exp_rot_in_mid = try makeSet(self.vk, P_ROT_IN, &.{ self.b_exp_mid.id, self.b_pool_sc.id, self.b_rot.id });
        self.set_exp_rot_out_gate = try makeSet(self.vk, P_ROT_OUT, &.{ self.b_sums.id, self.b_pool_sc.id, self.b_exp_gate.id });
        self.set_exp_rot_out_up = try makeSet(self.vk, P_ROT_OUT, &.{ self.b_sums.id, self.b_pool_sc.id, self.b_exp_up.id });
        self.set_exp_rot_out_dn = try makeSet(self.vk, P_ROT_OUT, &.{ self.b_sums.id, self.b_pool_sc.id, self.b_exp_outs.id });
        self.set_exp_rot_out_dn_tmp = try makeSet(self.vk, P_ROT_OUT, &.{ self.b_sums.id, self.b_pool_sc.id, self.b_exp_dn_tmp.id });
        self.set_exp_gather = try makeSet(self.vk, P_EXP_COPY, &.{ self.b_mlp_norm_bf.id, self.b_exp_x.id });
        self.set_exp_scatter = try makeSet(self.vk, P_EXP_COPY, &.{ self.b_exp_dn_tmp.id, self.b_exp_outs.id });

        @memset(&self.exp_to_slot, -1);
        self.slot_to_exp = try a.alloc(i32, max_slots);
        errdefer a.free(self.slot_to_exp);
        @memset(self.slot_to_exp, -1);
        self.slot_lru = try a.alloc(u64, max_slots);
        errdefer a.free(self.slot_lru);
        @memset(self.slot_lru, 0);

        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.a.free(self.slot_lru);
        self.a.free(self.slot_to_exp);
        self.a.free(self.embed_row_tmp);
        c.tf_vk_l0_close(self.vk);
        self.io_pool.deinit();
        self.st.deinit();
        self.a.free(self.stepped);
        self.a.free(self.model_dir);
        self.a.destroy(self);
    }

    pub fn reset(self: *Engine) void {
        self.pos = 0;
        @memset(self.b_k_hist.ptr[0..self.b_k_hist.bytes], 0);
        @memset(self.b_v_hist.ptr[0..self.b_v_hist.bytes], 0);
        @memset(self.b_attn_hist.ptr[0..self.b_attn_hist.bytes], 0);
        @memset(self.b_mlp_hist.ptr[0..self.b_mlp_hist.bytes], 0);
    }

    fn loadExl3Mat(self: *Engine, layer: u32, name: []const u8, k: u32, n: u32, in_buf: i32, in_buf_alt: i32, out_buf: i32) !Exl3MatSets {
        var nb: [160]u8 = undefined;
        const tr = try loadRawBuf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.{s}.trellis", .{ layer, name }));
        const su = try loadRawBuf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.{s}.suh", .{ layer, name }));
        const sv = try loadRawBuf(self.vk, &self.st, try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.{s}.svh", .{ layer, name }));
        const tiles: usize = (@as(usize, k) / 16) * (@as(usize, n) / 16);
        const words_per_tile: u32 = @intCast((tr.bytes / 4) / tiles);
        const halves: u32 = words_per_tile / 4;
        return .{
            .k = k,
            .n = n,
            .halves = halves,
            .set_rot_in = try makeSet(self.vk, P_ROT_IN, &.{ in_buf, su.id, self.b_rot.id }),
            .set_rot_in_alt = if (in_buf_alt >= 0) try makeSet(self.vk, P_ROT_IN, &.{ in_buf_alt, su.id, self.b_rot.id }) else -1,
            .set_matmul = try makeSet(self.vk, P_MATMUL, &.{ self.b_rot.id, tr.id, self.b_sums.id }),
            .set_matmul_mb = try makeSet(self.vk, P_MATMUL_MB, &.{ self.b_rot.id, tr.id, self.b_sums.id }),
            .set_rot_out = try makeSet(self.vk, P_ROT_OUT, &.{ self.b_sums.id, sv.id, out_buf }),
        };
    }

    fn dispatchExl3(self: *Engine, m: Exl3MatSets, use_alt: bool, n_tok: u32) void {
        const rin = if (use_alt and m.set_rot_in_alt >= 0) m.set_rot_in_alt else m.set_rot_in;
        const pc_in = PcRotIn{ .k = m.k, .su_off = 0 };
        c.tf_vk_l0_dispatch(self.vk, P_ROT_IN, rin, &pc_in, @sizeOf(PcRotIn), m.k / 128, n_tok, 1);

        const tn: u32 = 4 * m.halves;
        const tk: u32 = (m.n / 16) * tn;
        if (n_tok == 1) {
            const pc_mm = PcMatmul{ .k = m.k, .n = m.n, .halves = m.halves, .tile_k_words = tk, .tile_n_words = tn, .base_word = 0 };
            c.tf_vk_l0_dispatch(self.vk, P_MATMUL, m.set_matmul, &pc_mm, @sizeOf(PcMatmul), m.n / 16, 1, 1);
        } else {
            const pc_mm = PcMatmulMb{ .k = m.k, .n = m.n, .halves = m.halves, .tile_k_words = tk, .tile_n_words = tn, .base_word = 0, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(self.vk, P_MATMUL_MB, m.set_matmul_mb, &pc_mm, @sizeOf(PcMatmulMb), m.n / 16, (n_tok + 7) / 8, 1);
        }

        const pc_out = PcRotOut{ .n = m.n, .sv_off = 0, .out_off = 0 };
        c.tf_vk_l0_dispatch(self.vk, P_ROT_OUT, m.set_rot_out, &pc_out, @sizeOf(PcRotOut), m.n / 128, n_tok, 1);
    }

    fn submitWait(self: *Engine) !void {
        const t0 = nowNs();
        if (c.tf_vk_l0_submit_wait(self.vk) != 0) return error.VkSubmitFailed;
        self.gpu_ns += nowNs() - t0;
    }

    fn ensureExpertsSlice(self: *Engine, layer: u32, ids: []const u32, slots_out: []u32) !void {
        const t_io0 = nowNs();
        defer self.io_ns += nowNs() - t_io0;
        self.lru_clock += 1;
        const now = self.lru_clock;
        var pinned: [EXPERTS]i32 = @splat(-1);
        for (ids, 0..) |id, j| {
            const exp_id = layer * EXPERTS + id;
            const s = self.exp_to_slot[exp_id];
            if (s >= 0) {
                self.slot_lru[@intCast(s)] = now;
                pinned[j] = s;
                slots_out[j] = @intCast(s);
                self.cache_hits += 1;
            }
        }
        var tasks_buf: [EXPERTS * 2]dio.SpanTask = undefined;
        var n_tasks: usize = 0;
        for (ids, 0..) |id, j| {
            if (pinned[j] >= 0) continue;
            self.cache_misses += 1;
            const exp_id = layer * EXPERTS + id;
            var best_s: u32 = 0;
            var best_t: u64 = std.math.maxInt(u64);
            for (0..self.pool_slots) |s| {
                if (self.slot_to_exp[s] < 0) {
                    best_s = @intCast(s);
                    break;
                }
                if (self.slot_lru[s] < best_t) {
                    best_t = self.slot_lru[s];
                    best_s = @intCast(s);
                }
            }
            const old_exp = self.slot_to_exp[best_s];
            if (old_exp >= 0) self.exp_to_slot[@intCast(old_exp)] = -1;
            self.slot_to_exp[best_s] = @intCast(exp_id);
            self.exp_to_slot[exp_id] = @intCast(best_s);
            self.slot_lru[best_s] = now;
            slots_out[j] = best_s;

            const pi: usize = best_s / SLOTS_PER_POOL;
            const ls: usize = best_s % SLOTS_PER_POOL;
            const tr_dst = self.b_pool_tr[pi].ptr + ls * EXP_TR_BYTES;
            const sc_dst = self.b_pool_sc.ptr + @as(usize, best_s) * EXP_SC_BYTES;
            const loc = self.exp_locs[exp_id];
            // All 9 tensors of an Inkling EXL3 expert are contiguous in the shard -> coalesce into ONE 3.01 MB O_DIRECT pread!
            var items = [9]dio.ReadItem{
                .{ .fd_direct = self.st.direct_fds[loc.gate_tr.shard], .fd_cached = self.st.fds[loc.gate_tr.shard], .file_off = loc.gate_tr.file_off, .dst = tr_dst[0..EXP_PROJ_BYTES] },
                .{ .fd_direct = self.st.direct_fds[loc.up_tr.shard], .fd_cached = self.st.fds[loc.up_tr.shard], .file_off = loc.up_tr.file_off, .dst = tr_dst[EXP_PROJ_BYTES .. 2 * EXP_PROJ_BYTES] },
                .{ .fd_direct = self.st.direct_fds[loc.dn_tr.shard], .fd_cached = self.st.fds[loc.dn_tr.shard], .file_off = loc.dn_tr.file_off, .dst = tr_dst[2 * EXP_PROJ_BYTES .. 3 * EXP_PROJ_BYTES] },
                .{ .fd_direct = self.st.direct_fds[loc.gate_su.shard], .fd_cached = self.st.fds[loc.gate_su.shard], .file_off = loc.gate_su.file_off, .dst = sc_dst[0 .. 2304 * 2] },
                .{ .fd_direct = self.st.direct_fds[loc.gate_sv.shard], .fd_cached = self.st.fds[loc.gate_sv.shard], .file_off = loc.gate_sv.file_off, .dst = sc_dst[2304 * 2 .. 3456 * 2] },
                .{ .fd_direct = self.st.direct_fds[loc.up_su.shard], .fd_cached = self.st.fds[loc.up_su.shard], .file_off = loc.up_su.file_off, .dst = sc_dst[3456 * 2 .. 5760 * 2] },
                .{ .fd_direct = self.st.direct_fds[loc.up_sv.shard], .fd_cached = self.st.fds[loc.up_sv.shard], .file_off = loc.up_sv.file_off, .dst = sc_dst[5760 * 2 .. 6912 * 2] },
                .{ .fd_direct = self.st.direct_fds[loc.dn_su.shard], .fd_cached = self.st.fds[loc.dn_su.shard], .file_off = loc.dn_su.file_off, .dst = sc_dst[6912 * 2 .. 8064 * 2] },
                .{ .fd_direct = self.st.direct_fds[loc.dn_sv.shard], .fd_cached = self.st.fds[loc.dn_sv.shard], .file_off = loc.dn_sv.file_off, .dst = sc_dst[8064 * 2 .. 10368 * 2] },
            };
            n_tasks += dio.coalesceItems(&items, tasks_buf[n_tasks..]);
        }
        if (n_tasks > 0) {
            try self.io_pool.run(tasks_buf[0..n_tasks]);
        }
    }

    fn decodeEmbedToGpu(self: *Engine, token_id: u32, tok_slot: usize) !void {
        const row_u16s: usize = @as(usize, 9) * self.embed_gwords;
        const row_bytes: usize = row_u16s * 2;
        const file_off: u64 = self.embed_loc.file_off + @as(u64, token_id) * row_bytes;
        try preadAll(self.st.fds[self.embed_loc.shard], std.mem.sliceAsBytes(self.embed_row_tmp), file_off);

        const K = self.embed_k_bits;
        const words: u32 = 16 * K;
        const gwords: u32 = self.embed_gwords;
        const mask: u32 = (@as(u32, 1) << @intCast(K)) - 1;
        const steps: u32 = (15 + K) / K;

        var vals: [H]f32 = undefined;
        var ss: f32 = 0.0;
        for (0..9) |g| {
            const grp = self.embed_row_tmp[g * gwords ..][0..gwords];
            const scale = f16ToF32(grp[0]);
            const stream = grp[1..];
            var sym: [256]u32 = undefined;
            for (0..256) |t| {
                const bit: u32 = @intCast(t * K);
                const wi: u32 = bit >> 4;
                const w0: u32 = stream[wi];
                const w1: u32 = stream[if (wi + 1 == words) 0 else wi + 1];
                sym[t] = ((w0 | (w1 << 16)) >> @intCast(bit & 15)) & mask;
            }
            var hvec: [256]f32 = undefined;
            for (0..256) |t| {
                var st_val: u32 = 0;
                for (0..steps) |j| {
                    st_val |= sym[(t -% j) & 255] << @intCast(j * K);
                }
                hvec[t] = exl3Mul1Val(@truncate(st_val & 0xFFFF)) * scale;
            }
            hadamard256(&hvec);
            for (0..256) |t| {
                const v = (hvec[t] * 0.0625) * self.embed_signs[g * 256 + t];
                vals[g * 256 + t] = v;
                ss += v * v;
            }
        }
        const inv = 1.0 / @sqrt(ss / @as(f32, H) + 1e-6);
        const p_dst: [*]u16 = @ptrCast(@alignCast(self.b_p.ptr));
        const base = tok_slot * H;
        for (0..H) |d| {
            p_dst[base + d] = f32ToBf16(self.embed_norm[d] * (vals[d] * inv));
        }
    }

    pub fn step(self: *Engine, token_id: u32, compute_logits: bool) !void {
        try self.forwardChunk(&.{token_id}, compute_logits);
    }

    fn packIdxBytes(indices: []const u8) [4]u32 {
        var words: [4]u32 = .{ 0, 0, 0, 0 };
        for (indices, 0..) |v, k| {
            words[k >> 2] |= @as(u32, v) << @intCast((k & 3) * 8);
        }
        return words;
    }

    pub fn forwardChunk(self: *Engine, tokens: []const u32, compute_logits: bool) !void {
        const n_tok: u32 = @intCast(tokens.len);
        if (n_tok == 0 or n_tok > CHUNK) return error.BadChunkSize;
        if (self.pos + n_tok > self.max_context) return error.ContextFull;
        const pos0 = self.pos;

        for (tokens, 0..) |tid, ti| {
            try self.decodeEmbedToGpu(tid, ti);
        }

        if (c.tf_vk_l0_begin(self.vk) != 0) return error.VkBeginFailed;

        for (0..VISITS) |vi| {
            const v = VISIT_PLAN[vi];
            const ls = &self.layers[v.layer];
            const gated = v.has_messages;

            if (v.pass > 1 and v.layer == 6) {
                var dummy: u32 = 0;
                c.tf_vk_l0_dispatch(self.vk, P_BANK, self.set_bank, &dummy, 0, 48, n_tok, 1);
                const pc_p3 = PcPartial{ .mode = 3 };
                c.tf_vk_l0_dispatch(self.vk, P_PARTIAL, self.set_part_attn, &pc_p3, @sizeOf(PcPartial), 1, n_tok, 1);
            }

            if (v.layer != 0) {
                const pc_p4 = PcPartial{ .mode = 4 };
                c.tf_vk_l0_dispatch(self.vk, P_PARTIAL, self.set_part_attn, &pc_p4, @sizeOf(PcPartial), 1, n_tok, 1);
            }

            // Prepare attention inputs (q_norm, k_norm, v_norm)
            if (v.layer == 0) {
                const pc_n = PcNorm{ .mode = 1, .in_off = 0, .f32_stride = 3 * H };
                c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_q_norm_ar, &pc_n, @sizeOf(PcNorm), 1, n_tok, 1);
            } else {
                const pc_ar = PcAr{ .sources = ls.attn_sources, .q_base_off = ls.attn_q_off, .out_stride = 3 * H };
                c.tf_vk_l0_dispatch(self.vk, P_AR, self.set_ar_attn, &pc_ar, @sizeOf(PcAr), ls.attn_queries, n_tok, 1);
                if (gated) {
                    const core = v.layer - 6;
                    for (0..3) |role| {
                        const src_role: u32 = if (!ls.is_global) 0 else @intCast(role);
                        const pc_g = PcGate{
                            .h_off = src_role * H,
                            .msg_off = (core * 4 + @as(u32, @intCast(role))) * H,
                            .out_off = @as(u32, @intCast(role)) * H,
                            .h_stride = 3 * H,
                            .out_stride = 3 * H,
                        };
                        c.tf_vk_l0_dispatch(self.vk, P_GATE, ls.set_ctrl[role], &pc_g, @sizeOf(PcGate), 1, n_tok, 1);
                    }
                    const pc_n0 = PcNorm{ .mode = 0, .in_off = 0, .f32_stride = 3 * H };
                    const pc_n1 = PcNorm{ .mode = 0, .in_off = H, .f32_stride = 3 * H };
                    const pc_n2 = PcNorm{ .mode = 0, .in_off = 2 * H, .f32_stride = 3 * H };
                    c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_q_norm_gated, &pc_n0, @sizeOf(PcNorm), 1, n_tok, 1);
                    c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_k_norm_gated, &pc_n1, @sizeOf(PcNorm), 1, n_tok, 1);
                    c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_v_norm_gated, &pc_n2, @sizeOf(PcNorm), 1, n_tok, 1);
                } else if (!ls.is_global) {
                    const pc_n0 = PcNorm{ .mode = 0, .in_off = 0, .f32_stride = 3 * H };
                    c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_q_norm_ar, &pc_n0, @sizeOf(PcNorm), 1, n_tok, 1);
                } else {
                    const pc_n0 = PcNorm{ .mode = 0, .in_off = 0, .f32_stride = 3 * H };
                    const pc_n1 = PcNorm{ .mode = 0, .in_off = H, .f32_stride = 3 * H };
                    const pc_n2 = PcNorm{ .mode = 0, .in_off = 2 * H, .f32_stride = 3 * H };
                    c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_q_norm_ar, &pc_n0, @sizeOf(PcNorm), 1, n_tok, 1);
                    c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_k_norm_ar, &pc_n1, @sizeOf(PcNorm), 1, n_tok, 1);
                    c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_v_norm_ar, &pc_n2, @sizeOf(PcNorm), 1, n_tok, 1);
                }
            }

            const use_kv_norm = gated or ls.is_global;
            if (n_tok == 1) {
                // Parallelize all 5 attention EXL3 projections + sink (3 barriers instead of 16!)
                const mats = [_]Exl3MatSets{ ls.wq, ls.wk, ls.wv, ls.wr, ls.gate };
                const alts = [_]bool{ false, use_kv_norm, use_kv_norm, false, false };
                const rot_offs = [_]u32{ 0, H, 2 * H, 3 * H, 4 * H };
                const sum_offs = [_]u32{ 0, Q_WIDTH, Q_WIDTH + KV_WIDTH, Q_WIDTH + 2 * KV_WIDTH, Q_WIDTH + 2 * KV_WIDTH + REL_WIDTH };
                for (mats, alts, rot_offs) |m, ua, ro| {
                    const rin = if (ua and m.set_rot_in_alt >= 0) m.set_rot_in_alt else m.set_rot_in;
                    const pc_in = PcRotIn{ .k = m.k, .su_off = 0, .x_off = 0, .rot_off = ro };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_ROT_IN, rin, &pc_in, @sizeOf(PcRotIn), m.k / 128, 1, 1);
                }
                const pc_sink = PcBf16{ .n = HEADS, .k = H };
                c.tf_vk_l0_dispatch_nb(self.vk, P_BF16, ls.set_sink, &pc_sink, @sizeOf(PcBf16), HEADS, 1, 1);
                c.tf_vk_l0_barrier(self.vk);

                for (mats, rot_offs, sum_offs) |m, ro, so| {
                    const tn: u32 = 4 * m.halves;
                    const tk: u32 = (m.n / 16) * tn;
                    const pc_mm = PcMatmul{ .k = m.k, .n = m.n, .halves = m.halves, .tile_k_words = tk, .tile_n_words = tn, .base_word = 0, .x_off = ro, .sum_off = so };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_MATMUL, m.set_matmul, &pc_mm, @sizeOf(PcMatmul), m.n / 16, 1, 1);
                }
                c.tf_vk_l0_barrier(self.vk);

                for (mats, sum_offs) |m, so| {
                    const pc_out = PcRotOut{ .n = m.n, .sv_off = 0, .out_off = 0, .sum_off = so };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_ROT_OUT, m.set_rot_out, &pc_out, @sizeOf(PcRotOut), m.n / 128, 1, 1);
                }
                c.tf_vk_l0_barrier(self.vk);
            } else {
                self.dispatchExl3(ls.wq, false, n_tok);
                self.dispatchExl3(ls.wk, use_kv_norm, n_tok);
                self.dispatchExl3(ls.wv, use_kv_norm, n_tok);
                self.dispatchExl3(ls.wr, false, n_tok);
                const pc_sink = PcBf16{ .n = HEADS, .k = H };
                c.tf_vk_l0_dispatch(self.vk, P_BF16, ls.set_sink, &pc_sink, @sizeOf(PcBf16), HEADS, n_tok, 1);
                self.dispatchExl3(ls.gate, false, n_tok);
            }

            // K/V short convs (sequential over n_tok inside shader!)
            const kv_hist_off: u32 = v.cache_slot * 3 * KV_WIDTH;
            if (!ls.is_global) {
                const pc_cs = PcConvS{ .ch = KV_WIDTH, .hist_off = kv_hist_off, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(self.vk, P_CONV_S, ls.set_k_conv_q, &pc_cs, @sizeOf(PcConvS), (KV_WIDTH + 255) / 256, 1, 1);
                c.tf_vk_l0_dispatch(self.vk, P_CONV_S, ls.set_v_conv_q, &pc_cs, @sizeOf(PcConvS), (KV_WIDTH + 255) / 256, 1, 1);
            } else {
                const pc_cd = PcConvD{ .hist_off = kv_hist_off, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(self.vk, P_CONV_D, ls.set_k_conv_k, &pc_cd, @sizeOf(PcConvD), 1, 1, 1);
                c.tf_vk_l0_dispatch(self.vk, P_CONV_D, ls.set_v_conv_v, &pc_cd, @sizeOf(PcConvD), 1, 1, 1);
            }

            // Attention prep + causal attention
            const pc_prep = PcPrep{ .pos0 = pos0, .ring = self.visit_ring[vi], .is_global = @intFromBool(ls.is_global), .kv_visit_off = self.visit_kv_off[vi] };
            c.tf_vk_l0_dispatch(self.vk, P_PREP, ls.set_attn_prep, &pc_prep, @sizeOf(PcPrep), 32, n_tok, 1);
            const pc_att = PcAttn{ .pos0 = pos0, .ring = self.visit_ring[vi], .window = self.visit_window[vi], .kv_visit_off = self.visit_kv_off[vi] };
            c.tf_vk_l0_dispatch(self.vk, P_ATTN, ls.set_attn, &pc_att, @sizeOf(PcAttn), HEADS, n_tok, 1);

            // O projection + post-attn conv
            self.dispatchExl3(ls.wo, false, n_tok);
            const pc_ac = PcConvS{ .ch = H, .hist_off = v.cache_slot * 3 * H, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(self.vk, P_CONV_S, ls.set_attn_conv, &pc_ac, @sizeOf(PcConvS), (H + 255) / 256, 1, 1);

            // Attention partial + block boundary + MLP AR + norm + router
            const pc_pa = PcPartial{ .mode = if (ls.boundary) 1 else 0, .slot = ls.blocks_in };
            c.tf_vk_l0_dispatch(self.vk, P_PARTIAL, self.set_part_attn, &pc_pa, @sizeOf(PcPartial), 1, n_tok, 1);
            const pc_mar = PcAr{ .sources = ls.mlp_sources, .q_base_off = v.layer * H, .out_stride = H };
            c.tf_vk_l0_dispatch(self.vk, P_AR, self.set_ar_mlp, &pc_mar, @sizeOf(PcAr), 1, n_tok, 1);

            if (gated) {
                const core = v.layer - 6;
                const pc_mg = PcGate{ .h_off = 0, .msg_off = (core * 4 + 3) * H, .out_off = 0, .h_stride = H, .out_stride = H };
                c.tf_vk_l0_dispatch(self.vk, P_GATE, ls.set_ctrl[3], &pc_mg, @sizeOf(PcGate), 1, n_tok, 1);
                const pc_mn = PcNorm{ .mode = 0, .in_off = 0, .f32_stride = H };
                c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_mlp_norm_gated, &pc_mn, @sizeOf(PcNorm), 1, n_tok, 1);
            } else {
                const pc_mn = PcNorm{ .mode = 0, .in_off = 0, .f32_stride = H };
                c.tf_vk_l0_dispatch(self.vk, P_NORM, ls.set_mlp_norm_ar, &pc_mn, @sizeOf(PcNorm), 1, n_tok, 1);
            }

            var r_dummy: u32 = 0;
            c.tf_vk_l0_dispatch(self.vk, P_ROUTE, ls.set_route, &r_dummy, 0, 1, n_tok, 1);

            // Submit & wait so CPU can read picked expert IDs for all n_tok tokens and deduplicate
            try self.submitWait();
            const picked_all: [*]const u32 = @ptrCast(@alignCast(self.b_route_ids.ptr));

            if (n_tok == 1) {
                var slots: [TOPK]u32 = undefined;
                try self.ensureExpertsSlice(v.layer, picked_all[0..TOPK], &slots);
                if (c.tf_vk_l0_begin(self.vk) != 0) return error.VkBeginFailed;

                // Parallelize all 8 experts concurrently (7 barriers instead of 72!)
                // 1. All 16 gate+up rot_in -> b_rot[0..15 * H]
                for (0..TOPK) |e| {
                    const sc_base: u32 = slots[e] * EXP_SC_U16;
                    const eu: u32 = @intCast(e);
                    const pc_g_in = PcRotIn{ .k = H, .su_off = sc_base + 0, .x_off = 0, .rot_off = eu * H };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_ROT_IN, self.set_exp_rot_in_mlp, &pc_g_in, @sizeOf(PcRotIn), H / 128, 1, 1);
                    const pc_u_in = PcRotIn{ .k = H, .su_off = sc_base + 3456, .x_off = 0, .rot_off = (TOPK + eu) * H };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_ROT_IN, self.set_exp_rot_in_mlp, &pc_u_in, @sizeOf(PcRotIn), H / 128, 1, 1);
                }
                c.tf_vk_l0_barrier(self.vk);

                // 2. All 16 gate+up matmuls -> b_sums[0..15 * INTER]
                for (0..TOPK) |e| {
                    const s = slots[e];
                    const pi: usize = s / SLOTS_PER_POOL;
                    const tr_base: u32 = (s % SLOTS_PER_POOL) * EXP_TR_WORDS;
                    const eu: u32 = @intCast(e);
                    const pc_g_mm = PcMatmul{ .k = H, .n = INTER, .halves = 6, .tile_k_words = (INTER / 16) * 24, .tile_n_words = 24, .base_word = tr_base + 0, .x_off = eu * H, .sum_off = eu * INTER };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_MATMUL, self.set_exp_mm_pool[pi], &pc_g_mm, @sizeOf(PcMatmul), INTER / 16, 1, 1);
                    const pc_u_mm = PcMatmul{ .k = H, .n = INTER, .halves = 6, .tile_k_words = (INTER / 16) * 24, .tile_n_words = 24, .base_word = tr_base + EXP_PROJ_WORDS, .x_off = (TOPK + eu) * H, .sum_off = (TOPK + eu) * INTER };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_MATMUL, self.set_exp_mm_pool[pi], &pc_u_mm, @sizeOf(PcMatmul), INTER / 16, 1, 1);
                }
                c.tf_vk_l0_barrier(self.vk);

                // 3. All 16 gate+up rot_out -> b_exp_gate[0..7 * INTER], b_exp_up[0..7 * INTER]
                for (0..TOPK) |e| {
                    const sc_base: u32 = slots[e] * EXP_SC_U16;
                    const eu: u32 = @intCast(e);
                    const pc_g_out = PcRotOut{ .n = INTER, .sv_off = sc_base + 2304, .out_off = eu * INTER, .sum_off = eu * INTER };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_ROT_OUT, self.set_exp_rot_out_gate, &pc_g_out, @sizeOf(PcRotOut), INTER / 128, 1, 1);
                    const pc_u_out = PcRotOut{ .n = INTER, .sv_off = sc_base + 5760, .out_off = eu * INTER, .sum_off = (TOPK + eu) * INTER };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_ROT_OUT, self.set_exp_rot_out_up, &pc_u_out, @sizeOf(PcRotOut), INTER / 128, 1, 1);
                }
                c.tf_vk_l0_barrier(self.vk);

                // 4. Single batched SwiGLU for all 8 experts -> b_exp_mid[0..7 * INTER]
                const pc_sw = PcSwiglu{ .n = INTER };
                c.tf_vk_l0_dispatch(self.vk, P_SWIGLU, self.set_swiglu, &pc_sw, @sizeOf(PcSwiglu), (INTER + 255) / 256, TOPK, 1);

                // 5. All 8 down rot_in -> b_rot[0..7 * INTER]
                for (0..TOPK) |e| {
                    const sc_base: u32 = slots[e] * EXP_SC_U16;
                    const eu: u32 = @intCast(e);
                    const pc_d_in = PcRotIn{ .k = INTER, .su_off = sc_base + 6912, .x_off = eu * INTER, .rot_off = eu * INTER };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_ROT_IN, self.set_exp_rot_in_mid, &pc_d_in, @sizeOf(PcRotIn), INTER / 128, 1, 1);
                }
                c.tf_vk_l0_barrier(self.vk);

                // 6. All 8 down matmuls -> b_sums[0..7 * H]
                for (0..TOPK) |e| {
                    const s = slots[e];
                    const pi: usize = s / SLOTS_PER_POOL;
                    const tr_base: u32 = (s % SLOTS_PER_POOL) * EXP_TR_WORDS;
                    const eu: u32 = @intCast(e);
                    const pc_d_mm = PcMatmul{ .k = INTER, .n = H, .halves = 6, .tile_k_words = (H / 16) * 24, .tile_n_words = 24, .base_word = tr_base + 2 * EXP_PROJ_WORDS, .x_off = eu * INTER, .sum_off = eu * H };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_MATMUL, self.set_exp_mm_pool[pi], &pc_d_mm, @sizeOf(PcMatmul), H / 16, 1, 1);
                }
                c.tf_vk_l0_barrier(self.vk);

                // 7. All 8 down rot_out -> b_exp_outs[0..7 * H]
                for (0..TOPK) |e| {
                    const sc_base: u32 = slots[e] * EXP_SC_U16;
                    const eu: u32 = @intCast(e);
                    const pc_d_out = PcRotOut{ .n = H, .sv_off = sc_base + 8064, .out_off = eu * H, .sum_off = eu * H };
                    c.tf_vk_l0_dispatch_nb(self.vk, P_ROT_OUT, self.set_exp_rot_out_dn, &pc_d_out, @sizeOf(PcRotOut), H / 128, 1, 1);
                }
                c.tf_vk_l0_barrier(self.vk);
            } else {
                // Deduplicate experts across all n_tok tokens in the chunk and batch each unique expert!
                var exp_tok_cnt: [EXPERTS]u8 = @splat(0);
                var exp_toks: [EXPERTS][CHUNK]u8 = undefined;
                var exp_dsts: [EXPERTS][CHUNK]u8 = undefined; // token_idx * 8 + slot_j (fits in u8 since 16*8=128)
                var uniq_ids: [EXPERTS]u32 = undefined;
                var n_uniq: usize = 0;

                for (0..n_tok) |ti| {
                    for (0..TOPK) |j| {
                        const eid = picked_all[ti * TOPK + j];
                        if (exp_tok_cnt[eid] == 0) {
                            uniq_ids[n_uniq] = eid;
                            n_uniq += 1;
                        }
                        const c_i = exp_tok_cnt[eid];
                        exp_toks[eid][c_i] = @intCast(ti);
                        exp_dsts[eid][c_i] = @intCast(ti * TOPK + j);
                        exp_tok_cnt[eid] = c_i + 1;
                    }
                }

                var uniq_slots: [EXPERTS]u32 = undefined;
                try self.ensureExpertsSlice(v.layer, uniq_ids[0..n_uniq], uniq_slots[0..n_uniq]);

                if (c.tf_vk_l0_begin(self.vk) != 0) return error.VkBeginFailed;

                for (0..n_uniq) |ui| {
                    const eid = uniq_ids[ui];
                    const m: u32 = exp_tok_cnt[eid];
                    const s = uniq_slots[ui];
                    const pi: usize = s / SLOTS_PER_POOL;
                    const lslot: u32 = s % SLOTS_PER_POOL;
                    const sc_base: u32 = s * EXP_SC_U16;
                    const tr_base: u32 = lslot * EXP_TR_WORDS;

                    const g_idx = packIdxBytes(exp_toks[eid][0..m]);
                    const pc_gath = PcExpCopy{ .mode = 0, .p0 = g_idx[0], .p1 = g_idx[1], .p2 = g_idx[2], .p3 = g_idx[3] };
                    c.tf_vk_l0_dispatch(self.vk, P_EXP_COPY, self.set_exp_gather, &pc_gath, @sizeOf(PcExpCopy), (H + 255) / 256, m, 1);

                    // Gate: [H -> INTER] for m tokens
                    const pc_g_in = PcRotIn{ .k = H, .su_off = sc_base + 0 };
                    c.tf_vk_l0_dispatch(self.vk, P_ROT_IN, self.set_exp_rot_in_gathered, &pc_g_in, @sizeOf(PcRotIn), H / 128, m, 1);
                    if (m == 1) {
                        const pc_g_mm = PcMatmul{ .k = H, .n = INTER, .halves = 6, .tile_k_words = (INTER / 16) * 24, .tile_n_words = 24, .base_word = tr_base + 0 };
                        c.tf_vk_l0_dispatch(self.vk, P_MATMUL, self.set_exp_mm_pool[pi], &pc_g_mm, @sizeOf(PcMatmul), INTER / 16, 1, 1);
                    } else {
                        const pc_g_mm = PcMatmulMb{ .k = H, .n = INTER, .halves = 6, .tile_k_words = (INTER / 16) * 24, .tile_n_words = 24, .base_word = tr_base + 0, .n_tok = m };
                        c.tf_vk_l0_dispatch(self.vk, P_MATMUL_MB, self.set_exp_mm_pool_mb[pi], &pc_g_mm, @sizeOf(PcMatmulMb), INTER / 16, (m + 7) / 8, 1);
                    }
                    const pc_g_out = PcRotOut{ .n = INTER, .sv_off = sc_base + 2304, .out_off = 0 };
                    c.tf_vk_l0_dispatch(self.vk, P_ROT_OUT, self.set_exp_rot_out_gate, &pc_g_out, @sizeOf(PcRotOut), INTER / 128, m, 1);

                    // Up: [H -> INTER] for m tokens
                    const pc_u_in = PcRotIn{ .k = H, .su_off = sc_base + 3456 };
                    c.tf_vk_l0_dispatch(self.vk, P_ROT_IN, self.set_exp_rot_in_gathered, &pc_u_in, @sizeOf(PcRotIn), H / 128, m, 1);
                    if (m == 1) {
                        const pc_u_mm = PcMatmul{ .k = H, .n = INTER, .halves = 6, .tile_k_words = (INTER / 16) * 24, .tile_n_words = 24, .base_word = tr_base + EXP_PROJ_WORDS };
                        c.tf_vk_l0_dispatch(self.vk, P_MATMUL, self.set_exp_mm_pool[pi], &pc_u_mm, @sizeOf(PcMatmul), INTER / 16, 1, 1);
                    } else {
                        const pc_u_mm = PcMatmulMb{ .k = H, .n = INTER, .halves = 6, .tile_k_words = (INTER / 16) * 24, .tile_n_words = 24, .base_word = tr_base + EXP_PROJ_WORDS, .n_tok = m };
                        c.tf_vk_l0_dispatch(self.vk, P_MATMUL_MB, self.set_exp_mm_pool_mb[pi], &pc_u_mm, @sizeOf(PcMatmulMb), INTER / 16, (m + 7) / 8, 1);
                    }
                    const pc_u_out = PcRotOut{ .n = INTER, .sv_off = sc_base + 5760, .out_off = 0 };
                    c.tf_vk_l0_dispatch(self.vk, P_ROT_OUT, self.set_exp_rot_out_up, &pc_u_out, @sizeOf(PcRotOut), INTER / 128, m, 1);

                    // Capped SwiGLU for m tokens
                    const pc_sw = PcSwiglu{ .n = INTER };
                    c.tf_vk_l0_dispatch(self.vk, P_SWIGLU, self.set_swiglu, &pc_sw, @sizeOf(PcSwiglu), (INTER + 255) / 256, m, 1);

                    // Down: [INTER -> H] for m tokens -> exp_dn_tmp
                    const pc_d_in = PcRotIn{ .k = INTER, .su_off = sc_base + 6912 };
                    c.tf_vk_l0_dispatch(self.vk, P_ROT_IN, self.set_exp_rot_in_mid, &pc_d_in, @sizeOf(PcRotIn), INTER / 128, m, 1);
                    if (m == 1) {
                        const pc_d_mm = PcMatmul{ .k = INTER, .n = H, .halves = 6, .tile_k_words = (H / 16) * 24, .tile_n_words = 24, .base_word = tr_base + 2 * EXP_PROJ_WORDS };
                        c.tf_vk_l0_dispatch(self.vk, P_MATMUL, self.set_exp_mm_pool[pi], &pc_d_mm, @sizeOf(PcMatmul), H / 16, 1, 1);
                    } else {
                        const pc_d_mm = PcMatmulMb{ .k = INTER, .n = H, .halves = 6, .tile_k_words = (H / 16) * 24, .tile_n_words = 24, .base_word = tr_base + 2 * EXP_PROJ_WORDS, .n_tok = m };
                        c.tf_vk_l0_dispatch(self.vk, P_MATMUL_MB, self.set_exp_mm_pool_mb[pi], &pc_d_mm, @sizeOf(PcMatmulMb), H / 16, (m + 7) / 8, 1);
                    }
                    const pc_d_out = PcRotOut{ .n = H, .sv_off = sc_base + 8064, .out_off = 0 };
                    c.tf_vk_l0_dispatch(self.vk, P_ROT_OUT, self.set_exp_rot_out_dn_tmp, &pc_d_out, @sizeOf(PcRotOut), H / 128, m, 1);

                    // Scatter to exp_outs[(ti * 8 + j) * H]
                    const s_idx = packIdxBytes(exp_dsts[eid][0..m]);
                    const pc_scat = PcExpCopy{ .mode = 1, .p0 = s_idx[0], .p1 = s_idx[1], .p2 = s_idx[2], .p3 = s_idx[3] };
                    c.tf_vk_l0_dispatch(self.vk, P_EXP_COPY, self.set_exp_scatter, &pc_scat, @sizeOf(PcExpCopy), (H + 255) / 256, m, 1);
                }
            }

            // Combine 8 experts + post-MLP conv + residual update
            var c_dummy: u32 = 0;
            c.tf_vk_l0_dispatch(self.vk, P_COMBINE, self.set_combine, &c_dummy, 0, (H + 255) / 256, n_tok, 1);
            const pc_mc = PcConvS{ .ch = H, .hist_off = v.cache_slot * 3 * H, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(self.vk, P_CONV_S, ls.set_mlp_conv, &pc_mc, @sizeOf(PcConvS), (H + 255) / 256, 1, 1);
            const pc_pm = PcPartial{ .mode = 2, .save_prelude = @intFromBool(v.cache_slot == 5) };
            c.tf_vk_l0_dispatch(self.vk, P_PARTIAL, self.set_part_mlp, &pc_pm, @sizeOf(PcPartial), 1, n_tok, 1);
        }

        if (compute_logits) {
            // Compute final AR + norm + unembed ONLY for the last token (n_tok - 1) in the chunk!
            const pc_far = PcAr{ .sources = 5, .q_base_off = 0, .out_stride = H, .in_tok_off = n_tok - 1 };
            c.tf_vk_l0_dispatch(self.vk, P_AR, self.set_ar_out, &pc_far, @sizeOf(PcAr), 1, 1, 1);
            const pc_fn = PcNorm{ .mode = 0, .in_off = 0, .f32_stride = H, .in_tok_off = 0 };
            c.tf_vk_l0_dispatch(self.vk, P_NORM, self.set_final_norm, &pc_fn, @sizeOf(PcNorm), 1, 1, 1);

            const pc_uin = PcRotIn{ .k = H, .su_off = 0 };
            c.tf_vk_l0_dispatch(self.vk, P_ROT_IN, self.set_unembed_rot_in, &pc_uin, @sizeOf(PcRotIn), H / 128, 1, 1);
            const pc_umm = PcMatmul{ .k = H, .n = PADDED_VOCAB, .halves = 10, .tile_k_words = (PADDED_VOCAB / 16) * 40, .tile_n_words = 40, .base_word = 0 };
            c.tf_vk_l0_dispatch(self.vk, P_MATMUL, self.set_unembed_matmul, &pc_umm, @sizeOf(PcMatmul), PADDED_VOCAB / 16, 1, 1);
            const pc_ulg = PcLogits{ .unpadded_vocab = UNPADDED_VOCAB, .sv_signs = 0, .logit_cap = 30.0 };
            c.tf_vk_l0_dispatch(self.vk, P_LOGITS, self.set_unembed_logits, &pc_ulg, @sizeOf(PcLogits), PADDED_VOCAB / 128, 1, 1);
        }

        try self.submitWait();
        for (tokens, 0..) |tid, ti| self.stepped[pos0 + ti] = tid;
        self.pos += n_tok;
    }

    pub fn logits(self: *const Engine) []const f32 {
        const p: [*]const f32 = @ptrCast(@alignCast(self.b_logits.ptr));
        return p[0..UNPADDED_VOCAB];
    }

    pub fn argmax(self: *const Engine) u32 {
        const lg = self.logits();
        var best_i: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (lg, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        return @intCast(best_i);
    }
};

pub fn autoPoolMb() usize {
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return 4096; // macOS default
    defer _ = std.c.close(fd);
    var buf: [2048]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return 2048;
    const text = buf[0..@intCast(n)];
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var toks = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
            if (toks.next()) |num| {
                const kb = std.fmt.parseInt(usize, num, 10) catch return 2048;
                const avail_mb = kb / 1024;
                // Reserve ~1.2 GiB for resident Inkling weights + KV + ~1.5 GiB OS headroom
                if (avail_mb <= 3200) return 512;
                return @min(@as(usize, 4096), avail_mb - 2700);
            }
        }
    }
    return 2048;
}

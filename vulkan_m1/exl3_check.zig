//! MoltenVK / Android Vulkan bit-exact verification for EXL3 (mul1 + 128-pt Hadamard)
//! against an independent CPU EXL3 reference on real Inkling-2-Mini weights.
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
    pub extern "c" fn tf_vk_l0_begin(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
};

const spv_rot_in align(4) = @embedFile("shaders/spv/exl3_rotate_in.spv").*;
const spv_matmul align(4) = @embedFile("shaders/spv/exl3_matmul_row.spv").*;
const spv_rot_out align(4) = @embedFile("shaders/spv/exl3_rotate_out.spv").*;

const PcRotIn = extern struct { k: u32, su_signs: u32 };
const PcMatmul = extern struct { k: u32, n: u32, halves: u32, tile_k_words: u32, tile_n_words: u32 };
const PcRotOut = extern struct { n: u32, sv_signs: u32 };

fn spv(bytes: []const u8, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes.ptr)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
}

fn bf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn roundBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn cpuHadamard128(v: *[128]f32) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
}

fn cpuExl3Mul1(state16: u16) f32 {
    const x: u32 = @as(u32, state16) *% 0x83DCD12D;
    const h: u32 = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const S: f32 = f16ToF32(0x1EEE);
    const B: f32 = f16ToF32(0xC931);
    const f: f16 = @floatCast(@mulAdd(f32, @floatFromInt(h), S, B));
    return @floatCast(f);
}

fn cpuExl3State(tile: []const u32, halves: u32, p: u32) u16 {
    const ring = 128 * halves;
    const end_bit = ((p + 1) * halves - (if ((halves & 1) != 0) ((p + 1) & 1) else 0)) >> 1;
    const start_bit = (end_bit + ring - 16) % ring;
    const wi = start_bit >> 5;
    const off: u5 = @intCast(start_bit & 31);
    const nwords = 4 * halves;
    const wi_next = if (wi + 1 == nwords) 0 else wi + 1;
    const lo = tile[wi];
    const hi = tile[wi_next];
    const carry: u32 = if (off != 0) (hi >> @intCast(32 - @as(u32, off))) else 0;
    return @truncate(((lo << off) | carry) >> 16);
}

fn readTensor(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]u8 {
    const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    defer a.free(idx_path);
    const idx_bytes = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(64 << 20));
    defer a.free(idx_bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, idx_bytes, .{});
    defer parsed.deinit();
    const shard = parsed.value.object.get("weight_map").?.object.get(name).?.string;
    const spath = try std.fs.path.joinZ(a, &.{ dir, shard });
    defer a.free(spath);
    const fd = std.c.open(spath.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    var lb: [8]u8 = undefined;
    _ = std.c.pread(fd, &lb, 8, 0);
    const hlen = std.mem.readInt(u64, &lb, .little);
    const hdr = try a.alloc(u8, @intCast(hlen));
    defer a.free(hdr);
    _ = std.c.pread(fd, hdr.ptr, hdr.len, 8);
    var hp = try std.json.parseFromSlice(std.json.Value, a, hdr, .{});
    defer hp.deinit();
    const offs = hp.value.object.get(name).?.object.get("data_offsets").?.array.items;
    const b: u64 = @intCast(offs[0].integer);
    const e: u64 = @intCast(offs[1].integer);
    const out = try a.alloc(u8, @intCast(e - b));
    var done: usize = 0;
    while (done < out.len) {
        const n = std.c.pread(fd, out.ptr + done, out.len - done, @intCast(8 + hlen + b + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
    return out;
}

pub fn main(init: std.process.Init) !void {
    const a = std.heap.c_allocator;
    const io = init.io;
    // EXL3_CHECK_MODEL: the folder of the Inkling 2 Mini EXL3 checkpoint.
    const dir = std.mem.span(std.c.getenv("EXL3_CHECK_MODEL") orelse return error.SetExl3CheckModel);
    const prefix = "model.llm.layers.0.mlp.experts.0.gate_proj";
    const K: u32 = 2304;
    const N: u32 = 1152;
    const halves: u32 = 6; // K_bits = 3
    const tile_words: u32 = 4 * halves; // 24 u32 words per 16x16 tile

    const su_bytes = try readTensor(a, io, dir, prefix ++ ".suh");
    defer a.free(su_bytes);
    const sv_bytes = try readTensor(a, io, dir, prefix ++ ".svh");
    defer a.free(sv_bytes);
    const tr_bytes = try readTensor(a, io, dir, prefix ++ ".trellis");
    defer a.free(tr_bytes);

    // Deterministic bf16 input X[K]
    const x_bf = try a.alloc(u16, K);
    defer a.free(x_bf);
    for (0..K) |i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.137) * 0.5;
        x_bf[i] = roundBf16(v);
    }

    // CPU reference
    const su_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(su_bytes)));
    const sv_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(sv_bytes)));
    const tr_u32 = std.mem.bytesAsSlice(u32, @as([]align(4) const u8, @alignCast(tr_bytes)));

    const rot_cpu = try a.alloc(f16, K);
    defer a.free(rot_cpu);
    const inv_s: f32 = 0.08838834764831845;
    for (0..K / 128) |blk| {
        var v: [128]f32 = undefined;
        for (0..128) |j| v[j] = bf(x_bf[blk * 128 + j]) * f16ToF32(su_u16[blk * 128 + j]);
        cpuHadamard128(&v);
        for (0..128) |j| rot_cpu[blk * 128 + j] = @floatCast(v[j] * inv_s);
    }

    const sums_cpu = try a.alloc(f32, N);
    defer a.free(sums_cpu);
    @memset(sums_cpu, 0);
    const n_tiles_n = N / 16;
    const tile_k_words = n_tiles_n * tile_words;
    for (0..K / 16) |tk| {
        for (0..n_tiles_n) |tn| {
            const tile = tr_u32[tk * tile_k_words + tn * tile_words ..][0..tile_words];
            for (0..256) |p| {
                const l = p / 8;
                const e = p % 8;
                const r = 2 * (l % 4) + (e & 1) + 8 * ((e >> 1) & 1);
                const col = l / 4 + 8 * (e >> 2);
                const w = cpuExl3Mul1(cpuExl3State(tile, halves, @intCast(p)));
                sums_cpu[tn * 16 + col] += @as(f32, @floatCast(rot_cpu[tk * 16 + r])) * w;
            }
        }
    }

    const y_cpu = try a.alloc(u16, N);
    defer a.free(y_cpu);
    for (0..N / 128) |blk| {
        var v: [128]f32 = undefined;
        for (0..128) |j| v[j] = sums_cpu[blk * 128 + j];
        cpuHadamard128(&v);
        for (0..128) |j| y_cpu[blk * 128 + j] = roundBf16((v[j] * inv_s) * f16ToF32(sv_u16[blk * 128 + j]));
    }

    // Vulkan GPU run
    const pipes = [_]c.TfVkSpv{
        spv(&spv_rot_in, 3, @sizeOf(PcRotIn)),
        spv(&spv_matmul, 3, @sizeOf(PcMatmul)),
        spv(&spv_rot_out, 3, @sizeOf(PcRotOut)),
    };
    const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
    defer c.tf_vk_l0_close(vk);

    var p_x: ?*anyopaque = null;
    var p_su: ?*anyopaque = null;
    var p_rot: ?*anyopaque = null;
    var p_tr: ?*anyopaque = null;
    var p_sums: ?*anyopaque = null;
    var p_sv: ?*anyopaque = null;
    var p_y: ?*anyopaque = null;
    const b_x = c.tf_vk_l0_alloc(vk, K * 2, &p_x);
    const b_su = c.tf_vk_l0_alloc(vk, su_bytes.len, &p_su);
    const b_rot = c.tf_vk_l0_alloc(vk, K * 2, &p_rot);
    const b_tr = c.tf_vk_l0_alloc(vk, tr_bytes.len, &p_tr);
    const b_sums = c.tf_vk_l0_alloc(vk, N * 4, &p_sums);
    const b_sv = c.tf_vk_l0_alloc(vk, sv_bytes.len, &p_sv);
    const b_y = c.tf_vk_l0_alloc(vk, N * 2, &p_y);

    @memcpy(@as([*]u8, @ptrCast(p_x.?))[0 .. K * 2], std.mem.sliceAsBytes(x_bf));
    @memcpy(@as([*]u8, @ptrCast(p_su.?))[0..su_bytes.len], su_bytes);
    @memcpy(@as([*]u8, @ptrCast(p_tr.?))[0..tr_bytes.len], tr_bytes);
    @memcpy(@as([*]u8, @ptrCast(p_sv.?))[0..sv_bytes.len], sv_bytes);

    const s_in = c.tf_vk_l0_make_set(vk, 0, &[_]i32{ b_x, b_su, b_rot }, 3);
    const s_mm = c.tf_vk_l0_make_set(vk, 1, &[_]i32{ b_rot, b_tr, b_sums }, 3);
    const s_out = c.tf_vk_l0_make_set(vk, 2, &[_]i32{ b_sums, b_sv, b_y }, 3);

    const pc_in = PcRotIn{ .k = K, .su_signs = 0 };
    const pc_mm = PcMatmul{ .k = K, .n = N, .halves = halves, .tile_k_words = tile_k_words, .tile_n_words = tile_words };
    const pc_out = PcRotOut{ .n = N, .sv_signs = 0 };

    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBegin;
    c.tf_vk_l0_dispatch(vk, 0, s_in, &pc_in, @sizeOf(PcRotIn), K / 128, 1, 1);
    c.tf_vk_l0_dispatch(vk, 1, s_mm, &pc_mm, @sizeOf(PcMatmul), N / 16, 1, 1);
    c.tf_vk_l0_dispatch(vk, 2, s_out, &pc_out, @sizeOf(PcRotOut), N / 128, 1, 1);
    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmit;

    const y_gpu = std.mem.bytesAsSlice(u16, @as([*]u8, @ptrCast(p_y.?))[0 .. N * 2]);
    var exact: usize = 0;
    var max_err: f32 = 0;
    for (0..N) |i| {
        if (y_gpu[i] == y_cpu[i]) exact += 1;
        max_err = @max(max_err, @abs(bf(y_gpu[i]) - bf(y_cpu[i])));
    }
    std.debug.print("EXL3_VK_PARITY ({s}): exact={d}/{d} max|err|={d:.6}\n", .{ prefix, exact, N, max_err });
}

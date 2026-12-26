// The translated engine as a library (C ABI, for Python): persistent GPU buffers in shared storage, so host arrays
// are views of the memory the kernels read and write (no copies), and a rollout of several control steps, forward or
// adjoint, is one command buffer.
//
// State buffers come in two sets; control step t reads set t & 1 and writes set (t + 1) & 1 (qpos, qvel, warm start,
// BAM row), so nothing is copied between steps. Cotangents likewise, backwards: the adjoint of step t reads the
// cotangent set (t + 1) & 1 (of the state after step t) and writes set t & 1. ctrl, the tape and the ctrl gradients
// hold one slice per step of the horizon. Per-step loss cotangents (lossq, lossv: of the state after step t) are
// added on the GPU before step t's adjoint. flags / adj_flags: each world's flags of a call's steps, or-ed (the steps
// overwrite info and adj_info).
import Foundation
import Metal

// A .metallib (compiled offline: build.sh, xcrun metal), or Metal source (.metal) compiled here by the OS's Metal
// framework (no Xcode needed): `#include "prelude.metal"` is resolved next to the source file, then in
// DK_METAL_INCLUDE; the options are build.sh's offline ones (-std=metal3.1 -fno-fast-math).
func dkLoadLibrary(_ dev: MTLDevice, _ path: String) throws -> MTLLibrary {
  if !path.hasSuffix(".metal") { return try dev.makeLibrary(URL: URL(fileURLWithPath: path)) }
  var src = try String(contentsOfFile: path, encoding: .utf8)
  let inc = "#include \"prelude.metal\""
  if src.contains(inc) {
    let dirs = [URL(fileURLWithPath: path).deletingLastPathComponent().path] + (ProcessInfo.processInfo.environment["DK_METAL_INCLUDE"].map { [$0] } ?? [])
    guard let pre = dirs.lazy.compactMap({ try? String(contentsOfFile: $0 + "/prelude.metal", encoding: .utf8) }).first else {
      throw NSError(domain: "dkm", code: 1, userInfo: [NSLocalizedDescriptionKey: "prelude.metal not found next to \(path) or in DK_METAL_INCLUDE"])
    }
    src = src.replacingOccurrences(of: inc, with: pre)
  }
  let o = MTLCompileOptions()
  o.languageVersion = .version3_1
  o.fastMathEnabled = false
  return try dev.makeLibrary(source: src, options: o)
}

// Why the last dkm_create* or dkm_kin_setup failed (dkm_last_error: Python puts it into its exception): the library's
// load or compile error, the kernels and pipelines that could not be made. DK_METAL_DEBUG=1 prints each one as it
// happens (also one that is no failure, such as a fused k_substep that does not fit where the split forward runs).
var dkErrors: [String] = []
func dkNote(_ s: String) {
  dkErrors.append(s)
  if ProcessInfo.processInfo.environment["DK_METAL_DEBUG"] == "1" { FileHandle.standardError.write("dkm: \(s)\n".data(using: .utf8)!) }
}
func dkTryLoad(_ dev: MTLDevice, _ path: String) -> MTLLibrary? {
  do { return try dkLoadLibrary(dev, path) } catch {
    dkNote("library \(path): \(error.localizedDescription)")
    return nil
  }
}
@_cdecl("dkm_last_error")  // (valid until the next call of this function)
public func dkm_last_error() -> UnsafePointer<CChar> {
  free(dkErrorText)
  dkErrorText = strdup(dkErrors.joined(separator: "\n"))
  return UnsafePointer(dkErrorText!)
}
var dkErrorText: UnsafeMutablePointer<CChar>? = nil

final class Engine {
  let dev: MTLDevice, queue: MTLCommandQueue
  let fwd: MTLComputePipelineState?, adj: MTLComputePipelineState, add: MTLComputePipelineState, orr: MTLComputePipelineState
  let nw: Int, nq: Int, nv: Int, nu: Int, maxcon: Int, rec: Int, nsub: Int, horizon: Int, stride: Int
  // com words per world (the engine's COM_WORDS: 3, more with per-world parameters) and the adjoint's gctrl words per
  // world (nu, more where the adjoint also writes the parameters' gradients after the controls)
  var comWords = 3, guWords = 0
  // forward info words per world (4; 6 with capacity_diag) and the contact output cotangent's floats (gcon, bound to
  // k_adjoint at index 14: a contact_grad build's; 0: none)
  var infoWords = 4, gconFloats = 0
  var b: [String: MTLBuffer] = [:]
  var lastGPU = 0.0
  // DK_METAL_SPLIT (default: the split forward where the library has it; 0: k_substep): the forward as the split
  // kernels (k_pre, k_post per substep; Hand records in buffer "work"), as the engine's dk_forward_split (bitwise the
  // fused k_substep's results on Metal too)
  var pre: MTLComputePipelineState? = nil, post: MTLComputePipelineState? = nil
  // worlds per threadgroup of k_substep, k_adjoint, k_pre, k_post (to_metal.py DK_METAL_WPT; k_wpt reports them)
  var wpt = [1, 1, 1, 1]
  // DK_SPLIT_ORDER in the build (to_metal.py DK_METAL_SPLIT_ORDER): k_zero clears its counters before each control step
  var zero: MTLComputePipelineState? = nil, orderOff = 0, orderCount = 0
  // the forest engine's deferred convex pairs (k_pre_a queues them, k_ccd computes them): the queue's counter and pairs
  // after the Hand records and the ordering memory; nil without them
  var preA: MTLComputePipelineState? = nil, ccd: MTLComputePipelineState? = nil, zeroAny: MTLComputePipelineState? = nil
  var cvOff = 0, cvCap = 0
  // a terrain build's raycast kernel (k_terrain_rays: one thread per ray), nil without one
  var rays: MTLComputePipelineState? = nil

  init?(_ lib: String, _ nw: Int, _ nq: Int, _ nv: Int, _ maxcon: Int, _ rec: Int, _ nsub: Int, _ horizon: Int, nu nuIn: Int = -1, com comIn: Int = 3, gu guIn: Int = 0,
        info infoIn: Int = 4, gcon gconIn: Int = 0) {
    dkErrors = []
    guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { dkNote("no Metal device"); return nil }
    guard let l = dkTryLoad(d, lib) else { return nil }
    func pso(_ n: String) -> MTLComputePipelineState? {  // (a kernel the library has whose pipeline fails: the reason on stderr)
      guard let f = l.makeFunction(name: n) else {
        dkNote("no kernel \(n)")
        return nil
      }
      do { return try d.makeComputePipelineState(function: f) } catch {
        dkNote("pipeline \(n): \(error.localizedDescription)")
        return nil
      }
    }
    // k_substep may not fit (its fused state above the threadgroup memory, e.g. the forest G1 at 64 / 192): the split
    // forward is then required (DK_METAL_SPLIT=1)
    // DK_METAL_SPLIT: the split forward by default where the library has its kernels (k_pre, k_post); 0: the fused
    // k_substep; 1: the split forward required
    let splitEnv = ProcessInfo.processInfo.environment["DK_METAL_SPLIT"] ?? ""
    let split = splitEnv == "1" || (splitEnv != "0" && l.makeFunction(name: "k_pre") != nil)
    let f = pso("k_substep")
    guard f != nil || split, let a = pso("k_adjoint"), let ad = pso("k_add"), let o = pso("k_or") else { return nil }
    (dev, queue, fwd, adj, add, orr) = (d, q, f, a, ad, o)
    rays = pso("k_terrain_rays")
    var handBytes = 0, orderBytes = 0
    var uaBytes = 0  // the adjoint's per-world device record (to_metal.py DK_METAL_ADJ_DEVICE; 0: none)
    if let pw = pso("k_wpt"), let wb = d.makeBuffer(length: 32, options: .storageModeShared), let cb = q.makeCommandBuffer(),
       let enc = cb.makeComputeCommandEncoder() {
      enc.setComputePipelineState(pw); enc.setBuffer(wb, offset: 0, index: 0)
      enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
      enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
      let w = wb.contents().bindMemory(to: UInt32.self, capacity: 8)
      wpt = (0..<4).map { max(1, Int(w[$0])) }
      uaBytes = Int(w[4])
    }
    if split {
      guard let p1 = pso("k_pre"), let p2 = pso("k_post"), let ps = pso("k_sizes"),
            let sz = d.makeBuffer(length: 32, options: .storageModeShared), let cb = q.makeCommandBuffer(),
            let enc = cb.makeComputeCommandEncoder() else { return nil }
      enc.setComputePipelineState(ps); enc.setBuffer(sz, offset: 0, index: 0)
      enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
      enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
      let z = sz.contents().bindMemory(to: UInt32.self, capacity: 8)
      handBytes = Int(z[0])
      (pre, post) = (p1, p2)
      if z[7] != 0 {  // the deferred convex pairs' queue: CVQ_PER_WORLD pairs per world
        guard let pa = pso("k_pre_a"), let pc = pso("k_ccd"), let pz = pso("k_zero") else { return nil }
        (preA, ccd, zeroAny, cvCap) = (pa, pc, pz, nw * Int(z[7]))
      }
      if z[4] != 0 {  // counters [SPLIT_MAXSUB][SPLIT_NBUCKET], then order[2][SPLIT_NBUCKET][nw], after the Hand records
        guard let pz = pso("k_zero") else { return nil }
        (zero, orderOff, orderCount) = (pz, nw * handBytes, Int(z[5]) * Int(z[6]))
        orderBytes = (Int(z[5]) + 2 * nw) * Int(z[6]) * 4
      }
    }
    (self.nw, self.nq, self.nv, self.maxcon, self.rec, self.nsub, self.horizon) = (nw, nq, nv, maxcon, rec, nsub, horizon)
    nu = nuIn >= 0 ? nuIn : nv - 6; stride = 2 * nv + 2  // (default: the G1 class, actuators on the hinges)
    comWords = max(comIn, 3); guWords = guIn > 0 ? guIn : nu
    infoWords = max(infoIn, 4); gconFloats = max(gconIn, 0)
    var sizes: [(String, Int)] = [
      ("qpos0", nw * nq), ("qpos1", nw * nq), ("qvel0", nw * nv), ("qvel1", nw * nv), ("warm0", nw * nv), ("warm1", nw * nv),
      ("bam0", nw * stride), ("bam1", nw * stride), ("ctrl", horizon * nw * nu), ("fric", nw), ("com", nw * comWords),
      // ocon: the contact table, 12 words per contact (the forest engine's, with the forces; the G1 engine writes 8)
      ("info", nw * infoWords), ("ocon", nw * maxcon * 12), ("tape", horizon * nw * nsub * rec),
      ("gq0", nw * nq), ("gq1", nw * nq), ("gv0", nw * nv), ("gv1", nw * nv), ("gb0", nw * stride), ("gb1", nw * stride),
      ("gctrl", horizon * nw * guWords), ("lossq", horizon * nw * nq), ("lossv", horizon * nw * nv), ("adj_info", nw),
      ("flags", nw), ("adj_flags", nw), ("work", (nw * handBytes + orderBytes) / 4), ("adj_ua", nw * uaBytes / 4),
      ("gcon", gconFloats)]
    if cvCap > 0 {  // (the counter at cvOff, 16 bytes, then the pairs as int2)
      cvOff = ((nw * handBytes + orderBytes + 15) / 16) * 16
      sizes = sizes.map { $0.0 == "work" ? ("work", (cvOff + 16 + 8 * cvCap) / 4) : $0 }
    }
    for (name, n) in sizes {
      guard let m = d.makeBuffer(length: max(n * 4, 16), options: .storageModeShared) else {
        dkNote("buffer \(name) of \(n * 4) bytes"); return nil
      }
      memset(m.contents(), 0, m.length)
      b[name] = m
    }
  }

  func params(_ iters: Int, _ tape: Bool) -> MTLBuffer {
    var p: [Int32] = [Int32(nw), Int32(iters), Int32(nsub), tape ? 1 : 0, 1, 0]
    return dev.makeBuffer(bytes: &p, length: 24, options: .storageModeShared)!
  }
  func groups(_ enc: MTLComputeCommandEncoder, _ w: Int = 1) {  // w worlds (SIMD groups of 32) per threadgroup
    enc.dispatchThreadgroups(MTLSize(width: (nw + w - 1) / w, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32 * w, height: 1, depth: 1))
  }
  func encodeForward(_ enc: MTLComputeCommandEncoder, _ t: Int, _ p: MTLBuffer) {
    let i = t & 1, o = (t + 1) & 1
    if let pre = pre, let post = post {  // the split forward: per substep k, k_pre then k_post
      let kp = p.contents().bindMemory(to: Int32.self, capacity: 6)
      if let z = zero {
        enc.setComputePipelineState(z); enc.setBuffer(b["work"]!, offset: orderOff, index: 0)
        enc.dispatchThreads(MTLSize(width: orderCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(orderCount, z.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
      }
      for k in 0..<nsub {
        var q: [Int32] = [kp[0], kp[1], kp[2], kp[3], kp[4], Int32(k)]
        let s = k > 0 ? o : i  // the state: the step's inputs at k = 0, then its outputs
        if let pa = preA, let pc = ccd, let pz = zeroAny {  // the deferred convex pairs: queue, then one thread each
          enc.setComputePipelineState(pz); enc.setBuffer(b["work"]!, offset: cvOff, index: 0)
          enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
          enc.setComputePipelineState(pa)
          let ab: [(String, Int)] = [("qpos\(s)", 0), ("qvel\(s)", 0), ("ctrl", t * nw * nu * 4), ("fric", 0), ("com", 0), ("work", 0),
                                     ("work", cvOff + 16), ("work", cvOff), ("tape", t * nw * nsub * rec * 4)]
          for (n, (name, off)) in ab.enumerated() { enc.setBuffer(b[name]!, offset: off, index: n) }
          enc.setBytes(&q, length: 24, index: 9)
          groups(enc, wpt[2])
          enc.setComputePipelineState(pc)
          var kc: Int32 = Int32(cvCap)
          for (n, (name, off)) in [("work", cvOff + 16), ("work", cvOff), ("work", 0), ("fric", 0)].enumerated() {
            enc.setBuffer(b[name]!, offset: off, index: n)
          }
          enc.setBytes(&kc, length: 4, index: 4)
          enc.dispatchThreads(MTLSize(width: cvCap, height: 1, depth: 1),
                              threadsPerThreadgroup: MTLSize(width: min(cvCap, 64), height: 1, depth: 1))
        }
        enc.setComputePipelineState(pre)
        let pb: [(String, Int)] = [("qpos\(s)", 0), ("qvel\(s)", 0), ("ctrl", t * nw * nu * 4), ("fric", 0), ("com", 0), ("work", 0),
                                   ("ocon", 0), ("tape", t * nw * nsub * rec * 4), ("bam\(i)", 0)]
        for (n, (name, off)) in pb.enumerated() { enc.setBuffer(b[name]!, offset: off, index: n) }
        enc.setBytes(&q, length: 24, index: 9)
        groups(enc, wpt[2])
        enc.setComputePipelineState(post)
        let qb: [(String, Int)] = [("qpos\(s)", 0), ("qvel\(s)", 0), ("warm\(s)", 0), ("work", 0), ("qpos\(o)", 0), ("qvel\(o)", 0),
                                   ("warm\(o)", 0), ("info", 0), ("tape", t * nw * nsub * rec * 4), ("bam\(o)", 0)]
        for (n, (name, off)) in qb.enumerated() { enc.setBuffer(b[name]!, offset: off, index: n) }
        enc.setBytes(&q, length: 24, index: 10)
        enc.setBuffer(b["ocon"]!, offset: 0, index: 11)  // (the forest engine's k_post: the contact forces)
        groups(enc, wpt[3])
      }
      return
    }
    enc.setComputePipelineState(fwd!)
    let bufs: [(String, Int)] = [("qpos\(i)", 0), ("qvel\(i)", 0), ("warm\(i)", 0), ("ctrl", t * nw * nu * 4), ("fric", 0), ("com", 0),
                                 ("qpos\(o)", 0), ("qvel\(o)", 0), ("warm\(o)", 0), ("info", 0), ("ocon", 0),
                                 ("tape", t * nw * nsub * rec * 4), ("bam\(i)", 0), ("bam\(o)", 0)]
    for (k, (name, off)) in bufs.enumerated() { enc.setBuffer(b[name]!, offset: off, index: k) }
    enc.setBuffer(p, offset: 0, index: 14)
    groups(enc, wpt[0])
  }
  func encodeAdjoint(_ enc: MTLComputeCommandEncoder, _ t: Int, _ p: MTLBuffer, _ loss: Bool) {
    let o = (t + 1) & 1, i = t & 1   // cotangents of the state after step t (set o) -> of the state before it (set i)
    if loss {
      enc.setComputePipelineState(add)
      for (dst, src, n, per) in [("gq\(o)", "lossq", nw * nq, nw * nq), ("gv\(o)", "lossv", nw * nv, nw * nv)] {
        enc.setBuffer(b[dst]!, offset: 0, index: 0); enc.setBuffer(b[src]!, offset: t * per * 4, index: 1)
        enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(n, add.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
      }
    }
    enc.setComputePipelineState(adj)
    let bufs: [(String, Int)] = [("tape", t * nw * nsub * rec * 4), ("fric", 0), ("com", 0), ("gq\(o)", 0), ("gv\(o)", 0), ("gq\(i)", 0),
                                 ("gv\(i)", 0), ("gctrl", t * nw * guWords * 4), ("adj_info", 0), ("bam\(i)", 0), ("gb\(o)", 0), ("gb\(i)", 0)]
    for (k, (name, off)) in bufs.enumerated() { enc.setBuffer(b[name]!, offset: off, index: k) }
    enc.setBuffer(p, offset: 0, index: 12)
    enc.setBuffer(b["adj_ua"]!, offset: 0, index: 13)  // (used only by a DK_METAL_ADJ_DEVICE build)
    enc.setBuffer(b["gcon"]!, offset: 0, index: 14)    // (used only by a contact_grad build)
    groups(enc, wpt[1])
  }
  // dst |= a step's per-world flags (info's fourth word, or adj_info): the steps of a rollout overwrite them
  func encodeOr(_ enc: MTLComputeCommandEncoder, _ dst: String, _ src: String, _ stride: UInt32, _ off: UInt32) {
    var p: [UInt32] = [stride, off]
    enc.setComputePipelineState(orr)
    enc.setBuffer(b[dst]!, offset: 0, index: 0); enc.setBuffer(b[src]!, offset: 0, index: 1); enc.setBytes(&p, length: 8, index: 2)
    enc.dispatchThreads(MTLSize(width: nw, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(nw, orr.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
  }
  func submit(_ body: (MTLComputeCommandEncoder) -> Void) -> Int32 {
    guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return 1 }
    body(enc)
    enc.endEncoding()
    cb.commit(); cb.waitUntilCompleted()
    lastGPU = cb.gpuEndTime - cb.gpuStartTime
    return cb.error == nil ? 0 : 2
  }
}

func eng(_ h: UnsafeMutableRawPointer) -> Engine { Unmanaged<Engine>.fromOpaque(h).takeUnretainedValue() }

@_cdecl("dkm_rays")  // a terrain build's rays: n origins and directions (3 floats each, host memory) -> distances, normals
public func dkm_rays(_ h: UnsafeMutableRawPointer, _ n: Int32, _ pnt: UnsafePointer<Float>, _ vec: UnsafePointer<Float>,
                     _ maxd: Float, _ dist: UnsafeMutablePointer<Float>, _ nrm: UnsafeMutablePointer<Float>) -> Int32 {
  let e = eng(h)
  guard let pr = e.rays else { return 4 }
  let k = Int(n)
  if k <= 0 { return 0 }
  guard let bp = e.dev.makeBuffer(bytes: pnt, length: 12 * k, options: .storageModeShared),
        let bv = e.dev.makeBuffer(bytes: vec, length: 12 * k, options: .storageModeShared),
        let bd = e.dev.makeBuffer(length: 4 * k, options: .storageModeShared),
        let bn = e.dev.makeBuffer(length: 12 * k, options: .storageModeShared) else { return 1 }
  var kr: (Int32, Float) = (n, maxd)
  let rc = e.submit { enc in
    enc.setComputePipelineState(pr)
    for (i, b) in [bp, bv, bd, bn].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    enc.setBytes(&kr, length: 8, index: 4)
    enc.dispatchThreads(MTLSize(width: k, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: min(k, pr.maxTotalThreadsPerThreadgroup, 128), height: 1, depth: 1))
  }
  memcpy(dist, bd.contents(), 4 * k); memcpy(nrm, bn.contents(), 12 * k)
  return rc
}

@_cdecl("dkm_create")
public func dkm_create(_ lib: UnsafePointer<CChar>, _ nw: Int32, _ nq: Int32, _ nv: Int32, _ maxcon: Int32, _ rec: Int32,
                       _ nsub: Int32, _ horizon: Int32) -> UnsafeMutableRawPointer? {
  guard let e = Engine(String(cString: lib), Int(nw), Int(nq), Int(nv), Int(maxcon), Int(rec), Int(nsub), Int(horizon)) else { return nil }
  return Unmanaged.passRetained(e).toOpaque()
}
@_cdecl("dkm_create_nu")  // dkm_create with the model's actuator count (models whose actuators are not nv - 6)
public func dkm_create_nu(_ lib: UnsafePointer<CChar>, _ nw: Int32, _ nq: Int32, _ nv: Int32, _ nu: Int32, _ maxcon: Int32,
                          _ rec: Int32, _ nsub: Int32, _ horizon: Int32) -> UnsafeMutableRawPointer? {
  guard let e = Engine(String(cString: lib), Int(nw), Int(nq), Int(nv), Int(maxcon), Int(rec), Int(nsub), Int(horizon), nu: Int(nu)) else { return nil }
  return Unmanaged.passRetained(e).toOpaque()
}
@_cdecl("dkm_create_ex")  // dkm_create_nu with the com words per world and the adjoint's gctrl words per world
public func dkm_create_ex(_ lib: UnsafePointer<CChar>, _ nw: Int32, _ nq: Int32, _ nv: Int32, _ nu: Int32, _ maxcon: Int32,
                          _ rec: Int32, _ nsub: Int32, _ horizon: Int32, _ com: Int32, _ gu: Int32) -> UnsafeMutableRawPointer? {
  guard let e = Engine(String(cString: lib), Int(nw), Int(nq), Int(nv), Int(maxcon), Int(rec), Int(nsub), Int(horizon), nu: Int(nu),
                       com: Int(com), gu: Int(gu)) else { return nil }
  return Unmanaged.passRetained(e).toOpaque()
}
@_cdecl("dkm_create_ex2")  // dkm_create_ex with the forward info's words per world and the gcon buffer's floats
public func dkm_create_ex2(_ lib: UnsafePointer<CChar>, _ nw: Int32, _ nq: Int32, _ nv: Int32, _ nu: Int32, _ maxcon: Int32,
                           _ rec: Int32, _ nsub: Int32, _ horizon: Int32, _ com: Int32, _ gu: Int32, _ info: Int32,
                           _ gcon: Int32) -> UnsafeMutableRawPointer? {
  guard let e = Engine(String(cString: lib), Int(nw), Int(nq), Int(nv), Int(maxcon), Int(rec), Int(nsub), Int(horizon), nu: Int(nu),
                       com: Int(com), gu: Int(gu), info: Int(info), gcon: Int(gcon)) else { return nil }
  return Unmanaged.passRetained(e).toOpaque()
}
@_cdecl("dkm_destroy")
public func dkm_destroy(_ h: UnsafeMutableRawPointer) { Unmanaged<Engine>.fromOpaque(h).release() }
@_cdecl("dkm_buffer")  // the memory of a buffer by name (float32, or int32 for info / adj_info); nil if unknown
public func dkm_buffer(_ h: UnsafeMutableRawPointer, _ name: UnsafePointer<CChar>) -> UnsafeMutableRawPointer? {
  eng(h).b[String(cString: name)]?.contents()
}
@_cdecl("dkm_forward")  // control steps t0 .. t1 - 1 in one command buffer
public func dkm_forward(_ h: UnsafeMutableRawPointer, _ t0: Int32, _ t1: Int32, _ iterations: Int32, _ tape: Int32) -> Int32 {
  let e = eng(h)
  if t0 < 0 || t1 > e.horizon || t0 >= t1 { return 3 }
  let p = e.params(Int(iterations), tape != 0)
  memset(e.b["flags"]!.contents(), 0, e.nw * 4)
  return e.submit { enc in for t in Int(t0)..<Int(t1) { e.encodeForward(enc, t, p); e.encodeOr(enc, "flags", "info", UInt32(e.infoWords), 3) } }
}
@_cdecl("dkm_adjoint")  // the adjoints of steps t1 - 1 .. t0 in one command buffer; loss: add lossq / lossv per step
public func dkm_adjoint(_ h: UnsafeMutableRawPointer, _ t0: Int32, _ t1: Int32, _ loss: Int32) -> Int32 {
  let e = eng(h)
  if t0 < 0 || t1 > e.horizon || t0 >= t1 { return 3 }
  let p = e.params(0, true)
  memset(e.b["adj_flags"]!.contents(), 0, e.nw * 4)
  return e.submit { enc in
    for t in stride(from: Int(t1) - 1, through: Int(t0), by: -1) { e.encodeAdjoint(enc, t, p, loss != 0); e.encodeOr(enc, "adj_flags", "adj_info", 1, 0) }
  }
}
@_cdecl("dkm_last_gpu_seconds")
public func dkm_last_gpu_seconds(_ h: UnsafeMutableRawPointer) -> Double { eng(h).lastGPU }


// The kinematics outputs (gen_source.py --kinematics: k_kin, k_kin_vjp of nablaengine.g1_engine.kinematics) on buffers
// of their own: inputs kin_q, kin_v, kin_com; outputs kin_qn, kin_xpos, kin_xquat, kin_cvel, kin_sc; the VJP's
// cotangents g_qn .. g_sc and the added kin_gqin / kin_gvin -> kin_gq, kin_gv. One world per threadgroup.
var kinPSO: [UnsafeMutableRawPointer: (MTLComputePipelineState, MTLComputePipelineState)] = [:]

extension Engine {
  func kinSetup(_ lib: String, _ nb: Int) -> Int32 {
    dkErrors = []
    guard let l = dkTryLoad(dev, lib) else { return 1 }
    guard let f = l.makeFunction(name: "k_kin"), let g = l.makeFunction(name: "k_kin_vjp") else { dkNote("no kernel k_kin, k_kin_vjp"); return 1 }
    let pf: MTLComputePipelineState, pg: MTLComputePipelineState
    do { (pf, pg) = (try dev.makeComputePipelineState(function: f), try dev.makeComputePipelineState(function: g)) } catch {
      dkNote("pipeline k_kin, k_kin_vjp: \(error.localizedDescription)")
      return 1
    }
    let sizes: [(String, Int)] = [("kin_q", nw * nq), ("kin_v", nw * nv), ("kin_com", nw * comWords), ("kin_qn", nw * nq), ("kin_xpos", nw * nb * 3),
                                  ("kin_xquat", nw * nb * 4), ("kin_cvel", nw * nb * 6), ("kin_sc", nw * nb * 3), ("g_qn", nw * nq),
                                  ("g_xpos", nw * nb * 3), ("g_xquat", nw * nb * 4), ("g_cvel", nw * nb * 6), ("g_sc", nw * nb * 3),
                                  ("kin_gqin", nw * nq), ("kin_gvin", nw * nv), ("kin_gq", nw * nq), ("kin_gv", nw * nv)]
    for (name, n) in sizes {
      guard let m = dev.makeBuffer(length: max(n * 4, 16), options: .storageModeShared) else { return 2 }
      memset(m.contents(), 0, m.length)
      b[name] = m
    }
    kinPSO[Unmanaged.passUnretained(self).toOpaque()] = (pf, pg)
    return 0
  }
  func kinRun(_ n: Int, _ vjp: Bool) -> Int32 {
    guard let (pf, pg) = kinPSO[Unmanaged.passUnretained(self).toOpaque()], n >= 1, n <= nw else { return 3 }
    var p: [Int32] = [Int32(n), 0, 0, 0, 0, 0]
    return submit { enc in
      let names = vjp ? ["kin_q", "kin_v", "kin_com", "g_qn", "g_xpos", "g_xquat", "g_cvel", "g_sc", "kin_gqin", "kin_gvin", "kin_gq", "kin_gv"]
                      : ["kin_q", "kin_v", "kin_com", "kin_qn", "kin_xpos", "kin_xquat", "kin_cvel", "kin_sc"]
      enc.setComputePipelineState(vjp ? pg : pf)
      for (k, name) in names.enumerated() { enc.setBuffer(b[name]!, offset: 0, index: k) }
      enc.setBytes(&p, length: 24, index: names.count)
      enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
  }
}
@_cdecl("dkm_kin_setup")  // the kinematics kernels of a metallib built with gen_source.py --kinematics; nb: the model's bodies
public func dkm_kin_setup(_ h: UnsafeMutableRawPointer, _ lib: UnsafePointer<CChar>, _ nb: Int32) -> Int32 {
  eng(h).kinSetup(String(cString: lib), Int(nb))
}
@_cdecl("dkm_kinematics")  // k_kin on the first n worlds of kin_q / kin_v / kin_com
public func dkm_kinematics(_ h: UnsafeMutableRawPointer, _ n: Int32) -> Int32 { eng(h).kinRun(Int(n), false) }
@_cdecl("dkm_kinematics_vjp")  // k_kin_vjp on the first n worlds (kin_gqin / kin_gvin are added: zero them for none)
public func dkm_kinematics_vjp(_ h: UnsafeMutableRawPointer, _ n: Int32) -> Int32 { eng(h).kinRun(Int(n), true) }

// cbtrace: GPU timestamps and dispatch accounting for the Metal benchmark
// campaign (benchmarks/metal/campaign).
//
// Load before any Metal use (trace.load(), first thing in a worker process).
// Its constructor swizzles the concrete classes of the default device's
// command buffer, compute and blit encoders, which MLX and torch's MPS backend
// both encode through.
//
//   * every committed command buffer: GPUStartTime/GPUEndTime and the host
//     time of its commit (host time base, seconds = CACurrentMediaTime), kept
//     in memory until bt_cb_take() moves them out;
//   * compute dispatches (direct, threads, indirect) and blit fills/copies,
//     counted, with each dispatch's pipeline function name appended to a name
//     log that bt_names_take() moves out;
//   * bt_now(): CACurrentMediaTime(), the clock the GPU times are in;
//   * bt_thermal(): NSProcessInfo.thermalState (0 nominal .. 3 critical).
//
// trace.py builds it on first use:
//   clang -dynamiclib -fobjc-arc -O2 -framework Metal -framework Foundation \
//     -framework QuartzCore cbtrace.m -o libcbtrace.dylib
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

// Completed command buffers, FIFO.
#define CB_CAP (1 << 20)
static double* cb_start;
static double* cb_end;
static double* cb_commit;
static long cb_head = 0, cb_tail = 0, cb_dropped = 0;

static long g_dispatch = 0, g_blit = 0, g_psos = 0;
// Runtime switches: name logging on dispatch/blit hooks, and the per-commit
// completion handler that records GPU times.  Off, a hook only forwards.
static volatile int g_counting = 1, g_cb = 1, g_serialize = 0;
// Serialization of command buffers per queue (pipelined timing): a command
// buffer made while it is on waits, before its first command, for the
// previous such buffer of its queue to finish, and signals its own number
// when it finishes; consecutive calls then never overlap on the GPU.
static NSMapTable* q_events;   // queue -> MTLEvent
static NSMapTable* q_counts;   // queue -> NSNumber (buffers numbered so far)
static NSMapTable* cb_values;  // command buffer -> NSNumber (its number)
static long g_serialized = 0;
__attribute__((visibility("default"))) void bt_set_serialize(int on) { g_serialize = on; }
__attribute__((visibility("default"))) long bt_serialized(void) { return g_serialized; }
__attribute__((visibility("default"))) void bt_set_counting(int on) { g_counting = on; }
__attribute__((visibility("default"))) void bt_set_cb(int on) { g_cb = on; }
__attribute__((visibility("default"))) long bt_psos_created(void) { return __atomic_load_n(&g_psos, __ATOMIC_SEQ_CST); }
#define NAME_CAP (1 << 22)
static char* name_log;
static long name_len = 0, name_dropped = 0;

static NSMutableDictionary<NSValue*, NSString*>* pso_names;
static __thread __unsafe_unretained NSString* cur_name;

__attribute__((visibility("default"))) double bt_now(void) { return CACurrentMediaTime(); }

__attribute__((visibility("default"))) int bt_thermal(void) {
  return (int)[[NSProcessInfo processInfo] thermalState];
}

__attribute__((visibility("default"))) long bt_cb_take(double* s, double* e, double* c, long cap) {
  pthread_mutex_lock(&g_lock);
  long n = 0;
  while (cb_tail < cb_head && n < cap) {
    long i = cb_tail % CB_CAP;
    s[n] = cb_start[i];
    e[n] = cb_end[i];
    c[n] = cb_commit[i];
    n++;
    cb_tail++;
  }
  pthread_mutex_unlock(&g_lock);
  return n;
}

__attribute__((visibility("default"))) long bt_cb_pending(void) {
  pthread_mutex_lock(&g_lock);
  long n = cb_head - cb_tail;
  pthread_mutex_unlock(&g_lock);
  return n;
}

__attribute__((visibility("default"))) long bt_cb_dropped(void) { return cb_dropped; }

__attribute__((visibility("default"))) void bt_counts_reset(void) {
  pthread_mutex_lock(&g_lock);
  g_dispatch = 0;
  g_blit = 0;
  name_len = 0;
  name_dropped = 0;
  pthread_mutex_unlock(&g_lock);
}

__attribute__((visibility("default"))) long bt_dispatches(void) { return __atomic_load_n(&g_dispatch, __ATOMIC_SEQ_CST); }
__attribute__((visibility("default"))) long bt_blits(void) { return __atomic_load_n(&g_blit, __ATOMIC_SEQ_CST); }
__attribute__((visibility("default"))) long bt_names_dropped(void) { return name_dropped; }

// Copies the name log (';'-separated, '|' for a blit) into buf and clears it.
__attribute__((visibility("default"))) long bt_names_take(char* buf, long cap) {
  pthread_mutex_lock(&g_lock);
  long n = name_len < cap - 1 ? name_len : cap - 1;
  memcpy(buf, name_log, n);
  buf[n] = 0;
  name_len = 0;
  pthread_mutex_unlock(&g_lock);
  return n;
}

static void log_name(const char* u) {
  size_t ul = strlen(u);
  pthread_mutex_lock(&g_lock);
  if (name_len + ul + 2 < NAME_CAP) {
    memcpy(name_log + name_len, u, ul);
    name_len += ul;
    name_log[name_len++] = ';';
  } else {
    name_dropped++;
  }
  pthread_mutex_unlock(&g_lock);
}

static IMP orig_commit;
static void signal_if_numbered(id self) {
  pthread_mutex_lock(&g_lock);
  NSNumber* v = [cb_values objectForKey:self];
  id ev = nil;
  if (v) {
    [cb_values removeObjectForKey:self];
    ev = [q_events objectForKey:[(id<MTLCommandBuffer>)self commandQueue]];
  }
  pthread_mutex_unlock(&g_lock);
  if (v && ev) [(id<MTLCommandBuffer>)self encodeSignalEvent:ev value:[v unsignedLongLongValue]];
}

static void my_commit(id self, SEL cmd) {
  signal_if_numbered(self);
  if (!g_cb) {
    ((void (*)(id, SEL))orig_commit)(self, cmd);
    return;
  }
  const double committed = CACurrentMediaTime();
  [(id<MTLCommandBuffer>)self addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    const double s = cb.GPUStartTime, e = cb.GPUEndTime;
    pthread_mutex_lock(&g_lock);
    if (cb_head - cb_tail < CB_CAP) {
      long i = cb_head % CB_CAP;
      cb_start[i] = s;
      cb_end[i] = e;
      cb_commit[i] = committed;
      cb_head++;
    } else {
      cb_dropped++;
    }
    pthread_mutex_unlock(&g_lock);
  }];
  ((void (*)(id, SEL))orig_commit)(self, cmd);
}

static void note_dispatch(void) {
  if (!g_counting) return;
  __atomic_add_fetch(&g_dispatch, 1, __ATOMIC_SEQ_CST);
  NSString* n = cur_name ?: @"?";
  log_name([n UTF8String]);
}

typedef void (*SizeSize)(id, SEL, MTLSize, MTLSize);
typedef void (*Indirect)(id, SEL, id, NSUInteger, MTLSize);
typedef void (*SetPso)(id, SEL, id);
#define SLOTS 8
static Class s_cls[SLOTS];
static SizeSize s_tg[SLOTS], s_th[SLOTS];
static Indirect s_ind[SLOTS];
static SetPso s_pso[SLOTS];
static int s_n = 0;
static int slot_of(id obj) {
  for (Class c = object_getClass(obj); c; c = class_getSuperclass(c))
    for (int i = 0; i < s_n; i++)
      if (s_cls[i] == c) return i;
  return -1;
}
static void h_tg(id s, SEL c, MTLSize a, MTLSize b) { note_dispatch(); s_tg[slot_of(s)](s, c, a, b); }
static void h_th(id s, SEL c, MTLSize a, MTLSize b) { note_dispatch(); s_th[slot_of(s)](s, c, a, b); }
static void h_ind(id s, SEL c, id buf, NSUInteger off, MTLSize b) {
  note_dispatch();
  s_ind[slot_of(s)](s, c, buf, off, b);
}
static void h_pso(id s, SEL c, id pso) {
  if (!g_counting) {
    s_pso[slot_of(s)](s, c, pso);
    return;
  }
  pthread_mutex_lock(&g_lock);
  NSString* n = pso_names[[NSValue valueWithPointer:(__bridge const void*)pso]];
  if (!n) {
    n = [NSString stringWithFormat:@"pso:%@", [pso label] ?: @"?"];
    pso_names[[NSValue valueWithPointer:(__bridge const void*)pso]] = n;
  }
  pthread_mutex_unlock(&g_lock);
  cur_name = n;
  s_pso[slot_of(s)](s, c, pso);
}

typedef void (*Fill)(id, SEL, id, NSRange, uint8_t);
typedef void (*Copy)(id, SEL, id, NSUInteger, id, NSUInteger, NSUInteger);
static Fill o_fill;
static Copy o_copy;
static void h_fill(id s, SEL c, id b, NSRange r, uint8_t v) {
  if (g_counting) {
    __atomic_add_fetch(&g_blit, 1, __ATOMIC_SEQ_CST);
    log_name("|fill");
  }
  o_fill(s, c, b, r, v);
}
static void h_copy(id s, SEL c, id a, NSUInteger ao, id b, NSUInteger bo, NSUInteger n) {
  if (g_counting) {
    __atomic_add_fetch(&g_blit, 1, __ATOMIC_SEQ_CST);
    log_name("|copy");
  }
  o_copy(s, c, a, ao, b, bo, n);
}

// Pipeline creation: remember each pipeline's function name.
static IMP orig_new_fn_err, orig_new_desc, orig_new_fn_refl;
static void remember(id pso, NSString* name) {
  __atomic_add_fetch(&g_psos, 1, __ATOMIC_SEQ_CST);
  if (!pso || !name) return;
  pthread_mutex_lock(&g_lock);
  pso_names[[NSValue valueWithPointer:(__bridge const void*)pso]] = name;
  pthread_mutex_unlock(&g_lock);
}
static id my_new_fn_err(id self, SEL cmd, id fn, NSError** err) {
  id pso = ((id (*)(id, SEL, id, NSError**))orig_new_fn_err)(self, cmd, fn, err);
  remember(pso, [fn name]);
  return pso;
}
static id my_new_fn_refl(id self, SEL cmd, id fn, MTLPipelineOption o, MTLAutoreleasedComputePipelineReflection* r,
                         NSError** err) {
  id pso = ((id (*)(id, SEL, id, MTLPipelineOption, MTLAutoreleasedComputePipelineReflection*, NSError**))
                orig_new_fn_refl)(self, cmd, fn, o, r, err);
  remember(pso, [fn name]);
  return pso;
}
static id my_new_desc(id self, SEL cmd, MTLComputePipelineDescriptor* d, MTLPipelineOption o,
                      MTLAutoreleasedComputePipelineReflection* r, NSError** err) {
  id pso = ((id (*)(id, SEL, id, MTLPipelineOption, MTLAutoreleasedComputePipelineReflection*, NSError**))orig_new_desc)(
      self, cmd, d, o, r, err);
  remember(pso, [[d computeFunction] name]);
  return pso;
}

static id number_cb(id cb, id queue) {
  if (!g_serialize || !cb) return cb;
  pthread_mutex_lock(&g_lock);
  id ev = [q_events objectForKey:queue];
  if (!ev) {
    ev = [[(id<MTLCommandQueue>)queue device] newEvent];
    [q_events setObject:ev forKey:queue];
  }
  unsigned long long n = [[q_counts objectForKey:queue] unsignedLongLongValue] + 1;
  [q_counts setObject:@(n) forKey:queue];
  [cb_values setObject:@(n) forKey:cb];
  g_serialized++;
  pthread_mutex_unlock(&g_lock);
  [(id<MTLCommandBuffer>)cb encodeWaitForEvent:ev value:n - 1];
  return cb;
}
static IMP o_qcb, o_qcbu, o_qcbd;
static id h_qcb(id s, SEL c) { return number_cb(((id (*)(id, SEL))o_qcb)(s, c), s); }
static id h_qcbu(id s, SEL c) { return number_cb(((id (*)(id, SEL))o_qcbu)(s, c), s); }
static id h_qcbd(id s, SEL c, id d) { return number_cb(((id (*)(id, SEL, id))o_qcbd)(s, c, d), s); }

static IMP swap(Class cls, SEL sel, IMP imp) {
  Method m = class_getInstanceMethod(cls, sel);
  if (!m) return NULL;
  if (class_addMethod(cls, sel, imp, method_getTypeEncoding(m))) return method_getImplementation(m);
  return method_setImplementation(m, imp);
}

static void hook_compute(Class cls) {
  for (int i = 0; i < s_n; i++)
    if (s_cls[i] == cls) return;
  // A subclass that inherits an already hooked method is covered through its
  // superclass's slot (slot_of walks the class chain); hooking it again would
  // record the hook as its own original and recurse.  Such a class is left as
  // it is, whichever of the four methods it inherits hooked: a method it
  // overrides itself then goes uncounted (dispatch counts only; command
  // buffers are hooked separately).
  IMP mine[] = {(IMP)h_tg, (IMP)h_th, (IMP)h_ind, (IMP)h_pso};
  SEL sels[] = {@selector(dispatchThreadgroups:threadsPerThreadgroup:),
                @selector(dispatchThreads:threadsPerThreadgroup:),
                @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:),
                @selector(setComputePipelineState:)};
  for (int k = 0; k < 4; k++) {
    if (class_getMethodImplementation(cls, sels[k]) == mine[k]) {
      fprintf(stderr, "cbtrace: %s inherits a hooked encoder method; not hooked again\n", class_getName(cls));
      return;
    }
  }
  int i = s_n++;
  s_cls[i] = cls;
  s_tg[i] = (SizeSize)swap(cls, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)h_tg);
  s_th[i] = (SizeSize)swap(cls, @selector(dispatchThreads:threadsPerThreadgroup:), (IMP)h_th);
  s_ind[i] = (Indirect)swap(
      cls, @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:), (IMP)h_ind);
  s_pso[i] = (SetPso)swap(cls, @selector(setComputePipelineState:), (IMP)h_pso);
}

__attribute__((constructor)) static void bt_init(void) {
  cb_start = calloc(CB_CAP, sizeof(double));
  cb_end = calloc(CB_CAP, sizeof(double));
  cb_commit = calloc(CB_CAP, sizeof(double));
  name_log = calloc(NAME_CAP, 1);
  pso_names = [NSMutableDictionary new];
  q_events = [NSMapTable strongToStrongObjectsMapTable];
  q_counts = [NSMapTable strongToStrongObjectsMapTable];
  cb_values = [NSMapTable weakToStrongObjectsMapTable];
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    Class cbc = object_getClass(cb);
    Class qc = object_getClass(q);
    o_qcb = swap(qc, @selector(commandBuffer), (IMP)h_qcb);
    o_qcbu = swap(qc, @selector(commandBufferWithUnretainedReferences), (IMP)h_qcbu);
    o_qcbd = swap(qc, @selector(commandBufferWithDescriptor:), (IMP)h_qcbd);
    orig_commit = swap(cbc, @selector(commit), (IMP)my_commit);
    id<MTLCommandBuffer> cb2 = [q commandBufferWithUnretainedReferences];
    if (object_getClass(cb2) != cbc) swap(object_getClass(cb2), @selector(commit), (IMP)my_commit);
    id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
    Class c1 = object_getClass(e1);
    [e1 endEncoding];
    id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    Class c2 = object_getClass(e2);
    [e2 endEncoding];
    hook_compute(c1);
    hook_compute(c2);
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    Class bc = object_getClass(b);
    [b endEncoding];
    IMP p;
    if ((p = swap(bc, @selector(fillBuffer:range:value:), (IMP)h_fill))) o_fill = (Fill)p;
    if ((p = swap(bc, @selector(copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:), (IMP)h_copy)))
      o_copy = (Copy)p;
    Class dc = object_getClass(dev);
    orig_new_fn_err = swap(dc, @selector(newComputePipelineStateWithFunction:error:), (IMP)my_new_fn_err);
    orig_new_fn_refl =
        swap(dc, @selector(newComputePipelineStateWithFunction:options:reflection:error:), (IMP)my_new_fn_refl);
    orig_new_desc =
        swap(dc, @selector(newComputePipelineStateWithDescriptor:options:reflection:error:), (IMP)my_new_desc);
    fprintf(stderr, "cbtrace: hooked %s %s %s %s %s\n", class_getName(cbc), class_getName(c1), class_getName(c2),
            class_getName(bc), class_getName(dc));
  }
}

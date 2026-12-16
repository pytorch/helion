// The GPU's performance state and energy, from IOReport's "GPU Stats" and "Energy Model" channels
// (no root needed), for the Track 4 driver's monitor (monitor.py): how long the GPU spent in each
// of its performance states (GPUPH: OFF, then P1..P15, the GPU performance controller's states,
// P15 the fastest) and in each thermal-management cap (GPU_CLTM: a state the closed-loop thermal
// manager imposes, or NO_CLTM), and the energy it used ("GPU Energy"), between two calls of
// gs_take().
//
//   gs_open()          subscribes; 0 on success, -1 when the channels are not there.
//   gs_take(out, cap)  samples and writes the change since the previous call (the first call
//                      after gs_open: since gs_open) to out, GS_LEN doubles, each state found
//                      by its name:
//                        out[0]        seconds the GPUPH states account for
//                        out[1]        seconds in OFF
//                        out[2..16]    seconds in P1..P15
//                        out[17]       seconds under a CLTM cap (every GPU_CLTM state but
//                                      NO_CLTM)
//                        out[18]       1 when the sample had the GPUPH channel, else 0
//                        out[19]       1 when it had the GPU_CLTM channel, else 0
//                        out[20]       joules the GPU used ("GPU Energy", by its unit label)
//                        out[21]       1 when it had the GPU Energy channel, else 0
//                      returns GS_LEN, or -1 (not open, cap too small, no sample).
#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <string.h>

#define GS_LEN 22
#define GS_MAX_P 15

typedef struct __IOReportSubscriptionCF *IOReportSubscriptionRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t,
                                                          uint64_t, uint64_t);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *, CFMutableDictionaryRef,
                                                          CFMutableDictionaryRef *, uint64_t,
                                                          CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef, CFMutableDictionaryRef,
                                             CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
extern void IOReportMergeChannels(CFMutableDictionaryRef, CFMutableDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t *);
extern int IOReportStateGetCount(CFDictionaryRef);
extern int64_t IOReportStateGetResidency(CFDictionaryRef, int);
extern CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef, int);

static IOReportSubscriptionRef sub;
static CFMutableDictionaryRef channels;
static CFDictionaryRef last;
static double tick_s;

static int is(CFStringRef s, const char *want) {
  char buf[128];
  return s && CFStringGetCString(s, buf, sizeof buf, kCFStringEncodingUTF8) &&
         strcmp(buf, want) == 0;
}

// Joules per count of an energy channel's unit label (mJ, uJ, nJ), or 0 for another label.
static double joules(CFStringRef unit) {
  if (is(unit, "mJ")) return 1e-3;
  if (is(unit, "uJ") || is(unit, "\xc2\xb5J")) return 1e-6;
  if (is(unit, "nJ")) return 1e-9;
  return 0.0;
}

// The performance state a GPUPH state's name stands for: 0 for OFF, k for "Pk" (1..GS_MAX_P),
// -1 for any other name.
static int pstate(CFStringRef s) {
  char buf[32];
  if (!s || !CFStringGetCString(s, buf, sizeof buf, kCFStringEncodingUTF8)) return -1;
  if (strcmp(buf, "OFF") == 0) return 0;
  if (buf[0] != 'P' || buf[1] < '1' || buf[1] > '9') return -1;
  int k = 0;
  for (const char *c = buf + 1; *c; c++) {
    if (*c < '0' || *c > '9') return -1;
    k = 10 * k + (*c - '0');
  }
  return k <= GS_MAX_P ? k : -1;
}

__attribute__((visibility("default"))) int gs_open(void) {
  if (sub) return 0;
  mach_timebase_info_data_t timebase;
  mach_timebase_info(&timebase);
  tick_s = (double)timebase.numer / (double)timebase.denom * 1e-9;  // codespell:ignore numer
  CFMutableDictionaryRef all = IOReportCopyChannelsInGroup(CFSTR("GPU Stats"), NULL, 0, 0, 0);
  if (!all) return -1;
  CFMutableDictionaryRef energy =
      IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
  if (energy) {
    IOReportMergeChannels(all, energy, NULL);
    CFRelease(energy);
  }
  CFMutableDictionaryRef subscribed = NULL;
  sub = IOReportCreateSubscription(NULL, all, &subscribed, 0, NULL);
  CFRelease(all);
  if (!sub || !subscribed) {
    sub = NULL;
    return -1;
  }
  channels = subscribed;
  last = IOReportCreateSamples(sub, channels, NULL);
  return last ? 0 : -1;
}

__attribute__((visibility("default"))) int gs_take(double *out, int cap) {
  if (!sub || !last || cap < GS_LEN) return -1;
  CFDictionaryRef now = IOReportCreateSamples(sub, channels, NULL);
  if (!now) return -1;
  CFDictionaryRef delta = IOReportCreateSamplesDelta(last, now, NULL);
  if (!delta) {
    // The baseline stays the previous sample, as the caller's clock does.
    CFRelease(now);
    return -1;
  }
  CFRelease(last);
  last = now;
  for (int i = 0; i < GS_LEN; i++) out[i] = 0.0;
  CFArrayRef items = CFDictionaryGetValue(delta, CFSTR("IOReportChannels"));
  for (CFIndex i = 0; items && i < CFArrayGetCount(items); i++) {
    CFDictionaryRef c = CFArrayGetValueAtIndex(items, i);
    CFStringRef group = IOReportChannelGetSubGroup(c);
    CFStringRef name = IOReportChannelGetChannelName(c);
    if (is(group, "GPU Performance States") && is(name, "GPUPH")) {
      out[18] = 1.0;
      int n = IOReportStateGetCount(c);
      for (int k = 0; k < n; k++) {
        double s = (double)IOReportStateGetResidency(c, k) * tick_s;
        int p = pstate(IOReportStateGetNameForIndex(c, k));
        out[0] += s;
        if (p >= 0) out[1 + p] += s;
      }
    } else if (is(name, "GPU Energy")) {
      double scale = joules(IOReportChannelGetUnitLabel(c));
      if (scale > 0) {
        out[21] = 1.0;
        out[20] += (double)IOReportSimpleGetIntegerValue(c, NULL) * scale;
      }
    } else if (is(group, "CLTM-induced GPU Performance States") && is(name, "GPU_CLTM")) {
      out[19] = 1.0;
      int n = IOReportStateGetCount(c);
      for (int k = 0; k < n; k++)
        if (!is(IOReportStateGetNameForIndex(c, k), "NO_CLTM"))
          out[17] += (double)IOReportStateGetResidency(c, k) * tick_s;
    }
  }
  CFRelease(delta);
  return GS_LEN;
}

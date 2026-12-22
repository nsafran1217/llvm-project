; RUN: llc -mtriple=ia64-unknown-linux-gnu -O2 -verify-machineinstrs \
; RUN:   -pass-remarks-analysis=pipeliner -o /dev/null < %s 2>&1 | FileCheck %s

; buf[0] = *seed, buf[i] = buf[i - 1], *seed = buf[n - 1] for 16-byte
; elements: libstdc++'s __uninitialized_construct_buf_dispatch::__ucr, which
; std::stable_sort fills its buffer with. The loads and stores of each inlined
; memcpy are in a scope of their own, which holds within one copy only: a copy
; reads what the copy in the iteration before stored. Scheduled as if it did
; not, at II 1, the loads of one iteration went ahead of the stores of the one
; before, and *seed got a stale value.

; CHECK: Schedule found with Initiation Interval: 2, MaxStageCount: 1
define void @ucr(ptr %buf, i64 %n, ptr %seed) {
entry:
  %bytes = shl i64 %n, 4
  %last = getelementptr inbounds i8, ptr %buf, i64 %bytes
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %buf, ptr align 8 %seed, i64 16, i1 false)
  %one = icmp eq i64 %n, 1
  br i1 %one, label %exit, label %pre

pre:
  %cur0 = getelementptr inbounds nuw i8, ptr %buf, i64 16
  br label %loop

loop:
  %cur = phi ptr [ %cur.next, %loop ], [ %cur0, %pre ]
  %prev = phi ptr [ %prev.next, %loop ], [ %buf, %pre ]
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %cur, ptr align 8 %prev, i64 16, i1 false)
  %prev.next = getelementptr inbounds nuw i8, ptr %prev, i64 16
  %cur.next = getelementptr inbounds nuw i8, ptr %cur, i64 16
  %done = icmp eq ptr %cur.next, %last
  br i1 %done, label %exit, label %loop

exit:
  %p = phi ptr [ %buf, %entry ], [ %prev.next, %loop ]
  %a = load ptr, ptr %p, align 8
  store ptr %a, ptr %seed, align 8
  %p2 = getelementptr inbounds nuw i8, ptr %p, i64 8
  %b = load ptr, ptr %p2, align 8
  %s2 = getelementptr inbounds nuw i8, ptr %seed, i64 8
  store ptr %b, ptr %s2, align 8
  ret void
}
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

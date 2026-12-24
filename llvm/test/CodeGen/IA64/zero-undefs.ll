; RUN: llc -mtriple=ia64-unknown-linux-gnu -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=ia64-unknown-linux-gnu -O0 -verify-machineinstrs < %s \
; RUN:   | FileCheck %s --check-prefix=O0

; A register left unset may hold the NaT of a speculative load that failed
; earlier, which faults when it is stored. An undefined value that is passed
; on is made zero.

; An empty std::optional: the caller may store the first two registers.

define { i64, i64, i8 } @empty() {
; CHECK-LABEL: empty:
; CHECK-DAG:   mov r8 = r0
; CHECK-DAG:   mov r9 = r0
; CHECK-DAG:   mov r10 = r0
; CHECK:       br.ret.sptk.many b0
; O0-LABEL:    empty:
; O0-DAG:      r8 = r0
; O0-DAG:      r9 = r0
; O0:          br.ret.sptk.many b0
  ret { i64, i64, i8 } { i64 undef, i64 undef, i8 0 }
}

; The same on one path only.

define { i64, i8 } @maybe(ptr %p) {
; CHECK-LABEL: maybe:
; CHECK-DAG:   mov r8 = r0
; CHECK-DAG:   ld8 r8 =
; CHECK:       br.ret.sptk.many b0
entry:
  %null = icmp eq ptr %p, null
  br i1 %null, label %exit, label %load

load:
  %v = load i64, ptr %p
  call void asm sideeffect "", ""()
  br label %exit

exit:
  %value = phi i64 [ undef, %entry ], [ %v, %load ]
  %engaged = phi i8 [ 0, %entry ], [ 1, %load ]
  %r0 = insertvalue { i64, i8 } poison, i64 %value, 0
  %r1 = insertvalue { i64, i8 } %r0, i8 %engaged, 1
  ret { i64, i8 } %r1
}

; ldfd.sa leaves NaTVal in a floating-point register, and stfd faults on it.

define double @fp() {
; CHECK-LABEL: fp:
; CHECK:       mov f8 = f0
; CHECK:       br.ret.sptk.many b0
  ret double undef
}

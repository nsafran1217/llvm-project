; RUN: llc -mtriple=ia64-unknown-linux-gnu -verify-machineinstrs < %s \
; RUN:   | FileCheck %s
; RUN: llc -mtriple=ia64-unknown-linux-gnu -verify-machineinstrs -O0 < %s \
; RUN:   | FileCheck %s

; A branch on the sign of an i128 becomes a branch on setgt %v, -1. Looking
; under it for a loop decrement read the constant as a uint64_t, which -1 in
; 128 bits does not fit.

; CHECK-LABEL: sign:
; CHECK:       cmp.lt p{{[0-9]+}}, p{{[0-9]+}} = -1, r33
; CHECK:       br.ret
define i64 @sign(i128 %v) {
entry:
  %cmp = icmp slt i128 %v, 0
  br i1 %cmp, label %neg, label %pos
neg:
  ret i64 1
pos:
  ret i64 0
}

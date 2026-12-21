; RUN: llc -mtriple=ia64-unknown-linux-gnu -verify-machineinstrs < %s \
; RUN:   | FileCheck %s

; The MVE expander unrolls the two-stage loop and computes the iterations left
; from %n, and the loop pipelined after it rotates. Rotating recomputes the
; live interval of %n, which that loop reads, so what the MVE expander inserted
; to use %n must have slot indexes.
define void @mve_then_rotating(i32 %count, i1 %c, ptr noalias %p,
                               ptr noalias %q) {
; CHECK-LABEL: mve_then_rotating:
; CHECK-DAG:   br.ctop.sptk
; CHECK-DAG:   cmp.ltu p{{[0-9]+}}, p{{[0-9]+}} = 0, r{{[0-9]+}}
; CHECK:       br.ret.sptk
entry:
  %n = zext i32 %count to i64
  br i1 %c, label %mve, label %rotating

rotating:
  %i = phi i64 [ 0, %entry ], [ %i.next, %rotating ]
  %pa = getelementptr double, ptr %p, i64 %i
  %x = load i64, ptr %pa, align 8
  %y = add i64 %x, %n
  %f = bitcast i64 %y to double
  %m = fmul double %f, %f
  %qa = getelementptr double, ptr %q, i64 %i
  store double %m, ptr %qa, align 8
  %i.next = add i64 %i, 1
  %i.done = icmp eq i64 %i.next, 1000
  br i1 %i.done, label %exit, label %rotating

mve:
  %j = phi i64 [ %j.next, %mve ], [ %n, %entry ]
  %z = load i32, ptr %p, align 4
  store i32 %z, ptr %q, align 4
  %j.next = add i64 %j, -1
  %j.done = icmp eq i64 %j, 0
  br i1 %j.done, label %exit, label %mve

exit:
  ret void
}

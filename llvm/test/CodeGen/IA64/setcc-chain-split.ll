; RUN: llc -mtriple=ia64-unknown-linux-gnu -O2 -relocation-model=pic \
; RUN:   -verify-machineinstrs < %s | FileCheck %s

; An OR of more compares than one chain takes is split into chains of at
; most eight, whose results are ORed. One chain of all of them keeps every
; register its compares read live at once.

; Twelve compares: one chain of eight, one of four.
; CHECK-LABEL: twelve:
; CHECK-COUNT-10: .ne.or.andcm
; CHECK-NOT:  .or.andcm
; CHECK:      or r{{[0-9]+}} = r{{[0-9]+}}, r{{[0-9]+}}
; CHECK:      br.ret

define i1 @twelve(i32 %a0, i32 %b0, i32 %a1, i32 %b1, i32 %a2, i32 %b2, i32 %a3, i32 %b3, i32 %a4, i32 %b4, i32 %a5, i32 %b5, i32 %a6, i32 %b6, i32 %a7, i32 %b7, i32 %a8, i32 %b8, i32 %a9, i32 %b9, i32 %a10, i32 %b10, i32 %a11, i32 %b11) {
entry:
  %c0 = icmp ne i32 %a0, %b0
  %c1 = icmp ne i32 %a1, %b1
  %c2 = icmp ne i32 %a2, %b2
  %c3 = icmp ne i32 %a3, %b3
  %c4 = icmp ne i32 %a4, %b4
  %c5 = icmp ne i32 %a5, %b5
  %c6 = icmp ne i32 %a6, %b6
  %c7 = icmp ne i32 %a7, %b7
  %c8 = icmp ne i32 %a8, %b8
  %c9 = icmp ne i32 %a9, %b9
  %c10 = icmp ne i32 %a10, %b10
  %c11 = icmp ne i32 %a11, %b11
  %o1 = or i1 %c0, %c1
  %o2 = or i1 %o1, %c2
  %o3 = or i1 %o2, %c3
  %o4 = or i1 %o3, %c4
  %o5 = or i1 %o4, %c5
  %o6 = or i1 %o5, %c6
  %o7 = or i1 %o6, %c7
  %o8 = or i1 %o7, %c8
  %o9 = or i1 %o8, %c9
  %o10 = or i1 %o9, %c10
  %o11 = or i1 %o10, %c11
  ret i1 %o11
}

; Thirty-four, with the result live across a call, ran out of registers as
; one chain.
; CHECK-LABEL: thirty_four:
; CHECK-COUNT-29: .ne.or.andcm
; CHECK-NOT:  .or.andcm
; CHECK:      br.call

define i1 @thirty_four(ptr %f, i1 %more, i32 %a0, i32 %b0, i32 %a1, i32 %b1, i32 %a2, i32 %b2, i32 %a3, i32 %b3, i32 %a4, i32 %b4, i32 %a5, i32 %b5, i32 %a6, i32 %b6, i32 %a7, i32 %b7, i32 %a8, i32 %b8, i32 %a9, i32 %b9, i32 %a10, i32 %b10, i32 %a11, i32 %b11, i32 %a12, i32 %b12, i32 %a13, i32 %b13, i32 %a14, i32 %b14, i32 %a15, i32 %b15, i32 %a16, i32 %b16, i32 %a17, i32 %b17, i32 %a18, i32 %b18, i32 %a19, i32 %b19, i32 %a20, i32 %b20, i32 %a21, i32 %b21, i32 %a22, i32 %b22, i32 %a23, i32 %b23, i32 %a24, i32 %b24, i32 %a25, i32 %b25, i32 %a26, i32 %b26, i32 %a27, i32 %b27, i32 %a28, i32 %b28, i32 %a29, i32 %b29, i32 %a30, i32 %b30, i32 %a31, i32 %b31, i32 %a32, i32 %b32, i32 %a33, i32 %b33) {
entry:
  %c0 = icmp ne i32 %a0, %b0
  %c1 = icmp ne i32 %a1, %b1
  %c2 = icmp ne i32 %a2, %b2
  %c3 = icmp ne i32 %a3, %b3
  %c4 = icmp ne i32 %a4, %b4
  %c5 = icmp ne i32 %a5, %b5
  %c6 = icmp ne i32 %a6, %b6
  %c7 = icmp ne i32 %a7, %b7
  %c8 = icmp ne i32 %a8, %b8
  %c9 = icmp ne i32 %a9, %b9
  %c10 = icmp ne i32 %a10, %b10
  %c11 = icmp ne i32 %a11, %b11
  %c12 = icmp ne i32 %a12, %b12
  %c13 = icmp ne i32 %a13, %b13
  %c14 = icmp ne i32 %a14, %b14
  %c15 = icmp ne i32 %a15, %b15
  %c16 = icmp ne i32 %a16, %b16
  %c17 = icmp ne i32 %a17, %b17
  %c18 = icmp ne i32 %a18, %b18
  %c19 = icmp ne i32 %a19, %b19
  %c20 = icmp ne i32 %a20, %b20
  %c21 = icmp ne i32 %a21, %b21
  %c22 = icmp ne i32 %a22, %b22
  %c23 = icmp ne i32 %a23, %b23
  %c24 = icmp ne i32 %a24, %b24
  %c25 = icmp ne i32 %a25, %b25
  %c26 = icmp ne i32 %a26, %b26
  %c27 = icmp ne i32 %a27, %b27
  %c28 = icmp ne i32 %a28, %b28
  %c29 = icmp ne i32 %a29, %b29
  %c30 = icmp ne i32 %a30, %b30
  %c31 = icmp ne i32 %a31, %b31
  %c32 = icmp ne i32 %a32, %b32
  %c33 = icmp ne i32 %a33, %b33
  %o1 = or i1 %c0, %c1
  %o2 = or i1 %o1, %c2
  %o3 = or i1 %o2, %c3
  %o4 = or i1 %o3, %c4
  %o5 = or i1 %o4, %c5
  %o6 = or i1 %o5, %c6
  %o7 = or i1 %o6, %c7
  %o8 = or i1 %o7, %c8
  %o9 = or i1 %o8, %c9
  %o10 = or i1 %o9, %c10
  %o11 = or i1 %o10, %c11
  %o12 = or i1 %o11, %c12
  %o13 = or i1 %o12, %c13
  %o14 = or i1 %o13, %c14
  %o15 = or i1 %o14, %c15
  %o16 = or i1 %o15, %c16
  %o17 = or i1 %o16, %c17
  %o18 = or i1 %o17, %c18
  %o19 = or i1 %o18, %c19
  %o20 = or i1 %o19, %c20
  %o21 = or i1 %o20, %c21
  %o22 = or i1 %o21, %c22
  %o23 = or i1 %o22, %c23
  %o24 = or i1 %o23, %c24
  %o25 = or i1 %o24, %c25
  %o26 = or i1 %o25, %c26
  %o27 = or i1 %o26, %c27
  %o28 = or i1 %o27, %c28
  %o29 = or i1 %o28, %c29
  %o30 = or i1 %o29, %c30
  %o31 = or i1 %o30, %c31
  %o32 = or i1 %o31, %c32
  %o33 = or i1 %o32, %c33
  br label %loop

loop:
  %any = phi i1 [ %o33, %entry ], [ %next, %loop ]
  call void %f()
  %next = or i1 %any, %more
  br i1 %more, label %loop, label %done

done:
  ret i1 %next
}

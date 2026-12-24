//===-- IA64ZeroUndefs.cpp - Give undefined values a register's zero ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A register that nothing has written is not just any number on IA-64. A
// speculative load that deferred a fault leaves NaT in a general register or
// NaTVal in a floating-point one, and it stays there after the last use of
// the value. Storing such a register faults, and so does using it for an
// address, while a compare of it clears both of its predicates, so that
// neither arm of a select happens.
//
// An undefined value may be stored or passed on, though, and often is: a
// function returning an empty std::optional leaves the value's registers
// unset, and its caller stores them with the flag that says so.
//
// So this pass turns each IMPLICIT_DEF of a general or floating-point
// register into a copy of r0 or f0. GCC's init-regs pass does the same. This
// one runs before ProcessImplicitDefs, which would remove the IMPLICIT_DEFs
// and mark their uses undef.
//
//===----------------------------------------------------------------------===//

#include "IA64.h"
#include "IA64InstrInfo.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "ia64-zero-undefs"
#define PASS_NAME "IA64 zero undefined registers"

STATISTIC(NumZeroed, "Number of undefined values made zero");

namespace {

class IA64ZeroUndefs : public MachineFunctionPass {
public:
  static char ID;

  IA64ZeroUndefs() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return PASS_NAME; }

  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // end anonymous namespace

char IA64ZeroUndefs::ID = 0;

INITIALIZE_PASS(IA64ZeroUndefs, DEBUG_TYPE, PASS_NAME, false, false)

// The register that always reads as zero and can be copied to Reg, if Reg can
// hold NaT or NaTVal.
static Register getZeroFor(Register Reg, const MachineRegisterInfo &MRI) {
  if (Reg.isPhysical()) {
    if (IA64::GRRegClass.contains(Reg))
      return IA64::R0;
    if (IA64::FRRegClass.contains(Reg))
      return IA64::F0;
    return Register();
  }
  const TargetRegisterClass *RC = MRI.getRegClassOrNull(Reg);
  if (!RC)
    return Register();
  if (IA64::GRRegClass.hasSubClassEq(RC))
    return IA64::R0;
  if (IA64::FRRegClass.hasSubClassEq(RC))
    return IA64::F0;
  return Register();
}

// This is needed for correct code, so it runs at every optimization level and
// in functions marked optnone.
bool IA64ZeroUndefs::runOnMachineFunction(MachineFunction &MF) {
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const TargetInstrInfo *TII = MF.getSubtarget().getInstrInfo();

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (!MI.isImplicitDef() || MI.getNumOperands() != 1)
        continue;
      Register Reg = MI.getOperand(0).getReg();
      if (Reg.isVirtual() && MRI.use_nodbg_empty(Reg))
        continue;
      Register Zero = getZeroFor(Reg, MRI);
      if (!Zero)
        continue;
      MI.setDesc(TII->get(TargetOpcode::COPY));
      MachineInstrBuilder(MF, MI).addReg(Zero);
      ++NumZeroed;
      Changed = true;
    }
  }
  return Changed;
}

FunctionPass *llvm::createIA64ZeroUndefsPass() { return new IA64ZeroUndefs(); }

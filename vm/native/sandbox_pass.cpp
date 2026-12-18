// sandbox_pass.cpp - LLVM plugin: memory protection for the GPU-native python3.
//
// A GPU has no page faults that a program could survive: one wild access ends every process that shares the GPU, the model
// server included. And C programs do make wild accesses: hand-made bytecode, gc.get_referrers() and other corners of CPython
// are enough. So the compiled program gets what a CPU's memory protection gives a process, in software:
//
//   window     Everything the program can address lives in one 4 GiB window of addresses, aligned to 4 GiB and mapped as a
//              whole (npyvm_abi.h): its globals, its heap, and the stack variables whose address it takes. The address of an
//              access is put together from the window's upper 32 bits and the pointer's lower 32 bits, with the low bits
//              cleared that the access needs to be 0. So no access can leave the window or be misaligned.
//   report     If that changed the pointer, the pointer was wrong. This is collected in a register of the function; before the
//              function returns or calls another one, the program ends: gcpu_serve reports "Segmentation fault".
//   stack      Only variables with nothing but in-bounds accesses by name (in the function, or in functions that get their
//              address and do no more with it) stay on the GPU thread's own stack, next to the return addresses. All others
//              move to a second stack in the window; its stack pointer is in shared memory, which the program cannot address.
//              So no wild write reaches a return address.
//   calls      A function pointer is an index into a table outside the window. An indirect call checks it.
//   runtime    gcpu_rt.cpp (the "kernel": system calls, the serving loop) is not instrumented. Its data is outside the window,
//              and it checks the addresses that it gets from the program.
//
// A program that fails stores a function number in gcpu_fault (or 1 in gcpu_stack_over) and ends its thread.
// Nothing here relies on the program being correct C: attributes, metadata and flags that promise something about a value
// are not used to leave anything out.
//
// Passes:  gcpu-mark      (module, on gcpu_rt.bc alone)  marks the runtime's functions as kernel code
//          gcpu-sandbox   (module, after the optimizer and expand-variadics)
#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/AttributeMask.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#include "npyvm_abi.h"
#include <map>
#include <set>

using namespace llvm;

static cl::opt<std::string> MapFile("gcpu-map", cl::desc("write the function numbers of gcpu_fault to this file"));
static cl::opt<bool> NoChecks("gcpu-no-checks", cl::desc("leave the addresses as they are (to measure the cost, and to test that normal programs need none of this)"));
static cl::opt<bool> AtCalls("gcpu-report-at-calls", cl::init(true), cl::desc("report a wrong pointer before calls too, not only before returns"));

static const char *KERNEL = "gcpu-kernel";
static const int64_t MARGIN = NPY_WIN_MARGIN / 2;      // constant offsets from a checked address: the margins are mapped too

[[noreturn]] static void die(const Twine &m, const Value *v = nullptr) {
    errs() << "gcpu-sandbox: " << m;
    if (v) { errs() << ": "; v->print(errs()); }
    if (auto *I = dyn_cast_or_null<Instruction>(v)) errs() << "\n  in " << I->getFunction()->getName();
    errs() << "\n";
    exit(1);
}
static bool isKernel(const Function &F) { return F.hasFnAttribute(KERNEL); }

struct Mark : PassInfoMixin<Mark> {
    PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
        for (Function &F : M) {
            if (F.isDeclaration()) continue;
            const bool entry = F.getName() == "gcpu_dispatch";       // the one way into the program: program code
            if (!entry) F.addFnAttr(KERNEL);
            if (entry || F.hasExternalLinkage()) { F.removeFnAttr(Attribute::AlwaysInline); F.addFnAttr(Attribute::NoInline); }
        }
        for (GlobalVariable &G : M.globals()) if (G.getAddressSpace() == 4) G.setExternallyInitialized(true);       // by the host
        return PreservedAnalyses::none();
    }
    static bool isRequired() { return true; }
};

struct Sandbox : PassInfoMixin<Sandbox> {
    Module *M;
    const DataLayout *DL;
    LLVMContext *C;
    Type *I8, *I32, *I64, *Ptr, *PtrG;
    GlobalVariable *WinHi, *Fault, *Usp, *Over;
    std::map<StringRef, Function *> fastFns;
    Function *FnMemcpy = nullptr, *FnMemmove = nullptr, *FnMemset = nullptr;
    std::vector<Function *> user;
    // functions as pointers: value = NPY_FN_HI : 8 * index
    std::map<Function *, uint32_t> fnIndex;
    std::vector<Function *> fns;
    // the program's globals: offset in the window
    std::map<GlobalVariable *, uint64_t> at;
    std::vector<uint8_t> image;
    std::vector<uint32_t> rel;                          // image offsets whose upper word is the window's
    unsigned nAccess = 0, nSafe = 0, nGepSafe = 0, nSelReuse = 0, nCheck = 0, nAlign = 0, nReuse = 0, nAlloca = 0, nUnsafe = 0, nLocal = 0, nFrames = 0, nSites = 0, nCopies = 0, nReports = 0, nFastMem = 0;
    uint64_t maxFrame = 0; std::string maxFrameFn;

    struct FrameInfo { uint64_t size; unsigned align; };
    struct FnState {
        Function *F;
        Value *hi32 = nullptr, *hi64 = nullptr;         // of the window, loaded at the function's entry
        BasicBlock *fault = nullptr, *full = nullptr;   // blocks that end the program: wrong address, second stack used up
        AllocaInst *wrong = nullptr;                    // not 0: an address was wrong (becomes a register)
        unsigned id;
        std::map<Value *, FrameInfo> frames;            // pointers known to be good: base -> (size, align)
    };

    Constant *fnValue(Function *F) {
        if (isKernel(*F)) die("the program takes the address of a runtime function", F);
        auto it = fnIndex.find(F);
        if (it == fnIndex.end()) { it = fnIndex.emplace(F, (uint32_t)fns.size()).first; fns.push_back(F); }
        return ConstantInt::get(I64, ((uint64_t)NPY_FN_HI << 32) | (uint64_t)it->second * 8);
    }

    // ---------------------------------------------------------------- facts that hold whatever the program does
    // the largest value of an index, from its operations alone (no flags, attributes or metadata)
    bool maxIndex(Value *V, uint64_t &mx, unsigned *tz = nullptr) {
        SimplifyQuery Q(*DL, /*TLI=*/nullptr, /*DT=*/nullptr, /*AC=*/nullptr, /*CXTI=*/nullptr, /*UseInstrInfo=*/false);
        KnownBits K = computeKnownBits(V, Q);
        if (K.isUnknown() || !K.isNonNegative()) return false;
        mx = K.getMaxValue().getLimitedValue();
        if (tz) *tz = K.countMinTrailingZeros();
        return mx < (1ull << 31);
    }
    // ptr = base + [lo, hi] with constants only, as far as the base is another value; also tracks guaranteed offset alignment `al`
    bool gepRange(GEPOperator *G, int64_t &lo, int64_t &hi, unsigned &al, bool constOnly) {
        for (gep_type_iterator T = gep_type_begin(G), E = gep_type_end(G); T != E; ++T) {
            Value *Idx = T.getOperand();
            if (StructType *S = T.getStructTypeOrNull()) {
                int64_t o = DL->getStructLayout(S)->getElementOffset(cast<ConstantInt>(Idx)->getZExtValue());
                lo += o; hi += o; al = std::min(al, lowBit(o)); continue;
            }
            int64_t sz = (int64_t)T.getSequentialElementStride(*DL).getFixedValue();
            if (auto *CI = dyn_cast<ConstantInt>(Idx)) {
                if (CI->getValue().getSignificantBits() > 40 || sz > (1 << 24)) return false;
                int64_t o = CI->getSExtValue() * sz; lo += o; hi += o; al = std::min(al, lowBit(o)); continue;
            }
            uint64_t mx; unsigned tz = 0;
            if (constOnly || !maxIndex(Idx, mx, &tz) || sz > (1 << 24)) return false;
            hi += (int64_t)mx * sz;
            uint64_t step = tz < 4 ? ((uint64_t)sz << tz) : 16;
            al = std::min(al, lowBit((int64_t)step));
        }
        return std::abs(lo) < (1ll << 40) && std::abs(hi) < (1ll << 40);
    }
    Value *stripConst(Value *P, int64_t &off) {
        off = 0;
        while (auto *G = dyn_cast<GEPOperator>(P)) {
            int64_t lo = off, hi = off; unsigned al = 16;
            if (!gepRange(G, lo, hi, al, true)) break;
            off = lo; P = G->getPointerOperand();
        }
        return P;
    }
    // an object of the program that P points into, for every value P can have; with the range of offsets and guaranteed offset alignment
    Value *object(Value *P, int64_t &lo, int64_t &hi, unsigned &al) {
        lo = hi = 0; al = 16;
        while (auto *G = dyn_cast<GEPOperator>(P)) {
            if (!gepRange(G, lo, hi, al, false)) return nullptr;
            P = G->getPointerOperand();
        }
        return P;
    }

    // ---------------------------------------------------------------- memory accesses
    struct Acc { Instruction *I; unsigned op; uint64_t size; Value *len; unsigned align; };
    static unsigned lim(Align a) { return (unsigned)std::min<uint64_t>(a.value(), 16); }
    void accesses(Instruction *I, SmallVectorImpl<Acc> &out) {
        auto sz = [&](Type *T) { return DL->getTypeStoreSize(T).getFixedValue(); };
        if (auto *L = dyn_cast<LoadInst>(I)) out.push_back({I, L->getPointerOperandIndex(), sz(L->getType()), nullptr, lim(L->getAlign())});
        else if (auto *S = dyn_cast<StoreInst>(I)) out.push_back({I, S->getPointerOperandIndex(), sz(S->getValueOperand()->getType()), nullptr, lim(S->getAlign())});
        else if (auto *A = dyn_cast<AtomicRMWInst>(I)) out.push_back({I, A->getPointerOperandIndex(), sz(A->getType()), nullptr, lim(A->getAlign())});
        else if (auto *X = dyn_cast<AtomicCmpXchgInst>(I)) out.push_back({I, X->getPointerOperandIndex(), sz(X->getCompareOperand()->getType()), nullptr, lim(X->getAlign())});
        else if (auto *MI = dyn_cast<MemIntrinsic>(I)) {
            auto *K = dyn_cast<ConstantInt>(MI->getLength());
            if (K && K->isZero()) return;
            const bool small = K && K->getZExtValue() <= (uint64_t)MARGIN / 2;
            out.push_back({I, 0, small ? K->getZExtValue() : 0, small ? nullptr : MI->getLength(), lim(MI->getDestAlign().valueOrOne())});
            if (auto *T = dyn_cast<MemTransferInst>(MI))
                out.push_back({I, 1, small ? K->getZExtValue() : 0, small ? nullptr : MI->getLength(), lim(T->getSourceAlign().valueOrOne())});
        } else if (auto *CB = dyn_cast<CallBase>(I)) {
            for (unsigned k = 0; k < CB->arg_size(); k++)         // the call copies these
                if (CB->isByValArgument(k))
                    out.push_back({I, k, sz(CB->getParamByValType(k)), nullptr, lim(CB->getParamAlign(k).valueOrOne())});
        }
    }
    void known(Instruction *I) {                        // every instruction that touches memory must be one that we handle
        if (!I->mayReadOrWriteMemory()) return;
        if (isa<LoadInst, StoreInst, AtomicRMWInst, AtomicCmpXchgInst, FenceInst, MemIntrinsic>(I)) return;
        if (auto *CB = dyn_cast<CallBase>(I)) {
            if (auto *A = dyn_cast<InlineAsm>(CB->getCalledOperand())) {
                StringRef s = A->getAsmString();
                if (s.empty() || s == "exit;" || s == "st.global.u32 [$0], $1; exit;" || s == "st.global.u32 [$0], 1; exit;" || s.starts_with("stacksave.u32 $0;") || s.starts_with("mov.u64 $0, %globaltimer")) return;
                die("unknown inline assembly", I);
            }
            if (auto *II = dyn_cast<IntrinsicInst>(CB)) {
                switch (II->getIntrinsicID()) {
                case Intrinsic::lifetime_start: case Intrinsic::lifetime_end: case Intrinsic::assume: case Intrinsic::trap:
                case Intrinsic::experimental_noalias_scope_decl: case Intrinsic::fake_use:
                case Intrinsic::prefetch: case Intrinsic::invariant_start: case Intrinsic::invariant_end: return;
                default: die("unknown intrinsic that touches memory", I);
                }
            }
            return;
        }
        die("unknown memory instruction", I);
    }

    // How many bytes from P on do the uses of P touch, if they are nothing but direct accesses (also in functions that get P as
    // an argument)? False: something else happens to the address. P is an object's address plus [lo, hi] with alignment `al`.
    using Calls = SmallVector<std::pair<CallBase *, unsigned>, 8>;
    static constexpr uint64_t NO = ~0ull;
    struct Need { uint64_t bytes = NO; unsigned align = 1; };
    bool direct(Value *P, int64_t lo, int64_t hi, unsigned al, Need &need, Calls *calls) {
        for (Use &U : P->uses()) {
            auto *I = cast<Instruction>(U.getUser());
            if (auto *G = dyn_cast<GetElementPtrInst>(I)) {
                int64_t l = lo, h = hi; unsigned a2 = al;
                if (U.getOperandNo() != G->getPointerOperandIndex() || !gepRange(cast<GEPOperator>(G), l, h, a2, false) || !direct(G, l, h, a2, need, calls)) return false;
                continue;
            }
            if (auto *II = dyn_cast<IntrinsicInst>(I); II && II->isLifetimeStartOrEnd()) continue;
            if (isa<ICmpInst>(I)) continue;
            uint64_t n = NO;
            unsigned reqA = 1;
            SmallVector<Acc, 4> as;
            accesses(I, as);
            for (Acc &a : as) if (a.op == U.getOperandNo() && !a.len) { n = a.size; reqA = std::max(reqA, a.align); }
            if (auto *CB = dyn_cast<CallBase>(I); CB && n == NO && !isa<IntrinsicInst>(CB)) {
                auto *G = dyn_cast<Function>(CB->getCalledOperand());
                if (!G || !CB->isArgOperand(&U) || G->getFunctionType() != CB->getFunctionType()) return false;
                Need pn = paramNeed(G, CB->getArgOperandNo(&U));
                n = pn.bytes; reqA = pn.align;
                if (n != NO && calls) calls->push_back({CB, CB->getArgOperandNo(&U)});
            }
            if (n == NO || lo < 0 || al < reqA) return false;
            need.bytes = std::max(need.bytes, (uint64_t)hi + n);
            need.align = std::max(need.align, reqA);
        }
        return true;
    }
    std::map<std::pair<Function *, unsigned>, Need> needs;
    Need paramNeed(Function *G, unsigned k) {
        if (G->isDeclaration() || isKernel(*G) || G->isVarArg() || G->getArg(k)->hasByValAttr() || G->getInstructionCount() > 3000) return {NO, 1};
        auto it = needs.find({G, k});
        if (it != needs.end()) return it->second;
        needs[{G, k}] = {NO, 1};                        // (recursion: no)
        Need n{0, 1};
        if (direct(G->getArg(k), 0, 0, 16, n, nullptr)) needs[{G, k}] = n;
        return needs[{G, k}];
    }
    bool isPrivate(Value *P, uint64_t size, unsigned align, Calls *calls = nullptr) {
        Need n{0, 1};
        return direct(P, 0, 0, align, n, calls) && n.bytes <= size && align >= n.align;
    }
    // A function that gets the address of a private variable works with the thread's stack there, not with the window: such calls
    // go to a copy of the function.
    std::map<Function *, std::map<unsigned, FrameInfo>> privateArgs;           // of the copies: argument -> (bytes, align)
    std::set<Value *> stays;                                                   // variables that stay on the thread's stack
    void copies() {
        std::map<std::pair<Function *, std::vector<unsigned>>, Function *> made;
        std::vector<std::pair<CallBase *, Function *>> redirect;
        for (size_t f = 0; f < user.size(); f++) {                             // (the copies are added to `user`)
            Function *F = user[f];
            std::map<CallBase *, std::set<unsigned>> want;
            auto take = [&](Value *P, uint64_t size, unsigned align) {
                Calls cs;
                if (!isPrivate(P, size, align, &cs)) return;
                stays.insert(P);
                for (auto &[CB, k] : cs) want[CB].insert(k);
            };
            for (Instruction &I : instructions(*F))
                if (auto *A = dyn_cast<AllocaInst>(&I); A && A->isStaticAlloca() && A->getAlign().value() <= 16) take(A, A->getAllocationSize(*DL)->getFixedValue(), lim(A->getAlign()));
            for (Argument &A : F->args()) if (A.hasByValAttr()) take(&A, DL->getTypeStoreSize(A.getParamByValType()).getFixedValue(), lim(A.getParamAlign().valueOrOne()));
            if (auto it = privateArgs.find(F); it != privateArgs.end()) for (auto &[k, fi] : it->second) take(F->getArg(k), fi.size, fi.align);
            for (auto &[CB, ks] : want) {
                Function *G = CB->getCalledFunction();
                Function *&N = made[{G, std::vector<unsigned>(ks.begin(), ks.end())}];
                if (!N) {
                    ValueToValueMapTy VM;
                    N = CloneFunction(G, VM);
                    N->setName(G->getName() + ".private");
                    N->setLinkage(GlobalValue::InternalLinkage);
                    for (unsigned k : ks) { Need pn = paramNeed(G, k); privateArgs[N][k] = {pn.bytes, pn.align}; }
                    user.push_back(N);
                }
                redirect.push_back({CB, N});
            }
        }
        nCopies = made.size();
        for (auto &[CB, N] : redirect) CB->setCalledFunction(N);
        // originals that nobody calls any more
        for (bool more = true; more;) {
            more = false;
            for (Function *&F : user)
                if (F && F->use_empty() && F->hasLocalLinkage()) { for (Instruction &I : instructions(*F)) I.dropAllReferences(); F->eraseFromParent(); F = nullptr; more = true; }
        }
        user.erase(std::remove(user.begin(), user.end(), nullptr), user.end());
    }

    Value *winPtr(FnState &S, IRBuilder<> &B, Value *lo32) {     // window address of a 32-bit offset
        return B.CreateIntToPtr(B.CreateOr(S.hi64, B.CreateZExt(lo32, I64)), Ptr);
    }
    Value *winPtr(FnState &S, IRBuilder<> &B, uint64_t off) { return B.CreateIntToPtr(B.CreateOr(S.hi64, ConstantInt::get(I64, off)), Ptr); }

    CallInst *faultCall(IRBuilder<> &B, unsigned id) {
        auto *FT = FunctionType::get(B.getVoidTy(), {Ptr, I32}, false);
        auto *A = InlineAsm::get(FT, "st.global.u32 [$0], $1; exit;", "l,r,~{memory}", true);
        return B.CreateCall(FT, A, {Fault, ConstantInt::get(I32, id)});
    }
    BasicBlock *faultBlock(FnState &S) {
        if (!S.fault) {
            S.fault = BasicBlock::Create(*C, "gcpu.fault", S.F);
            IRBuilder<> B(S.fault);
            faultCall(B, S.id)->setDoesNotReturn();
            B.CreateUnreachable();
        }
        return S.fault;
    }

    BasicBlock *fullBlock(FnState &S) {
        if (!S.full) {
            S.full = BasicBlock::Create(*C, "gcpu.full", S.F);
            IRBuilder<> B(S.full);
            auto *FT = FunctionType::get(B.getVoidTy(), {Ptr}, false);
            B.CreateCall(FT, InlineAsm::get(FT, "st.global.u32 [$0], 1; exit;", "l,~{memory}", true), {Over})->setDoesNotReturn();
            B.CreateUnreachable();
        }
        return S.full;
    }

    // ---------------------------------------------------------------- 1. promises about values, unreachable code
    void strip(Function &F) {
        AttributeMask AM;
        for (auto k : {Attribute::Dereferenceable, Attribute::DereferenceableOrNull, Attribute::NonNull, Attribute::NoUndef, Attribute::Range})
            AM.addAttribute(k);
        auto params = [&](auto &X, unsigned n, auto byval) {
            X.removeRetAttrs(AM); X.removeRetAttr(Attribute::Alignment);
            for (unsigned k = 0; k < n; k++) { X.removeParamAttrs(k, AM); if (!byval(k)) X.removeParamAttr(k, Attribute::Alignment); }
        };
        params(F, F.arg_size(), [&](unsigned k) { return F.hasParamAttribute(k, Attribute::ByVal); });
        for (Instruction &I : make_early_inc_range(instructions(F))) {
            if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
                if (II->getIntrinsicID() == Intrinsic::assume || II->getIntrinsicID() == Intrinsic::prefetch) { II->eraseFromParent(); continue; }
                if (II->getIntrinsicID() == Intrinsic::invariant_end) { II->eraseFromParent(); continue; }
                if (II->getIntrinsicID() == Intrinsic::invariant_start) { II->replaceAllUsesWith(PoisonValue::get(II->getType())); II->eraseFromParent(); continue; }
                if (II->getIntrinsicID() == Intrinsic::trap) { IRBuilder<> B(II); faultCall(B, 0); II->eraseFromParent(); continue; }
                if (isa<MemIntrinsic>(II)) continue;              // (its align attributes say how it is expanded)
            }
            if (auto *CB = dyn_cast<CallBase>(&I)) params(*CB, CB->arg_size(), [&](unsigned k) { return CB->isByValArgument(k); });
            for (unsigned k : {LLVMContext::MD_range, LLVMContext::MD_nonnull, LLVMContext::MD_align, LLVMContext::MD_dereferenceable,
                               LLVMContext::MD_dereferenceable_or_null, LLVMContext::MD_invariant_load, LLVMContext::MD_noundef})
                I.setMetadata(k, nullptr);
        }
    }
    // expand-variadics passes the buffer of variable arguments as a pointer to stack memory. It is in the window now, so such a
    // pointer is a window address under another type: keep the bits, do not convert it (as a cast would).
    void casts(Function &F) {
        for (Instruction &I : make_early_inc_range(instructions(F))) {
            auto *A = dyn_cast<AddrSpaceCastInst>(&I);
            if (!A) continue;
            const unsigned f = A->getSrcAddressSpace(), t = A->getDestAddressSpace();
            if (!((f == 0 && t == 5) || (f == 5 && t == 0)) || isa<AllocaInst>(getUnderlyingObject(A->getPointerOperand())) != (f == 0)) die("an address space cast", A);
            IRBuilder<> B(A);
            A->replaceAllUsesWith(B.CreateIntToPtr(B.CreatePtrToInt(A->getPointerOperand(), I64), A->getType()));
            A->eraseFromParent();
        }
    }
    // Code that "cannot be reached" ends the thread. (This also gives switches without a default their range check.)
    void unreachables(FnState &S) {
        for (BasicBlock &BB : *S.F)
            if (auto *U = dyn_cast<UnreachableInst>(BB.getTerminator())) { IRBuilder<> B(U); faultCall(B, S.id); }
    }

    // ---------------------------------------------------------------- 2. stack variables
    void stack(FnState &S) {
        Function &F = *S.F;
        for (Argument &A : F.args()) {
            if (!A.hasByValAttr()) continue;
            Type *T = A.getParamByValType();
            const uint64_t size = DL->getTypeStoreSize(T).getFixedValue();
            S.frames[&A] = {size, lim(A.getParamAlign().valueOrOne())};
            if (stays.count(&A)) continue;
            IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
            AllocaInst *N = B.CreateAlloca(T, nullptr, A.getName() + ".copy");
            N->setAlignment(std::max(N->getAlign(), A.getParamAlign().valueOrOne()));
            A.replaceAllUsesWith(N);
            B.SetInsertPoint(cast<Instruction>(S.hi64)->getNextNode());
            B.CreateMemCpy(N, N->getAlign(), &A, A.getParamAlign().valueOrOne(), size);
        }
        if (auto it = privateArgs.find(&F); it != privateArgs.end()) for (auto &[k, fi] : it->second) S.frames[F.getArg(k)] = fi;
        SmallVector<AllocaInst *, 16> whole;            // variables of the whole function
        std::map<BasicBlock *, SmallVector<Local, 4>> local;      // of a part of one block
        for (Instruction &I : instructions(F)) {
            auto *A = dyn_cast<AllocaInst>(&I);
            if (!A || A == S.wrong) continue;
            if (!A->isStaticAlloca()) die("a stack variable without a fixed size", A);
            if (A->getAlign().value() > 4096) die("alignment of a stack variable", A);
            nAlloca++;
            const uint64_t size = A->getAllocationSize(*DL)->getFixedValue();
            if (stays.count(A)) { S.frames[A] = {size, lim(A->getAlign())}; continue; }
            nUnsafe++;
            Local L{A, nullptr, nullptr};
            if (inOneBlock(A, L)) { local[L.from->getParent()].push_back(L); nLocal++; } else whole.push_back(A);
        }
        if (!whole.empty()) {
            nFrames++;
            for (AllocaInst *A : whole)
                for (User *U : make_early_inc_range(A->users()))
                    if (auto *II = dyn_cast<IntrinsicInst>(U); II && II->isLifetimeStartOrEnd()) II->eraseFromParent();
            Value *old = frame(S, whole, cast<Instruction>(S.hi64)->getNextNode());
            for (BasicBlock &BB : F)
                if (auto *R = dyn_cast<ReturnInst>(BB.getTerminator())) { IRBuilder<> E(R); E.CreateStore(old, Usp); }
        }
        // Most of these are the argument buffers of calls such as PyErr_Format(), on paths that are rarely taken: room for them
        // is made there, not at the function's start.
        for (auto &[BB, ls] : local) {
            llvm::sort(ls, [](const Local &a, const Local &b) { return a.from->comesBefore(b.from); });
            for (size_t i = 0; i < ls.size();) {
                SmallVector<AllocaInst *, 16> as{ls[i].A};
                SmallVector<Instruction *, 16> marks{ls[i].from, ls[i].to};
                Instruction *from = ls[i].from, *to = ls[i].to;
                for (i++; i < ls.size() && ls[i].from->comesBefore(to); i++) {
                    as.push_back(ls[i].A); marks.push_back(ls[i].from); marks.push_back(ls[i].to);
                    if (to->comesBefore(ls[i].to)) to = ls[i].to;
                }
                Value *old = frame(S, as, from);
                IRBuilder<>(to).CreateStore(old, Usp);
                for (Instruction *m : marks) m->eraseFromParent();
            }
        }
    }
    struct Local { AllocaInst *A; Instruction *from, *to; };
    // is the variable alive only in a part of one block, from a lifetime.start to a lifetime.end?
    bool inOneBlock(AllocaInst *A, Local &L) {
        for (User *U : A->users())
            if (auto *II = dyn_cast<IntrinsicInst>(U); II && II->isLifetimeStartOrEnd()) {
                Instruction *&m = II->getIntrinsicID() == Intrinsic::lifetime_start ? L.from : L.to;
                if (m) return false;
                m = II;
            }
        if (!L.from || !L.to || L.from->getParent() != L.to->getParent() || !L.from->comesBefore(L.to)) return false;
        SmallVector<Instruction *, 16> w{A};
        while (!w.empty())
            for (User *U : w.pop_back_val()->users()) {
                auto *I = cast<Instruction>(U);
                if (I == L.from || I == L.to) continue;
                if (I->getParent() != L.from->getParent() || !L.from->comesBefore(I) || !I->comesBefore(L.to) || isa<PHINode>(I)) return false;
                if (I->getType()->isPtrOrPtrVectorTy() && !isa<LoadInst, CallBase>(I)) w.push_back(I);
            }
        return true;
    }
    // Room on the second stack for these variables, made before `at`. Returns the stack pointer to restore.
    Value *frame(FnState &S, ArrayRef<AllocaInst *> as, Instruction *at) {
        uint64_t total = 0, maxAl = 16;
        SmallVector<uint64_t, 16> offs;
        for (AllocaInst *A : as) {
            const uint64_t al = std::max<uint64_t>(A->getAlign().value(), 8);
            maxAl = std::max(maxAl, al);
            offs.push_back(total = alignTo(total, al));
            total += A->getAllocationSize(*DL)->getFixedValue();
        }
        total = alignTo(total, maxAl);
        if (total > maxFrame) { maxFrame = total; maxFrameFn = S.F->getName().str(); }
        if (total > 256 << 10) die("the stack variables of one function are too big", S.F);
        IRBuilder<> B(at);
        Value *old = B.CreateLoad(I32, Usp, "usp");
        Value *nw = B.CreateSub(old, ConstantInt::get(I32, total));
        uint64_t need = total;
        if (maxAl > 16) {
            nw = B.CreateAnd(nw, ConstantInt::get(I32, ~(uint32_t)(maxAl - 1)));
            need += maxAl - 1;
        }
        Value *over = B.CreateICmpULT(old, ConstantInt::get(I32, NPY_USTACK_LO + need));
        splits.push_back({cast<Instruction>(B.CreateStore(nw, Usp)), over, true});
        Value *base = winPtr(S, B, nw);
        S.frames[base] = {total, 16};
        for (size_t k = 0; k < as.size(); k++) {
            as[k]->replaceAllUsesWith(offs[k] ? B.CreateConstGEP1_64(I8, base, offs[k]) : base);
            as[k]->eraseFromParent();
        }
        return old;
    }

    // ---------------------------------------------------------------- 3. addresses
    struct Split { Instruction *at; Value *bad; bool full; };
    std::vector<Split> splits;                                      // before this instruction: end the program if the value is true
    struct Seen { Value *generic = nullptr, *glob, *lo; unsigned align; };        // an address made safe, also as a pointer to global memory
    using Table = ScopedHashTable<Value *, Seen>;
    static unsigned lowBit(int64_t v) { return v ? (unsigned)std::min<uint64_t>(v & -v, 16) : 16; }
    // All memory of the window is global memory; saying so gives faster instructions than generic addresses.
    void setAddr(Acc &a, Value *generic, Value *glob, int64_t off, IRBuilder<> &B) {
        Value *p = isa<LoadInst, StoreInst, AtomicRMWInst, AtomicCmpXchgInst>(a.I) ? glob : generic;
        a.I->setOperand(a.op, off ? B.CreatePtrAdd(p, ConstantInt::getSigned(I64, off)) : p);
    }
    void wrong(FnState &S, IRBuilder<> &B, Value *v) { B.CreateStore(B.CreateOr(B.CreateLoad(I32, S.wrong), v), S.wrong); }
    void access(FnState &S, Acc &a, Table &T) {
        nAccess++;
        Value *P = a.I->getOperand(a.op);
        const unsigned as = P->getType()->getPointerAddressSpace();
        if (P == Usp || P == S.wrong) return;
        int64_t lo, hi; unsigned al = 16;
        Value *O = object(P, lo, hi, al);
        if (as == 4 && O && isa<GlobalVariable>(O)) { nSafe++; return; }             // constant memory: reads of any offset are harmless
        IRBuilder<> B(a.I);
        if (as == 3) {                                                // shared memory: variables of fixed size, indexed (obmalloc.c)
            auto *G = dyn_cast<GlobalVariable>(getUnderlyingObject(P));
            const uint64_t size = G ? DL->getTypeAllocSize(G->getValueType()).getFixedValue() : 0;
            const unsigned baseAl = G ? lim(G->getAlign().valueOrOne()) : 1;
            if (O == G && G && lo >= 0 && (uint64_t)hi + a.size <= size && std::min(al, baseAl) >= a.align) { nSafe++; return; }
            if (!isPowerOf2_64(size) || a.len) die("an access to shared memory", a.I);
            Value *o = B.CreateAnd(B.CreateSub(B.CreatePtrToInt(P, I64), B.CreatePtrToInt(G, I64)), (size - 1) & ~(uint64_t)(a.size - 1));
            if (!isPowerOf2_64(a.size)) die("an access to shared memory", a.I);
            a.I->setOperand(a.op, B.CreatePtrAdd(G, o));
            return;
        }
        if (as != 0) die("an access to another address space", a.I);
        if (O && !a.len && lo >= 0) {
            uint64_t size = 0; unsigned baseAl = 1;
            if (auto *G = dyn_cast<GlobalVariable>(O)) {
                size = DL->getTypeAllocSize(G->getValueType()).getFixedValue();
                baseAl = (unsigned)std::min<uint64_t>(std::max<uint64_t>(DL->getPreferredAlign(G).value(), 8), 16);
            } else if (auto it = S.frames.find(O); it != S.frames.end()) {
                size = it->second.size; baseAl = it->second.align;
            }
            if ((uint64_t)hi + a.size <= size && std::min(al, baseAl) >= a.align) {
                nSafe++;
                if (!isa<AllocaInst, Argument>(O) && !isa<MemIntrinsic, CallBase>(a.I)) setAddr(a, P, B.CreateIntToPtr(B.CreatePtrToInt(P, I64), PtrG), 0, B);
                return;
            }
        }
        if (NoChecks) return;
        int64_t off;
        Value *B0 = stripConst(P, off);
        if (off < -MARGIN || off + (int64_t)a.size > MARGIN || isa<Constant>(B0)) { B0 = P; off = 0; }
        // (an access of length 0 has no address)
        auto note = [&](Value *v) { wrong(S, B, a.len ? B.CreateSelect(B.CreateICmpEQ(a.len, ConstantInt::get(a.len->getType(), 0)), ConstantInt::get(I32, 0), v) : v); };
        auto make = [&](Value *lo32, unsigned align) {
            Seen s; s.lo = lo32; s.align = align;
            Value *a64 = B.CreateOr(S.hi64, B.CreateZExt(lo32, I64));
            s.generic = B.CreateIntToPtr(a64, Ptr);
            s.glob = B.CreateIntToPtr(a64, PtrG);
            return s;
        };
        Seen s = T.lookup(B0);
        if (s.generic) {
            nReuse++;
        } else if (auto *Sel = dyn_cast<SelectInst>(B0)) {
            int64_t o1 = 0, o2 = 0;
            Value *v1 = stripConst(Sel->getTrueValue(), o1), *v2 = stripConst(Sel->getFalseValue(), o2);
            Seen s1 = T.lookup(v1), s2 = T.lookup(v2);
            if (s1.generic && s2.generic) {
                if (o1 == 0 && o2 == 0) {
                    Value *cond = B.CreateFreeze(Sel->getCondition());
                    s.lo = B.CreateSelect(cond, s1.lo, s2.lo);
                    s.generic = B.CreateSelect(cond, s1.generic, s2.generic);
                    s.glob = B.CreateSelect(cond, s1.glob, s2.glob);
                    s.align = std::min(s1.align, s2.align);
                    nSelReuse++;
                    nReuse++;
                } else if (!a.len &&
                           o1 + off >= -MARGIN && o1 + off + (int64_t)a.size <= MARGIN &&
                           o2 + off >= -MARGIN && o2 + off + (int64_t)a.size <= MARGIN &&
                           std::min({s1.align, lowBit(o1), lowBit(off)}) >= a.align &&
                           std::min({s2.align, lowBit(o2), lowBit(off)}) >= a.align) {
                    Value *cond = B.CreateFreeze(Sel->getCondition());
                    const bool useG = isa<LoadInst, StoreInst, AtomicRMWInst, AtomicCmpXchgInst>(a.I);
                    Value *b1 = useG ? s1.glob : s1.generic, *b2 = useG ? s2.glob : s2.generic;
                    if (o1 + off) b1 = B.CreatePtrAdd(b1, ConstantInt::getSigned(I64, o1 + off));
                    if (o2 + off) b2 = B.CreatePtrAdd(b2, ConstantInt::getSigned(I64, o2 + off));
                    a.I->setOperand(a.op, B.CreateSelect(cond, b1, b2));
                    nSafe++; nSelReuse++;
                    return;         // do NOT insert B0 into T: margin bounds must never compound
                }
            }
        }
        if (!s.generic) {
            // Multi-level bounded-GEP check elimination: walk up to 4 chained GEPs until reaching a checked base in T.
            if (!a.len && isa<GetElementPtrInst>(B0)) {
                SmallVector<std::pair<GetElementPtrInst *, int64_t>, 4> chain;
                int64_t glo = 0, ghi = 0;
                unsigned gal = 16;
                Value *cur = B0;
                bool ok = true;
                Seen q;
                for (int depth = 0; depth < 4; depth++) {
                    auto *G = dyn_cast<GetElementPtrInst>(cur);
                    if (!G || !gepRange(cast<GEPOperator>(G), glo, ghi, gal, /*constOnly=*/false)) { ok = false; break; }
                    int64_t co = 0;
                    Value *next = stripConst(G->getPointerOperand(), co);
                    if (std::abs(co) >= MARGIN) { ok = false; break; }
                    glo += co; ghi += co; gal = std::min(gal, lowBit(co));
                    chain.push_back({G, co});
                    if (Seen cand = T.lookup(next); cand.generic) { q = cand; break; }
                    cur = next;
                }
                if (ok && q.generic) {
                    const int64_t totLo = glo + off, totHi = ghi + off;
                    const unsigned effAl = std::min({q.align, gal, lowBit(off)});
                    if (totLo >= -MARGIN && totHi + (int64_t)a.size <= MARGIN && effAl >= a.align) {
                        Value *p = isa<LoadInst, StoreInst, AtomicRMWInst, AtomicCmpXchgInst>(a.I) ? q.glob : q.generic;
                        for (int k = (int)chain.size() - 1; k >= 0; k--) {
                            GetElementPtrInst *G = chain[k].first;
                            if (chain[k].second) p = B.CreatePtrAdd(p, ConstantInt::getSigned(I64, chain[k].second));
                            SmallVector<Value *, 4> idxs;
                            for (Value *idx : G->indices()) idxs.push_back(isa<Constant>(idx) ? idx : B.CreateFreeze(idx));
                            p = B.CreateGEP(G->getSourceElementType(), p, idxs);
                        }
                        if (off) p = B.CreatePtrAdd(p, ConstantInt::getSigned(I64, off));
                        a.I->setOperand(a.op, p);
                        nSafe++; nGepSafe++;
                        return;     // do NOT insert B0 into T: margin bounds must never compound
                    }
                }
            }
            // An element of an array: the array's address may be known to be aligned.
            Value *V = B0;
            unsigned al = 1;
            if (auto *G = dyn_cast<GetElementPtrInst>(B0)) {
                int64_t o0;
                Value *P0 = stripConst(G->getPointerOperand(), o0);
                if (Seen q = T.lookup(P0); q.generic && std::abs(o0) < MARGIN) {
                    al = std::min(q.align, lowBit(o0));
                    for (gep_type_iterator t = gep_type_begin(G), E = gep_type_end(G); t != E; ++t)
                        al = std::min(al, t.getStructTypeOrNull() ? lowBit(DL->getStructLayout(t.getStructType())->getElementOffset(cast<ConstantInt>(t.getOperand())->getZExtValue()))
                                                                  : lowBit(t.getSequentialElementStride(*DL).getFixedValue()));
                    auto *N = cast<GetElementPtrInst>(G->clone());
                    N->setOperand(0, o0 ? B.CreatePtrAdd(q.generic, ConstantInt::getSigned(I64, o0)) : q.generic);
                    N->insertBefore(a.I->getIterator());
                    V = N;
                }
            }
            // (frozen: one value, whatever the optimizer knows or assumes about it)
            // Keep checks 32-bit so ptxas fuses (hi ^ hi32) | (lo & (align-1)) into SM80 LOP3.LUT.
            Value *X = B.CreatePtrToInt(B.CreateFreeze(V), I64);
            Value *hi = B.CreateXor(B.CreateTrunc(B.CreateLShr(X, 32), I32), S.hi32);
            Value *lo = B.CreateTrunc(X, I32);
            if (off % (int64_t)a.align == 0 && al < a.align) {
                note(B.CreateOr(hi, B.CreateAnd(lo, a.align - 1)));
                s = make(B.CreateAnd(lo, ~(a.align - 1)), a.align);
                nAlign++;
            } else {
                note(hi);
                s = make(lo, al);
            }
            nCheck++;
        }
        if (off % (int64_t)a.align != 0) {                            // the alignment is that of base + offset
            Value *x = B.CreateAdd(s.lo, ConstantInt::get(I32, (uint32_t)off));
            note(B.CreateAnd(x, a.align - 1));
            Seen t = make(B.CreateAnd(x, ~(a.align - 1)), a.align);
            if (!a.len) T.insert(B0, s);
            s = t; off = 0;
            nAlign++;
        } else {
            if (s.align < a.align) {
                note(B.CreateAnd(s.lo, a.align - 1));
                s = make(B.CreateAnd(s.lo, ~(a.align - 1)), a.align);
                nAlign++;
            }
            if (!a.len) T.insert(B0, s);
        }
        setAddr(a, s.generic, s.glob, off, B);
        if (a.len) {                                                  // [p, p + len) must end inside the window
            auto *MI = cast<MemIntrinsic>(a.I);
            Value *L = MI->getLength(), *end = B.CreateSub(ConstantInt::getSigned(I64, (1ll << 32) + MARGIN - off), B.CreateZExt(s.lo, I64));
            Value *far = B.CreateICmpUGT(B.CreateZExtOrTrunc(L, I64), end);
            wrong(S, B, B.CreateZExt(far, I32));
            MI->setLength(B.CreateSelect(far, ConstantInt::get(L->getType(), 0), L));
        }
    }
    // Before returns (and calls): if an address was wrong, the program ends.
    void reports(FnState &S) {
        std::vector<Instruction *> at;
        for (Instruction &I : instructions(*S.F)) {
            auto *CB = dyn_cast<CallBase>(&I);
            if (isa<ReturnInst>(I) || (AtCalls && CB && !isa<IntrinsicInst>(CB) && !CB->isInlineAsm())) at.push_back(&I);
        }
        for (Instruction *I : at) {
            IRBuilder<> B(I);
            splits.push_back({I, B.CreateICmpNE(B.CreateLoad(I32, S.wrong), ConstantInt::get(I32, 0)), false});
            B.CreateStore(ConstantInt::get(I32, 0), S.wrong);         // (it is 0 from here on: no register is needed during the call)
        }
        std::vector<Value *> conds;
        for (auto &x : splits) if (!x.full) conds.push_back(x.bad);
        applySplits(S);
        DominatorTree DT(*S.F);
        if (!isAllocaPromotable(S.wrong)) die("the register of wrong addresses", S.wrong);
        PromoteMemToReg({S.wrong}, DT);
        S.wrong = nullptr;
        SimplifyQuery Q(*DL);
        for (Value *c : conds) {                                      // nothing to report there
            auto *I = dyn_cast<Instruction>(c);
            Value *v = I ? simplifyInstruction(I, Q) : nullptr;
            if (auto *K = dyn_cast_or_null<ConstantInt>(v)) {
                BasicBlock *BB = I->getParent();
                I->replaceAllUsesWith(K); I->eraseFromParent();
                ConstantFoldTerminator(BB);
            } else nReports++;
        }
    }
    bool fastMemCall(FnState &S, Instruction *I) {
        auto isLocalStack = [&](Value *V) {
            Value *U = getUnderlyingObject(V);
            return isa<AllocaInst, Argument>(U) && S.frames.count(U);
        };
        if (auto *MI = dyn_cast<MemIntrinsic>(I)) {
            if (MI->isVolatile() || MI->getDestAddressSpace() != 0) return false;
            auto *MT = dyn_cast<MemTransferInst>(MI);
            if (MT && MT->getSourceAddressSpace() != 0) return false;
            if (auto *K = dyn_cast<ConstantInt>(MI->getLength()); K && K->getZExtValue() <= 64) return false;
            if (isLocalStack(MI->getRawDest()) || (MT && isLocalStack(MT->getRawSource()))) return false;
            IRBuilder<> B(MI);
            Value *len = B.CreateZExtOrTrunc(MI->getLength(), I64);
            if (isa<MemCpyInst>(MI) && FnMemcpy) {
                B.CreateCall(FnMemcpy, {MI->getRawDest(), MT->getRawSource(), len});
                MI->eraseFromParent(); nFastMem++; return true;
            }
            if (isa<MemMoveInst>(MI) && FnMemmove) {
                B.CreateCall(FnMemmove, {MI->getRawDest(), MT->getRawSource(), len});
                MI->eraseFromParent(); nFastMem++; return true;
            }
            if (auto *MS = dyn_cast<MemSetInst>(MI); MS && FnMemset) {
                B.CreateCall(FnMemset, {MS->getRawDest(), B.CreateZExt(MS->getValue(), I32), len});
                MI->eraseFromParent(); nFastMem++; return true;
            }
            return false;
        }
        if (auto *CB = dyn_cast<CallBase>(I); CB && !CB->isInlineAsm()) {
            if (auto *G = dyn_cast<Function>(CB->getCalledOperand())) {
                auto it = fastFns.find(G->getName());
                if (it != fastFns.end() && it->second->getFunctionType() == CB->getFunctionType()) {
                    for (Value *arg : CB->args()) if (arg->getType()->isPointerTy() && isLocalStack(arg)) return false;
                    CB->setCalledFunction(it->second);
                    nFastMem++;
                    return true;
                }
            }
        }
        return false;
    }
    void addresses(FnState &S) {
        DominatorTree DT(*S.F);
        Table T;
        // dominator tree walk: an address made safe in a block that dominates this one can be used here
        struct Node { DomTreeNode *N; DomTreeNode::iterator next; std::unique_ptr<Table::ScopeTy> scope; };
        std::vector<Node> st;
        auto enter = [&](DomTreeNode *N) {
            st.push_back({N, N->begin(), std::make_unique<Table::ScopeTy>(T)});
            for (Instruction &I : make_early_inc_range(*N->getBlock())) {
                known(&I);
                if (fastMemCall(S, &I)) continue;
                SmallVector<Acc, 4> as;
                accesses(&I, as);
                for (Acc &a : as) access(S, a, T);
            }
        };
        enter(DT.getRootNode());
        while (!st.empty()) {
            if (st.back().next == st.back().N->end()) { st.pop_back(); continue; }
            DomTreeNode *c = *st.back().next++;
            enter(c);
        }
    }
    void applySplits(FnState &S) {
        for (auto &[I, bad, full] : splits) {
            BasicBlock *BB = I->getParent();
            BasicBlock *N = BB->splitBasicBlock(I->getIterator());
            BB->getTerminator()->eraseFromParent();
            IRBuilder<> B(BB);
            B.CreateCondBr(bad, full ? fullBlock(S) : faultBlock(S), N, MDBuilder(*C).createBranchWeights(1, 1u << 20));
        }
        splits.clear();
    }

    // ---------------------------------------------------------------- 4. indirect calls
    // One trampoline per signature. (ptxas and nvlink look at every address-taken function at each indirect call site;
    // with CPython's 100,000 sites that takes hours and hundreds of GB.)
    struct Tramp { Function *F; FunctionType *T; AttributeList A; };
    std::vector<Tramp> tramps;
    AttributeList abiAttrs(AttributeList L, unsigned nargs) {
        auto keep = [&](AttributeSet s) {
            AttrBuilder b(*C);
            for (auto k : {Attribute::SExt, Attribute::ZExt}) if (s.hasAttribute(k)) b.addAttribute(k);
            if (s.hasAttribute(Attribute::ByVal)) { b.addAttribute(s.getAttribute(Attribute::ByVal)); if (s.hasAttribute(Attribute::Alignment)) b.addAttribute(s.getAttribute(Attribute::Alignment)); }
            if (s.hasAttribute(Attribute::StructRet)) b.addAttribute(s.getAttribute(Attribute::StructRet));
            return AttributeSet::get(*C, b);
        };
        SmallVector<AttributeSet, 8> ps;
        for (unsigned k = 0; k < nargs; k++) ps.push_back(keep(L.getParamAttrs(k)));
        return AttributeList::get(*C, AttributeSet(), keep(L.getRetAttrs()), ps);
    }
    AttributeList abiAttrs(CallBase *CB) { return abiAttrs(CB->getAttributes(), CB->arg_size()); }
    AttributeList abiAttrs(Function *F) { return abiAttrs(F->getAttributes(), F->arg_size()); }
    void indirect(Function &F) {
        for (Instruction &I : make_early_inc_range(instructions(F))) {
            auto *CB = dyn_cast<CallBase>(&I);
            if (!CB || CB->isInlineAsm() || isa<Function>(CB->getCalledOperand())) continue;
            if (!isa<CallInst>(CB)) die("an indirect call that is not a call instruction", CB);
            FunctionType *T = CB->getFunctionType();
            if (T->isVarArg()) die("an indirect call with variable arguments", CB);
            AttributeList A = abiAttrs(CB);
            Tramp *t = nullptr;
            for (auto &x : tramps) if (x.T == T && x.A == A) { t = &x; break; }
            SmallVector<AttributeSet, 8> ps{AttributeSet()};
            for (unsigned k = 0; k < CB->arg_size(); k++) ps.push_back(A.getParamAttrs(k));
            AttributeList A1 = AttributeList::get(*C, AttributeSet(), A.getRetAttrs(), ps);
            if (!t) {
                SmallVector<Type *, 8> ts{Ptr};
                for (Type *p : T->params()) ts.push_back(p);
                auto *N = Function::Create(FunctionType::get(T->getReturnType(), ts, false), GlobalValue::InternalLinkage, "__gcpu_tr_" + Twine(tramps.size()), *M);
                N->setAttributes(A1);
                N->addFnAttr(Attribute::NoInline); N->addFnAttr(KERNEL);
                tramps.push_back({N, T, A});
                t = &tramps.back();
            }
            SmallVector<Value *, 8> args{CB->getCalledOperand()};
            for (Value *v : CB->args()) args.push_back(v);
            auto *N = CallInst::Create(t->F->getFunctionType(), t->F, args, "", CB->getIterator());
            N->setAttributes(A1);
            N->takeName(CB);
            CB->replaceAllUsesWith(N);
            CB->eraseFromParent();
            nSites++;
        }
    }
    void trampolineBodies(GlobalVariable *Tab, GlobalVariable *KindTab, unsigned kindBytes) {
        Type *KT = kindBytes == 1 ? I8 : Type::getInt16Ty(*C);
        for (size_t ti = 0; ti < tramps.size(); ti++) {
            auto &t = tramps[ti];
            auto *E = BasicBlock::Create(*C, "", t.F), *Chk = BasicBlock::Create(*C, "chk", t.F),
                 *Bad = BasicBlock::Create(*C, "bad", t.F), *Ok = BasicBlock::Create(*C, "ok", t.F);
            IRBuilder<> B(E);
            Value *X = B.CreatePtrToInt(t.F->getArg(0), I64), *lo = B.CreateTrunc(X, I32);
            Value *bad = B.CreateICmpNE(B.CreateTrunc(B.CreateLShr(X, 32), I32), ConstantInt::get(I32, NPY_FN_HI));
            bad = B.CreateOr(bad, B.CreateICmpUGE(lo, ConstantInt::get(I32, fns.size() * 8)));
            bad = B.CreateOr(bad, B.CreateICmpNE(B.CreateAnd(lo, 7), ConstantInt::get(I32, 0)));
            B.CreateCondBr(bad, Bad, Chk, MDBuilder(*C).createBranchWeights(1, 1u << 20));
            B.SetInsertPoint(Chk);
            Value *idx = B.CreateZExt(B.CreateLShr(lo, 3), I64);
            Value *offK = kindBytes == 1 ? idx : B.CreateShl(idx, 1);
            Value *k = B.CreateAlignedLoad(KT, B.CreatePtrAdd(KindTab, offK), Align(kindBytes));
            B.CreateCondBr(B.CreateICmpNE(k, ConstantInt::get(KT, ti)), Bad, Ok, MDBuilder(*C).createBranchWeights(1, 1u << 20));
            B.SetInsertPoint(Bad); faultCall(B, 1); B.CreateUnreachable();
            B.SetInsertPoint(Ok);
            Value *f = B.CreateAlignedLoad(Ptr, B.CreatePtrAdd(Tab, B.CreateZExt(lo, I64)), Align(8));
            SmallVector<Value *, 8> args;
            for (unsigned k = 1; k < t.F->arg_size(); k++) args.push_back(t.F->getArg(k));
            auto *R = B.CreateCall(t.T, f, args);
            R->setAttributes(t.A);
            if (t.T->getReturnType()->isVoidTy()) B.CreateRetVoid(); else B.CreateRet(R);
        }
    }

    // ---------------------------------------------------------------- 5. globals
    void put(uint64_t off, uint64_t v, unsigned n) { for (unsigned k = 0; k < n; k++) image[off + k] = (uint8_t)(v >> (8 * k)); }
    // a constant address or integer: the window (with an offset), a function, or a plain number
    enum Kind { NUM, WIN };
    Kind eval(Constant *K, uint64_t &v) {
        if (K->isNullValue() || isa<UndefValue>(K)) { v = 0; return NUM; }
        if (auto *I = dyn_cast<ConstantInt>(K)) { if (I->getBitWidth() > 64) die("a wide integer", K); v = I->getZExtValue(); return NUM; }
        if (auto *F = dyn_cast<Function>(K)) { v = cast<ConstantInt>(fnValue(F))->getZExtValue(); return NUM; }
        if (auto *G = dyn_cast<GlobalVariable>(K)) { auto it = at.find(G); if (it == at.end()) die("an address outside the window", K); v = it->second; return WIN; }
        if (auto *G = dyn_cast<GEPOperator>(K)) {
            APInt o(64, 0);
            if (!G->accumulateConstantOffset(*DL, o)) die("a constant address", K);
            Kind k = eval(cast<Constant>(G->getPointerOperand()), v); v += o.getSExtValue(); return k;
        }
        if (auto *E = dyn_cast<ConstantExpr>(K)) {
            uint64_t a, b;
            switch (E->getOpcode()) {
            case Instruction::PtrToInt: case Instruction::PtrToAddr: case Instruction::IntToPtr: case Instruction::BitCast: return eval(E->getOperand(0), v);
            case Instruction::Add: { Kind x = eval(E->getOperand(0), a), y = eval(E->getOperand(1), b); if (x == WIN && y == WIN) break; v = a + b; return x == WIN || y == WIN ? WIN : NUM; }
            case Instruction::Sub: { Kind x = eval(E->getOperand(0), a), y = eval(E->getOperand(1), b); v = a - b; if (x == y) return NUM; if (x == WIN) return WIN; break; }
            case Instruction::Trunc: if (eval(E->getOperand(0), a) == NUM) { v = a & maskTrailingOnes<uint64_t>(E->getType()->getIntegerBitWidth()); return NUM; } break;
            default: break;
            }
        }
        die("a constant that cannot be placed in the window", K);
    }
    void emit(Constant *K, uint64_t off) {
        if (K->isNullValue() || isa<UndefValue>(K)) return;
        Type *T = K->getType();
        if (auto *D = dyn_cast<ConstantDataSequential>(K)) {
            StringRef r = D->getRawDataValues();
            memcpy(&image[off], r.data(), r.size());
            return;
        }
        if (auto *F = dyn_cast<ConstantFP>(K)) { APInt b = F->getValueAPF().bitcastToAPInt(); put(off, b.getZExtValue(), b.getBitWidth() / 8); return; }
        if (auto *I = dyn_cast<ConstantInt>(K); I && I->getBitWidth() > 64) {
            const unsigned n = (unsigned)DL->getTypeStoreSize(T).getFixedValue();
            for (unsigned k = 0; k < n; k += 8) put(off + k, I->getValue().extractBitsAsZExtValue(std::min(64u, I->getBitWidth() - 8 * k), 8 * k), std::min(8u, n - k));
            return;
        }
        if (isa<ConstantStruct>(K)) {
            auto *L = DL->getStructLayout(cast<StructType>(T));
            for (unsigned k = 0; k < K->getNumOperands(); k++) emit(cast<Constant>(K->getOperand(k)), off + L->getElementOffset(k));
            return;
        }
        if (isa<ConstantArray>(K)) {
            const uint64_t s = DL->getTypeAllocSize(cast<ArrayType>(T)->getElementType()).getFixedValue();
            for (unsigned k = 0; k < K->getNumOperands(); k++) emit(cast<Constant>(K->getOperand(k)), off + k * s);
            return;
        }
        if (isa<ConstantVector>(K)) {
            const uint64_t s = DL->getTypeAllocSize(cast<FixedVectorType>(T)->getElementType()).getFixedValue();
            for (unsigned k = 0; k < K->getNumOperands(); k++) emit(cast<Constant>(K->getOperand(k)), off + k * s);
            return;
        }
        uint64_t v;
        const unsigned n = (unsigned)DL->getTypeStoreSize(T).getFixedValue();
        if (eval(K, v) == WIN) {
            if (n != 8 || off % 4) die("a stored address", K);
            rel.push_back((uint32_t)off + 4);
            v &= 0xffffffffull;
        }
        put(off, v, n);
    }
    static void owners(Constant *K, std::set<Function *> &fs, bool &data) {
        for (User *U : K->users()) {
            if (auto *I = dyn_cast<Instruction>(U)) fs.insert(I->getFunction());
            else if (isa<GlobalVariable>(U)) data = true;
            else if (auto *C2 = dyn_cast<Constant>(U)) owners(C2, fs, data);
        }
    }
    void globals() {
        std::vector<GlobalVariable *> gs;
        for (GlobalVariable &G : make_early_inc_range(M->globals())) {
            if (G.getAddressSpace() != 0 || G.getName().starts_with("llvm.") || &G == Fault || &G == Over) continue;
            std::set<Function *> fs; bool data = false, inK = false, inU = false;
            owners(&G, fs, data);
            for (Function *F : fs) (isKernel(*F) ? inK : inU) = true;
            if (!inU && !data) { if (!inK && !G.isDeclaration()) G.eraseFromParent(); continue; }      // the runtime's own (or unused)
            if (inK) {                                  // a constant that both use (merged strings): one copy each
                if (!G.isConstant() || G.isDeclaration()) die("the runtime and the program share a variable", &G);
                auto *N = new GlobalVariable(*M, G.getValueType(), true, GlobalValue::InternalLinkage, G.getInitializer(), G.getName() + ".k");
                N->setAlignment(G.getAlign());
                convertUsersOfConstantsToInstructions({&G});
                G.replaceUsesWithIf(N, [](Use &U) { auto *I = dyn_cast<Instruction>(U.getUser()); return I && isKernel(*I->getFunction()); });
            }
            if (G.isDeclaration()) die("a variable without a definition", &G);
            gs.push_back(&G);
        }
        // initialized data first, then what is zero
        std::stable_partition(gs.begin(), gs.end(), [](GlobalVariable *G) { return !G->getInitializer()->isNullValue(); });
        uint64_t off = NPY_DATA_OFF, end = off;
        for (GlobalVariable *G : gs) {
            off = alignTo(off, std::max<uint64_t>(DL->getPreferredAlign(G).value(), 8));
            at[G] = off;
            off += std::max<uint64_t>(DL->getTypeAllocSize(G->getValueType()).getFixedValue(), 1);
            if (!G->getInitializer()->isNullValue()) end = off;
        }
        dataEnd = off;
        if (dataEnd > (64u << 20)) die("the program has more than 64 MiB of variables");
        image.assign(alignTo(end - NPY_DATA_OFF, 8), 0);
        for (GlobalVariable *G : gs) {
            const uint64_t o = at[G] - NPY_DATA_OFF;
            if (!G->getInitializer()->isNullValue()) emit(G->getInitializer(), o);
        }
    }
    uint64_t dataEnd = 0;
    void replaceGlobals(std::vector<FnState> &fs) {
        SmallVector<Constant *, 0> all;
        for (auto &[G, o] : at) all.push_back(G);
        for (Function *F : user) all.push_back(F);
        convertUsersOfConstantsToInstructions(all);     // (only those in functions; initializers are in the image already)
        std::map<Function *, FnState *> st;
        for (FnState &S : fs) {
            st[S.F] = &S;
            BasicBlock &E = S.F->getEntryBlock();       // (that may have put instructions at the very start)
            for (Value *v : {S.hi64, cast<Instruction>(S.hi64)->getOperand(0), S.hi32}) cast<Instruction>(v)->moveBefore(E, E.getFirstInsertionPt());
        }
        auto uses = [&](Constant *K, auto make) {
            SmallVector<Use *, 16> us;
            SmallSetVector<PHINode *, 4> phis;
            for (Use &U : K->uses())
                if (auto *I = dyn_cast<Instruction>(U.getUser()); I && !isKernel(*I->getFunction())) {
                    if (auto *N = dyn_cast<PHINode>(I)) phis.insert(N); else us.push_back(&U);
                }
            for (Use *U : us) {
                auto *I = cast<Instruction>(U->getUser());
                IRBuilder<> B(I);
                U->set(make(B, *st[I->getFunction()]));
            }
            for (PHINode *N : phis) {                   // one value per predecessor, also when it is listed twice
                std::map<BasicBlock *, Value *> per;
                for (unsigned k = 0; k < N->getNumIncomingValues(); k++) {
                    if (N->getIncomingValue(k) != K) continue;
                    Value *&v = per[N->getIncomingBlock(k)];
                    if (!v) { IRBuilder<> B(N->getIncomingBlock(k)->getTerminator()); v = make(B, *st[N->getFunction()]); }
                    N->setIncomingValue(k, v);
                }
            }
        };
        for (auto &[G, o] : at) { const uint64_t off = o; uses(G, [&](IRBuilder<> &B, FnState &S) { return winPtr(S, B, off); }); }
        for (Function *F : user) {
            bool taken = false;
            for (Use &U : F->uses()) { auto *CB = dyn_cast<CallBase>(U.getUser()); if (isa<Instruction>(U.getUser()) && !(CB && CB->isCallee(&U))) taken = true; }
            if (!taken) continue;
            Constant *v = nullptr;
            for (Use &U : make_early_inc_range(F->uses())) {
                auto *I = dyn_cast<Instruction>(U.getUser());
                auto *CB = dyn_cast<CallBase>(U.getUser());
                if (!I || isKernel(*I->getFunction()) || (CB && CB->isCallee(&U))) continue;
                if (!v) v = ConstantExpr::getIntToPtr(fnValue(F), Ptr);
                U.set(v);
            }
        }
        for (auto &[G, o] : at) G->setInitializer(Constant::getNullValue(G->getValueType()));   // no references between them
        for (auto &[G, o] : at) {
            G->removeDeadConstantUsers();
            if (!G->use_empty()) {
                for (User *U : G->users()) if (!isa<GlobalVariable>(U)) die("a use of a variable is left", U);
            }
        }
        for (auto &[G, o] : at) if (G->use_empty()) G->eraseFromParent(); else die("a variable is left", G);
        at.clear();
    }
    void define(StringRef name, Constant *v, unsigned align = 8, unsigned as = 0) {
        GlobalVariable *D = M->getGlobalVariable(name, true);
        auto *N = new GlobalVariable(*M, v->getType(), true, GlobalValue::ExternalLinkage, v, "", nullptr, GlobalValue::NotThreadLocal, as);
        N->setAlignment(Align(align));
        if (D) { D->replaceAllUsesWith(N); N->takeName(D); D->eraseFromParent(); } else N->setName(name);
    }

    PreservedAnalyses run(Module &Mod, ModuleAnalysisManager &) {
        M = &Mod; DL = &M->getDataLayout(); C = &M->getContext();
        I8 = Type::getInt8Ty(*C); I32 = Type::getInt32Ty(*C); I64 = Type::getInt64Ty(*C); Ptr = PointerType::get(*C, 0); PtrG = PointerType::get(*C, 1);
        for (const char *nm : {"memcpy", "memmove", "memset", "memcmp", "memchr", "strlen", "strcmp", "strncmp"}) {
            if (Function *F = M->getFunction((std::string("__gcpu_") + nm)); F && !F->isDeclaration() && isKernel(*F)) fastFns[nm] = F;
        }
        FnMemcpy = fastFns.count("memcpy") ? fastFns["memcpy"] : nullptr;
        FnMemmove = fastFns.count("memmove") ? fastFns["memmove"] : nullptr;
        FnMemset = fastFns.count("memset") ? fastFns["memset"] : nullptr;
        WinHi = M->getGlobalVariable("gcpu_win_hi", true); Fault = M->getGlobalVariable("gcpu_fault", true);
        Over = M->getGlobalVariable("gcpu_stack_over", true);
        if (!WinHi || WinHi->getAddressSpace() != 4 || !WinHi->isExternallyInitialized() || !Fault || !Over) die("the runtime (gcpu_rt.cpp) is missing");
        if (GlobalVariable *U = M->getGlobalVariable("llvm.used")) U->eraseFromParent();
        if (GlobalVariable *U = M->getGlobalVariable("llvm.compiler.used")) U->eraseFromParent();
        for (GlobalAlias &A : make_early_inc_range(M->aliases())) { A.replaceAllUsesWith(A.getAliasee()); A.eraseFromParent(); }
        Usp = M->getGlobalVariable("gcpu_usp", true);
        if (!Usp || Usp->getAddressSpace() != 3) die("the runtime (gcpu_rt.cpp) has no gcpu_usp");
        for (Function &F : *M) if (!F.isDeclaration() && !isKernel(F)) user.push_back(&F);
        for (Function &F : *M) {                        // the runtime calls program code only through gcpu_dispatch
            if (F.isDeclaration() || !isKernel(F)) continue;
            for (Instruction &I : instructions(F))
                if (auto *CB = dyn_cast<CallBase>(&I))
                    if (auto *G = dyn_cast<Function>(CB->getCalledOperand()); G && !G->isIntrinsic() && !isKernel(*G) && G->getName() != "gcpu_dispatch")
                        die("the runtime calls " + G->getName(), &I);
        }
        for (Function *F : user) { strip(*F); casts(*F); }
        copies();
        std::vector<FnState> fs;
        fs.reserve(user.size());
        for (Function *F : user) {
            for (Instruction &I : instructions(*F))
                if (auto *CB = dyn_cast<CallBase>(&I))
                    if (auto *G = dyn_cast<Function>(CB->getCalledOperand()); G && !G->isIntrinsic()) {
                        if (G->isDeclaration()) die("an undefined function", &I);
                        if (isKernel(*G) && !G->hasFnAttribute(Attribute::NoInline)) die("a runtime function that could be inlined", &I);
                    }
            fs.push_back({F});
            FnState &S = fs.back();
            S.id = 2 + (unsigned)fs.size() - 1;         // gcpu_fault: 1 = a call of something that is no function
            IRBuilder<> B(&*F->getEntryBlock().getFirstInsertionPt());
            S.wrong = B.CreateAlloca(I32, nullptr, "wrong");
            while (isa<AllocaInst>(&*B.GetInsertPoint())) B.SetInsertPoint(B.GetInsertPoint()->getNextNode());
            B.CreateStore(ConstantInt::get(I32, 0), S.wrong);
            S.hi32 = B.CreateLoad(I32, WinHi, "win");
            S.hi64 = B.CreateShl(B.CreateZExt(S.hi32, I64), 32);
            unreachables(S);
            stack(S);
            addresses(S);
            reports(S);
            indirect(*F);
        }
        globals();
        replaceGlobals(fs);
        // what the runtime needs to set the program up
        std::vector<uint64_t> w(image.size() / 8);
        memcpy(w.data(), image.data(), image.size());
        define("gcpu_image", ConstantDataArray::get(*C, ArrayRef<uint64_t>(w)), 16);
        std::sort(rel.begin(), rel.end());
        define("gcpu_rel", ConstantDataArray::get(*C, ArrayRef<uint32_t>(rel)), 8);
        define("gcpu_image_bytes", ConstantInt::get(I32, image.size()));
        define("gcpu_rel_n", ConstantInt::get(I32, rel.size()));
        define("gcpu_data_end", ConstantInt::get(I32, dataEnd));
        std::vector<Constant *> fp(fns.begin(), fns.end());
        const unsigned kindBytes = tramps.size() < 255 ? 1u : 2u;
        if (tramps.size() >= 65535) die("too many indirect call signatures");
        // Constant memory (addrspace 4) is capped at 64 KiB; spill large tables automatically to global read-only memory (addrspace 1).
        const unsigned tabAs = fp.size() * (8 + kindBytes) <= 60000 ? 4u : 1u;
        define("gcpu_fntab", ConstantArray::get(ArrayType::get(Ptr, fp.size()), fp), 8, tabAs);
        auto findKind = [&](Function *F) -> uint16_t {
            FunctionType *T = F->getFunctionType();
            AttributeList A = abiAttrs(F);
            for (size_t ti = 0; ti < tramps.size(); ti++) if (tramps[ti].T == T && tramps[ti].A == A) return (uint16_t)ti;
            return kindBytes == 1 ? 0xffu : 0xffffu;
        };
        if (kindBytes == 1) {
            std::vector<uint8_t> fk; fk.reserve(fns.size());
            for (Function *F : fns) fk.push_back((uint8_t)findKind(F));
            define("gcpu_fnkind", ConstantDataArray::get(*C, ArrayRef<uint8_t>(fk)), 1, tabAs);
        } else {
            std::vector<uint16_t> fk; fk.reserve(fns.size());
            for (Function *F : fns) fk.push_back(findKind(F));
            define("gcpu_fnkind", ConstantDataArray::get(*C, ArrayRef<uint16_t>(fk)), 2, tabAs);
        }
        trampolineBodies(M->getGlobalVariable("gcpu_fntab", true), M->getGlobalVariable("gcpu_fnkind", true), kindBytes);
        for (Function *F : user) F->removeDeadConstantUsers();
        if (!MapFile.empty()) {
            std::error_code ec; raw_fd_ostream o(MapFile, ec);
            o << "1 (a call of something that is no function)\n";
            for (FnState &S : fs) o << S.id << " " << S.F->getName() << "\n";
        }
        errs() << "gcpu-sandbox: " << user.size() << " functions; " << nAccess << " accesses: " << nSafe << " in bounds by construction (" << nGepSafe << " bounded GEP), "
               << nReuse << " of an address made safe before (" << nSelReuse << " select), " << nCheck << " new addresses, " << nAlign << " alignments; " << nFastMem << " fast mem/str calls; " << nReports
               << " places to report a wrong one; " << nCopies << " functions with a copy for private arguments; stack variables: " << nAlloca << ", "
               << nUnsafe << " moved, " << nLocal << " of them for a part of one block (" << nFrames << " functions with a second frame, largest "
               << maxFrame << " bytes, " << maxFrameFn << "); " << nSites << " indirect calls of " << tramps.size()
               << " kinds, " << fns.size() << " functions as pointers; data " << (dataEnd - NPY_DATA_OFF) << " bytes, " << image.size()
               << " initialized, " << rel.size() << " addresses in it\n";
        for (Function *F : user) if (verifyFunction(*F, &errs())) { F->print(errs()); die("the result is not valid", F); }
        if (verifyModule(*M, &errs())) die("the result is not valid");
        return PreservedAnalyses::none();
    }
    static bool isRequired() { return true; }
};

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
    return {LLVM_PLUGIN_API_VERSION, "gcpu-sandbox", "1", [](PassBuilder &PB) {
                PB.registerPipelineParsingCallback([](StringRef n, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
                    if (n == "gcpu-mark") { MPM.addPass(Mark()); return true; }
                    if (n == "gcpu-sandbox") { MPM.addPass(Sandbox()); return true; }
                    return false;
                });
            }};
}

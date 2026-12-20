import Lean.Data.Json

/- A sparse coupling records an output component, a monomial row and a
   weight slice. The coefficient uval is indexed by position in the stream.
   Selectors map compact indices back to original indices. -/
namespace Symcon

structure Term where
  out : Nat
  m : Nat
  k : Nat
  deriving Lean.FromJson

structure Certificate where
  monos : Array Nat
  weights : Array Nat
  before : List Term
  after : List Term
  deriving Lean.FromJson

def check (ms ks : Array Nat) : List Term → List Term → Bool
  | [], [] => true
  | a :: as, b :: bs =>
    a.out == b.out && ms[b.m]? == some a.m && ks[b.k]? == some a.k && check ms ks as bs
  | _, _ => false

-- Tables are arbitrary functions on original indices. The fallback is
-- unreachable for every compact lookup in an accepted certificate.
def selectRows (indices : Array Nat) (table : Nat → α) (i : Nat) : α :=
  table (indices[i]?.getD 0)

-- step receives the accumulator, coefficient position, output component,
-- monomial and weight. No assumptions about associativity or rounding.
def run (step : S → Nat → Nat → M → W → S) (mono : Nat → M) (weight : Nat → W) :
    List Term → Nat → S → S
  | [], _, acc => acc
  | t :: ts, i, acc =>
    run step mono weight ts (i + 1) (step acc i t.out (mono t.m) (weight t.k))

theorem check_sound (ms ks : Array Nat) (before after : List Term)
    (h : check ms ks before after = true)
    (step : S → Nat → Nat → M → W → S) (mono : Nat → M) (weight : Nat → W)
    (i : Nat) (acc : S) :
    run step (selectRows ms mono) (selectRows ks weight) after i acc =
    run step mono weight before i acc := by
  induction before generalizing after i acc with
  | nil => cases after <;> simp_all [check, run]
  | cons a as ih =>
    cases after with
    | nil => simp [check] at h
    | cons b bs =>
      simp only [check, Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨⟨⟨hout, hm⟩, hk⟩, tail⟩ := h
      rw [run, run, ih bs tail]
      simp [selectRows, hm, hk, hout]

-- Positive and negative checks include a repeated term, a swapped weight,
-- a missing coefficient, a changed output and an out-of-range lookup.
private def source : List Term := [⟨0, 2, 1⟩, ⟨0, 2, 1⟩]
private def target : List Term := [⟨0, 1, 0⟩, ⟨0, 1, 0⟩]
example : check #[0, 2] #[1] source target = true := by decide
example : check #[0, 2] #[2] source target = false := by decide
example : check #[0, 2] #[1] source target.tail = false := by decide
example : check #[0, 2] #[1] source [⟨1, 1, 0⟩, ⟨0, 1, 0⟩] = false := by decide
example : check #[0] #[1] source target = false := by decide

end Symcon

-- Optional development check of actual export layouts. No Lean runtime is
-- needed to produce or load a .tmace file.
def main (args : List String) : IO Unit := do
  for path in args do
    let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))
    let blocks : Array Symcon.Certificate ← IO.ofExcept (Lean.fromJson? json)
    if blocks.isEmpty then throw (IO.userError "empty certificate")
    for block in blocks do
      unless Symcon.check block.monos block.weights block.before block.after do
        throw (IO.userError s!"invalid symcon remapping in {path}")
    IO.println s!"{path}: checked {blocks.size} blocks"

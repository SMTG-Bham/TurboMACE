import Lean.Data.Json

/- A term names an output, a weight slice and the factors read from its
   monomial row. The coefficient is selected by position in the list.
   Evaluate in any commutative, associative product, including polynomial
   expressions. This is not a statement about IEEE reassociation. -/
namespace Moments

structure Term where
  out : Nat
  k : Nat
  factors : List Nat
  deriving Lean.FromJson

structure Block where
  before : List Term
  after : List Term
  deriving Lean.FromJson

def check : List Term → List Term → Bool
  | [], [] => true
  | a :: as, b :: bs =>
    a.out == b.out && a.k == b.k && decide (List.Perm a.factors b.factors) && check as bs
  | _, _ => false

variable {α : Type} (mul : α → α → α) (one : α) (x : Nat → α)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (comm : ∀ a b, mul a b = mul b a)

def product : List Nat → α
  | [] => one
  | i :: is => mul (x i) (product is)

include assoc comm in
theorem perm_product {l r : List Nat} (h : List.Perm l r) :
    product mul one x l = product mul one x r := by
  induction h with
  | nil => rfl
  | cons i _ ih => simp only [product, ih]
  | swap i j tail =>
    simp only [product]
    rw [← assoc, comm (x j) (x i), assoc]
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

def evaluate (step : S → Nat → Nat → Nat → α → S) : List Term → Nat → S → S
  | [], _, s => s
  | t :: ts, i, s =>
    evaluate step ts (i + 1) (step s i t.out t.k (product mul one x t.factors))

include assoc comm in
theorem check_sound (before after : List Term) (h : check before after = true)
    (step : S → Nat → Nat → Nat → α → S) (i : Nat) (s : S) :
    evaluate mul one x step before i s = evaluate mul one x step after i s := by
  induction before generalizing after i s with
  | nil => cases after <;> simp_all [check, evaluate]
  | cons a as ih =>
    cases after with
    | nil => simp [check] at h
    | cons b bs =>
      simp only [check, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
      obtain ⟨⟨⟨ho, hk⟩, hp⟩, ht⟩ := h
      rw [evaluate, evaluate, ho, hk, perm_product mul one x assoc comm hp, ih bs ht]

example : check [⟨1, 0, [0, 1, 1]⟩] [⟨1, 0, [1, 1, 0]⟩] = true := by decide
example : check [⟨1, 0, [0, 1, 1]⟩] [⟨1, 0, [1, 0, 0]⟩] = false := by decide

end Moments

def main (args : List String) : IO Unit := do
  for path in args do
    let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))
    let blocks : Array Moments.Block ← IO.ofExcept (Lean.fromJson? json)
    if blocks.isEmpty then throw (IO.userError "empty certificate")
    for b in blocks do
      unless Moments.check b.before b.after do
        throw (IO.userError s!"invalid moment factorisation in {path}")
    IO.println s!"{path}: checked {blocks.size} blocks"

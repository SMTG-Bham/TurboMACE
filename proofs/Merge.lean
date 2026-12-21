import Lean.Data.Json

/- Exact dyadics can be expressed as integers at a common scale. The
   feature function includes the monomial and an output selector.
   The weight scale may differ from the coefficient and feature scales. -/
namespace Merge

structure Row where
  out : Nat
  mono : Nat
  coeff : Int
  deriving DecidableEq, Lean.FromJson

structure Pair where
  left : List Row
  right : List Row
  subtract : Bool
  deriving Lean.FromJson

def negate (r : Row) : Row := { r with coeff := -r.coeff }

def check (p : Pair) : Bool :=
  decide (p.right = if p.subtract then p.left.map negate else p.left)

def column (f : Nat → Nat → Int) : List Row → Int
  | [] => 0
  | r :: rs => r.coeff * f r.out r.mono + column f rs

theorem negate_column (f : Nat → Nat → Int) (rows : List Row) :
    column f (rows.map negate) = -column f rows := by
  induction rows with
  | nil => simp [column]
  | cons r rs ih =>
    simp only [List.map_cons, column, negate, Int.neg_mul, ih]
    omega

def combine (subtract : Bool) (a b : Int) : Int :=
  if subtract then a - b else a + b

-- One element and channel, for arbitrary input features. The new weight
-- is the exact sum or difference. Apply once per accepted pair.
theorem merge_sound (p : Pair) (h : check p = true)
    (f : Nat → Nat → Int) (a b : Int) :
    column f p.left * combine p.subtract a b =
      column f p.left * a + column f p.right * b := by
  simp only [check, decide_eq_true_eq] at h
  rw [h]
  cases p.subtract <;> simp [combine, negate_column, Int.mul_add, Int.mul_neg,
    Int.neg_mul, Int.sub_eq_add_neg]

-- In rounded mode, the discrepancy is exactly the representative
-- column times the weight rounding error, before evaluation rounding.
theorem merge_error (p : Pair) (h : check p = true)
    (f : Nat → Nat → Int) (a b stored : Int) :
    column f p.left * stored - (column f p.left * a + column f p.right * b) =
      column f p.left * (stored - combine p.subtract a b) := by
  rw [Int.mul_sub, merge_sound p h]

private def sample : List Row := [⟨0, 3, 7⟩, ⟨1, 4, -11⟩]
example : check ⟨sample, sample, false⟩ = true := by decide
example : check ⟨sample, [⟨0, 3, -7⟩, ⟨1, 4, 11⟩], true⟩ = true := by decide
example : check ⟨sample, [⟨0, 3, -7⟩, ⟨1, 4, 10⟩], true⟩ = false := by decide
example : check ⟨sample, sample.tail, false⟩ = false := by decide

end Merge

def main (args : List String) : IO Unit := do
  for path in args do
    let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))
    let pairs : Array Merge.Pair ← IO.ofExcept (Lean.fromJson? json)
    for p in pairs do
      unless Merge.check p do throw (IO.userError s!"invalid column merge in {path}")
    IO.println s!"{path}: checked {pairs.size} merges"

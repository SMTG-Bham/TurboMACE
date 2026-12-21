/- Exact arithmetic behind the portable CUDA experiments.
   No assumption of identical rounding, storage or atomic order. -/
namespace PortableSpline

structure Edge where
  row : Nat
  t : Rat
  inv : Rat

def cubic (c : Nat → Rat) (e : Edge) : Rat × Rat :=
  (c 0 + e.t * (c 1 + e.t * (c 2 + e.t * c 3)),
   e.inv * (c 1 + 2*e.t*c 2 + 3*e.t*e.t*c 3))

-- The caller filters the cutoff and fixes a table and channel. A hit
-- transfers only that channel's coefficients, never the edge coordinate.
def cached (table : Nat → Nat → Rat) (prev : Nat) : List Edge → List (Rat × Rat)
  | [] => []
  | e :: es =>
    let c := if prev == e.row then table prev else table e.row
    cubic c e :: cached table e.row es

theorem traversal (table : Nat → Nat → Rat) (prev : Nat) (edges : List Edge) :
    cached table prev edges = edges.map (fun e => cubic (table e.row) e) := by
  induction edges generalizing prev with
  | nil => rfl
  | cons e es ih =>
    by_cases h : prev = e.row <;> simp [cached, h, ih]

-- Every output has the same scalar input and path weight, but its
-- angular coupling may be different.
theorem outputs {n : Nat} (acc coupling : Fin n → Rat) (w h : Rat) :
    (fun i => acc i + w * (coupling i * h)) =
    (fun i => acc i + coupling i * (w * h)) := by
  funext i
  grind

-- The tiled linear kernel must still visit all terms, in order,
-- and all K components within each term. Masked rows are excluded.
def product (term : Nat → Nat → Rat) (width : Nat → Nat)
    (terms : List Nat) (a : Rat) : Rat :=
  terms.foldl (fun v i => (List.range (width i)).foldl (fun s k => s + term i k) v) a

theorem fixedWidth (term : Nat → Nat → Rat) (width : Nat → Nat)
    (terms : List Nat) (a : Rat) (same : ∀ i ∈ terms, width i = 128) :
    product term width terms a = product term (fun _ => 128) terms a := by
  induction terms generalizing a with
  | nil => rfl
  | cons i rest ih =>
    have h := same i (by simp)
    have tail : ∀ j ∈ rest, width j = 128 := fun j hj => same j (by simp [hj])
    unfold product at *
    simp only [List.foldl_cons, h]
    exact ih _ tail

-- Sufficient budget for the two residual motions after subtracting
-- a nonnegative roundoff allowance and a bound for cell contraction.
theorem residual (left right eps radius skin guard : Rat)
    (hg : 0 ≤ guard)
    (hl : 2*left < skin - eps*radius - guard)
    (hr : 2*right < skin - eps*radius - guard) :
    left + right + eps*radius < skin := by
  grind

end PortableSpline

/- Exact forward and reverse maps of the direct harmonic instruction.
   For pair p the sole coefficient multiplies component offset + p.
   Assume one is a multiplicative identity and zero a right additive identity. -/
namespace DirectHarmonic

variable {R : Type} [One R] [Zero R] [Mul R] [Add R]

abbrev Row (R : Type) := Nat → R

def pair (y : Row R) (terms : List (Nat × R)) : R :=
  terms.foldl (fun acc t => t.2 * y t.1 + acc) 0

def addAt (row : Row R) (index : Nat) (v : R) : Row R :=
  fun i => if i = index then v + row i else row i

def scatter (offset : Nat) (g : Row R) (indices : List Nat) (row : Row R) : Row R :=
  indices.foldl (fun acc p => addAt acc (offset + p) (1 * g p)) row

theorem read_row (oneMul : ∀ r : R, 1 * r = r) (addZero : ∀ r : R, r + 0 = r)
    (y : Row R) (offset p : Nat) :
    pair y [(offset + p, 1)] = y (offset + p) := by
  simp [pair, oneMul, addZero]

-- The general multiply-add forms (1 * g) + old. Direct accumulation
-- forms old + g, including contributions from earlier instructions.
omit [Zero R] in
theorem reverse_row (oneMul : ∀ r : R, 1 * r = r) (comm : ∀ a b : R, a + b = b + a)
    (offset : Nat) (g row : Row R) (count : Nat) :
    scatter offset g (List.range count) row =
      (List.range count).foldl
        (fun acc p i => if i = offset + p then acc i + g p else acc i) row := by
  have step (acc : Row R) (p : Nat) :
      addAt acc (offset + p) (1 * g p) =
        (fun i => if i = offset + p then acc i + g p else acc i) := by
    funext i
    simp only [addAt, oneMul, comm (g p) (acc i)]
  simp only [scatter, step]

end DirectHarmonic

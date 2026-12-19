/- The row number is independent of the column layout. The CUDA buffer
   is indexed by original edge id, even when consumers scan a permutation.
   Rationals model the cubic algebra, not device rounding. -/
namespace BasisLocation

structure Loc where
  q : Nat
  t : Rat
  ih : Rat

def store : Option Loc → Int × Rat × Rat
  | none => (-1, 0, 0)
  | some l => (l.q, l.t, l.ih)

def read (r : Int × Rat × Rat) : Option Loc :=
  if r.1 < 0 then none else some ⟨r.1.toNat, r.2.1, r.2.2⟩

theorem restore (fresh : Option Loc) : read (store fresh) = fresh := by
  cases fresh <;> simp [store, read]

def evaluate (tab : Nat → Rat) (width lane : Nat) (l : Loc) : Rat × Rat :=
  let i := 4 * (l.q * width + lane)
  let t := l.t
  let y := tab (i+2) + t * tab (i+3)
  let z := tab (i+1) + t * y
  (tab i + t * z, (tab (i+1) + t * (2 * tab (i+2) + 3 * t * tab (i+3))) * l.ih)

-- A negative sentinel excludes the same skin edges. The consumer supplies
-- its own compact table and width, never the full table's byte offset.
theorem gather (locate : Nat → Option Loc) (order : Nat → Nat)
    (tab : Nat → Rat) (width lane p : Nat) :
    let buf := store ∘ locate
    (read (buf (order p))).map (evaluate tab width lane) =
      (locate (order p)).map (evaluate tab width lane) := by
  simp [restore]

-- k_basis_table writes four adjacent coefficients per fp32 column.
-- A compact basis consumer first offsets its pointer to the start of
-- the row, then loads the lane's column within a 32-column slab.
theorem address (q width lane slab j : Nat) :
    q * 4 * width + (lane + 32 * slab) * 4 + j =
      4 * (q * width + (lane + 32 * slab)) + j := by
  grind

-- Staging all edges before filtering by sender species preserves both
-- the order and multiplicity of the live records in a receiver's list.
theorem stage (locate : Nat → Option Loc) (owner : Nat → Nat)
    (edges : List Nat) (z : Nat) :
    let buf := store ∘ locate
    edges.filterMap (fun e => if owner e = z then read (buf e) else none) =
      edges.filterMap (fun e => if owner e = z then locate e else none) := by
  simp [restore]

theorem derivative (b c d t ih : Rat) :
    (b + t * (2*c + 3*t*d)) * ih = (b + 2*c*t + 3*d*t*t) * ih := by
  grind

end BasisLocation

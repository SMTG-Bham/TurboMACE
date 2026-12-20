/- A pair omitted at list construction has distance at least cutoff + skin.
   For a fixed periodic image, the reverse triangle inequality bounds its
   contraction by the sum of the two endpoint motions. Distances are exact
   rationals here. The floating-point motion test needs its own margin. -/
namespace Verlet

theorem omitted (cutoff skin old now left right : Rat)
    (outside : cutoff + skin ≤ old)
    (motion : old ≤ now + left + right)
    (hl : 2 * left < skin) (hr : 2 * right < skin) :
    cutoff < now := by
  grind

-- For a moving cell, eps bounds the fractional contraction of an
-- arbitrary image vector. The residual endpoint motions are measured
-- after deforming the reference coordinates with the current cell.
theorem strained (cutoff skin old now eps left right : Rat)
    (outside : cutoff + skin ≤ old)
    (strain : eps ≤ 1)
    (motion : (1 - eps) * old ≤ now + left + right)
    (budget : left + right + eps * (cutoff + skin) < skin) :
    cutoff < now := by
  have h : 0 ≤ (1 - eps) * (old - (cutoff + skin)) :=
    Rat.mul_nonneg (by grind) (by grind)
  grind

-- One Cartesian component of an edge with integer image (i,j,k).
-- Reordering the images once and applying the current cell commutes
-- with forming all Cartesian shifts first and gathering the edges.
def shift (image : Nat → Int × Int × Int) (x y z : Rat) (e : Nat) : Rat :=
  let (i,j,k) := image e
  i * x + j * y + k * z

theorem currentCell (image : Nat → Int × Int × Int) (order : Nat → Nat)
    (x y z : Rat) (e : Nat) :
    shift (image ∘ order) x y z e = (shift image x y z ∘ order) e := by
  rfl

-- Species and system indices are per atom. New edges need only the
-- current endpoint indices, even when the old edge list has expired.
theorem endpoints {α : Type} (old fresh : Nat → α) (same : ∀ a, old a = fresh a)
    (sender receiver : Nat → Nat) (e : Nat) :
    (old (sender e), old (receiver e)) = (fresh (sender e), fresh (receiver e)) := by
  rw [same, same]

-- Removing a common displacement from every atom leaves each
-- Cartesian component of the relative motion unchanged.
theorem centered (sender receiver shift : Rat) :
    (sender - shift) - (receiver - shift) = sender - receiver := by
  grind

-- Once the two largest centred residual norms bound the movement of
-- distinct endpoints, their sum suffices even if one exceeds half the skin.
theorem twoLargest (cutoff skin old now left right first second : Rat)
    (outside : cutoff + skin ≤ old) (motion : old ≤ now + left + right)
    (bounds : (left ≤ first ∧ right ≤ second) ∨ (right ≤ first ∧ left ≤ second))
    (budget : first + second < skin) : cutoff < now := by
  grind

-- A reference need not be an observed frame. The centre of an interval
-- minimises its largest endpoint displacement in each coordinate.
theorem midpoint (lo hi x other radius : Rat)
    (hx : lo ≤ x ∧ x ≤ hi) (covers : other - radius ≤ lo ∧ hi ≤ other + radius)
    (c r : Rat) (centre : 2 * c = lo + hi) (span : 2 * r = hi - lo) :
    c - r ≤ x ∧ x ≤ c + r ∧ r ≤ radius := by
  grind

-- Build with the synthetic reference, evaluate the actual frame.
theorem relative (x y a b : Rat) :
    (a - b) + ((x - a) - (y - b)) = x - y := by
  grind

-- A pruned fixed-cell list may use different displacement bounds at
-- the two endpoints. Each later frame checks both radii.
theorem prunePair (old now cutoff left right a b : Rat)
    (omitted : cutoff + a + b < old) (motion : old ≤ now + left + right)
    (sender : left ≤ a) (receiver : right ≤ b) : cutoff < now := by
  grind

end Verlet

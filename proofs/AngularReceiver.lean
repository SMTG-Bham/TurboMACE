/- A receiver channel at one edge. p is the vector of first harmonics,
   h the sender vector and k the shared diagonal coupling times the
   output gradient. The weights are independent of the angular inputs. -/
namespace AngularReceiver

variable {R : Type} [Add R] [Mul R]

structure Laws (R : Type) [Add R] [Mul R] : Prop where
  assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  comm : ∀ a b : R, a * b = b * a
  left : ∀ a b c : R, a * (b + c) = a * b + a * c
  right : ∀ a b c : R, (a + b) * c = a * c + b * c
  swap : ∀ a b c d : R, (a + b) + (c + d) = (a + c) + (b + d)

abbrev V (R : Type) := Fin 3 → R

def dot (v h : V R) := v 0 * h 0 + v 1 * h 1 + v 2 * h 2
def scale (k : R) (v : V R) : V R := fun i => k * v i
def plus (u v : V R) : V R := fun i => u i + v i

variable (laws : Laws R)
include laws

theorem dotScale (k : R) (p h : V R) :
    dot (scale k p) h = k * dot p h := by
  simp only [dot, scale, laws.left, laws.assoc]

theorem dotPlus (a b h : V R) :
    dot (plus a b) h = dot a h + dot b h := by
  simp only [dot, plus, laws.right]
  rw [laws.swap (a 0 * h 0) (b 0 * h 0), laws.swap]

-- For the scalar output, the radial, sender and angular pullbacks.
theorem diagonal (k w dw : R) (p h : V R) :
    dot (scale k p) h * dw = (k * dot p h) * dw ∧
    scale w (scale k p) = scale (w * k) p ∧
    scale k (scale w h) = scale (w * k) h := by
  refine ⟨congrArg (· * dw) (dotScale laws k p h), ?_, ?_⟩
  · funext i
    simp only [scale, laws.assoc]
  · funext i
    simp only [scale, laws.comm w k, laws.assoc]

-- Product rule for w(r) * k * dot p h, with k held fixed. Contract the
-- three factored gradients with arbitrary radial and vector perturbations.
theorem diagonalDifferential (k w dw dr : R) (p h dp dh : V R) :
    (dw * dr) * (k * dot p h) + w * (k * (dot dp h + dot p dh)) =
      ((k * dot p h) * dw) * dr + (dot (scale (w * k) h) dp + dot (scale (w * k) p) dh) := by
  have symm : dot dp h = dot h dp := by
    unfold dot
    rw [laws.comm (dp 0), laws.comm (dp 1), laws.comm (dp 2)]
  rw [laws.comm (dw * dr), laws.assoc (k * dot p h) dw dr, symm]
  simp only [dotScale laws, laws.left, laws.assoc]

-- Three pathways share a vector. The weights include any fixed signs and
-- multiplicities. This applies both to one component of U p and to U h.
theorem shared (a b c : R) (v : V R) :
    plus (plus (scale a v) (scale b v)) (scale c v) = scale (a + b + c) v := by
  funext i
  simp only [plus, scale, laws.right]

-- One row from each of B, Q and T, coefficients w6, -w7 and 2*w9.
-- Apply the combined row once to h in the angular derivative.
theorem joint (a b c : R) (B Q T h : V R) :
    a * dot B h + b * dot Q h + c * dot T h =
      dot (plus (plus (scale a B) (scale b Q)) (scale c T)) h := by
  simp only [dotPlus laws, dotScale laws]

end AngularReceiver

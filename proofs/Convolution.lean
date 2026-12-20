/- Algebra behind the CUDA angular, spline and projection experiments.
   Use Lean 4.24.0 with its standard library. The polynomial identities
   are over exact scalars. The last theorem allows arbitrary arithmetic. -/
namespace Convolution
variable {R : Type} [Lean.Grind.CommRing R]

-- The coordinates are the Cartesian components of the unit direction.
-- a through g include the channel weights and the normalization of each
-- of the seven l=3 harmonics in sph_harm_gen.hpp. In particular d includes
-- half of the coefficient of y^3. Collect the quadratic partials by axis.
theorem harmonicEuler (a b c d e f g x y z : R) :
    let v := a*x*(3*z^2-x^2) + b*x*y*z + c*x*(4*y^2-x^2-z^2) +
      d*y*(2*y^2-3*x^2-3*z^2) + e*z*(4*y^2-x^2-z^2) +
      f*y*(z^2-x^2) + g*z*(z^2-3*x^2)
    let dx := 3*a*(z^2-x^2) + b*y*z + c*(4*y^2-3*x^2-z^2) -
      6*d*x*y - 2*e*x*z - 2*f*x*y - 6*g*x*z
    let dy := b*x*z + 8*c*x*y + 3*d*(2*y^2-x^2-z^2) + 8*e*y*z + f*(z^2-x^2)
    let dz := 6*a*x*z + b*x*y - 2*c*x*z - 6*d*y*z +
      e*(4*y^2-x^2-3*z^2) + 2*f*y*z + 3*g*(z^2-x^2)
    3*v = x*dx + y*dy + z*dz := by
  dsimp
  grind

def value (a b c d t : R) := a + t * (b + t * (c + t * d))
def slope (b c d t : R) := b + t * (2*c + 3*t*d)

theorem sharedHorner (a b c d t : R) :
    let y := c + t*d
    let z := b + t*y
    (a + t*z, z + t*(y + t*d)) = (value a b c d t, slope b c d t) := by
  dsimp [value, slope]
  congr 1
  grind

-- In T(p) the third diagonal entry can be recovered from the first two
-- when the rank-three tensor has zero trace on its first two indices.
theorem contractedTrace (a b c d f g x y z : R) :
    (-(a + d))*x + (-(b + f))*y + (-(c + g))*z =
      -((a*x + b*y + c*z) + (d*x + f*y + g*z)) := by
  grind

-- Take the trace of the joint angular operator after combining the
-- three weighted rows. Each of B, Q and T(p) has trace zero.
theorem jointTrace (a b c Bx By Qx Qy Tx Ty : R) :
    a * (-(Bx + By)) - b * (-(Qx + Qy)) + (c+c) * (-(Tx + Ty)) =
      -((a*Bx - b*Qx + (c+c)*Tx) + (a*By - b*Qy + (c+c)*Ty)) := by
  grind

-- The forward lookup stores either a missing edge or the interval index,
-- local coordinate and inverse spacing. The lookup key includes the grid,
-- element pair and geometry. Assume the same key for both passes.
def radial (coeff : Nat → R × R × R × R) (loc : Option (Nat × R × R)) : Option (R × R) :=
  loc.map fun (k,t,ih) =>
    let (a,b,c,d) := coeff k
    (value a b c d t, ih * slope b c d t)

def cached (coeff : Nat → R × R × R × R) (loc : Option (Nat × R × R)) : Option (R × R) :=
  loc.map fun (k,t,ih) =>
    let (a,b,c,d) := coeff k
    let y := c + t*d
    let z := b + t*y
    (a + t*z, ih * (z + t*(y + t*d)))

theorem cachedRadial {K : Type} (lookup : K → Option (Nat × R × R))
    (coeff : Nat → R × R × R × R) (forward backward : K) (same : forward = backward) :
    cached coeff (lookup forward) = radial coeff (lookup backward) := by
  rw [same]
  cases lookup backward with
  | none => rfl
  | some loc =>
    rcases loc with ⟨k,t,ih⟩
    rcases hc : coeff k with ⟨a,b,c,d⟩
    simp only [cached, radial, Option.map, hc]
    exact congrArg (fun p : R × R => some (p.1, ih * p.2)) (sharedHorner a b c d t)

-- A shared tile stores one row per receiver and harmonic. The column
-- index packs species and channel, including both 32-lane channel slabs.
theorem tileBounds (n m z k tile species : Nat)
    (hn : n < tile) (hm : m < 16) (hz : z < species) (hk : k < 64) :
    ((n*16+m)*species+z)*64+k < tile*16*species*64 := by
  have h : n*16+m+1 ≤ tile*16 := by omega
  have bound := Nat.mul_le_mul_right species h
  rw [Nat.add_mul, Nat.one_mul] at bound
  omega

-- A tile may keep P on chip. Prove that two element-specific linear
-- products agree if their ordered reads of P agree. No associativity
-- assumption is needed for this storage transformation.
def product {A : Type} (madd : A → A → A → A) (seed : A)
    (p g : Nat → A) (cols : List Nat) : A :=
  cols.foldl (fun acc k => madd (p k) (g k) acc) seed

theorem localTile {A : Type} (madd : A → A → A → A) (seed : A)
    (globalRow localRow g : Nat → A) (cols : List Nat)
    (reads : ∀ k ∈ cols, globalRow k = localRow k) :
    product madd seed globalRow g cols = product madd seed localRow g cols := by
  induction cols generalizing seed with
  | nil => rfl
  | cons k ks ih =>
    simp only [product, List.foldl_cons]
    rw [reads k (by simp)]
    exact ih _ (fun j hj => reads j (by simp [hj]))

end Convolution

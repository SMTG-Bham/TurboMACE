/- The first three nonconstant real harmonics are c times the unit
   direction u, with c = sqrt 3. The higher harmonics in the first
   convolution contribute an arbitrary gradient h with respect to u.
   The second convolution has no higher harmonics. -/
namespace EdgePullback

variable {R : Type} [Lean.Grind.CommRing R]
abbrev Vec (R : Type) := Fin 3 → R

def dot (a b : Vec R) := a 0 * b 0 + a 1 * b 1 + a 2 * b 2

-- One Cartesian component. q is the inverse radius, dr the radial
-- adjoint. The caller skips edges at zero radius.
def pull (u : Vec R) (q dr : R) (g : Vec R) (i : Fin 3) :=
  (g i - dot u g * u i) * q + dr * u i

theorem foldLow (u h a b : Vec R) (q c da db : R) (i : Fin 3) :
    pull u q da (fun j => h j + c * a j) i +
      pull u q db (fun j => c * b j) i =
    pull u q (da + db) (fun j => h j + c * (a j + b j)) i := by
  simp only [pull, dot]
  grind

-- Within a receiver's row a live edge belongs to the warp for its
-- sender species. Splitting the scan into J consecutive runs of width
-- w in each round gives one writer even for a partial last round.
theorem owner (e w J z : Nat) (hw : 0 < w) (hj : 0 < J) :
    let run := e / w
    let warp := z * J + run % J
    e % w < w ∧ warp / J = z ∧ warp % J = run % J ∧
      (run / J * J + warp % J) * w + e % w = e := by
  dsimp
  refine ⟨Nat.mod_lt e hw, ?_⟩
  have h := Nat.mod_lt (e / w) hj
  rw [Nat.mul_comm z, Nat.mul_add_div hj, Nat.div_eq_of_lt h, Nat.add_zero,
      Nat.mul_add_mod, Nat.mod_eq_of_lt h, Nat.div_add_mod' _ _, Nat.div_add_mod' _ _]
  simp

end EdgePullback

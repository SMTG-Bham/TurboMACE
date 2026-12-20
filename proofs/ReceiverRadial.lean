/- For one sender feature and channel, each pair is the contracted
   angular value v and the radial derivative dw before inverse spacing.
   Other paths can occur between these terms in the original running sum.
   Exact rationals do not model fp32 accumulation or atomics. -/
namespace ReceiverRadial

def direct (h : Rat) : List (Rat × Rat) → Rat
  | [] => 0
  | (v, dw) :: rest => (h * v) * dw + direct h rest

def partialSum : List (Rat × Rat) → Rat
  | [] => 0
  | (v, dw) :: rest => v * dw + partialSum rest

theorem factor (h : Rat) (xs : List (Rat × Rat)) :
    direct h xs = h * partialSum xs := by
  induction xs with
  | nil => simp [direct, partialSum]
  | cons p xs ih =>
    rcases p with ⟨v, dw⟩
    rw [direct, partialSum, ih]
    grind

-- Move every scalar term out of a stream of arbitrary other contributions.
-- The two accumulators start at their caller-supplied values. The inverse
-- spacing and the warp sum are still applied after the per-channel sum.
inductive Term where
  | scalar (v dw : Rat)
  | other (value : Rat)

def original (h r : Rat) : List Term → Rat
  | [] => r
  | .scalar v dw :: xs => original h (r + h * v * dw) xs
  | .other x :: xs => original h (r + x) xs

def separate (h r s : Rat) : List Term → Rat
  | [] => r + h * s
  | .scalar v dw :: xs => separate h r (s + v * dw) xs
  | .other x :: xs => separate h (r + x) s xs

theorem channel (h : Rat) (xs : List Term) (r s : Rat) :
    separate h r s xs = original h (r + h * s) xs := by
  induction xs generalizing r s with
  | nil => rfl
  | cons p xs ih =>
    cases p <;> simp only [separate, original, ih] <;> congr 1 <;> grind

theorem scaled (h r ih : Rat) (xs : List Term) :
    separate h r 0 xs * ih = original h r xs * ih := by
  rw [channel, show r + h * 0 = r by grind]

-- The vector receiver can accumulate the same partial sum for each
-- component. In the joint kernel, the component along p is already
-- available as hp, the dot product of the sender vector and p.
abbrev V := Rat × Rat × Rat

def dot (h v : V) : Rat := h.1 * v.1 + h.2.1 * v.2.1 + h.2.2 * v.2.2

def madd (u : V) (w : Rat) (v : V) : V :=
  (u.1 + w * v.1, u.2.1 + w * v.2.1, u.2.2 + w * v.2.2)

theorem vectorStep (h u v : V) (dw : Rat) :
    dot h u + dot h v * dw = dot h (madd u dw v) := by
  unfold dot madd
  dsimp
  grind

theorem jointStep (h p u v : V) (s k dw : Rat) :
    dot h u + s * dot h p + (k * dot h p + dot h v) * dw =
      dot h (madd u dw v) + (s + k * dw) * dot h p := by
  rw [← vectorStep]
  grind

end ReceiverRadial

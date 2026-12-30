/- Leaving out the components of a message whose weights are tiny (python/turbomace/_zero_projection.py).
   Exact arithmetic. That a double keeps its bits when so little is added to it is checked numerically. -/
namespace TinyWeights

/-- x lies between -b and b. -/
def Within (x b : Rat) : Prop := -b ≤ x ∧ x ≤ b

theorem Within.nonneg {x b : Rat} (h : Within x b) : 0 ≤ b := by
  obtain ⟨h1, h2⟩ := h
  grind

theorem Within.add {x y a b : Rat} (hx : Within x a) (hy : Within y b) : Within (x + y) (a + b) := by
  obtain ⟨h1, h2⟩ := hx
  obtain ⟨h3, h4⟩ := hy
  constructor <;> grind

theorem Within.mul {x y a b : Rat} (hx : Within x a) (hy : Within y b) : Within (x * y) (a * b) := by
  obtain ⟨h1, h2⟩ := hx
  obtain ⟨h3, h4⟩ := hy
  have p1 := Rat.mul_nonneg (show 0 ≤ a - x by grind) (show 0 ≤ b + y by grind)
  have p2 := Rat.mul_nonneg (show 0 ≤ a + x by grind) (show 0 ≤ b - y by grind)
  have p3 := Rat.mul_nonneg (show 0 ≤ a - x by grind) (show 0 ≤ b - y by grind)
  have p4 := Rat.mul_nonneg (show 0 ≤ a + x by grind) (show 0 ≤ b + y by grind)
  constructor <;> grind

theorem Within.mono {x a b : Rat} (h : Within x a) (hab : a ≤ b) : Within x b := by
  obtain ⟨h1, h2⟩ := h
  constructor <;> grind

/-- A component of the message: the features a of an atom times the weights w, as a list of (w, a, s) with a between -s and s. The same
    for the derivatives of the features. -/
def dot : List (Rat × Rat × Rat) → Rat
  | [] => 0
  | (w, a, _) :: l => w * a + dot l

def sizes : List (Rat × Rat × Rat) → Rat
  | [] => 0
  | (_, _, s) :: l => s + sizes l

/-- With weights of at most e a component is at most e times what weights of one would allow. -/
theorem dot_within {e : Rat} (l : List (Rat × Rat × Rat)) (h : ∀ x ∈ l, Within x.1 e ∧ Within x.2.1 x.2.2) :
    Within (dot l) (e * sizes l) := by
  induction l with
  | nil => constructor <;> simp [dot, sizes] <;> grind
  | cons x l ih =>
    have h1 := h x (by simp)
    have h2 := (h1.1.mul h1.2).add (ih fun y hy => h y (by simp [hy]))
    have e1 : e * sizes (x :: l) = e * x.2.2 + e * sizes l := by simp only [sizes]; grind
    rw [e1]
    exact h2

/-- The same component when every weight that satisfies `tiny` is zero. -/
def flushed (tiny : Rat → Bool) : List (Rat × Rat × Rat) → Rat
  | [] => 0
  | (w, a, _) :: l => (if tiny w then 0 else w) * a + flushed tiny l

/-- **Setting tiny weights to zero** changes a component by at most e times what weights of one would allow, if none of these weights is above e.
    The other weights can have any size. -/
theorem flushed_within {e : Rat} {tiny : Rat → Bool} (he : 0 ≤ e) (l : List (Rat × Rat × Rat))
    (h : ∀ x ∈ l, (tiny x.1 → Within x.1 e) ∧ Within x.2.1 x.2.2) :
    Within (dot l - flushed tiny l) (e * sizes l) := by
  induction l with
  | nil => constructor <;> simp [dot, flushed, sizes] <;> grind
  | cons x l ih =>
    have h1 := h x (by simp)
    have ih := ih fun y hy => h y (by simp [hy])
    have e1 : e * sizes (x :: l) = e * x.2.2 + e * sizes l := by simp only [sizes]; grind
    rw [e1]
    by_cases t : tiny x.1
    · have h2 := ((h1.1 t).mul h1.2).add ih
      have e2 : dot (x :: l) - flushed tiny (x :: l) = x.1 * x.2.1 + (dot l - flushed tiny l) := by
        simp only [dot, flushed, t, if_true]; grind
      rw [e2]
      exact h2
    · have p := Rat.mul_nonneg he h1.2.nonneg
      have h2 : Within (0 : Rat) (e * x.2.2) := by constructor <;> grind
      have h3 := h2.add ih
      have e2 : dot (x :: l) - flushed tiny (x :: l) = 0 + (dot l - flushed tiny l) := by
        simp [dot, flushed, t]; grind
      rw [e2]
      exact h3

/-- The product of these components, a monomial of the contraction, and its derivative when the components have the derivatives d. -/
def prod (m : Nat → Rat) : List Nat → Rat
  | [] => 1
  | i :: l => m i * prod m l

def tangent (m d : Nat → Rat) : List Nat → Rat
  | [] => 0
  | i :: l => d i * prod m l + m i * tangent m d l

/-- A common scale on the message occurs once for every factor of the monomial.
    Each repeated index contributes again. -/
theorem prod_scaled (s : Rat) (m : Nat → Rat) (l : List Nat) :
    prod (fun i => s * m i) l = s ^ l.length * prod m l := by
  induction l with
  | nil => simp [prod]
  | cons i l ih =>
    simp only [prod, ih, List.length_cons, Rat.pow_succ]
    grind

/-- A constant scale multiplies the message and its derivative alike. -/
theorem tangent_scaled (s : Rat) (m d : Nat → Rat) (l : List Nat) :
    tangent (fun i => s * m i) (fun i => s * d i) l = s ^ l.length * tangent m d l := by
  induction l with
  | nil => simp [tangent]
  | cons i l ih =>
    simp only [tangent, prod_scaled, ih, List.length_cons, Rat.pow_succ]
    grind

/-- Compensating a scale in the coefficient for each degree preserves both the value
    and the directional derivative of that term, even if the new coefficient is tiny. -/
theorem compensate (m d : Nat → Rat) (l : List Nat) {s w c : Rat} (h : c * s ^ l.length = w) :
    c * prod (fun i => s * m i) l = w * prod m l ∧
    c * tangent (fun i => s * m i) (fun i => s * d i) l = w * tangent m d l := by
  rw [prod_scaled, tangent_scaled, ← Rat.mul_assoc, ← Rat.mul_assoc, h]
  exact ⟨rfl, rfl⟩

/-- The cubic regression. The coefficient is below the fp32 half-step. Counting
    the input scale just once would leave it below the fp64 screen at one. -/
example : (1 / 2 ^ 165 : Rat) ≤ 1 / 2 ^ 150 ∧
    (1 / 2 ^ 165 : Rat) * 2 ^ 55 < 1 / 2 ^ 53 ∧
    (1 / 2 ^ 165 : Rat) * (2 ^ 55) ^ 3 = 1 := by decide +kernel

/-- How much smaller a component is because of its weights. -/
def small (e : Rat) (dead : Nat → Bool) (i : Nat) : Rat := if dead i then e else 1

/-- The derivative of a monomial of n components, each at most M with derivatives of at most D. -/
def room (M D : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => D * M ^ n + M * room M D n

section
variable {e M D : Rat} {dead : Nat → Bool} {m d : Nat → Rat}

theorem prod_within (hm : ∀ i, Within (m i) (small e dead i * M)) (l : List Nat) :
    Within (prod m l) (prod (small e dead) l * M ^ l.length) := by
  induction l with
  | nil => constructor <;> simp [prod] <;> grind
  | cons i l ih =>
    have e1 : prod (small e dead) (i :: l) * M ^ (i :: l).length
        = small e dead i * M * (prod (small e dead) l * M ^ l.length) := by
      simp only [prod, List.length_cons, Rat.pow_succ]; grind
    rw [e1]
    exact (hm i).mul ih

theorem tangent_within (hm : ∀ i, Within (m i) (small e dead i * M))
    (hd : ∀ i, Within (d i) (small e dead i * D)) (l : List Nat) :
    Within (tangent m d l) (prod (small e dead) l * room M D l.length) := by
  induction l with
  | nil => constructor <;> simp [tangent, room] <;> grind
  | cons i l ih =>
    have e1 : prod (small e dead) (i :: l) * room M D (i :: l).length
        = small e dead i * D * (prod (small e dead) l * M ^ l.length)
          + small e dead i * M * (prod (small e dead) l * room M D l.length) := by
      simp only [prod, room, List.length_cons]; grind
    rw [e1]
    exact ((hd i).mul (prod_within hm l)).add ((hm i).mul ih)

theorem small_bounds (h0 : 0 ≤ e) (h1 : e ≤ 1) (l : List Nat) :
    0 ≤ prod (small e dead) l ∧ prod (small e dead) l ≤ 1 := by
  induction l with
  | nil => simp [prod]; grind
  | cons i l ih =>
    obtain ⟨a, b⟩ := ih
    have p := Rat.mul_nonneg h0 a
    have q := Rat.mul_nonneg (show 0 ≤ 1 - e by grind) a
    simp only [prod, small]
    split <;> constructor <;> grind

/-- One component with tiny weights makes a monomial e times as large, and two make it e * e times. -/
theorem small_one (h0 : 0 ≤ e) (h1 : e ≤ 1) (l : List Nat) (h : 1 ≤ l.countP dead) :
    prod (small e dead) l ≤ e := by
  induction l with
  | nil => simp at h
  | cons i l ih =>
    obtain ⟨a, b⟩ := small_bounds (dead := dead) h0 h1 l
    simp only [prod, small]
    by_cases hi : dead i
    · have := Rat.mul_nonneg h0 (show 0 ≤ 1 - prod (small e dead) l by grind)
      simp only [hi, if_true]
      grind
    · have := ih (by simpa [List.countP_cons, hi] using h)
      simp [hi]
      grind

theorem small_two (h0 : 0 ≤ e) (h1 : e ≤ 1) (l : List Nat) (h : 2 ≤ l.countP dead) :
    prod (small e dead) l ≤ e * e := by
  induction l with
  | nil => simp at h
  | cons i l ih =>
    simp only [prod, small]
    by_cases hi : dead i
    · have h2 := small_one h0 h1 l (dead := dead) (by rw [List.countP_cons, if_pos hi] at h; omega)
      have := Rat.mul_nonneg h0 (show 0 ≤ e - prod (small e dead) l by grind)
      simp only [hi, if_true]
      grind
    · have := ih (by simpa [List.countP_cons, hi] using h)
      simp [hi]
      grind

end

/-- The scalar of the contraction, for its terms (c, l) with coefficients c. f is the value of a monomial or its derivative. -/
def total (f : List Nat → Rat) : List (Rat × List Nat) → Rat
  | [] => 0
  | (c, l) :: t => c * f l + total f t

def size (c : Rat) : Rat := if 0 ≤ c then c else -c

/-- What the terms with tiny weights could give if their weights were one. -/
def rest (dead : Nat → Bool) (b : Nat → Rat) : List (Rat × List Nat) → Rat
  | [] => 0
  | (c, l) :: t => (if l.any dead then size c * b l.length else 0) + rest dead b t

def kept (dead : Nat → Bool) (t : List (Rat × List Nat)) := t.filter fun x => !x.2.any dead

theorem size_within (c : Rat) : Within c (size c) := by
  unfold size
  split <;> constructor <;> grind

theorem left_out {e : Rat} {dead : Nat → Bool} {f : List Nat → Rat} {b : Nat → Rat} (h0 : 0 ≤ e) (h1 : e ≤ 1)
    (hb : ∀ n, 0 ≤ b n) (hf : ∀ l, Within (f l) (prod (small e dead) l * b l.length))
    (t : List (Rat × List Nat)) (two : ∀ x ∈ t, x.2.any dead → 2 ≤ x.2.countP dead) :
    Within (total f t - total f (kept dead t)) (e * e * rest dead b t) := by
  induction t with
  | nil => constructor <;> simp [total, rest, kept] <;> grind
  | cons x t ih =>
    have ih := ih fun y hy => two y (by simp [hy])
    obtain ⟨c, l⟩ := x
    by_cases hl : l.any dead
    · have s := small_two h0 h1 l (dead := dead) (two (c, l) (by simp) hl)
      have g : Within (f l) (e * e * b l.length) := (hf l).mono (by
        have := Rat.mul_nonneg (show 0 ≤ e * e - prod (small e dead) l by grind) (hb l.length)
        grind)
      have k := ((size_within c).mul g).add ih
      have e1 : total f ((c, l) :: t) - total f (kept dead ((c, l) :: t))
          = c * f l + (total f t - total f (kept dead t)) := by
        simp [total, kept, hl]; grind
      have e2 : e * e * rest dead b ((c, l) :: t) = size c * (e * e * b l.length) + e * e * rest dead b t := by
        simp only [rest, hl, if_true]; grind
      rw [e1, e2]
      exact k
    · have e1 : total f ((c, l) :: t) - total f (kept dead ((c, l) :: t)) = total f t - total f (kept dead t) := by
        simp [total, kept, hl]; grind
      have e2 : e * e * rest dead b ((c, l) :: t) = e * e * rest dead b t := by
        simp [rest, hl]; grind
      rw [e1, e2]
      exact ih

/-- **The energy without the components with tiny weights.** All weights of the components that are left out are at most e, and a scalar has at
    least two of them in every term that has one. Then the terms that are left out change the scalar by at most e * e times what they could give
    with weights of one. For e = 2^(-150), the limit in fp32, this is less than 1e-90. -/
theorem energy {e M : Rat} {dead : Nat → Bool} {m : Nat → Rat} (h0 : 0 ≤ e) (h1 : e ≤ 1) (hM : 0 ≤ M)
    (hm : ∀ i, Within (m i) (small e dead i * M)) (t : List (Rat × List Nat))
    (two : ∀ x ∈ t, x.2.any dead → 2 ≤ x.2.countP dead) :
    Within (total (prod m) t - total (prod m) (kept dead t)) (e * e * rest dead (fun n => M ^ n) t) :=
  left_out (b := fun n => M ^ n) h0 h1 (fun _ => Rat.pow_nonneg hM) (prod_within hm) t two

/-- **The same for the forces and the stress**: the derivatives d of the components for any change of the positions or the cell. -/
theorem forces {e M D : Rat} {dead : Nat → Bool} {m d : Nat → Rat} (h0 : 0 ≤ e) (h1 : e ≤ 1) (hM : 0 ≤ M) (hD : 0 ≤ D)
    (hm : ∀ i, Within (m i) (small e dead i * M)) (hd : ∀ i, Within (d i) (small e dead i * D))
    (t : List (Rat × List Nat)) (two : ∀ x ∈ t, x.2.any dead → 2 ≤ x.2.countP dead) :
    Within (total (tangent m d) t - total (tangent m d) (kept dead t)) (e * e * rest dead (room M D) t) := by
  refine left_out (b := room M D) h0 h1 (fun n => ?_) (tangent_within hm hd) t two
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    have p := Rat.mul_nonneg hD (Rat.pow_nonneg (n := n) hM)
    have q := Rat.mul_nonneg hM ih
    simp only [room]
    grind

-- 2^(-150) squared
example : (1 / 2 ^ 150 : Rat) * (1 / 2 ^ 150) < 1 / 10 ^ 90 := by decide +kernel

#print axioms dot_within
#print axioms flushed_within
#print axioms compensate
#print axioms energy
#print axioms forces

end TinyWeights

/- One receiver, angular block, harmonic component and output channel.
   The sender row is constant across edges in a single-element model. -/
namespace RadialBasis

variable {R : Type} [Zero R] [Add R] [Mul R]

structure Laws (R : Type) [Zero R] [Add R] [Mul R] : Prop where
  addZero : ∀ x : R, x + 0 = x
  interchange : ∀ a b c d : R, (a + b) + (c + d) = (a + c) + (b + d)
  mulZero : ∀ x : R, x * 0 = 0
  zeroMul : ∀ x : R, 0 * x = 0
  mulAdd : ∀ a b c : R, a * (b + c) = a * b + a * c
  addMul : ∀ a b c : R, (a + b) * c = a * c + b * c
  assoc : ∀ a b c : R, (a * b) * c = a * (b * c)

def total (rows : List Nat) (f : Nat → R) : R :=
  match rows with
  | [] => 0
  | i :: tail => f i + total tail f

variable (h : Laws R)
include h

theorem totalAdd (rows : List Nat) (f g : Nat → R) :
    total rows (fun i => f i + g i) = total rows f + total rows g := by
  induction rows with
  | nil => exact (h.addZero 0).symm
  | cons i rows ih => simp only [total, ih, h.interchange (f i) (g i)]

theorem totalMul (rows : List Nat) (f : Nat → R) (c : R) :
    total rows f * c = total rows (fun i => f i * c) := by
  induction rows <;> simp only [total, h.zeroMul, h.addMul, *]

theorem mulTotal (rows : List Nat) (c : R) (f : Nat → R) :
    c * total rows f = total rows (fun i => c * f i) := by
  induction rows <;> simp only [total, h.mulZero, h.mulAdd, *]

theorem exchange (rows mid : List Nat) (f : Nat → Nat → R) :
    total rows (fun i => total mid (f i)) = total mid (fun j => total rows (fun i => f i j)) := by
  induction rows with
  | nil =>
    change (0 : R) = total mid (fun _ => 0)
    induction mid with
    | nil => rfl
    | cons j mid ih => rw [total, ← ih, h.addZero]
  | cons i rows ih => simp only [total, ih, totalAdd h]

-- Project each edge from hidden channels to the full width, then sum.
-- A constant sender embedding means the projection can follow the sum.
theorem aggregate (edges hidden : List Nat) (y a : Nat → R)
    (b : Nat → Nat → R) (sender : R) :
    total edges (fun e => y e * (total hidden (fun k => b e k * a k) * sender)) =
      total hidden (fun k => total edges (fun e => y e * b e k) * (a k * sender)) := by
  simp only [totalMul h, mulTotal h, h.assoc]
  exact exchange h edges hidden (fun e k => y e * (b e k * (a k * sender)))

-- y includes the angular coefficient. b contains the radial activations,
-- A the final radial weights, s the constant sender, m one message column.
theorem factor (edges hidden channels : List Nat) (y s m : Nat → R)
    (b A : Nat → Nat → R) :
    total channels (fun c => total edges (fun e =>
      y e * (total hidden (fun k => b e k * A k c) * s c)) * m c) =
    total hidden (fun k => total edges (fun e => y e * b e k) *
      total channels (fun c => (A k c * s c) * m c)) := by
  have perChannel (c : Nat) := aggregate h edges hidden y (fun k => A k c) b (s c)
  simp only [perChannel]
  simp only [totalMul h hidden, mulTotal h channels, h.assoc]
  exact exchange h channels hidden (fun c k =>
    total edges (fun e => y e * b e k) * (A k c * (s c * m c)))

-- Directional derivative for arbitrary angular and radial perturbations.
-- The sender, projection and message weights are independent of geometry.
-- Each side uses the product rule before or after moving the projection.
theorem factorTangent (edges hidden channels : List Nat) (y dy s m : Nat → R)
    (b db A : Nat → Nat → R) :
    total channels (fun c => total edges (fun e =>
      dy e * (total hidden (fun k => b e k * A k c) * s c) +
      y e * (total hidden (fun k => db e k * A k c) * s c)) * m c) =
    total hidden (fun k => total edges (fun e => dy e * b e k + y e * db e k) *
      total channels (fun c => (A k c * s c) * m c)) := by
  simp only [totalAdd h edges, h.addMul, totalAdd h channels, totalAdd h hidden]
  rw [factor h edges hidden channels dy s m b A, factor h edges hidden channels y s m db A]

-- A binary sender chooses a constant embedding independently on each edge.
-- Mask the angular factor to collect the two species into separate sums.
def mask (z : Nat → Bool) (side : Bool) (y : Nat → R) (e : Nat) : R :=
  if z e = side then y e else 0

def projected (edges hidden channels : List Nat) (z : Nat → Bool)
    (y u v m : Nat → R) (b A : Nat → Nat → R) : R :=
  total channels (fun c => total edges (fun e =>
    y e * (total hidden (fun k => b e k * A k c) * (if z e then u c else v c))) * m c)

def folded (edges hidden channels : List Nat) (y s m : Nat → R) (b A : Nat → Nat → R) : R :=
  total hidden (fun k => total edges (fun e => y e * b e k) *
    total channels (fun c => (A k c * s c) * m c))

theorem binary (zeroAdd : ∀ x : R, 0 + x = x)
    (edges hidden channels : List Nat) (z : Nat → Bool)
    (y u v m : Nat → R) (b A : Nat → Nat → R) :
    projected edges hidden channels z y u v m b A =
      folded edges hidden channels (mask z true y) u m b A +
      folded edges hidden channels (mask z false y) v m b A := by
  have split (e c : Nat) (w : R) :
      y e * (w * (if z e then u c else v c)) =
      mask z true y e * (w * u c) + mask z false y e * (w * v c) := by
    cases he : z e <;> simp [mask, he, h.zeroMul, h.addZero, zeroAdd]
  unfold projected folded
  simp only [split, totalAdd h edges, h.addMul, totalAdd h channels, factor h]

-- The species partition stays fixed under position and cell perturbations.
-- Differentiate the product of the angular and radial inputs on each side.
theorem binaryTangent (zeroAdd : ∀ x : R, 0 + x = x)
    (edges hidden channels : List Nat) (z : Nat → Bool)
    (y dy u v m : Nat → R) (b db A : Nat → Nat → R) :
    projected edges hidden channels z dy u v m b A +
      projected edges hidden channels z y u v m db A =
    (folded edges hidden channels (mask z true dy) u m b A +
      folded edges hidden channels (mask z true y) u m db A) +
    (folded edges hidden channels (mask z false dy) v m b A +
      folded edges hidden channels (mask z false y) v m db A) := by
  rw [binary h zeroAdd, binary h zeroAdd, h.interchange]

end RadialBasis

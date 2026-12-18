/- Exact arithmetic for one component of one irrep and one species.
   Rows can be arbitrarily wide. A zero weight represents an absent path.
   The scale is the reciprocal of the node divisor, assumed defined. -/
namespace Linears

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

def linear (rows : List Nat) (A : Nat → Nat → R) (x : Nat → R) (j : Nat) :=
  total rows fun i => x i * A i j

def compose (mid : List Nat) (A B : Nat → Nat → R) (i k : Nat) :=
  total mid fun j => A i j * B j k

def table (rows : List Nat) (E A : Nat → Nat → R) (b : Nat → R) (s j : Nat) :=
  linear rows A (E s) j + b j

theorem lookup (rows : List Nat) (E A : Nat → Nat → R) (b : Nat → R) (s j : Nat) :
    table rows E A b s j = linear rows A (E s) j + b j := rfl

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

theorem chain (rows mid : List Nat) (A B : Nat → Nat → R) (x : Nat → R) (k : Nat) :
    linear mid B (linear rows A x) k = linear rows (compose mid A B) x k := by
  simp only [linear, compose, totalMul h, mulTotal h, h.assoc]
  exact exchange h mid rows (fun j i => x i * (A i j * B j k))

theorem scale (rows : List Nat) (A : Nat → Nat → R) (x : Nat → R) (c : R) (k : Nat) :
    linear rows A (fun i => c * x i) k = c * linear rows A x k := by
  simp only [linear, mulTotal h, h.assoc]

theorem residual (u v mid : List Nat) (A B C : Nat → Nat → R) (x y : Nat → R) (k : Nat) :
    linear mid C (fun j => linear u A x j + linear v B y j) k =
      linear u (compose mid A C) x k + linear v (compose mid B C) y k := by
  rw [← chain h, ← chain h]
  unfold linear
  simp only [h.addMul, totalAdd h]

end Linears

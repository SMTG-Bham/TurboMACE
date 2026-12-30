/- Exact arithmetic behind the B-spline radial tables
   (cpp/src/common/bspline_grid.hpp, cpp/src/cuda/cuda_math.cuh).
   Rounding, the grid search and the fit are checked numerically. -/
namespace BSpline

def poly (t c0 c1 c2 c3 c4 c5 : Rat) : Rat :=
  t * (t * (t * (t * (t * c5 + c4) + c3) + c2) + c1) + c0

-- The factors of the six coefficients at t in an interval, as the fp64 kernels compute them.
def value (c0 c1 c2 c3 c4 c5 t : Rat) : Rat :=
  1/120 * ((1 - t)^5 * c0 + poly t 26 (-50) 20 20 (-20) 5 * c1
    + (t^2 * (t^2 * (t * (-10) + 30) + -60) + 66) * c2 + poly t 26 50 20 (-20) (-20) 10 * c3
    + poly t 1 5 10 10 5 (-5) * c4 + t^5 * c5)

-- The slope from the differences of neighbouring coefficients (fp32) ...
def p1 (t : Rat) : Rat := t * (t * (t * (t * (-4) + 12) + -6) + -12) + 11
def p2 (t : Rat) : Rat := t * (t * (t * (t * 6 + -12) + -6) + 12) + 11
def p3 (t : Rat) : Rat := t * (t * (t * (t * (-4) + 4) + 6) + 4) + 1

def slope (d0 d1 d2 d3 d4 t : Rat) : Rat :=
  1/24 * ((1 - t)^4 * d0 + p1 t * d1 + p2 t * d2 + p3 t * d3 + t^4 * d4)

-- ... and from the coefficients themselves (fp64).
def slopeDirect (c0 c1 c2 c3 c4 c5 t : Rat) : Rat :=
  1/24 * (-(1 - t)^4 * c0 + ((1 - t)^4 - p1 t) * c1 + (p1 t - p2 t) * c2 + (p2 t - p3 t) * c3
    + (-t^2 * t^2 + p3 t) * c4 + t^4 * c5)

theorem slope_direct (c0 c1 c2 c3 c4 c5 t : Rat) :
    slopeDirect c0 c1 c2 c3 c4 c5 t
      = slope (c1 - c0) (c2 - c1) (c3 - c2) (c4 - c3) (c5 - c4) t := by
  grind [slopeDirect, slope]

-- The value from one coefficient and five differences (fp32). Only this
-- coefficient carries the size of the function, and its factor is one.
def valueSplit (c d0 d1 d2 d3 d4 t : Rat) : Rat :=
  c + 1/120 * (-(1 - t)^5 * d0 - poly t 27 (-55) 30 10 (-15) 4 * d1
    + poly t 27 55 30 (-10) (-15) 6 * d2 + poly t 1 5 10 10 5 (-4) * d3 + t^5 * d4)

theorem value_split (c0 c1 c2 c3 c4 c5 t : Rat) :
    value c0 c1 c2 c3 c4 c5 t
      = valueSplit c2 (c1 - c0) (c2 - c1) (c3 - c2) (c4 - c3) (c5 - c4) t := by
  grind [value, valueSplit, poly]

-- Equal coefficients give a constant.
theorem constant (c t : Rat) : value c c c c c c t = c := by
  grind [value, poly]

/-! ### Smoothness -/

-- A polynomial from its coefficients, the lowest power first, and its derivative.
def eval : List Rat → Rat → Rat
  | [], _ => 0
  | a :: l, t => a + t * eval l t

def scale : Rat → List Rat → List Rat
  | _, [] => []
  | n, a :: l => n * a :: scale (n + 1) l

def derivative (l : List Rat) : List Rat := scale 1 l.tail

-- The polynomial of the interval that reads these six coefficients.
def cell (c0 c1 c2 c3 c4 c5 : Rat) : List Rat :=
  [1/120 * (c0 + 26*c1 + 66*c2 + 26*c3 + c4), 1/24 * (-c0 - 10*c1 + 10*c3 + c4),
   1/12 * (c0 + 2*c1 - 6*c2 + 2*c3 + c4), 1/12 * (-c0 + 2*c1 - 2*c3 + c4),
   1/24 * (c0 - 4*c1 + 6*c2 - 4*c3 + c4), 1/120 * (-c0 + 5*c1 - 10*c2 + 10*c3 - 5*c4 + c5)]

theorem value_cell (c0 c1 c2 c3 c4 c5 t : Rat) :
    value c0 c1 c2 c3 c4 c5 t = eval (cell c0 c1 c2 c3 c4 c5) t := by
  simp only [value, poly, eval, cell]
  grind

-- The slope is the derivative of the function that `value` gives.
theorem slope_cell (c0 c1 c2 c3 c4 c5 t : Rat) :
    slopeDirect c0 c1 c2 c3 c4 c5 t = eval (derivative (cell c0 c1 c2 c3 c4 c5)) t := by
  simp only [slopeDirect, p1, p2, p3, eval, cell, derivative, scale, List.tail]
  grind

-- The next interval reads the coefficients one row further on. At the knot
-- between them the value and four derivatives agree for any coefficients.
theorem knot (c0 c1 c2 c3 c4 c5 c6 : Rat) :
    let left := cell c0 c1 c2 c3 c4 c5
    let right := cell c1 c2 c3 c4 c5 c6
    let d := derivative
    eval left 1 = eval right 0 ∧ eval (d left) 1 = eval (d right) 0
    ∧ eval (d (d left)) 1 = eval (d (d right)) 0
    ∧ eval (d (d (d left))) 1 = eval (d (d (d right))) 0
    ∧ eval (d (d (d (d left)))) 1 = eval (d (d (d (d right)))) 0 := by
  simp only [eval, cell, derivative, scale, List.tail]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> grind

/-! ### Stored rows -/

-- A run of M intervals has M + 5 rows, and a row serves up to six intervals.
theorem rows (M i k : Nat) (hi : i < M) (hk : k < 6) : i + k < M + 5 := by
  omega

-- The fp32 rows hold coefficients and differences to the next row. Interval i
-- reads the differences i ... i + 4 and coefficient i + 2.
theorem stored (c : Nat → Rat) (i : Nat) (t : Rat) :
    let d := fun j => c (j + 1) - c j
    valueSplit (c (i + 2)) (d i) (d (i + 1)) (d (i + 2)) (d (i + 3)) (d (i + 4)) t
      = value (c i) (c (i + 1)) (c (i + 2)) (c (i + 3)) (c (i + 4)) (c (i + 5)) t :=
  (value_split ..).symm

end BSpline
